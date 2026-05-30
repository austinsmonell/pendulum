import asyncio
from collections import deque
import math
import time


# Either flag, or both. If both are True the sim runs first for sim_duration
# seconds, then the hardware loop starts.
run_hardware = True
run_sim = True
sim_duration = 10.0   # seconds; only used when both flags are True


# Shared controller parameters
controller_type = "ppo"   # "pid", "lqr", "ppo", or "cascade"
dt = 0.05             # control period (s) — 100 Hz
target = (0.5, 0.0)     # rev, revs/s

ppo_model_path = "ppo_pendulum"  # saved PPO model (no .zip extension)

# Cascade: RL outer loop sets a reference, inner LQR tracks it at loop freq.
cascade_model_path = "ppo_cascade"  # outer-loop policy (trained by train_cascade.py)
cascade_ref_span = 1.0     # rev; RL position target = target_pos +/- this
cascade_vel_span = 1.0     # rev/s; RL velocity target = +/- this
cascade_outer_period = 10  # inner LQR ticks per outer RL update (100 Hz -> 10 Hz)

# PID gains
pos_kp = 10
pos_kd = 2
pos_ki = 0.02
integral_limit = 1  # clamp on |integral| to prevent windup

# LQR plant params + cost weights
lqr_Q_diag = (10.0, 1.0)  # [theta_err, theta_dot]
lqr_R = 1.0

max_torque = 0.4  # sim has no set_moteus safety net; clamp here

gravity, length, mass = -9.81, 0.44, 0.155
print_period = 0.05 # print out period in seconds 

# Hardware backend for run_on_hardware: "moteus", "vesc" (USB), or "vesc_udp"
hardware_backend = "vesc_udp"
vesc_port = "COM4"
vesc_pole_pairs = 15
vesc_kt = 0.3588          # Nm/A; Kt = 8.27/Kv or 1.5*pole_pairs*flux_linkage
vesc_direction = 1.0      # flip to -1.0 if the motor drives the wrong way

# vesc_udp: VESC reached over WiFi/UDP via the Nano 33 IoT bridge
vesc_udp_host = "192.168.0.111"   # bridge IP (printed on the Nano's USB Serial)
vesc_udp_port = 5005

def make_controller():
    if controller_type == "pid":
        from controller import PIDController
        return PIDController(
            target=target, kp=pos_kp, kd=pos_kd, ki=pos_ki,
            dt=dt, integral_limit=integral_limit,
            max_torque=max_torque
        )
    if controller_type == "lqr":
        import numpy as np
        from controller import LQRController
        return LQRController(
            target=target,
            constants=[gravity, length, mass],
            lin_state = [math.pi, 0, 0],
            Q=np.diag(lqr_Q_diag),
            R=np.array([[lqr_R]]),
            method="finite_differences",
            max_torque=max_torque
        )
    if controller_type == "ppo":
        from controller import RLController
        return RLController(
            target=target,
            model_path=ppo_model_path,
            max_torque=max_torque,
        )
    if controller_type == "cascade":
        import numpy as np
        from controller import LQRController, CascadedController
        lqr = LQRController(
            target=target,
            constants=[gravity, length, mass],
            lin_state=[math.pi, 0, 0],
            Q=np.diag(lqr_Q_diag),
            R=np.array([[lqr_R]]),
            method="finite_differences",
            max_torque=max_torque,
        )
        return CascadedController(
            lqr=lqr,
            model_path=cascade_model_path,
            base_target=target,
            ref_span=cascade_ref_span,
            vel_span=cascade_vel_span,
            outer_period=cascade_outer_period,
        )
    raise ValueError(f"unknown controller_type: {controller_type!r}")


async def run_on_hardware(controller):
    from set_moteus import VelocityLimitExceeded, TemperatureLimitExceeded

    if hardware_backend == "moteus":
        from moteus_wrapper import MoteusMotor
        from initialize import initialize as init_fn
        from set_moteus import set_moteus as set_fn
        motor = MoteusMotor()
    elif hardware_backend == "vesc":
        from set_vesc import VescMotor, initialize_vesc as init_fn, set_vesc as set_fn
        motor = VescMotor(port=vesc_port, pole_pairs=vesc_pole_pairs,
                          kt=vesc_kt, direction=vesc_direction)
    elif hardware_backend == "vesc_udp":
        from set_vesc_udp import VescMotor, initialize_vesc as init_fn, set_vesc as set_fn
        motor = VescMotor(host=vesc_udp_host, port=vesc_udp_port,
                          pole_pairs=vesc_pole_pairs, kt=vesc_kt,
                          direction=vesc_direction)
    else:
        raise ValueError(f"unknown hardware_backend: {hardware_backend!r}")

    try:
        await init_fn(motor)

        init_time = time.perf_counter()
        next_iter = time.perf_counter()
        iter = 0
        while True:
            iter += 1
            try:
                temp = motor.get_temp()
                torque_cmd = controller.compute(motor.get_pos(), motor.get_vel())
                await set_fn(motor, torque_cmd)
                pos = motor.get_pos()
                vel = motor.get_vel()
                trq = motor.get_trq()
                if iter % int(print_period/dt) == 0:
                    print(f"time={time.perf_counter()-init_time:+.3f} s  "
                        f"pos_cmd={controller.target_pos:+.3f} rev  "
                        f"pos={pos:+.3f} rev  "
                        f"vel_cmd={controller.target_vel:+.3f} rev/s  "
                        f"vel={vel:+.3f} rev/s  "
                        f"trq_cmd={torque_cmd:+.3f} Nm  "
                        f"trq={trq:+.3f} Nm  "
                        f"temp={temp:+.3f} C")
            except (VelocityLimitExceeded, TemperatureLimitExceeded) as e:
                print(f"safety stop: {e}")
                break

            # Wait until next_iter, regardless of how inaccurate asyncio.sleep is
            next_iter += dt

            while time.perf_counter() < next_iter:
                pass
    finally:
        # Shield the stop so a cancellation (e.g. Ctrl+C) can't abort it
        # before the controller actually receives the stop command.
        await asyncio.shield(asyncio.ensure_future(motor.stop()))


async def run_in_sim(controller, duration=None):
    import mujoco.viewer
    from sim_motor import SimMotor

    motor = SimMotor("pendulum_big.xml")
    steps_per_cycle = max(1, int(round(dt / motor.sim_dt)))

    with mujoco.viewer.launch_passive(motor.model, motor.data) as viewer:
        viewer.cam.lookat[2] += 1
        sim_start = motor.data.time
        wall_start = time.perf_counter()
        
        try:
            iter = 0
            while True:
                iter += 1
                if duration is not None and (motor.data.time - sim_start) >= duration:
                    break
                
                # Run physics for this control cycle
                torque_cmd = controller.compute(motor.get_pos(), motor.get_vel())
                motor.set_torque(torque_cmd)
                motor.step_n(steps_per_cycle)
                viewer.sync()
                if iter % int(print_period/dt) == 0:
                    print(f"time={motor.data.time-sim_start:+.3f} s  "
                        f"pos_cmd={controller.target_pos:+.3f} rev  "
                        f"pos={motor.get_pos():+.3f} rev  "
                        f"vel_cmd={controller.target_vel:+.3f} rev/s  "
                        f"vel={motor.get_vel():+.3f} rev/s  "
                        f"trq_cmd={torque_cmd:+.3f} Nm  "
                        f"trq={motor.get_trq():+.3f} Nm")
                
                # Synchronize wall clock to sim clock
                sim_elapsed = motor.data.time - sim_start
                wall_elapsed = time.perf_counter() - wall_start
                lag = sim_elapsed - wall_elapsed  # positive means sim is ahead
                
                if lag > 0:
                    # Sim is ahead — wait for wall clock to catch up
                    target_wall = wall_start + sim_elapsed
                    while time.perf_counter() < target_wall:
                        await asyncio.sleep(max(0, target_wall - time.perf_counter()))
                # If lag < 0, sim is behind — just run as fast as possible to catch up
        finally:
            motor.stop()


async def main():
    controller = make_controller()
    if not (run_hardware or run_sim):
        raise RuntimeError(
            "Set at least one of run_hardware / run_sim to True.")
    if run_sim:
        # If hardware is also enabled, time-box the sim; otherwise run until
        # the viewer is closed.
        await run_in_sim(controller, duration=sim_duration if run_hardware else None)
    if run_hardware:
        await run_on_hardware(controller)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
