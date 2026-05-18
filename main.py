import asyncio


# Either flag, or both. If both are True the sim runs first for sim_duration
# seconds, then the hardware loop starts.
run_hardware = True
run_sim = True
sim_duration = 20.0   # seconds; only used when both flags are True


# Shared controller parameters
dt = 0.02             # control period (s) — 50 Hz keeps the moteus watchdog happy
target_pos = 0.5      # rev
pos_kp = 8
pos_kd = 1
pos_ki = 1
integral_limit = 1  # clamp on |integral| to prevent windup
max_torque_sim = 1.0  # sim has no set_moteus safety net; clamp here


async def run_on_hardware():
    from moteus_wrapper import MoteusMotor
    from initialize import initialize
    from set_moteus import (
        set_moteus,
        VelocityLimitExceeded,
        TemperatureLimitExceeded,
    )

    motor = MoteusMotor()
    integral = 0.0

    try:
        await initialize(motor)

        while True:
            try:
                #_________________________Controller________________________________
                pos_err = target_pos - motor.get_pos()
                integral += pos_err * dt
                if integral > integral_limit:
                    integral = integral_limit
                elif integral < -integral_limit:
                    integral = -integral_limit
                # Derivative on measurement (-kd * velocity) avoids derivative
                # kick when target_pos changes and reuses the controller's vel.
                torque_cmd = (pos_kp * pos_err
                              + pos_ki * integral
                              - pos_kd * motor.get_vel())
                await set_moteus(motor, torque_cmd)
                #___________________________________________________________________
            except VelocityLimitExceeded as e:
                print(f"safety stop: {e}")
                break
            except TemperatureLimitExceeded as e:
                print(f"safety stop: {e}")
                break

            await asyncio.sleep(dt)

    finally:
        # Shield the stop so a cancellation (e.g. Ctrl+C) can't abort it
        # before the controller actually receives the stop command.
        await asyncio.shield(asyncio.ensure_future(motor.stop()))


async def run_in_sim(duration=None):
    import time
    import mujoco.viewer
    from sim_motor import SimMotor

    motor = SimMotor("pendulum.xml")
    integral = 0.0
    steps_per_cycle = max(1, int(round(dt / motor.sim_dt)))
    deadline = None if duration is None else time.monotonic() + duration

    with mujoco.viewer.launch_passive(motor.model, motor.data) as viewer:
        viewer.cam.lookat[2] += 1   # raise the camera focal point by 1 m
        try:
            while viewer.is_running():
                if deadline is not None and time.monotonic() >= deadline:
                    break
                #_________________________Controller________________________________
                pos_err = target_pos - motor.get_pos()
                integral += pos_err * dt
                if integral > integral_limit:
                    integral = integral_limit
                elif integral < -integral_limit:
                    integral = -integral_limit
                torque_cmd = (pos_kp * pos_err
                              + pos_ki * integral
                              - pos_kd * motor.get_vel())
                if torque_cmd > max_torque_sim:
                    torque_cmd = max_torque_sim
                elif torque_cmd < -max_torque_sim:
                    torque_cmd = -max_torque_sim
                motor.set_torque(torque_cmd)
                motor.step_n(steps_per_cycle)
                viewer.sync()
                #___________________________________________________________________
                print(f"pos={motor.get_pos():+.3f} rev  "
                      f"vel={motor.get_vel():+.3f} rev/s  "
                      f"trq={motor.get_trq():+.3f} Nm")
                await asyncio.sleep(dt)
        finally:
            motor.stop()


async def main():
    if not (run_hardware or run_sim):
        raise RuntimeError(
            "Set at least one of run_hardware / run_sim to True.")
    if run_sim:
        # If hardware is also enabled, time-box the sim; otherwise run until
        # the viewer is closed.
        await run_in_sim(duration=sim_duration if run_hardware else None)
    if run_hardware:
        await run_on_hardware()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
