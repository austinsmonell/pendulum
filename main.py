import asyncio
from collections import deque


# Either flag, or both. If both are True the sim runs first for sim_duration
# seconds, then the hardware loop starts.
run_hardware = True
run_sim = True
sim_duration = 10.0   # seconds; only used when both flags are True


# Shared controller parameters
dt = 0.01             # control period (s) — 50 Hz keeps the moteus watchdog happy
target_pos = 0.5      # rev
pos_kp = 6
pos_kd = 0
pos_ki = 0
integral_limit = 1  # clamp on |integral| to prevent windup
max_torque_sim = 1.0  # sim has no set_moteus safety net; clamp here
avg_window = 50       # cycles


class MovingAverage:
    def __init__(self, window):
        self.window = deque(maxlen=window)

    def update(self, value):
        self.window.append(float(value))
        return sum(self.window) / len(self.window)


def make_controller():
    from controller import PIDController
    return PIDController(
        target=target_pos, kp=pos_kp, kd=pos_kd, ki=pos_ki,
        dt=dt, integral_limit=integral_limit,
    )


async def run_on_hardware():
    from moteus_wrapper import MoteusMotor
    from initialize import initialize
    from set_moteus import (
        set_moteus,
        VelocityLimitExceeded,
        TemperatureLimitExceeded,
    )

    motor = MoteusMotor()
    controller = make_controller()
    pos_avg = MovingAverage(avg_window)
    vel_avg = MovingAverage(avg_window)
    trq_avg = MovingAverage(avg_window)
    temp_avg = MovingAverage(avg_window)

    try:
        await initialize(motor)

        while True:
            try:
                torque_cmd = controller.compute(motor.get_pos(), motor.get_vel())
                await set_moteus(motor, torque_cmd)
                print(f"pos={pos_avg.update(motor.get_pos()):+.3f} rev  "
                      f"vel={vel_avg.update(motor.get_vel()):+.3f} rev/s  "
                      f"trq={trq_avg.update(motor.get_trq()):+.3f} Nm  "
                      f"temp={temp_avg.update(motor.get_temp()):+.3f} C")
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
    controller = make_controller()
    pos_avg = MovingAverage(avg_window)
    vel_avg = MovingAverage(avg_window)
    trq_avg = MovingAverage(avg_window)
    steps_per_cycle = max(1, int(round(dt / motor.sim_dt)))
    deadline = None if duration is None else time.monotonic() + duration

    with mujoco.viewer.launch_passive(motor.model, motor.data) as viewer:
        viewer.cam.lookat[2] += 1   # raise the camera focal point by 1 m
        try:
            while viewer.is_running():
                if deadline is not None and time.monotonic() >= deadline:
                    break
                torque_cmd = controller.compute(motor.get_pos(), motor.get_vel())
                
                motor.set_torque(torque_cmd)
                motor.step_n(steps_per_cycle)
                viewer.sync()
                print(f"pos={pos_avg.update(motor.get_pos()):+.3f} rev  "
                      f"vel={vel_avg.update(motor.get_vel()):+.3f} rev/s  "
                      f"trq={trq_avg.update(motor.get_trq()):+.3f} Nm")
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
