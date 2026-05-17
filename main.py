import asyncio

from moteus_wrapper import MoteusMotor
from initialize import initialize
from set_moteus import set_moteus, VelocityLimitExceeded, TemperatureLimitExceeded


async def main():
    motor = MoteusMotor()

    target_torque = 0.5   # Nm
    dt = 0.02             # 50 Hz keeps the moteus watchdog happy
    target_pos = 0.5
    pos_kp = 3.5
    pos_kd = 0.1
    pos_ki = 0
    integral_limit = 1.0  # clamp on |integral| to prevent windup

    integral = 0.0        # PID integral accumulator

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


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
