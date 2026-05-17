import asyncio

from moteus_wrapper import MoteusMotor
from initialize import initialize
from set_moteus import set_moteus, VelocityLimitExceeded


async def main():
    motor = MoteusMotor()

    target_torque = 0.5   # Nm
    dt = 0.02             # 50 Hz keeps the moteus watchdog happy

    try:
        await initialize(motor)

        while True:
            try:
                await set_moteus(motor, target_torque)
            except VelocityLimitExceeded as e:
                print(f"safety stop: {e}")
                break

            await asyncio.sleep(dt)

    finally:
        await motor.stop()


asyncio.run(main())
