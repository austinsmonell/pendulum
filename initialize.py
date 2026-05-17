import asyncio
import math


async def initialize(motor, brake_duration=7.0, brake_torque=1.0, dt=0.02):
    """Brake for `brake_duration` seconds, then rezero position to 0.

    Holds velocity=0 with kd active and bounded torque, which actively pulls
    the motor to a stop. Once the brake phase ends, the controller's reported
    output position is set to exactly 0 (equivalent to `d exact 0`).
    """
    await motor.stop()  # clear any prior state

    iterations = int(brake_duration / dt)
    for _ in range(iterations):
        state = await motor.controller.set_position(
            position=math.nan,
            velocity=0,
            kp_scale=0,
            kd_scale=10,
            maximum_torque=brake_torque,
            query=True,
        )
        motor.last_state = state
        await asyncio.sleep(dt)

    await motor.rezero()
    await motor.update()
