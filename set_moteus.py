import asyncio
import math


class VelocityLimitExceeded(RuntimeError):
    pass
class TemperatureLimitExceeded(RuntimeError):
    pass

async def set_moteus(motor, torque, max_torque=1.0, max_velocity=3.0, max_temp = 60,
                    safety_brake_duration=3.0, safety_brake_dt=0.02):
    """Command a torque with safety clamps.

    - |torque| is clamped to max_torque.
    - If the most recently observed |velocity| exceeds max_velocity, the motor
      is braked, stopped, and VelocityLimitExceeded is raised.

    Returns the new state from the controller.
    """
    temp = motor.get_temp()
    if temp > max_temp:
        await motor.stop()
        raise TemperatureLimitExceeded(
            f"temperature {temp:+.0f} C exceeded max {max_temp} C, let motor/controller cool down"
        )
        


    if abs(torque) > max_torque:
        torque = math.copysign(max_torque, torque)

    if motor.last_state is not None:
        vel = motor.get_vel()
        if abs(vel) > max_velocity:
            iterations = int(safety_brake_duration / safety_brake_dt)
            for _ in range(iterations):
                state = await motor.controller.set_position(
                    position=math.nan,
                    velocity=0,
                    kp_scale=0,
                    kd_scale=10,
                    maximum_torque=max_torque,
                    query=True,
                )
                motor.last_state = state
                await asyncio.sleep(safety_brake_dt)
            await motor.stop()
            raise VelocityLimitExceeded(
                f"velocity {vel:+.3f} rev/s exceeded max {max_velocity} rev/s"
            )

    state = await motor.controller.set_position(
        position=math.nan,
        velocity=0,
        kp_scale=0,
        kd_scale=0,
        feedforward_torque=torque,
        maximum_torque=max_torque,
        query=True,
    )
    motor.last_state = state
    print(f"pos={motor.get_pos():+.3f} rev  vel={motor.get_vel():+.3f} rev/s  trq={motor.get_trq():+.3f} Nm  temp={motor.get_temp():+.3f} C")
    return state
