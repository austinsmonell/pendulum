import asyncio
import math
import moteus


async def main():
    c = moteus.Controller()
    try:
        await c.set_stop()  # clear any prior state

        target_torque = 0.8   # Nm (positive or negative)
        max_torque = 1.0 #Nm
        max_velocity = 3    # rev/s — brake once |velocity| exceeds this
        brake_torque = 1.0    # Nm — max torque the active brake may apply
        braking = False
        rezero = True

        settle_threshold = 0.05   # rev/s — count as "stopped" below this
        settle_frames = 25        # consecutive frames required (25 * 0.02s = 0.5s)
        settle_count = 0

        if rezero:
            # diagnostic-channel equivalent of `d exact 0` — force current
            # output position to exactly 0 before entering the loop.
            await c.set_output_exact(position=0.0)

        # Send commands at 50 Hz to keep the watchdog happy.
        while True:
            
            if braking:
                state = await c.set_position(
                    position=math.nan,         # don't care about position
                    velocity=0,                # target zero velocity
                    kp_scale=0,                # no position term
                    kd_scale=5,                # full velocity term -> active brake
                    maximum_torque=brake_torque,
                    query=True,
                )
                

            else:
                state = await c.set_position(
                    position=math.nan,         # don't care about position
                    velocity=0,                # don't care about velocity
                    kp_scale=0,                # disable position loop
                    kd_scale=0,                # disable velocity loop
                    feedforward_torque=target_torque,  # pure torque command
                    maximum_torque=abs(max_torque),
                    query=True,
                )
            vel = state.values[moteus.Register.VELOCITY]
            pos = state.values[moteus.Register.POSITION]
            if not braking and abs(vel) >= max_velocity:
                braking = True
            

            print(f"pos={state.values[moteus.Register.POSITION]:+.3f}  "
                  f"vel={vel:+.3f}  "
                  f"torque={state.values[moteus.Register.TORQUE]:+.3f}  "
                  f"{'BRAKE' if braking else 'DRIVE'}")
            if braking:
                if abs(vel) < settle_threshold:
                    settle_count += 1
                else:
                    settle_count = 0
                if settle_count >= settle_frames:
                    break

            await asyncio.sleep(0.02)

    finally:
        await c.set_stop()  # always stop on exit


asyncio.run(main())