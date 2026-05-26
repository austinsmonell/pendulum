"""VESC (Flipsky FSESC) hardware backend mirroring the moteus interface.

Provides VescMotor + initialize_vesc + set_vesc as drop-in equivalents of
moteus_wrapper.MoteusMotor + initialize + set_moteus, so run_on_hardware in
main.py can drive a VESC by toggling hardware_backend.

Conventions match the controllers: position in rev, velocity in rev/s, torque
in Nm (via the torque constant kt = tau / current). Flip `direction` to -1.0 if
the motor turns the wrong way for the control sign.
"""
import asyncio
import math

from set_moteus import VelocityLimitExceeded, TemperatureLimitExceeded
from vesc_test import VESC


class VescMotor:
    """Wraps the VESC serial driver with a moteus-like, state-caching API."""

    def __init__(self, port="COM4", pole_pairs=15, kt=0.3588, direction=1.0):
        self.vesc = VESC(port)
        self.pole_pairs = pole_pairs
        self.kt = kt
        self.direction = direction
        self.last_state = None
        # Position comes from the FOC observer angle (pid_pos), interpolated
        # between Hall edges so it avoids the raw 4-deg Hall staircase. It is
        # the *electrical* angle (wraps pole_pairs times per mechanical rev), so
        # we unwrap it to continuous electrical revs and divide in get_pos.
        self._pos_offset = 0.0   # unwrapped electrical revs captured at rezero
        self._last_raw = None    # previous single-turn electrical reading (rev)
        self._unwrapped = 0.0    # continuous multi-turn electrical position (rev)

    async def update(self):
        """Query telemetry, cache it, and advance the position estimate."""
        self.last_state = self.vesc.get_values()
        self._track_position(self.last_state)
        return self.last_state

    def _track_position(self, st):
        # pid_pos: FOC observer *electrical* angle in degrees. Unwrap to a
        # continuous multi-turn electrical rev count (get_pos divides by
        # pole_pairs). Assumes < 0.5 electrical rev between updates; at 100 Hz
        # with 15 pole pairs that's ~3.3 mechanical rev/s, well above pendulum
        # speeds.
        if st.get("pid_pos") is not None:
            raw = (st["pid_pos"] / 360.0) % 1.0
            if self._last_raw is None:
                self._last_raw = raw
            delta = raw - self._last_raw
            if delta > 0.5:
                delta -= 1.0
            elif delta < -0.5:
                delta += 1.0
            self._unwrapped += delta
            self._last_raw = raw
        else:
            # Fallback: raw Hall tachometer (already multi-turn, 4-deg steps).
            self._unwrapped = st["tachometer"] / (6 * self.pole_pairs)

    def get_pos(self):
        # _unwrapped is in electrical revs (pid_pos is the electrical angle), so
        # divide by pole_pairs to get mechanical revolutions.
        return self.direction * (self._unwrapped - self._pos_offset) / self.pole_pairs

    def get_vel(self):
        rev_s = (self.last_state["erpm"] / self.pole_pairs) / 60.0
        return self.direction * rev_s

    def get_trq(self):
        return self.direction * self.last_state["current_motor"] * self.kt

    def get_temp(self):
        return self.last_state["temp_fet"]   # controller FET temperature

    def set_torque(self, torque):
        self.vesc.set_current(self.direction * torque / self.kt)

    async def stop(self):
        self.vesc.set_current(0.0)

    async def rezero(self):
        await self.update()
        self._pos_offset = self._unwrapped


async def initialize_vesc(motor, brake_duration=3.0, brake_current=2.0, dt=0.02):
    """Brake to a stop with braking current, then zero the position.

    Mirrors initialize(): actively holds the motor still, then defines the
    current position as 0 rev.
    """
    await motor.stop()
    for _ in range(int(brake_duration / dt)):
        motor.vesc.set_current_brake(brake_current)
        await asyncio.sleep(dt)
    await motor.stop()
    await motor.rezero()


async def set_vesc(motor, torque, torque_limit=5.0, max_velocity=3.0, max_temp=80,
                   safety_brake_duration=2.0, safety_brake_dt=0.02, brake_current=3.0):
    """Command a torque (Nm) with the same safety clamps as set_moteus.

    - |torque| is clamped to torque_limit.
    - FET over-temperature -> stop and raise TemperatureLimitExceeded.
    - |velocity| over max_velocity -> brake, stop and raise VelocityLimitExceeded.

    Returns the freshly queried state.
    """
    state = await motor.update()

    temp = motor.get_temp()
    if temp > max_temp:
        await motor.stop()
        raise TemperatureLimitExceeded(
            f"FET temp {temp:+.0f} C exceeded max {max_temp} C, let it cool down"
        )

    if abs(torque) > torque_limit:
        torque = math.copysign(torque_limit, torque)

    vel = motor.get_vel()
    if abs(vel) > max_velocity:
        for _ in range(int(safety_brake_duration / safety_brake_dt)):
            motor.vesc.set_current_brake(brake_current)
            await asyncio.sleep(safety_brake_dt)
        await motor.stop()
        raise VelocityLimitExceeded(
            f"velocity {vel:+.3f} rev/s exceeded max {max_velocity} rev/s"
        )

    motor.set_torque(torque)
    return state
