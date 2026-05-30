"""VESC hardware backend over WiFi/UDP (mirrors set_vesc but via UDP).

Drop-in replacement for set_vesc when the VESC is reached through the
Nano 33 IoT bridge sketch (wifi_udp_bridge.ino) instead of USB serial.
Provides VescMotor + initialize_vesc + set_vesc with the same names and
semantics, so run_on_hardware can import from set_vesc_udp instead of
set_vesc to switch transports.

Conventions match the controllers: position in rev, velocity in rev/s, torque
in Nm (via the torque constant kt = tau / current). Flip `direction` to -1.0
if the motor turns the wrong way for the control sign.
"""
import asyncio
import math
import time

from set_moteus import VelocityLimitExceeded, TemperatureLimitExceeded
from vesc_udp import VescUdp


class VescMotor:
    """Wraps the VESC UDP driver with a moteus-like, state-caching API."""

    def __init__(self, host, port=5005, pole_pairs=15, kt=0.3588,
                 direction=1.0, pos_filter_gain=0.1, timeout=0.5):
        self.vesc = VescUdp(host, port, timeout=timeout)
        self.pole_pairs = pole_pairs
        self.kt = kt
        self.direction = direction
        self.pos_filter_gain = pos_filter_gain  # position correction gain
        self.last_state = None
        # Raw position (Hall tachometer, multi-turn rev) is quantized at low
        # speed by the 6 Hall states. It is interpolated between edges by
        # integrating the raw erpm velocity (complementary filter).
        self._pos_offset = 0.0   # tachometer revs captured at rezero
        self._filt_pos = 0.0     # filtered mechanical position (rev)
        self._last_time = None   # perf_counter at previous update

    async def update(self):
        """Query telemetry, cache it, and advance the position estimate."""
        self.last_state = self.vesc.get_values()
        self._update_position(self.last_state)
        return self.last_state

    def _update_position(self, st):
        # Complementary filter: integrate the raw erpm velocity to interpolate
        # between the coarse Hall tachometer edges, then correct toward the
        # quantized reading. Turns the 4-deg staircase into a ramp without the
        # phase lag of a plain low-pass.
        raw_pos = self.direction * (
            st["tachometer"] / (6 * self.pole_pairs) - self._pos_offset)
        raw_vel = self.get_vel()
        now = time.perf_counter()
        if self._last_time is None:
            self._filt_pos = raw_pos
        else:
            dt = now - self._last_time
            pred = self._filt_pos + raw_vel * dt
            self._filt_pos = pred + self.pos_filter_gain * (raw_pos - pred)
        self._last_time = now

    def get_pos(self):
        return self._filt_pos

    def get_vel(self):
        return self.direction * (self.last_state["erpm"] / self.pole_pairs) / 60.0

    def get_trq(self):
        return self.direction * self.last_state["current_motor"] * self.kt

    def get_temp(self):
        return self.last_state["temp_fet"]   # controller FET temperature

    def set_torque(self, torque):
        self.vesc.set_current(self.direction * torque / self.kt)

    async def stop(self):
        self.vesc.set_current(0.0)

    async def rezero(self):
        st = await self.update()
        self._pos_offset = st["tachometer"] / (6 * self.pole_pairs)
        self._filt_pos = 0.0
        self._last_time = None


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


async def set_vesc(motor, torque, torque_limit=5.0, max_velocity=3.0, max_temp=40,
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
