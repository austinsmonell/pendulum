"""Gymnasium env to train the RL outer loop of the cascaded controller.

Each env step is one *outer* tick: the RL action sets a position reference, and
an inner LQR then stabilizes toward it for `outer_period` control ticks (the
~10 Hz outer / 100 Hz inner split). The reward accrues over those inner ticks,
so the policy learns which references drive the pendulum upright and hold it.

The observation and reference mapping match controller.CascadedController, so a
policy trained here drops straight into it.
"""
import math

import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

from sim_motor import SimMotor
from controller import LQRController


class CascadedRefEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 100}

    def __init__(self, model_path="pendulum_big.xml", base_target=(0.5, 0.0),
                 ref_span=1.0, vel_span=1.0, dt=0.01, outer_period=10,
                 max_torque=0.4, max_outer_steps=200, constants=(0, 0, 0),
                 lqr_Q=(10.0, 1.0), lqr_R=1.0, render_mode=None):
        super().__init__()
        self.base_target = base_target
        self.ref_span = ref_span
        self.vel_span = vel_span
        self.dt = dt
        self.outer_period = outer_period
        self.max_outer_steps = max_outer_steps
        self.render_mode = render_mode

        self.motor = SimMotor(model_path)
        self.steps_per_cycle = max(1, int(round(dt / self.motor.sim_dt)))

        # Inner LQR -- same construction the runtime cascade uses.
        self.lqr = LQRController(
            target=base_target, constants=(0, 0, 0),
            lin_state=[math.pi, 0, 0],
            Q=np.diag(lqr_Q), R=np.array([[lqr_R]]),
            method="finite_differences", max_torque=max_torque)
        self.lqr._prev_target = base_target
        # Enable MuJoCo's KE/PE computation (data.energy = [potential, kinetic])
        # and capture the energy of the upright at rest as the swing-up target.
        self.motor.model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
        self.energy_weight = 1.0
        self.motor.reset_state(pos=self.base_target[0], vel=0.0)
        self.energy_top = float(self.motor.data.energy[0])  # PE at top, KE=0

        self.max_theta_dot = 30.0
        obs_low = np.array([-1.0, -1.0, -self.max_theta_dot, 0], dtype=np.float32)
        obs_high = np.array([1.0, 1.0, self.max_theta_dot, self.energy_top*2], dtype=np.float32)
        self.observation_space = spaces.Box(obs_low, obs_high, dtype=np.float32)
        # action = [position-target scale, velocity-target scale], both [-1, 1]
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self._prev_action = 0.0
        self._outer_count = 0
        self._viewer = None

    def _obs(self):
        pos = self.motor.get_pos()
        vel = self.motor.get_vel()
        theta_err = (pos - self.base_target[0]) * 2.0 * math.pi
        theta_dot = float(np.clip(vel * 2.0 * math.pi,
                                  -self.max_theta_dot, self.max_theta_dot))
        energy = self.motor.data.energy[0] + self.motor.data.energy[1]
        energy_err = float(energy) - self.energy_top
        return np.array(
            [math.cos(theta_err), math.sin(theta_err), theta_dot, energy_err],
            dtype=np.float32,
        )

    def _tick_reward(self, torque):
        pos = self.motor.get_pos()
        vel = self.motor.get_vel()

        energy = self.motor.data.energy[0] + self.motor.data.energy[1]
        energy_err = float(energy) - self.energy_top

        d_action = (torque-self._prev_action)/self.lqr.max_torque
        self._prev_action = torque

        theta_err = (pos - self.base_target[0]) * 2.0 * math.pi
        # Wrap to [-pi, pi] so the balance term matches the cos/sin observation.
        theta_err = (theta_err + math.pi) % (2.0 * math.pi) - math.pi
        theta_dot_err = (vel - self.base_target[1]) * 2.0 * math.pi
        # Sharp position/velocity well confined to near the top, to capture and
        # hold the upright once the energy term has brought it there. Gating it
        # keeps the energy term free to drive large swings during swing-up.
        upright_gate = math.exp(-(theta_err ** 2) / (2.0 * 0.5 ** 2))
        # reward = -(self.energy_weight * energy_err ** 2
        #            + 0.5 * upright_gate * (1.0 * theta_err ** 2 + 0.1 * theta_dot_err ** 2)
        #            + 0.0 * d_action ** 2)
        reward = -(self.energy_weight * energy_err ** 2
                   + 0.5 * (1.0 * theta_err ** 2 + 0.05 * theta_dot_err ** 2)
                   + 0.00 * torque ** 2
                   + 0.03 * d_action ** 2)
        return reward

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        init_pos = self.np_random.uniform(-0.5, 0.5)
        init_vel = self.np_random.uniform(-1, 1)
        self.motor.reset_state(pos=init_pos, vel=init_vel)
        self._outer_count = 0
        self._prev_action = 0.0
        self.lqr._prev_target = self.base_target
        return self._obs(), {}

    def step(self, action):
        # Outer action -> position + velocity reference for the inner LQR.
        a = np.clip(action, -1.0, 1.0)
        pos_ref = self.base_target[0] + float(a[0]) * self.ref_span
        vel_ref = self.base_target[1] + float(a[1]) * self.vel_span
        self.lqr.target = [pos_ref, vel_ref]
        d_pos_ref = (self.lqr.target[0]-self.lqr._prev_target[0])/self.ref_span
        d_vel_ref = (self.lqr.target[1]-self.lqr._prev_target[1])/self.vel_span

        self.lqr._prev_target = self.lqr.target
        # Inner loop: LQR stabilizes toward the reference for outer_period ticks.
        reward = 0.0
        for _ in range(self.outer_period):
            torque = self.lqr.compute(self.motor.get_pos(), self.motor.get_vel())
            self.motor.set_torque(torque)
            self.motor.step_n(self.steps_per_cycle)
            reward += self._tick_reward(torque)
            if self.render_mode == "human":
                self.render()
        reward /= self.outer_period
        # Action-rate penalty: discourage the outer loop from snapping its
        # reference around (which forces the inner LQR to oscillate). d_pos_ref
        # and d_vel_ref are normalized to action units (each in [-2, 2]).
        reward -= 0.00 * (d_pos_ref ** 2 + d_vel_ref ** 2)

        self._outer_count += 1
        truncated = self._outer_count >= self.max_outer_steps
        return self._obs(), reward, False, truncated, {}

    def render(self):
        if self.render_mode != "human":
            return
        import mujoco.viewer
        if self._viewer is None:
            self._viewer = mujoco.viewer.launch_passive(
                self.motor.model, self.motor.data)
            self._viewer.cam.lookat[2] += 1
        self._viewer.sync()

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
