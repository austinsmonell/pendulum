import math

import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

from sim_motor import SimMotor


class PendulumTrackingEnv(gym.Env):
    """Gymnasium env wrapping the MuJoCo pendulum for position tracking.

    The policy learns to drive the joint to ``target_pos`` (rev) and hold it.

    Observation (matches controller convention, theta in rad):
        [cos(theta_err), sin(theta_err), theta_dot]
      where theta_err = (pos - target) * 2*pi and theta_dot = vel * 2*pi.
      The cos/sin encoding wraps cleanly so reaching the target by either
      rotation direction is equivalent.
    Action: scalar in [-1, 1], scaled to +/- max_torque (Nm).
    Reward (energy-shaped swing-up + balance):
      -( w_E*(E - E_top)^2                      # drive total energy to upright
       + upright_gate*(5*theta_err^2 + 0.5*theta_dot^2)  # pin/hold at the top
       + 0.01*torque^2 + 0.05*d_action^2 )      # economical, smooth effort
      where E = KE + PE (from MuJoCo's data.energy), E_top is the energy of the
      upright at rest, and upright_gate = exp(-theta_err^2 / (2*0.5^2)). The
      energy term pumps the pendulum up over multiple swings with weak torque
      and makes it arrive with ~zero KE (so it stops overshooting); spinning has
      E > E_top and is penalized. The gated well captures and balances at top.
    """

    metadata = {"render_modes": ["human"], "render_fps": 100}

    def __init__(self, model_path="pendulum_big.xml", target_pos=0.5, dt=0.05,
                 max_torque=0.4, max_steps=300, render_mode=None):
        super().__init__()
        self.target_pos = target_pos
        self.dt = dt
        self.max_torque = max_torque
        self.max_steps = max_steps
        self.render_mode = render_mode

        self.motor = SimMotor(model_path)
        self.steps_per_cycle = max(1, int(round(dt / self.motor.sim_dt)))

        # Enable MuJoCo's KE/PE computation (data.energy = [potential, kinetic])
        # and capture the energy of the upright at rest as the swing-up target.
        self.motor.model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
        self.energy_weight = 1.0
        self.motor.reset_state(pos=self.target_pos, vel=0.0)
        self.energy_top = float(self.motor.data.energy[0])  # PE at top, KE=0

        self.max_theta_dot = 30.0  # rad/s, clip for a bounded observation
        obs_low = np.array([-1.0, -1.0, -self.max_theta_dot, 0], dtype=np.float32)
        obs_high = np.array([1.0, 1.0, self.max_theta_dot, self.energy_top*2], dtype=np.float32)
        self.observation_space = spaces.Box(obs_low, obs_high, dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

        self._step_count = 0
        self._prev_action = 0.0
        self._viewer = None

    def _obs(self):
        pos = self.motor.get_pos()
        vel = self.motor.get_vel()
        theta_err = (pos - self.target_pos) * 2.0 * math.pi
        theta_dot = float(np.clip(vel * 2.0 * math.pi,
                                  -self.max_theta_dot, self.max_theta_dot))
        energy = self.motor.data.energy[0] + self.motor.data.energy[1]
        energy_err = float(energy) - self.energy_top
        return np.array(
            [math.cos(theta_err), math.sin(theta_err), theta_dot, energy_err],
            dtype=np.float32,
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # Start hanging at the bottom with a small perturbation, so the policy
        # must pump energy by swinging back and forth to reach the top.
        init_pos = self.np_random.uniform(-0.5, 0.5)          # rev
        init_vel = self.np_random.uniform(-1, 1)            # rev/s
        self.motor.reset_state(pos=init_pos, vel=init_vel)
        self._step_count = 0
        self._prev_action = 0.0
        return self._obs(), {}

    def step(self, action):
        a = float(np.clip(action[0], -1.0, 1.0))
        torque = a * self.max_torque
        self.motor.set_torque(torque)
        self.motor.step_n(self.steps_per_cycle)

        pos = self.motor.get_pos()
        vel = self.motor.get_vel()
        # Total mechanical energy vs. the upright-at-rest energy. Driving this
        # to zero pumps the pendulum up (weak torque, multiple swings) and makes
        # it arrive with ~zero kinetic energy; spinning has E > E_top.
        energy = self.motor.data.energy[0] + self.motor.data.energy[1]
        energy_err = float(energy) - self.energy_top

        theta_err = (pos - self.target_pos) * 2.0 * math.pi
        # Wrap to [-pi, pi] so the balance term matches the cos/sin observation.
        theta_err = (theta_err + math.pi) % (2.0 * math.pi) - math.pi
        theta_dot = vel * 2.0 * math.pi
        # Sharp position/velocity well confined to near the top, to capture and
        # hold the upright once the energy term has brought it there.
        upright_gate = 0#math.exp(-(theta_err ** 2) / (2.0 * 0.5 ** 2))
        # Penalize torque *changes* to keep the holding effort smooth.
        d_action = a - self._prev_action
        self._prev_action = a
        reward = -(self.energy_weight * energy_err ** 2
                   + 0.5 * (1.0 * theta_err ** 2 + 0.05 * theta_dot ** 2)
                   + 0.00 * torque ** 2
                   + 0.03 * d_action ** 2)

        self._step_count += 1
        truncated = self._step_count >= self.max_steps

        if self.render_mode == "human":
            self.render()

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
