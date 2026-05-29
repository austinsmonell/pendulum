import math

import numpy as np
from scipy.linalg import solve_continuous_are, solve_discrete_are
from linearize_analytical import linearize_analytical
from linearize_mujoco import linearize_fd


class PIDController:
    """Position PID with derivative-on-measurement and integral clamp."""

    def __init__(self, target, kp, kd, ki, dt, integral_limit, max_torque=1):
        self.target = target
        self.kp = kp
        self.kd = kd
        self.ki = ki
        self.dt = dt
        self.integral_limit = integral_limit
        self.integral = 0.0
        self.max_torque = max_torque

    def compute(self, pos, vel):
        err = self.target - pos
        self.integral += err * self.dt
        if self.integral > self.integral_limit:
            self.integral = self.integral_limit
        elif self.integral < -self.integral_limit:
            self.integral = -self.integral_limit
        u = self.kp * err + self.ki * self.integral - self.kd * vel
        trq_cmd = np.clip(u, -self.max_torque, self.max_torque)
        return trq_cmd


class LQRController:
    """LQR for an inverted pendulum linearized at the target.

    State (internal, SI): x = [theta_err, theta_dot] in rad, rad/s.
    Input: torque in Nm. Position I/O is in revolutions (motor convention).
    Dynamics ignore damping: A = [[0, 1], [g/L, 0]], B = [[0], [1/(m L^2)]].
    """

    def __init__(self, target, constants, lin_state, Q=None, R=None, method="finite_differences", max_torque=1):
        self.target = target
        gravity, length, mass = constants
        self.max_torque = max_torque
        if Q is None:
            Q = np.diag([10.0, 1.0])
        if R is None:
            R = np.array([[1.0]])
        A = []
        B = []
        P = []
        match method:
            case "hardcode":
                A = np.array([[0.0, 1.0], [gravity / length, 0.0]])
                B = np.array([[0.0], [1.0 / mass * length ** 2]])
                P = solve_continuous_are(A, B, Q, R)
            case "analytical":
                A, B = linearize_analytical(lin_state, constants)
                P = solve_continuous_are(A, B, Q, R)
            case "finite_differences":
                A, B = linearize_fd(lin_state)
                P = solve_discrete_are(A, B, Q, R)
        
        self.K = np.linalg.solve(R, B.T @ P)  # shape (1, 2)

    def compute(self, pos, vel):
        theta_err = (pos - self.target) * 2.0 * math.pi
        theta_dot = vel * 2.0 * math.pi
        u = -self.K @ np.array([theta_err, theta_dot])
        trq_cmd = np.clip(float(u[0]), -self.max_torque, self.max_torque)
        return trq_cmd


class RLController:
    """PPO policy trained with pendulum_env.PendulumTrackingEnv.

    Reconstructs the same observation the policy was trained on and maps the
    [-1, 1] action back to torque. Position I/O is in revolutions.
    """

    def __init__(self, target, model_path, max_torque=1):
        from stable_baselines3 import PPO
        self.target = target
        self.max_torque = max_torque
        self.model = PPO.load(model_path)

    def compute(self, pos, vel):
        theta_err = (pos - self.target) * 2.0 * math.pi
        theta_dot = vel * 2.0 * math.pi
        obs = np.array(
            [math.cos(theta_err), math.sin(theta_err), theta_dot],
            dtype=np.float32,
        )
        action, _ = self.model.predict(obs, deterministic=True)
        return float(action[0]) * self.max_torque


class CascadedController:
    """RL outer loop (low frequency) sets a position reference that an inner
    LQR tracks at loop frequency.

    - Inner: an LQRController, recomputed every tick toward the current
      reference (stabilizing feedback, clamped to its own max_torque).
    - Outer: a PPO policy queried every `outer_period` ticks; its [-1, 1]
      action maps to a target position: reference = base_target + a * ref_span.

    Same compute(pos, vel) -> torque interface as the other controllers.
    Train the outer policy with cascade_env.CascadedRefEnv.
    """

    def __init__(self, lqr, model_path, base_target, ref_span=0.5,
                 outer_period=10):
        from stable_baselines3 import PPO
        self.lqr = lqr
        self.model = PPO.load(model_path)
        self.base_target = base_target
        self.ref_span = ref_span
        self.outer_period = outer_period
        self._tick = 0
        self._reference = base_target
        self.lqr.target = base_target

    def _update_reference(self, pos, vel):
        theta_err = (pos - self.base_target) * 2.0 * math.pi
        theta_dot = vel * 2.0 * math.pi
        obs = np.array(
            [math.cos(theta_err), math.sin(theta_err), theta_dot],
            dtype=np.float32,
        )
        action, _ = self.model.predict(obs, deterministic=True)
        self._reference = self.base_target + float(action[0]) * self.ref_span
        self.lqr.target = self._reference

    def compute(self, pos, vel):
        # Outer loop: refresh the LQR reference every outer_period ticks.
        if self._tick % self.outer_period == 0:
            self._update_reference(pos, vel)
        self._tick += 1
        # Inner loop: LQR stabilizes toward the current reference every tick.
        return self.lqr.compute(pos, vel)
