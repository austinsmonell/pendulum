import math

import numpy as np
from scipy.linalg import solve_continuous_are, solve_discrete_are
from linearize_analytical import linearize_analytical
from linearize_mujoco import linearize_fd


class PIDController:
    """Position PID with derivative-on-measurement and integral clamp."""

    def __init__(self, target, kp, kd, ki, dt, integral_limit):
        self.target = target
        self.kp = kp
        self.kd = kd
        self.ki = ki
        self.dt = dt
        self.integral_limit = integral_limit
        self.integral = 0.0

    def compute(self, pos, vel):
        err = self.target - pos
        self.integral += err * self.dt
        if self.integral > self.integral_limit:
            self.integral = self.integral_limit
        elif self.integral < -self.integral_limit:
            self.integral = -self.integral_limit
        return self.kp * err + self.ki * self.integral - self.kd * vel


class LQRController:
    """LQR for an inverted pendulum linearized at the target.

    State (internal, SI): x = [theta_err, theta_dot] in rad, rad/s.
    Input: torque in Nm. Position I/O is in revolutions (motor convention).
    Dynamics ignore damping: A = [[0, 1], [g/L, 0]], B = [[0], [1/(m L^2)]].
    """

    def __init__(self, target, constants, lin_state, Q=None, R=None, method="finite_differences"):
        self.target = target
        gravity, length, mass = constants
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
        return float(u[0])
