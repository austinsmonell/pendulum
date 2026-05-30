import math

import numpy as np
from scipy.linalg import solve_continuous_are, solve_discrete_are
from linearize_analytical import linearize_analytical
from linearize_mujoco import linearize_fd


def mujoco_energy_params(model_path, joint_name="hinge", gravity=9.81):
    """Extract (inertia_about_hinge, mass, cg_distance) from a MuJoCo model so
    mechanical energy can be computed analytically at runtime (no sim needed).

    inertia = joint-space mass-matrix term M[dof,dof] (kg m^2)
    mass    = total moving subtree mass (kg)
    l_cg    = perpendicular distance from the hinge axis to the subtree CG (m)
    """
    import mujoco
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if jid < 0:
        raise ValueError(f"joint '{joint_name}' not found in {model_path}")
    dof = model.jnt_dofadr[jid]
    bid = model.jnt_bodyid[jid]
    mujoco.mj_forward(model, data)

    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, M, data.qM)
    inertia = float(M[dof, dof])

    mass = float(model.body_subtreemass[bid])
    anchor = np.array(data.xanchor[jid])
    axis = np.array(data.xaxis[jid])
    com = np.array(data.subtree_com[bid])
    r = com - anchor
    l_cg = float(np.linalg.norm(r - np.dot(r, axis) * axis))  # perp to hinge axis
    return inertia, mass, l_cg


def energy_error(theta_err, theta_dot, inertia, mgl):
    """Mechanical energy relative to the upright at rest (J).

    theta_err: angle from upright (rad), theta_dot: rad/s, mgl = mass*g*l_cg.
    Matches MuJoCo's (PE+KE) - PE_upright (the absolute-PE offset cancels).
    """
    return 0.5 * inertia * theta_dot ** 2 - mgl * (1.0 - math.cos(theta_err))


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
        err = self.target[0] - pos
        self.integral += err * self.dt
        if self.integral > self.integral_limit:
            self.integral = self.integral_limit
        elif self.integral < -self.integral_limit:
            self.integral = -self.integral_limit
        u = self.kp * err + self.ki * self.integral - self.kd * vel
        trq_cmd = np.clip(u, -self.max_torque, self.max_torque)
        return trq_cmd

    @property
    def target_pos(self):
        return self.target[0]

    @property
    def target_vel(self):
        # PID drives velocity to zero implicitly (the -kd*vel term).
        return self.target[1]


class LQRController:
    """LQR for an inverted pendulum linearized at the target.

    State (internal, SI): x = [theta_err, theta_dot] in rad, rad/s.
    Input: torque in Nm. Position I/O is in revolutions (motor convention).
    Dynamics ignore damping: A = [[0, 1], [g/L, 0]], B = [[0], [1/(m L^2)]].
    """

    def __init__(self, target, constants, lin_state, Q=None, R=None, method="finite_differences", max_torque=1):
        self.target = target  # [theta_target (rev), theta_dot_target (rev/s)]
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
        theta_err = (pos - self.target[0]) * 2.0 * math.pi
        theta_dot_err = (vel - self.target[1]) * 2.0 * math.pi
        u = -self.K @ np.array([theta_err, theta_dot_err])
        trq_cmd = np.clip(float(u[0]), -self.max_torque, self.max_torque)
        return trq_cmd

    @property
    def target_pos(self):
        # target = [theta_target, theta_dot_target]; expose the position only
        return self.target[0]

    @property
    def target_vel(self):
        return self.target[1]


class RLController:
    """PPO policy trained with pendulum_env.PendulumTrackingEnv.

    Reconstructs the same observation the policy was trained on and maps the
    [-1, 1] action back to torque. Position I/O is in revolutions.
    """

    def __init__(self, target, model_path, max_torque=1,
                 plant_model="pendulum_big.xml", max_theta_dot=30.0):
        from stable_baselines3 import PPO
        self.target = target
        self.max_torque = max_torque
        self.max_theta_dot = max_theta_dot
        self.model = PPO.load(model_path)
        inertia, mass, l_cg = mujoco_energy_params(plant_model)
        self._inertia = inertia
        self._mgl = mass * 9.81 * l_cg

    def compute(self, pos, vel):
        theta_err = (pos - self.target[0]) * 2.0 * math.pi
        theta_dot = (vel - self.target[1]) * 2.0 * math.pi
        e_err = energy_error(theta_err, theta_dot, self._inertia, self._mgl)
        obs = np.array(
            [math.cos(theta_err), math.sin(theta_err),
             float(np.clip(theta_dot, -self.max_theta_dot, self.max_theta_dot)),
             e_err],
            dtype=np.float32,
        )
        action, _ = self.model.predict(obs, deterministic=True)
        return float(action[0]) * self.max_torque

    @property
    def target_pos(self):
        return self.target[0]

    @property
    def target_vel(self):
        # The torque PPO doesn't command a velocity target.
        return self.target[1]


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
                 vel_span=2.0, outer_period=10, plant_model="pendulum_big.xml",
                 max_theta_dot=30.0):
        from stable_baselines3 import PPO
        self.lqr = lqr
        self.model = PPO.load(model_path)
        # base_target = [base position (rev), base velocity (rev/s)]
        self.base_target = base_target
        self.ref_span = ref_span
        self.vel_span = vel_span
        self.outer_period = outer_period
        self.max_theta_dot = max_theta_dot
        inertia, mass, l_cg = mujoco_energy_params(plant_model)
        self._inertia = inertia
        self._mgl = mass * 9.81 * l_cg
        self._tick = 0
        self._reference = list(base_target)
        self.lqr.target = list(base_target)

    def _update_reference(self, pos, vel):
        theta_err = (pos - self.base_target[0]) * 2.0 * math.pi
        theta_dot = vel * 2.0 * math.pi
        e_err = energy_error(theta_err, theta_dot, self._inertia, self._mgl)
        obs = np.array(
            [math.cos(theta_err), math.sin(theta_err),
             float(np.clip(theta_dot, -self.max_theta_dot, self.max_theta_dot)),
             e_err],
            dtype=np.float32,
        )
        action, _ = self.model.predict(obs, deterministic=True)
        pos_ref = self.base_target[0] + float(action[0]) * self.ref_span
        vel_ref = self.base_target[1] + float(action[1]) * self.vel_span
        self._reference = [pos_ref, vel_ref]
        self.lqr.target = [pos_ref, vel_ref]

    def compute(self, pos, vel):
        # Outer loop: refresh the LQR reference every outer_period ticks.
        if self._tick % self.outer_period == 0:
            self._update_reference(pos, vel)
        self._tick += 1
        # Inner loop: LQR stabilizes toward the current reference every tick.
        return self.lqr.compute(pos, vel)

    @property
    def target_pos(self):
        # Dynamic: reflects the most recent reference set by the outer loop.
        return self.lqr.target[0]

    @property
    def target_vel(self):
        return self.lqr.target[1]
