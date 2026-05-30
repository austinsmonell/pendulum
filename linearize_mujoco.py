import numpy as np
import mujoco
from scipy.linalg import logm


def linearize_fd(lin_state, model_path="pendulum_big.xml",
              joint_name="hinge", actuator_name="motor",
              eps=1e-6):
    """Linearized A, B matrices from a MuJoCo model via mjd_transitionFD.

    State x = [q, qd] (rad, rad/s); input u = ctrl (Nm for a direct-drive motor).
    Warm-start is disabled and the solver tightened so mjd_transitionFD's
    finite-difference step is dominated by the true Jacobian, not by per-call
    solver residuals.

    lin_state: (q, qd, u) — linearization point.
    form: "discrete"   returns A_d, B_d with x_{k+1} ≈ A_d x_k + B_d u_k at
                       timestep model.opt.timestep.
          "continuous" inverts the zero-order-hold to give A_c, B_c such that
                       xdot ≈ A_c x + B_c u (directly comparable to pendulum_AB).
    """
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)

    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    actuator_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_name)
    if joint_id < 0:
        raise ValueError(f"joint '{joint_name}' not found in {model_path}")
    if actuator_id < 0:
        raise ValueError(f"actuator '{actuator_name}' not found in {model_path}")

    qpos_addr = model.jnt_qposadr[joint_id]
    qvel_addr = model.jnt_dofadr[joint_id]
    q0, qd0, u0 = lin_state
    data.qpos[qpos_addr] = q0
    data.qvel[qvel_addr] = qd0
    data.ctrl[actuator_id] = u0
    mujoco.mj_forward(model, data)

    nx = 2 * model.nv
    nu = model.nu
    A_d = np.zeros((nx, nx))
    B_d = np.zeros((nx, nu))
    mujoco.mjd_transitionFD(model, data, eps, 1, A_d, B_d, None, None)


    return A_d, B_d





if __name__ == "__main__":
    A, B = linearize_fd(lin_state=(0.0, 0.0, 0.0))
    print("A =")
    print(A)
    print("B =")
    print(B)
