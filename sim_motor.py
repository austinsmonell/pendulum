import math
import mujoco


class SimMotor:
    """MuJoCo stand-in for the hardware motor.

    Units match the moteus convention:
      - position in revolutions (mujoco internally uses radians)
      - velocity in rev/s
      - torque in Nm
    """

    def __init__(self, model_path, joint_name="hinge", actuator_name="motor"):
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)

        joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        actuator_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_name)
        if joint_id < 0:
            raise ValueError(f"joint '{joint_name}' not found in {model_path}")
        if actuator_id < 0:
            raise ValueError(f"actuator '{actuator_name}' not found in {model_path}")

        self.actuator_id = actuator_id
        self.qpos_addr = self.model.jnt_qposadr[joint_id]
        self.qvel_addr = self.model.jnt_dofadr[joint_id]

        self._torque = 0.0

    @property
    def sim_dt(self):
        return self.model.opt.timestep

    def reset_state(self, pos=0.0, vel=0.0):
        """Reset the sim to a given position/velocity (motor convention:
        rev, rev/s). Sign matches get_pos/get_vel."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qpos_addr] = -pos * 2 * math.pi
        self.data.qvel[self.qvel_addr] = -vel * 2 * math.pi
        self._torque = 0.0
        mujoco.mj_forward(self.model, self.data)

    def step_n(self, n):
        """Advance the sim by n physics steps, holding the current torque."""
        for _ in range(n):
            self.data.ctrl[self.actuator_id] = self._torque
            mujoco.mj_step(self.model, self.data)

    def set_torque(self, torque):
        self._torque = -float(torque)

    def get_pos(self):
        return -self.data.qpos[self.qpos_addr] / (2 * math.pi)

    def get_vel(self):
        return -self.data.qvel[self.qvel_addr] / (2 * math.pi)

    def get_trq(self):
        return -self._torque

    def stop(self):
        self._torque = 0.0
        self.data.ctrl[self.actuator_id] = 0.0
