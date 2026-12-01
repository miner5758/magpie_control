"""SimRobot: a MuJoCo fingertip that answers the controller like the arm does.

speedL semantics: each command sets a velocity that the target position
integrates; stiff position servos make the carriage track that target. A
command takes effect command_delay_s after it is sent, and the physics then
advances one control period per wait_for_next_tick(), like the CB3 clocking
the loop at the control rate.

Scenes come from sim/scenes.py. Needs the optional sim extra: pip install -e .[sim]
"""
import collections
import dataclasses

import mujoco
import numpy as np

from magpie_control import config
SERVO_NAMES = ("servo_x", "servo_y", "servo_z")
SLIDE_JOINT_NAMES = ("slide_x", "slide_y", "slide_z")
CARRIAGE_BODY = "carriage"
TOOL_BODY = "tool"
FINGERTIP_GEOM = "fingertip"
SENSOR_SITE = "force_sensor_site"
OBJECT_BODY = "object"
HOLD_OBJECT_EQUALITY = "hold_object"


@dataclasses.dataclass(frozen=True)
class SimSettings:
    timestep_s: float
    servo_stiffness_n_per_m: float
    fingertip_mass_kg: float
    command_delay_s: float
    sensor_rate_hz: float
    sensor_noise_std_n: float

    @classmethod
    def from_config(cls):
        values = {}
        for field in dataclasses.fields(cls):
            values[field.name] = float(config.value(f"hybrid.sim.{field.name}"))
        return cls(**values)


class SimRobot:
    def __init__(self, settings, control_rate_hz, start_position_m, scene_xml):
        """scene_xml: a scene from sim/scenes.py (it must contain the fingertip rig)."""
        self.settings = settings
        self.model = mujoco.MjModel.from_xml_string(scene_xml)
        self._apply_settings()
        self.data = mujoco.MjData(self.model)
        self._joint_addresses = [self.model.joint(name).qposadr[0] for name in SLIDE_JOINT_NAMES]
        self._tool_body = self.model.body(TOOL_BODY).id
        self._sensor_site = self.model.site(SENSOR_SITE).id
        self._steps_per_tick = max(1, int(round(1.0 / (control_rate_hz * settings.timestep_s))))
        self.reset_to(start_position_m)

    def reset_to(self, position_m):
        """Put the fingertip at rest at position_m, with no command in flight."""
        mujoco.mj_resetData(self.model, self.data)
        self.target_position_m = np.asarray(position_m, dtype=float).copy()
        self.data.qpos[self._joint_addresses] = self.target_position_m
        self.data.ctrl[:] = self.target_position_m
        self._active_velocity_mps = np.zeros(3)
        self._pending_commands = collections.deque()
        self.last_commanded_velocity_mps = np.zeros(3)
        mujoco.mj_forward(self.model, self.data)

    def _apply_settings(self):
        settings = self.settings
        model = self.model
        model.opt.timestep = settings.timestep_s
        model.body(CARRIAGE_BODY).mass[0] = settings.fingertip_mass_kg
        total_mass_kg = settings.fingertip_mass_kg + model.body(TOOL_BODY).mass[0]
        critical_damping = 2.0 * np.sqrt(settings.servo_stiffness_n_per_m * total_mass_kg)
        for name in SERVO_NAMES:
            actuator = model.actuator(name)
            actuator.gainprm[0] = settings.servo_stiffness_n_per_m
            actuator.biasprm[1] = -settings.servo_stiffness_n_per_m
            actuator.biasprm[2] = -critical_damping

    # ---- the interface HybridController uses --------------------------------

    def fingertip_position_m(self):
        return self.data.site_xpos[self._sensor_site].copy()

    def command_fingertip_velocity(self, velocity_mps):
        velocity_mps = np.asarray(velocity_mps, dtype=float).copy()
        self.last_commanded_velocity_mps = velocity_mps
        self._pending_commands.append((self.data.time + self.settings.command_delay_s, velocity_mps))

    def stop(self):
        """speedL to zero. Supersedes anything still in flight, after the same delay."""
        self._pending_commands.clear()
        self.command_fingertip_velocity(np.zeros(3))

    def wait_for_next_tick(self):
        for _ in range(self._steps_per_tick):
            self._step()

    # ---- simulation only -----------------------------------------------------

    @property
    def fingertip_radius_m(self):
        return float(self.model.geom(FINGERTIP_GEOM).size[0])

    @property
    def time_s(self):
        return float(self.data.time)

    def _step(self):
        while self._pending_commands and self._pending_commands[0][0] <= self.data.time:
            self._active_velocity_mps = self._pending_commands.popleft()[1]
        self.target_position_m = self.target_position_m + self._active_velocity_mps * self.settings.timestep_s
        self.data.ctrl[:] = self.target_position_m
        mujoco.mj_step(self.model, self.data)

    def settle(self, duration_s):
        """Advance time with no new commands (for test set-up)."""
        for _ in range(int(round(duration_s / self.settings.timestep_s))):
            self._step()

    def object_pose_base(self):
        """(rotation, position) of the scene's object body, the ground truth for scoring."""
        body = self.model.body(OBJECT_BODY).id
        return self.data.xmat[body].reshape(3, 3).copy(), self.data.xpos[body].copy()

    def release_object(self):
        """Switch off the weld that holds the object at its start pose."""
        self.data.eq_active[self.model.equality(HOLD_OBJECT_EQUALITY).id] = 0

    def apply_external_force_base_n(self, force_base_n):
        """A push on the tool, like a hand on the fingertip. Zero to remove it."""
        self.data.xfrc_applied[self._tool_body, :3] = np.asarray(force_base_n, dtype=float)
