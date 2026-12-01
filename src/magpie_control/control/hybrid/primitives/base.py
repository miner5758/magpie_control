"""What every hand-coded primitive shares.

A primitive is written in its own scene frame: the table is the plane z = 0,
and the pivot edge or wall runs along y. scene_origin_base_m and
scene_yaw_rad place that frame in the robot base frame (a translation plus a
turn about the vertical), so the same primitive works wherever the block or
wall sits.

The object's pose is never measured. Each step it is worked out from the
fingertip position, assuming the planned contacts still hold (design doc,
outer loop step 1).
"""
import dataclasses

import numpy as np

from magpie_control import config
from magpie_control.control.hybrid import contact_model


def rotation_about_y(angle_rad):
    cosine = np.cos(angle_rad)
    sine = np.sin(angle_rad)
    return np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])


def rotation_about_z(angle_rad):
    cosine = np.cos(angle_rad)
    sine = np.sin(angle_rad)
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def load_settings(settings_class, config_section):
    """Fill a settings dataclass from config/robot.yaml, one key per field."""
    values = {}
    for field in dataclasses.fields(settings_class):
        values[field.name] = float(config.value(f"{config_section}.{field.name}"))
    return settings_class(**values)


class Primitive:
    """Base class. Subclasses fill in the geometry hooks below."""

    settings_class = None

    def __init__(self, settings, scene_origin_base_m=None, scene_yaw_rad=0.0,
                 friction_facets=None, gravity_mps2=None):
        self.settings = settings
        if scene_origin_base_m is None:
            scene_origin_base_m = np.zeros(3)
        self.scene_origin_base_m = np.asarray(scene_origin_base_m, dtype=float)
        self.scene_rotation = rotation_about_z(scene_yaw_rad)
        if friction_facets is None:
            friction_facets = int(config.value("hybrid.friction_cone_facets"))
        self.friction_facets = friction_facets
        if gravity_mps2 is None:
            gravity_mps2 = float(config.value("hybrid.gravity_mps2"))
        self.gravity_mps2 = gravity_mps2

    @classmethod
    def from_config(cls, **placement):
        return cls(cls.settings_class.from_config(), **placement)

    # ---- geometry hooks (scene frame) -------------------------------------

    @property
    def fingertip_point_on_object_m(self):
        raise NotImplementedError

    @property
    def centre_of_mass_on_object_m(self):
        raise NotImplementedError

    @property
    def mass_kg(self):
        raise NotImplementedError

    def object_pose_in_scene(self, angle_rad, fingertip_position_scene_m):
        """(rotation, position) of the object frame in the scene frame."""
        raise NotImplementedError

    def object_angle_from_scene_fingertip(self, fingertip_position_scene_m):
        raise NotImplementedError

    def contacts(self, object_rotation_base):
        """The planned ContactSpecs at this object orientation."""
        raise NotImplementedError

    def goal(self):
        """(goal_matrix, goal_vector) for one step."""
        raise NotImplementedError

    def surface_point_base_m(self, contact_name):
        """A point on the fixed surface an environment contact touches."""
        raise NotImplementedError

    # ---- shared -------------------------------------------------------------

    @property
    def start_angle_rad(self):
        return np.radians(self.settings.start_angle_deg)

    @property
    def goal_angle_rad(self):
        return np.radians(self.settings.goal_angle_deg)

    def scene_point(self, position_base_m):
        return self.scene_rotation.T @ (np.asarray(position_base_m, dtype=float) - self.scene_origin_base_m)

    def base_point(self, position_scene_m):
        return self.scene_origin_base_m + self.scene_rotation @ position_scene_m

    def object_angle_rad(self, fingertip_position_m):
        return self.object_angle_from_scene_fingertip(self.scene_point(fingertip_position_m))

    def object_pose(self, fingertip_position_m):
        """(rotation, position) of the object frame in the base frame."""
        fingertip_position_scene_m = self.scene_point(fingertip_position_m)
        angle_rad = self.object_angle_from_scene_fingertip(fingertip_position_scene_m)
        rotation_scene, position_scene_m = self.object_pose_in_scene(angle_rad, fingertip_position_scene_m)
        return self.scene_rotation @ rotation_scene, self.base_point(position_scene_m)

    def fingertip_position_at_angle(self, angle_rad):
        """Where the fingertip is when the object is at this angle (no lateral slide)."""
        rotation_scene, position_scene_m = self.object_pose_in_scene(angle_rad, np.zeros(3))
        return self.base_point(position_scene_m + rotation_scene @ self.fingertip_point_on_object_m)

    def build_problem(self, fingertip_position_m):
        object_rotation_base, _ = self.object_pose(fingertip_position_m)
        goal_matrix, goal_vector = self.goal()
        external_force = contact_model.gravity_generalized_force(
            object_rotation_base, self.centre_of_mass_on_object_m, self.mass_kg, self.gravity_mps2)
        return contact_model.assemble_problem(
            self.contacts(object_rotation_base), object_rotation_base, goal_matrix, goal_vector,
            external_force, self.friction_facets)

    def is_done(self, fingertip_position_m):
        return self.object_angle_rad(fingertip_position_m) >= self.goal_angle_rad
