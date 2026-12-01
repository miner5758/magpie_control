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
from scipy.optimize import minimize_scalar

from magpie_control import config
from magpie_control.control.hybrid import contact_model


# The angle estimate searches this far either side of the planned range.
ESTIMATE_SEARCH_MARGIN_RAD = 0.5
ESTIMATE_ANGLE_TOLERANCE_RAD = 1e-10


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
    # +1 if the object frame turns by +theta about the scene y axis as it
    # tilts, -1 if by -theta.
    tilt_sign = 1.0

    def __init__(self, settings, scene_origin_base_m=None, scene_yaw_rad=0.0,
                 friction_facets=None, gravity_mps2=None, fingertip_radius_m=None):
        self.settings = settings
        if fingertip_radius_m is None:
            fingertip_radius_m = float(config.value("hybrid.fingertip_radius_m"))
        # The robot reports the centre of a ball tip, which sits this far off
        # the face it touches; the primitives model that centre as the point
        # fixed to the object.
        self.fingertip_radius_m = fingertip_radius_m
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
        # Subtracted from every angle estimate; set by anchor_estimate().
        self.angle_offset_rad = 0.0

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

    def rolled_fingertip_point_m(self, angle_rad):
        """Where the ball tip's centre sits on the object at this angle.

        The tool never turns, so as the object turns the ball rolls along the
        face: its centre moves r * (angle - start angle) along the object's x
        axis, against the tilt (measured in M3: 1.7 mm over 22 deg with a
        5 mm tip). The nominal point is where it touches at the start angle.
        """
        rolled_m = -self.tilt_sign * self.fingertip_radius_m * (angle_rad - self.start_angle_rad)
        return self.fingertip_point_on_object_m + np.array([rolled_m, 0.0, 0.0])

    def fingertip_contact_point_for_rotation(self, object_rotation_base):
        """The point on the face the ball touches, for the fingertip ContactSpec.

        The ball never turns, so every point of it moves with its centre.
        Rolling without slipping is therefore exactly: the centre's velocity
        equals the object's velocity at this face point (one radius below the
        centre, along the face normal, object z). Using it, rather than the
        centre, makes OCHS plan the rolling the estimate expects.
        """
        centre_m = self.rolled_fingertip_point_m(self.object_angle_from_rotation(object_rotation_base))
        return centre_m - np.array([0.0, 0.0, self.fingertip_radius_m])

    def _scene_fingertip_at_angle(self, angle_rad, fingertip_position_scene_m):
        rotation_scene, position_scene_m = self.object_pose_in_scene(angle_rad, fingertip_position_scene_m)
        return position_scene_m + rotation_scene @ self.rolled_fingertip_point_m(angle_rad)

    def _squared_distance_to_plan(self, angle_rad, fingertip_position_scene_m):
        offset_m = self._scene_fingertip_at_angle(angle_rad, fingertip_position_scene_m) - fingertip_position_scene_m
        return float(offset_m[0] ** 2 + offset_m[2] ** 2)

    def object_angle_from_scene_fingertip(self, fingertip_position_scene_m):
        """The angle whose planned fingertip position is closest to the measured one.

        Closest in the x-z plane, where the object turns. Pressing the tip
        into the contact compliance moves it mostly off the planned path, so
        this is far less biased by force than the height alone (which read
        5 deg low on lever-up in M3).
        """
        result = minimize_scalar(
            self._squared_distance_to_plan,
            bounds=(self.start_angle_rad - ESTIMATE_SEARCH_MARGIN_RAD,
                    self.goal_angle_rad + ESTIMATE_SEARCH_MARGIN_RAD),
            args=(fingertip_position_scene_m,), method="bounded",
            options={"xatol": ESTIMATE_ANGLE_TOLERANCE_RAD})
        return float(result.x)

    def _estimated_angle_rad(self, fingertip_position_scene_m):
        return self.object_angle_from_scene_fingertip(fingertip_position_scene_m) - self.angle_offset_rad

    def object_angle_rad(self, fingertip_position_m):
        return self._estimated_angle_rad(self.scene_point(fingertip_position_m))

    def anchor_estimate(self, fingertip_position_m):
        """Calibrate the angle estimate at the known start state.

        Call once with the fingertip pressed on the object at its start angle
        (flat for the block). Wrong geometry in the model, and the tip pressing
        into the contact's compliance, both show up mostly as a constant
        offset in the estimate; this removes it. In M3, without it, a 5 mm
        block-size error made the estimate read 30 deg at 26.6 deg true.
        """
        self.angle_offset_rad = 0.0
        raw_angle_rad = self.object_angle_rad(fingertip_position_m)
        self.angle_offset_rad = raw_angle_rad - self.start_angle_rad
        return self.angle_offset_rad

    def object_angle_from_rotation(self, object_rotation_base):
        """The tilt angle of an object orientation (used to score sim runs)."""
        rotation_scene = self.scene_rotation.T @ object_rotation_base
        return self.tilt_sign * np.arctan2(rotation_scene[0, 2], rotation_scene[0, 0])

    def object_pose(self, fingertip_position_m):
        """(rotation, position) of the object frame in the base frame."""
        fingertip_position_scene_m = self.scene_point(fingertip_position_m)
        angle_rad = self._estimated_angle_rad(fingertip_position_scene_m)
        rotation_scene, position_scene_m = self.object_pose_in_scene(angle_rad, fingertip_position_scene_m)
        return self.scene_rotation @ rotation_scene, self.base_point(position_scene_m)

    def fingertip_position_at_angle(self, angle_rad):
        """Where the fingertip is when the object is at this angle (no lateral slide)."""
        return self.base_point(self._scene_fingertip_at_angle(angle_rad, np.zeros(3)))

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
