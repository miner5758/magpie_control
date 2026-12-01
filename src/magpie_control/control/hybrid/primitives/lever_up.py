"""Lever-up against a wall: the AutoGrasp case.

A flat tile leans with its bottom edge on the table and its far edge on a
wall. The fingertip sticks to the top face and pushes the tile toward the
wall, so the bottom edge slides along the table, the far edge slides up the
wall, and the tile stands up. Both edges are sliding line contacts, each
modelled as two sliding points (normal constraint and minimum normal force
only, no friction: the design doc's sliding model).

Scene frame: the wall is the plane x = 0 facing -x, the table is z = 0, so
the wall-table corner runs along y through the origin. Object frame: origin at
the middle of the tile's table edge; x runs along the tile toward the wall,
z through its thickness. At angle theta the tile is turned by -theta about y
and its table edge sits at x = -length cos(theta).

A tile lying flat (theta = 0) cannot be started this way: the push has no
lever arm there, so the plan starts from start_angle_deg. With one fixed
fingertip contact the forces only balance over a window of angles that moves
with the contact point (see the comment in config/robot.yaml), so a full
0-90 deg lever-up would need the fingertip to move along the tile.

Ignoring friction at the sliding contacts is optimistic: real friction at the
table and wall resists the motion, so the real forces will be higher.
"""
import dataclasses

import numpy as np

from magpie_control.control.hybrid import contact_model
from magpie_control.control.hybrid.primitives.base import Primitive, load_settings, rotation_about_y
from magpie_control.control.hybrid.types import FINGERTIP_CONTACT, SLIDING, STICKING, ContactSpec

CONFIG_SECTION = "hybrid.lever_up"
TABLE_NORMAL_SCENE = np.array([0.0, 0.0, 1.0])
WALL_NORMAL_SCENE = np.array([-1.0, 0.0, 0.0])
TILT_AXIS_OBJECT = np.array([0.0, 1.0, 0.0])
TOP_FACE_NORMAL_OBJECT = np.array([0.0, 0.0, 1.0])
UNUSED_FRICTION_COEFFICIENT = 0.0   # sliding contacts carry no friction force


@dataclasses.dataclass(frozen=True)
class LeverUpSettings:
    tile_length_m: float
    tile_width_m: float
    tile_thickness_m: float
    tile_mass_kg: float
    fingertip_distance_from_table_edge_m: float
    fingertip_friction_coefficient_min: float
    min_normal_force_n: float
    rotation_rate_radps: float
    start_angle_deg: float
    goal_angle_deg: float

    @classmethod
    def from_config(cls):
        return load_settings(cls, CONFIG_SECTION)

    def with_model_error(self, error_m):
        """The same plan with the tile's length off by error_m (M3's model error).

        Shift the wall location by passing a shifted scene_origin_base_m.
        """
        return dataclasses.replace(self, tile_length_m=self.tile_length_m + error_m)


class LeverUp(Primitive):
    settings_class = LeverUpSettings

    @property
    def fingertip_point_on_object_m(self):
        settings = self.settings
        return np.array([settings.fingertip_distance_from_table_edge_m, 0.0, settings.tile_thickness_m])

    @property
    def centre_of_mass_on_object_m(self):
        settings = self.settings
        return np.array([0.5 * settings.tile_length_m, 0.0, 0.5 * settings.tile_thickness_m])

    @property
    def mass_kg(self):
        return self.settings.tile_mass_kg

    def object_pose_in_scene(self, angle_rad, fingertip_position_scene_m):
        # The tile may slide along the wall (y); the fingertip sticks at y = 0
        # on the tile, so the tile's y is the fingertip's.
        table_edge_scene_m = np.array([
            -self.settings.tile_length_m * np.cos(angle_rad),
            fingertip_position_scene_m[1],
            0.0,
        ])
        return rotation_about_y(-angle_rad), table_edge_scene_m

    def _fingertip_scene_xz(self, angle_rad):
        rotation_scene, position_scene_m = self.object_pose_in_scene(angle_rad, np.zeros(3))
        fingertip_scene_m = position_scene_m + rotation_scene @ self.fingertip_point_on_object_m
        return fingertip_scene_m[0], fingertip_scene_m[2]

    def object_angle_from_scene_fingertip(self, fingertip_position_scene_m):
        # Height: z = s sin(theta) + h cos(theta) = rho sin(theta + alpha).
        # Two angles fit it; the fingertip's x picks the right one.
        along_m = self.settings.fingertip_distance_from_table_edge_m
        thickness_m = self.settings.tile_thickness_m
        radius_m = np.hypot(along_m, thickness_m)
        phase_rad = np.arctan2(thickness_m, along_m)
        height_ratio = np.clip(fingertip_position_scene_m[2] / radius_m, -1.0, 1.0)
        principal_rad = np.arcsin(height_ratio)
        candidates_rad = [principal_rad - phase_rad, np.pi - principal_rad - phase_rad]
        best_angle_rad = candidates_rad[0]
        best_error_m = np.inf
        for candidate_rad in candidates_rad:
            predicted_x_m, _ = self._fingertip_scene_xz(candidate_rad)
            error_m = abs(predicted_x_m - fingertip_position_scene_m[0])
            if error_m < best_error_m:
                best_error_m = error_m
                best_angle_rad = candidate_rad
        return best_angle_rad

    def contacts(self, object_rotation_base):
        settings = self.settings
        half_width_m = 0.5 * settings.tile_width_m
        surfaces = (
            ("table", 0.0, self.scene_rotation @ TABLE_NORMAL_SCENE),
            ("wall", settings.tile_length_m, self.scene_rotation @ WALL_NORMAL_SCENE),
        )
        environment_contacts = []
        for surface_name, along_tile_m, normal_base in surfaces:
            for side_name, side in (("left", 1.0), ("right", -1.0)):
                environment_contacts.append(ContactSpec(
                    name=f"{surface_name}_{side_name}",
                    point_on_object_m=np.array([along_tile_m, side * half_width_m, 0.0]),
                    surface_normal_base=normal_base,
                    mode=SLIDING,
                    friction_coefficient_min=UNUSED_FRICTION_COEFFICIENT,
                    min_normal_force_n=settings.min_normal_force_n,
                ))
        fingertip_contact = ContactSpec(
            name="fingertip",
            point_on_object_m=self.fingertip_point_on_object_m,
            surface_normal_base=object_rotation_base @ TOP_FACE_NORMAL_OBJECT,
            mode=STICKING,
            friction_coefficient_min=settings.fingertip_friction_coefficient_min,
            min_normal_force_n=settings.min_normal_force_n,
            contact_type=FINGERTIP_CONTACT,
        )
        return environment_contacts + [fingertip_contact]

    def goal(self):
        # The tile turns by -theta about its y axis, so theta grows when the
        # body angular velocity about y is negative.
        return contact_model.object_rotation_rate_goal(TILT_AXIS_OBJECT, -self.settings.rotation_rate_radps)

    def surface_point_base_m(self, contact_name):
        # The scene origin lies on both the table and the wall.
        return self.scene_origin_base_m.copy()
