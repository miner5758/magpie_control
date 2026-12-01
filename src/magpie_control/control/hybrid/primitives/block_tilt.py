"""Block tilting: the check against Hou and Mason's 2019 experiment.

A cube sits on the table. The fingertip sticks to the top face and rotates the
block about one bottom edge (the pivot), which sticks to the table. That edge
is modelled as two sticking points at its ends.

Scene frame: the pivot edge runs along y through the origin, on the table
(z = 0). Object frame: origin at the middle of the pivot edge, axes matching
the scene when the block is flat; the block fills x in [-size, 0]. Tilting by
angle theta is a turn of +theta about y, which lifts the far (-x) side.

Expected OCHS answer: one velocity axis along the fingertip's arc, a force
pressing toward the pivot, and about 0 N along the edge.
"""
import dataclasses

import numpy as np

from magpie_control.control.hybrid import contact_model
from magpie_control.control.hybrid.primitives.base import Primitive, load_settings, rotation_about_y
from magpie_control.control.hybrid.types import FINGERTIP_CONTACT, STICKING, ContactSpec

CONFIG_SECTION = "hybrid.block_tilt"
TABLE_NORMAL_SCENE = np.array([0.0, 0.0, 1.0])
EDGE_AXIS_SCENE = np.array([0.0, 1.0, 0.0])
TOP_FACE_NORMAL_OBJECT = np.array([0.0, 0.0, 1.0])


@dataclasses.dataclass(frozen=True)
class BlockTiltSettings:
    block_size_m: float
    block_mass_kg: float
    fingertip_offset_from_pivot_m: float
    table_friction_coefficient_min: float
    fingertip_friction_coefficient_min: float
    min_normal_force_n: float
    rotation_rate_radps: float
    start_angle_deg: float
    goal_angle_deg: float

    @classmethod
    def from_config(cls):
        return load_settings(cls, CONFIG_SECTION)

    def with_model_error(self, error_m):
        """The same plan with the block's size off by error_m (M3's model error).

        Shift the pivot location by passing a shifted scene_origin_base_m.
        """
        return dataclasses.replace(self, block_size_m=self.block_size_m + error_m)


class BlockTilt(Primitive):
    settings_class = BlockTiltSettings

    @property
    def fingertip_point_on_object_m(self):
        return np.array([self.settings.fingertip_offset_from_pivot_m, 0.0, self.settings.block_size_m])

    @property
    def centre_of_mass_on_object_m(self):
        half_size_m = 0.5 * self.settings.block_size_m
        return np.array([-half_size_m, 0.0, half_size_m])

    @property
    def mass_kg(self):
        return self.settings.block_mass_kg

    @property
    def pivot_position_base_m(self):
        return self.scene_origin_base_m.copy()

    @property
    def edge_axis_base(self):
        return self.scene_rotation @ EDGE_AXIS_SCENE

    def object_pose_in_scene(self, angle_rad, fingertip_position_scene_m):
        # The pivot sticks, so the block never moves along the edge.
        return rotation_about_y(angle_rad), np.zeros(3)

    def object_angle_from_scene_fingertip(self, fingertip_position_scene_m):
        # Turning by theta about y lowers the fingertip's polar angle in the
        # x-z plane (measured from +x toward +z) by theta.
        planned_point = self.fingertip_point_on_object_m
        planned_polar_rad = np.arctan2(planned_point[2], planned_point[0])
        current_polar_rad = np.arctan2(fingertip_position_scene_m[2], fingertip_position_scene_m[0])
        return planned_polar_rad - current_polar_rad

    def contacts(self, object_rotation_base):
        settings = self.settings
        table_normal_base = self.scene_rotation @ TABLE_NORMAL_SCENE
        half_size_m = 0.5 * settings.block_size_m
        pivot_contacts = []
        for name, side in (("pivot_left", 1.0), ("pivot_right", -1.0)):
            pivot_contacts.append(ContactSpec(
                name=name,
                point_on_object_m=np.array([0.0, side * half_size_m, 0.0]),
                surface_normal_base=table_normal_base,
                mode=STICKING,
                friction_coefficient_min=settings.table_friction_coefficient_min,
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
        return pivot_contacts + [fingertip_contact]

    def goal(self):
        # theta grows with a turn about +y, which is the object's own y axis.
        return contact_model.object_rotation_rate_goal(EDGE_AXIS_SCENE, self.settings.rotation_rate_radps)

    def surface_point_base_m(self, contact_name):
        return self.scene_origin_base_m.copy()
