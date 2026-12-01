"""MuJoCo scenes, written from config/robot.yaml so the true geometry has one source.

Every scene has the same fingertip rig: a carriage on three slide joints with
position servos (SimRobot drives them along the integrated speedL target), and
a tool body hanging off it with the ball tip and the force sensor site. The
gains and masses are set by SimRobot from hybrid.sim.

Collisions come only from explicit <pair>s, so each pair's friction is exactly
the scene's configured value (MuJoCo would otherwise take the larger of the
two geoms' frictions).

Object scenes put the object at the primitive's start pose and weld it there
(equality "hold_object"), so a leaning tile does not fall before the fingertip
has pressed on it; SimRobot.release_object() lets go.

Model error is applied to the planner's primitive, never to these scenes
(design doc, "Evaluation").
"""
import numpy as np
from scipy.spatial.transform import Rotation

from magpie_control import config

TORSION_FRICTION = 0.005
ROLLING_FRICTION = 0.0001
WALL_THICKNESS_M = 0.02
WALL_HEIGHT_M = 0.3

HEADER = """<mujoco model="{name}">
  <option timestep="0.0005" gravity="0 0 -9.81" cone="elliptic" impratio="10" noslip_iterations="10"/>
  <worldbody>
    <light pos="0 0 1" dir="0 0 -1"/>
    <geom name="table" type="plane" size="0.5 0.5 0.01" contype="0" conaffinity="0" rgba="0.8 0.8 0.8 1"/>
"""

FINGERTIP_RIG = """    <body name="carriage" gravcomp="1">
      <joint name="slide_x" type="slide" axis="1 0 0"/>
      <joint name="slide_y" type="slide" axis="0 1 0"/>
      <joint name="slide_z" type="slide" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="0.1" diaginertia="1e-5 1e-5 1e-5"/>
      <body name="tool" gravcomp="1">
        <inertial pos="0 0 0" mass="0.01" diaginertia="1e-7 1e-7 1e-7"/>
        <site name="force_sensor_site" pos="0 0 0"/>
        <geom name="fingertip" type="sphere" size="{radius}" solref="0.002 1" contype="0" conaffinity="0"
              rgba="0.9 0.3 0.2 1"/>
      </body>
    </body>
  </worldbody>
"""

ACTUATORS_AND_SENSOR = """  <actuator>
    <position name="servo_x" joint="slide_x" kp="20000" kv="90"/>
    <position name="servo_y" joint="slide_y" kp="20000" kv="90"/>
    <position name="servo_z" joint="slide_z" kp="20000" kv="90"/>
  </actuator>
  <sensor>
    <force name="tool_force" site="force_sensor_site"/>
  </sensor>
</mujoco>
"""


def _pair(geom1, geom2, friction):
    return (f'    <pair geom1="{geom1}" geom2="{geom2}" '
            f'friction="{friction} {friction} {TORSION_FRICTION} {ROLLING_FRICTION} {ROLLING_FRICTION}"/>\n')


def _contact_block(pairs):
    return "  <contact>\n" + "".join(pairs) + "  </contact>\n"


def _hold_block():
    return '  <equality>\n    <weld name="hold_object" body1="object"/>\n  </equality>\n'


def _start_pose(primitive):
    """Base-frame position and (w, x, y, z) quaternion of the object at the start angle."""
    rotation_scene, position_scene_m = primitive.object_pose_in_scene(primitive.start_angle_rad, np.zeros(3))
    rotation_base = primitive.scene_rotation @ rotation_scene
    quaternion = Rotation.from_matrix(rotation_base).as_quat(scalar_first=True)
    return primitive.base_point(position_scene_m), quaternion


def _vector(values):
    return " ".join(f"{float(value):.9g}" for value in values)


def _scene_friction(scene, key):
    return float(config.value(f"hybrid.sim.scenes.{scene}.{key}"))


def fingertip_scene_xml(fingertip_radius_m):
    """M2: the fingertip over an empty table."""
    pairs = [_pair("fingertip", "table", _scene_friction("fingertip", "fingertip_table_friction"))]
    return (HEADER.format(name="hybrid_fingertip")
            + FINGERTIP_RIG.format(radius=fingertip_radius_m)
            + _contact_block(pairs)
            + ACTUATORS_AND_SENSOR)


def _object_body(position_m, quaternion, box_half_sizes_m, box_centre_m, mass_kg):
    return (f'    <body name="object" pos="{_vector(position_m)}" quat="{_vector(quaternion)}">\n'
            f'      <freejoint name="object_free"/>\n'
            f'      <geom name="object_geom" type="box" size="{_vector(box_half_sizes_m)}" '
            f'pos="{_vector(box_centre_m)}" mass="{mass_kg:.9g}" contype="0" conaffinity="0" '
            f'rgba="0.85 0.7 0.45 1"/>\n'
            f'    </body>\n')


def block_tilt_scene_xml(primitive, block_mass_kg=None):
    """A cube with its pivot edge on the scene y axis, flat on the table (start angle 0)."""
    settings = primitive.settings
    half_size_m = 0.5 * settings.block_size_m
    if block_mass_kg is None:
        block_mass_kg = settings.block_mass_kg
    position_m, quaternion = _start_pose(primitive)
    body = _object_body(position_m, quaternion, [half_size_m] * 3, [-half_size_m, 0.0, half_size_m], block_mass_kg)
    pairs = [
        _pair("object_geom", "table", _scene_friction("block_tilt", "block_table_friction")),
        _pair("fingertip", "object_geom", _scene_friction("block_tilt", "fingertip_object_friction")),
    ]
    return (HEADER.format(name="hybrid_block_tilt") + body
            + FINGERTIP_RIG.format(radius=primitive.fingertip_radius_m)
            + _contact_block(pairs) + _hold_block() + ACTUATORS_AND_SENSOR)


def lever_up_scene_xml(primitive, tile_mass_kg=None):
    """A tile leaning at the start angle between the table and a wall at scene x = 0."""
    settings = primitive.settings
    if tile_mass_kg is None:
        tile_mass_kg = settings.tile_mass_kg
    position_m, quaternion = _start_pose(primitive)
    half_sizes_m = [0.5 * settings.tile_length_m, 0.5 * settings.tile_width_m, 0.5 * settings.tile_thickness_m]
    body = _object_body(position_m, quaternion, half_sizes_m, half_sizes_m[:1] + [0.0] + half_sizes_m[2:], tile_mass_kg)
    wall_centre_m = primitive.base_point(np.array([0.5 * WALL_THICKNESS_M, 0.0, 0.5 * WALL_HEIGHT_M]))
    wall_quaternion = Rotation.from_matrix(primitive.scene_rotation).as_quat(scalar_first=True)
    wall = (f'    <geom name="wall" type="box" size="{_vector([0.5 * WALL_THICKNESS_M, 0.3, 0.5 * WALL_HEIGHT_M])}" '
            f'pos="{_vector(wall_centre_m)}" quat="{_vector(wall_quaternion)}" contype="0" conaffinity="0" rgba="0.6 0.6 0.7 1"/>\n')
    pairs = [
        _pair("object_geom", "table", _scene_friction("lever_up", "tile_table_friction")),
        _pair("object_geom", "wall", _scene_friction("lever_up", "tile_wall_friction")),
        _pair("fingertip", "object_geom", _scene_friction("lever_up", "fingertip_object_friction")),
    ]
    return (HEADER.format(name="hybrid_lever_up") + wall + body
            + FINGERTIP_RIG.format(radius=primitive.fingertip_radius_m)
            + _contact_block(pairs) + _hold_block() + ACTUATORS_AND_SENSOR)
