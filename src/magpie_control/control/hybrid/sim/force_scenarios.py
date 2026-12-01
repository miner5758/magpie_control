"""The M2 force tests in MuJoCo, shared by tests/test_hybrid_sim.py and
tools/experiments/hybrid/force_tests.py.

1. hold 5 N into the table;
2. slide 10 cm at 10 mm/s while holding 5 N, in base axes and with the task
   frame turned 45 deg about z;
3. force-control one axis at 0 N while a push is applied: it should give way;
4. a 3 N force limit aborts a 5 N hold, ending with speedL at zero.
"""
import dataclasses

import numpy as np

from magpie_control import config
from magpie_control.control.hybrid.controller import ControllerAbort, ControllerSettings, HybridController
from magpie_control.control.hybrid.primitives.base import rotation_about_z
from magpie_control.control.hybrid.sim.sim_force_sensor import SimForceSensor
from magpie_control.control.hybrid.sim.scenes import fingertip_scene_xml
from magpie_control.control.hybrid.sim.sim_robot import SimRobot, SimSettings
from magpie_control.control.hybrid.types import HybridAction

# The sim table is z = 0 around the origin; keep the box generous but finite.
SIM_WORKSPACE_MIN_M = (-0.5, -0.5, -0.01)
SIM_WORKSPACE_MAX_M = (0.5, 0.5, 0.3)
START_HEIGHT_ABOVE_CONTACT_M = 0.002
SETTLE_BEFORE_ZERO_S = 0.05
FREE_SPACE_HEIGHT_M = 0.05


def sim_controller_settings(**changes):
    settings = dataclasses.replace(
        ControllerSettings.from_config(),
        workspace_min_m=SIM_WORKSPACE_MIN_M,
        workspace_max_m=SIM_WORKSPACE_MAX_M,
    )
    return dataclasses.replace(settings, **changes)


@dataclasses.dataclass
class SimRig:
    robot: SimRobot
    sensor: SimForceSensor
    controller: HybridController


def make_rig(start_position_m=None, controller_settings=None, sim_settings=None, random_seed=0):
    """A sim robot, sensor and controller. Default start: just above the table."""
    if controller_settings is None:
        controller_settings = sim_controller_settings()
    if sim_settings is None:
        sim_settings = SimSettings.from_config()
    scene_xml = fingertip_scene_xml(float(config.value("hybrid.fingertip_radius_m")))
    robot = SimRobot(sim_settings, controller_settings.control_rate_hz, [0.0, 0.0, FREE_SPACE_HEIGHT_M], scene_xml)
    if start_position_m is None:
        start_position_m = [0.0, 0.0, robot.fingertip_radius_m + START_HEIGHT_ABOVE_CONTACT_M]
    robot.reset_to(start_position_m)
    sensor = SimForceSensor(robot, random_seed=random_seed)
    robot.settle(SETTLE_BEFORE_ZERO_S)
    sensor.zero()   # at the start pose, out of contact, as on the arm
    return SimRig(robot, sensor, HybridController(robot, sensor, controller_settings))


def press_down_rotation(yaw_rad=0.0):
    """Task axes, force first: press down; then the turned x and -y axes (det +1)."""
    turn = rotation_about_z(yaw_rad)
    return np.vstack([[0.0, 0.0, -1.0], turn @ [1.0, 0.0, 0.0], turn @ [0.0, -1.0, 0.0]])


def press_action(force_n, speed_mps=0.0, yaw_rad=0.0):
    return HybridAction(press_down_rotation(yaw_rad), 1, np.array([force_n]), np.array([speed_mps, 0.0]))


def hold_force(force_n=5.0, duration_s=6.0, controller_settings=None, random_seed=0):
    rig = make_rig(controller_settings=controller_settings, random_seed=random_seed)
    log = rig.controller.run(press_action(force_n), duration_s)
    rig.controller.stop()
    return log


@dataclasses.dataclass
class SlideResult:
    settle_log: object
    slide_log: object
    direction_base: np.ndarray
    distance_m: float
    max_off_line_m: float


def slide_while_holding(force_n=5.0, distance_m=0.10, speed_mps=0.010, yaw_rad=0.0,
                        settle_s=3.0, side_push_n=0.0, side_axis_force_controlled=False, random_seed=0):
    """Press, then slide along the turned x axis.

    side_push_n pushes the tool sideways (perpendicular to the path, in the
    table plane) during the slide, so the straight-path check has something
    to reject. side_axis_force_controlled=True makes that side axis a 0 N force
    axis instead of a 0 m/s velocity axis: the negative control, which a
    wrong task frame would look like, and which should drift with the push.
    """
    rig = make_rig(random_seed=random_seed)
    settle_log = rig.controller.run(press_action(force_n), settle_s)
    turn = rotation_about_z(yaw_rad)
    direction_base = turn @ [1.0, 0.0, 0.0]
    side_base = turn @ [0.0, 1.0, 0.0]
    if side_axis_force_controlled:
        rotation = np.vstack([[0.0, 0.0, -1.0], side_base, direction_base])
        slide_action = HybridAction(rotation, 2, np.array([force_n, 0.0]), np.array([speed_mps]))
    else:
        slide_action = press_action(force_n, speed_mps, yaw_rad)
    rig.robot.apply_external_force_base_n(side_push_n * side_base)
    slide_log = rig.controller.run(slide_action, distance_m / speed_mps)
    rig.robot.apply_external_force_base_n(np.zeros(3))
    rig.controller.stop()
    path_xy_m = slide_log.fingertip_position_m[:, :2] - slide_log.fingertip_position_m[0, :2]
    along_m = path_xy_m @ direction_base[:2]
    off_line_m = path_xy_m - np.outer(along_m, direction_base[:2])
    return SlideResult(settle_log, slide_log, direction_base, float(along_m[-1]),
                       float(np.max(np.linalg.norm(off_line_m, axis=1))))


def give_way_under_push(push_n=3.0, duration_s=4.0, force_controlled=True, random_seed=0):
    """Fingertip in free space; push along +y. Returns (log, displacement in base)."""
    rig = make_rig([0.0, 0.0, FREE_SPACE_HEIGHT_M], random_seed=random_seed)
    if force_controlled:
        # y held at 0 N; x and z velocity controlled at zero.
        rotation = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        action = HybridAction(rotation, 1, np.array([0.0]), np.array([0.0, 0.0]))
    else:
        action = HybridAction(np.eye(3), 0, np.zeros(0), np.zeros(3))
    start_m = rig.robot.fingertip_position_m()
    rig.robot.apply_external_force_base_n([0.0, push_n, 0.0])
    log = rig.controller.run(action, duration_s)
    rig.controller.stop()
    return log, rig.robot.fingertip_position_m() - start_m


def force_limit_abort(force_limit_n=3.0, force_n=5.0, duration_s=10.0):
    """Returns (the ControllerAbort or None, the rig) for a hold that should trip the limit."""
    rig = make_rig(controller_settings=sim_controller_settings(force_limit_n=force_limit_n))
    try:
        rig.controller.run(press_action(force_n), duration_s)
    except ControllerAbort as abort:
        return abort, rig
    return None, rig
