"""M3: one primitive trial in MuJoCo, scored against the ground truth.

A trial:
1. builds the true scene from config geometry, with a little per-seed
   variation (object mass +/-10 %, where the fingertip touches +/-1 mm);
2. gives the planner a model whose object size and pivot/wall location are
   off by model_error_m (design doc: error goes in the model, not the table);
3. zeros the sensor at the start pose, presses the fingertip onto the object,
   anchors the model's angle estimate at the known start angle, preloads the
   first planned action's forces with its velocities at zero, anchors again
   at the preload force, then lets go of the object (the same for both
   controllers, so they start from the same state);
4. runs the outer loop with the hybrid controller or the velocity-only
   baseline until the model says the goal angle is reached;
5. scores it with the object's true angle, and labels any failure as the
   design doc's evaluation does: force abort, fingertip slipped, lost
   contact, or stuck (at the wall, for lever-up).
"""
import dataclasses

import numpy as np

from magpie_control.control.hybrid import contact_model
from magpie_control.control.hybrid.controller import ControllerAbort, HybridController
from magpie_control.control.hybrid.primitives.block_tilt import BlockTilt
from magpie_control.control.hybrid.primitives.lever_up import LeverUp
from magpie_control.control.hybrid.runner import HYBRID, plan_action, run_primitive
from magpie_control.control.hybrid.sim import scenes
from magpie_control.control.hybrid.sim.force_scenarios import sim_controller_settings
from magpie_control.control.hybrid.sim.sim_force_sensor import SimForceSensor
from magpie_control.control.hybrid.sim.sim_robot import SimRobot, SimSettings
from magpie_control.control.hybrid.types import HybridAction

PRIMITIVES = {"block_tilt": BlockTilt, "lever_up": LeverUp}
SCENE_BUILDERS = {"block_tilt": scenes.block_tilt_scene_xml, "lever_up": scenes.lever_up_scene_xml}
# Timed out short of the goal ("stopped short" is the estimate saying done too early).
STUCK_LABELS = {"block_tilt": "stuck", "lever_up": "stuck at the wall"}

OUTER_PERIOD_S = 0.1
APPROACH_GAP_M = 0.002
APPROACH_FORCE_N = 2.0
# The approach presses until the force is this fraction of its target, then
# holds a little longer. At k_f = 0.0005 (m/s)/N a 2 N target closes a 2 mm
# gap at about 1 mm/s.
APPROACH_CONTACT_FRACTION = 0.8
APPROACH_TIMEOUT_S = 8.0
APPROACH_HOLD_S = 0.5
# Preload: hold the first OCHS action at zero velocity until every force axis
# is within this of its setpoint (the force loop is too slow to catch up once
# the velocity axes move; design doc risk "force loop too slow").
PRELOAD_TOLERANCE_N = 0.5
PRELOAD_TIMEOUT_S = 6.0
SETTLE_BEFORE_ZERO_S = 0.05
GOAL_TOLERANCE_DEG = 3.0
SLIP_LIMIT_M = 0.005
LOST_CONTACT_FORCE_N = 0.2
LOST_CONTACT_STEPS = 3
OVERSHOOT_LIMIT_DEG = 30.0
MASS_VARIATION = 0.10
CONTACT_POINT_VARIATION_M = 0.001


@dataclasses.dataclass
class TrialResult:
    primitive: str
    mode: str
    model_error_m: float
    random_seed: int
    success: bool
    failure_label: str
    abort_reason: str
    final_true_angle_deg: float
    goal_angle_deg: float
    peak_force_n: float
    max_slip_m: float
    duration_s: float
    n_steps: int
    mean_solve_time_s: float


def _mass_field(primitive_name):
    if primitive_name == "block_tilt":
        return "block_mass_kg"
    return "tile_mass_kg"


def _contact_field(primitive_name):
    if primitive_name == "block_tilt":
        return "fingertip_offset_from_pivot_m"
    return "fingertip_distance_from_table_edge_m"


def true_and_model_primitives(primitive_name, model_error_m, random_generator):
    primitive_class = PRIMITIVES[primitive_name]
    nominal = primitive_class.settings_class.from_config()
    contact_field = _contact_field(primitive_name)
    contact_shift_m = random_generator.uniform(-CONTACT_POINT_VARIATION_M, CONTACT_POINT_VARIATION_M)
    true_settings = dataclasses.replace(
        nominal, **{contact_field: getattr(nominal, contact_field) + contact_shift_m})
    true_primitive = primitive_class(true_settings)
    model_primitive = primitive_class(
        nominal.with_model_error(model_error_m),
        scene_origin_base_m=np.array([model_error_m, 0.0, 0.0]),
    )
    return true_primitive, model_primitive


def press_until_contact(controller, face_normal_base, force_n):
    """Press along -normal until the force is established. Returns False on timeout."""
    action = approach_action(face_normal_base, force_n)
    for _ in range(int(round(APPROACH_TIMEOUT_S / OUTER_PERIOD_S))):
        log = controller.run(action, OUTER_PERIOD_S)
        if log.applied_force_task_n[-1, 0] >= APPROACH_CONTACT_FRACTION * force_n:
            controller.run(action, APPROACH_HOLD_S)
            return True
    return False


def preload(controller, model_primitive):
    """Reach the first hybrid action's forces without moving. Returns False on timeout."""
    fingertip_position_m = controller.robot.fingertip_position_m()
    planned, _ = plan_action(model_primitive, fingertip_position_m, HYBRID)
    still = HybridAction(planned.task_rotation, planned.n_force_axes, planned.force_setpoints_n,
                         np.zeros(planned.n_velocity_axes))
    for _ in range(int(round(PRELOAD_TIMEOUT_S / OUTER_PERIOD_S))):
        log = controller.run(still, OUTER_PERIOD_S)
        force_error_n = log.applied_force_task_n[-1, :still.n_force_axes] - still.force_setpoints_n
        if np.all(np.abs(force_error_n) < PRELOAD_TOLERANCE_N):
            return True
    return False


def approach_action(face_normal_base, force_n):
    """Press along -normal at force_n; hold still along the face."""
    first_tangent, second_tangent = contact_model.tangent_basis(face_normal_base)
    rotation = np.vstack([-face_normal_base, first_tangent, second_tangent])
    return HybridAction(rotation, 1, np.array([force_n]), np.zeros(2))


class GroundTruthWatcher:
    """Called after every outer step: tracks the true angle, slip and contact."""

    def __init__(self, robot, true_primitive):
        self.robot = robot
        self.true_primitive = true_primitive
        self.reference_tip_in_object_m = self._tip_in_object_m()
        self.reference_angle_rad = self.true_angle_rad()
        self.max_slip_m = 0.0
        self.low_force_steps = 0

    def _tip_in_object_m(self):
        rotation, position_m = self.robot.object_pose_base()
        return rotation.T @ (self.robot.fingertip_position_m() - position_m)

    def true_angle_rad(self):
        rotation, _ = self.robot.object_pose_base()
        return self.true_primitive.object_angle_from_rotation(rotation)

    def __call__(self, run):
        movement_m = self._tip_in_object_m() - self.reference_tip_in_object_m
        # Only motion along the face (object x and y) can be slip. The tool
        # never turns, so as the object turns by d(theta) the ball rolls
        # r d(theta) along the face without slipping; that much is allowed.
        rolling_m = self.true_primitive.fingertip_radius_m * abs(self.true_angle_rad() - self.reference_angle_rad)
        slip_m = max(0.0, float(np.linalg.norm(movement_m[:2])) - rolling_m)
        self.max_slip_m = max(self.max_slip_m, slip_m)
        if slip_m > SLIP_LIMIT_M:
            return "fingertip slipped"
        step_forces_n = np.linalg.norm(run.step_logs[-1].contact_force_base_n, axis=1)
        if np.all(step_forces_n < LOST_CONTACT_FORCE_N):
            self.low_force_steps += 1
        else:
            self.low_force_steps = 0
        if self.low_force_steps >= LOST_CONTACT_STEPS:
            return "lost contact"
        overshoot_rad = self.true_angle_rad() - self.true_primitive.goal_angle_rad
        if overshoot_rad > np.radians(OVERSHOOT_LIMIT_DEG):
            return "object tipped past the goal"
        return ""


def failure_label(primitive_name, run, true_angle_deg, goal_angle_deg):
    reason = run.abort_reason
    if reason.startswith("force"):
        return "force abort"
    if reason.startswith("fingertip"):
        return "fingertip slipped"
    if reason.startswith("lost contact"):
        return "lost contact"
    if reason.startswith("OCHS"):
        return "OCHS infeasible"
    if "workspace" in reason:
        return "workspace abort"
    if reason.startswith("object tipped"):
        return "tipped past the goal"
    if run.reached_goal and true_angle_deg < goal_angle_deg - GOAL_TOLERANCE_DEG:
        # The estimate said the goal was reached; the object had not got there.
        return "stopped short"
    if true_angle_deg < goal_angle_deg - GOAL_TOLERANCE_DEG:
        return STUCK_LABELS[primitive_name]
    return "unlabelled"


def run_trial(primitive_name, mode, model_error_m=0.0, random_seed=0, sim_settings=None,
              controller_settings=None):
    random_generator = np.random.default_rng(random_seed)
    true_primitive, model_primitive = true_and_model_primitives(primitive_name, model_error_m, random_generator)
    if sim_settings is None:
        sim_settings = SimSettings.from_config()
    if controller_settings is None:
        controller_settings = sim_controller_settings()
    mass_field = _mass_field(primitive_name)
    true_mass_kg = getattr(true_primitive.settings, mass_field) * random_generator.uniform(
        1.0 - MASS_VARIATION, 1.0 + MASS_VARIATION)
    scene_xml = SCENE_BUILDERS[primitive_name](true_primitive, true_mass_kg)

    start_angle_rad = true_primitive.start_angle_rad
    touching_m = true_primitive.fingertip_position_at_angle(start_angle_rad)
    start_rotation, _ = true_primitive.object_pose(touching_m)
    face_normal_base = start_rotation @ [0.0, 0.0, 1.0]
    robot = SimRobot(sim_settings, controller_settings.control_rate_hz,
                     touching_m + APPROACH_GAP_M * face_normal_base, scene_xml)
    sensor = SimForceSensor(robot, random_seed=random_seed)
    robot.settle(SETTLE_BEFORE_ZERO_S)
    sensor.zero()
    controller = HybridController(robot, sensor, controller_settings)

    try:
        touched = press_until_contact(controller, face_normal_base, APPROACH_FORCE_N)
    except ControllerAbort as abort:
        controller.stop()
        return _result(primitive_name, mode, model_error_m, random_seed, None, 0.0, 0.0,
                       true_primitive, abort_reason=f"approach: {abort.reason}")
    if not touched:
        controller.stop()
        return _result(primitive_name, mode, model_error_m, random_seed, None, 0.0, 0.0,
                       true_primitive, abort_reason="approach: no contact")
    model_primitive.anchor_estimate(robot.fingertip_position_m())
    try:
        preloaded = preload(controller, model_primitive)
    except ControllerAbort as abort:
        controller.stop()
        return _result(primitive_name, mode, model_error_m, random_seed, None, 0.0, 0.0,
                       true_primitive, abort_reason=f"preload: {abort.reason}")
    if not preloaded:
        controller.stop()
        return _result(primitive_name, mode, model_error_m, random_seed, None, 0.0, 0.0,
                       true_primitive, abort_reason="preload: forces never settled")
    model_primitive.anchor_estimate(robot.fingertip_position_m())
    robot.release_object()

    watcher = GroundTruthWatcher(robot, true_primitive)
    planned_s = (true_primitive.goal_angle_rad - start_angle_rad) / true_primitive.settings.rotation_rate_radps
    start_time_s = robot.time_s
    run = run_primitive(model_primitive, controller, mode, OUTER_PERIOD_S,
                        timeout_s=2.0 * planned_s + 2.0, after_step=watcher)
    duration_s = robot.time_s - start_time_s
    return _result(primitive_name, mode, model_error_m, random_seed, run, watcher.true_angle_rad(),
                   watcher.max_slip_m, true_primitive, duration_s=duration_s)


def _result(primitive_name, mode, model_error_m, random_seed, run, true_angle_rad, max_slip_m,
            true_primitive, abort_reason="", duration_s=0.0):
    goal_angle_deg = float(true_primitive.settings.goal_angle_deg)
    true_angle_deg = float(np.degrees(true_angle_rad))
    if run is None:
        return TrialResult(primitive_name, mode, model_error_m, random_seed, False, "approach failed",
                           abort_reason, true_angle_deg, goal_angle_deg, 0.0, 0.0, 0.0, 0, 0.0)
    forces_n = np.linalg.norm(run.concatenated("contact_force_base_n"), axis=1)
    peak_force_n = float(np.max(forces_n, initial=0.0))
    success = (not run.aborted and run.reached_goal
               and true_angle_deg >= goal_angle_deg - GOAL_TOLERANCE_DEG)
    label = ""
    if not success:
        label = failure_label(primitive_name, run, true_angle_deg, goal_angle_deg)
    mean_solve_time_s = 0.0
    if run.steps:
        mean_solve_time_s = float(np.mean([step.solve_time_s for step in run.steps]))
    return TrialResult(
        primitive=primitive_name, mode=mode, model_error_m=model_error_m, random_seed=random_seed,
        success=success, failure_label=label, abort_reason=run.abort_reason,
        final_true_angle_deg=true_angle_deg, goal_angle_deg=goal_angle_deg, peak_force_n=peak_force_n,
        max_slip_m=max_slip_m, duration_s=duration_s, n_steps=len(run.steps),
        mean_solve_time_s=mean_solve_time_s,
    )
