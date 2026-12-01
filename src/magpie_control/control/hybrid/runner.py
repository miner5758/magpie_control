"""The outer loop: one OCHS solve per step, held by the inner loop in between.

Design doc, "Outer loop, once per step":
1. estimate the object pose from the fingertip (inside primitive.build_problem);
2. build this step's HybridProblem;
3. solve_velocity, then solve_force (hybrid) or velocity_only_action (baseline);
4. hold the action for one outer period, until the primitive reports its goal.

Works with any robot/sensor pair HybridController accepts. Every way out,
success included, ends with the robot stopped.
"""
import dataclasses
import time

import numpy as np

from magpie_control.control.hybrid import ochs
from magpie_control.control.hybrid.controller import ControllerAbort

HYBRID = "hybrid"
VELOCITY_ONLY = "velocity"
CONTROLLER_MODES = (HYBRID, VELOCITY_ONLY)


@dataclasses.dataclass
class OuterStep:
    estimated_angle_rad: float
    task_rotation: np.ndarray
    n_force_axes: int
    force_setpoints_n: np.ndarray
    velocity_setpoints_mps: np.ndarray
    solve_time_s: float


@dataclasses.dataclass
class PrimitiveRun:
    reached_goal: bool = False
    abort_reason: str = ""
    steps: list = dataclasses.field(default_factory=list)
    step_logs: list = dataclasses.field(default_factory=list)

    @property
    def aborted(self):
        return bool(self.abort_reason)

    def concatenated(self, field):
        """One controller-log field across every step, e.g. 'contact_force_base_n'."""
        pieces = [getattr(log, field) for log in self.step_logs if len(log.tick)]
        if not pieces:
            return np.zeros((0, 3))
        return np.concatenate(pieces)


def plan_action(primitive, fingertip_position_m, mode):
    """Steps 2-3 for one fingertip position. Returns (action, solve time)."""
    start_s = time.perf_counter()
    problem = primitive.build_problem(fingertip_position_m)
    velocity = ochs.solve_velocity(problem)
    if mode == HYBRID:
        action = ochs.solve_force(problem, velocity)
    else:
        action = ochs.velocity_only_action(velocity)
    return action, time.perf_counter() - start_s


def run_primitive(primitive, controller, mode, outer_period_s, timeout_s, after_step=None,
                  planner=plan_action):
    """Run the primitive until it reports its goal, aborts, or times out.

    after_step(run) is called after every held step (the sim uses it to watch
    the ground truth); it may return a reason string to stop the run.
    planner(primitive, fingertip_position_m, mode) -> (action, solve time);
    the M4 checks pass their own to hold still without a real plan.
    """
    if mode not in CONTROLLER_MODES:
        raise ValueError(f"mode must be one of {CONTROLLER_MODES}")
    run = PrimitiveRun()
    robot = controller.robot
    max_steps = int(np.ceil(timeout_s / outer_period_s))
    try:
        for _ in range(max_steps):
            fingertip_position_m = np.asarray(robot.fingertip_position_m(), dtype=float)
            if primitive.is_done(fingertip_position_m):
                run.reached_goal = True
                break
            try:
                action, solve_time_s = planner(primitive, fingertip_position_m, mode)
            except (ochs.InfeasibleGoalError, ochs.InfeasibleForceError) as error:
                controller.stop()
                run.abort_reason = f"OCHS infeasible: {error}"
                break
            run.steps.append(OuterStep(
                estimated_angle_rad=float(primitive.object_angle_rad(fingertip_position_m)),
                task_rotation=action.task_rotation,
                n_force_axes=action.n_force_axes,
                force_setpoints_n=np.asarray(action.force_setpoints_n, dtype=float),
                velocity_setpoints_mps=np.asarray(action.velocity_setpoints_mps, dtype=float),
                solve_time_s=solve_time_s,
            ))
            try:
                run.step_logs.append(controller.run(action, outer_period_s))
            except ControllerAbort as abort:
                run.step_logs.append(abort.log)
                run.abort_reason = abort.reason
                break
            if after_step is not None:
                stop_reason = after_step(run)
                if stop_reason:
                    controller.stop()
                    run.abort_reason = stop_reason
                    break
        else:
            run.abort_reason = f"timeout after {timeout_s:.1f} s"
    finally:
        controller.stop()
    return run
