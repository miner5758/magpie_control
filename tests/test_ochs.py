"""Stage 1 M1: the OCHS solver (control/hybrid/ochs.py).

Two kinds of check:
- randomized: for random constraint and goal matrices, C has orthonormal
  rows, C annihilates Null([N; G]) (the design doc's "C sigma = 0"), and every
  v with N v = 0 and C v = b_C reproduces the goal (paper Eq. 10);
- known answer: block tilting gives one velocity axis along the arc, a force
  pressing toward the pivot, and about 0 N along the edge.
"""
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from magpie_control.control.hybrid import ochs
from magpie_control.control.hybrid.primitives.block_tilt import BlockTilt
from magpie_control.control.hybrid.types import HybridProblem

RANDOM_SEED = 11
N_RANDOM_PROBLEMS = 300
MAX_SOLVE_TIME_S = 0.005


def null_space_rows(matrix):
    _, singular_values, right_vectors = np.linalg.svd(matrix)
    rank = int(np.sum(singular_values > 1e-9))
    return right_vectors[rank:]


def random_velocity_problem(generator):
    n_constraints = int(generator.integers(2, 8))
    n_goals = int(generator.integers(1, 3))
    constraint_jacobian = generator.normal(size=(n_constraints, 9))
    goal_matrix = generator.normal(size=(n_goals, 9))
    goal_vector = generator.normal(size=n_goals)
    return HybridProblem(
        constraint_jacobian=constraint_jacobian,
        goal_matrix=goal_matrix,
        goal_vector=goal_vector,
        external_force=np.zeros(9),
        guard_matrix=np.zeros((0, n_constraints + 9)),
        guard_vector=np.zeros(0),
    )


def solved_random_problems():
    generator = np.random.default_rng(RANDOM_SEED)
    solved = []
    for _ in range(N_RANDOM_PROBLEMS):
        problem = random_velocity_problem(generator)
        try:
            solution = ochs.solve_velocity(problem)
        except ochs.InfeasibleGoalError:
            continue
        solved.append((problem, solution))
    return solved


SOLVED_RANDOM_PROBLEMS = solved_random_problems()


def test_enough_random_problems_are_feasible():
    assert len(SOLVED_RANDOM_PROBLEMS) > N_RANDOM_PROBLEMS // 4


def test_velocity_controlled_rows_are_orthonormal_and_unactuated_free():
    for _, solution in SOLVED_RANDOM_PROBLEMS:
        rows = solution.velocity_controlled_rows
        np.testing.assert_allclose(rows @ rows.T, np.eye(rows.shape[0]), atol=1e-9)
        np.testing.assert_allclose(rows[:, :6], 0.0, atol=1e-12)


def test_velocity_controlled_rows_annihilate_the_goal_null_space():
    for problem, solution in SOLVED_RANDOM_PROBLEMS:
        goal_null = null_space_rows(np.vstack([problem.constraint_jacobian, problem.goal_matrix]))
        np.testing.assert_allclose(solution.velocity_controlled_rows @ goal_null.T, 0.0, atol=1e-9)


def test_number_of_velocity_axes_is_the_minimum():
    for problem, solution in SOLVED_RANDOM_PROBLEMS:
        stacked = np.vstack([problem.constraint_jacobian, problem.goal_matrix])
        expected = np.linalg.matrix_rank(stacked) - np.linalg.matrix_rank(problem.constraint_jacobian)
        assert solution.n_velocity_axes == expected


def test_task_rotation_is_a_rotation_with_velocity_rows_last():
    for _, solution in SOLVED_RANDOM_PROBLEMS:
        rotation = solution.task_rotation
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-9)
        assert np.linalg.det(rotation) == pytest.approx(1.0)
        np.testing.assert_allclose(rotation[solution.n_force_axes:],
                                   solution.velocity_controlled_rows[:, 6:], atol=1e-12)


def test_every_motion_allowed_by_the_action_reaches_the_goal():
    generator = np.random.default_rng(RANDOM_SEED)
    for problem, solution in SOLVED_RANDOM_PROBLEMS:
        constraint_jacobian = problem.constraint_jacobian
        rows = solution.velocity_controlled_rows
        special = solution.generalized_velocity
        np.testing.assert_allclose(constraint_jacobian @ special, 0.0, atol=1e-9)
        np.testing.assert_allclose(rows @ special, solution.velocity_setpoints_mps, atol=1e-9)
        free_directions = null_space_rows(np.vstack([constraint_jacobian, rows]))
        for _ in range(5):
            weights = generator.normal(size=free_directions.shape[0])
            allowed_velocity = special + weights @ free_directions
            np.testing.assert_allclose(problem.goal_matrix @ allowed_velocity, problem.goal_vector, atol=1e-8)


def test_goal_that_needs_a_blocked_robot_raises():
    constraint_jacobian = np.zeros((3, 9))
    constraint_jacobian[:, 6:9] = np.eye(3)    # the fingertip cannot move
    goal_matrix = np.zeros((1, 9))
    goal_matrix[0, 0] = 1.0                    # ...but the goal moves the object
    problem = HybridProblem(constraint_jacobian, goal_matrix, np.array([0.01]), np.zeros(9),
                            np.zeros((0, 12)), np.zeros(0))
    with pytest.raises(ochs.InfeasibleGoalError):
        ochs.solve_velocity(problem)


def test_contradictory_goal_raises():
    constraint_jacobian = np.zeros((1, 9))
    constraint_jacobian[0, 6] = 1.0
    goal_matrix = np.zeros((1, 9))
    goal_matrix[0, 6] = 1.0                    # asks the constrained axis to move
    problem = HybridProblem(constraint_jacobian, goal_matrix, np.array([0.01]), np.zeros(9),
                            np.zeros((0, 10)), np.zeros(0))
    with pytest.raises(ochs.InfeasibleGoalError):
        ochs.solve_velocity(problem)


# ---- block tilting: the paper's known answer --------------------------------

TILT_ANGLES_DEG = [0.0, 10.0, 20.0, 30.0]


@pytest.fixture
def block_tilt():
    return BlockTilt.from_config()


def contact_point_base_m(block_tilt, angle_rad):
    """The face point the ball touches: one radius below its centre, along the top-face normal."""
    fingertip_position_m = block_tilt.fingertip_position_at_angle(angle_rad)
    rotation, _ = block_tilt.object_pose(fingertip_position_m)
    return fingertip_position_m - block_tilt.fingertip_radius_m * (rotation @ [0.0, 0.0, 1.0])


def tilt_geometry(block_tilt, angle_rad):
    """The paper's answer. The ball never turns, so it rolls: its centre moves
    with the block's face point it touches, i.e. along the arc of that point."""
    fingertip_position_m = block_tilt.fingertip_position_at_angle(angle_rad)
    pivot_m = block_tilt.pivot_position_base_m
    edge_axis = block_tilt.edge_axis_base
    lever_arm = contact_point_base_m(block_tilt, angle_rad) - pivot_m
    lever_arm = lever_arm - (lever_arm @ edge_axis) * edge_axis
    arc_tangent = np.cross(edge_axis, lever_arm)
    arc_tangent = arc_tangent / np.linalg.norm(arc_tangent)
    toward_pivot = -lever_arm / np.linalg.norm(lever_arm)
    return fingertip_position_m, edge_axis, arc_tangent, toward_pivot


@pytest.mark.parametrize("angle_deg", TILT_ANGLES_DEG)
def test_block_tilt_has_one_velocity_axis_along_the_arc(block_tilt, angle_deg):
    fingertip_position_m, _, arc_tangent, _ = tilt_geometry(block_tilt, np.radians(angle_deg))
    solution = ochs.solve_velocity(block_tilt.build_problem(fingertip_position_m))
    assert solution.n_force_axes == 2
    assert solution.n_velocity_axes == 1
    velocity_axis = solution.task_rotation[2]
    assert abs(velocity_axis @ arc_tangent) == pytest.approx(1.0, abs=1e-9)
    fingertip_velocity_mps = velocity_axis * solution.velocity_setpoints_mps[0]
    lever_arm_m = np.linalg.norm(contact_point_base_m(block_tilt, np.radians(angle_deg))
                                 - block_tilt.pivot_position_base_m)
    expected_speed_mps = block_tilt.settings.rotation_rate_radps * lever_arm_m
    assert fingertip_velocity_mps @ arc_tangent == pytest.approx(expected_speed_mps, rel=1e-6)


@pytest.mark.parametrize("angle_deg", TILT_ANGLES_DEG)
def test_block_tilt_force_presses_toward_the_pivot_with_nothing_along_the_edge(block_tilt, angle_deg):
    fingertip_position_m, edge_axis, _, toward_pivot = tilt_geometry(block_tilt, np.radians(angle_deg))
    problem = block_tilt.build_problem(fingertip_position_m)
    action = ochs.solve_force(problem, ochs.solve_velocity(problem))
    force_on_force_axes_n = action.force_axes_base.T @ action.force_setpoints_n
    assert abs(force_on_force_axes_n @ edge_axis) < 0.05
    assert force_on_force_axes_n @ toward_pivot > block_tilt.settings.min_normal_force_n * 0.5


@pytest.mark.parametrize("angle_deg", TILT_ANGLES_DEG)
def test_block_tilt_forces_satisfy_newton_and_the_guards(block_tilt, angle_deg):
    fingertip_position_m = block_tilt.fingertip_position_at_angle(np.radians(angle_deg))
    problem = block_tilt.build_problem(fingertip_position_m)
    velocity = ochs.solve_velocity(problem)
    action = ochs.solve_force(problem, velocity)
    robot_force = np.zeros(9)
    robot_force[6:9] = action.task_rotation.T @ action.all_axis_forces_n
    newton_residual = (problem.constraint_jacobian.T @ action.contact_forces_n
                       + robot_force + problem.external_force)
    np.testing.assert_allclose(newton_residual, 0.0, atol=1e-6)
    stacked = np.concatenate([action.contact_forces_n, robot_force])
    assert np.all(problem.guard_matrix @ stacked - problem.guard_vector <= 1e-6)


TIMING_SCRIPT = """
import time
import numpy as np
from magpie_control.control.hybrid import ochs
from magpie_control.control.hybrid.primitives.{module} import {primitive}
primitive = {primitive}.from_config()
fingertip_position_m = primitive.fingertip_position_at_angle(primitive.start_angle_rad + np.radians(10.0))
durations_s = []
for _ in range(50):
    start_s = time.perf_counter()
    problem = primitive.build_problem(fingertip_position_m)
    ochs.solve_force(problem, ochs.solve_velocity(problem))
    durations_s.append(time.perf_counter() - start_s)
print(np.median(durations_s))
"""


@pytest.mark.parametrize("module, primitive", [("block_tilt", "BlockTilt"), ("lever_up", "LeverUp")])
def test_one_step_solves_within_the_time_budget(module, primitive):
    """Design doc M1: each step solves in under 5 ms.

    Timed in a fresh interpreter: inside a long pytest run on Windows, after
    the MuJoCo tests, everything in the process ran ~3x slower (numpy, scipy
    and plain Python alike; not memory, threads or GC), while a fresh process
    and a plain script running the same scenarios stayed at ~1.7 ms.
    """
    source_dir = pathlib.Path(__file__).resolve().parents[1] / "src"
    environment = dict(os.environ, PYTHONPATH=str(source_dir))
    completed = subprocess.run([sys.executable, "-c", TIMING_SCRIPT.format(module=module, primitive=primitive)],
                               capture_output=True, text=True, env=environment, check=True)
    median_s = float(completed.stdout.strip().splitlines()[-1])
    assert median_s < MAX_SOLVE_TIME_S


def test_velocity_only_action_follows_the_planned_fingertip_velocity(block_tilt):
    problem = block_tilt.build_problem(block_tilt.fingertip_position_at_angle(np.radians(10.0)))
    velocity = ochs.solve_velocity(problem)
    action = ochs.velocity_only_action(velocity)
    assert action.n_force_axes == 0
    np.testing.assert_allclose(action.task_rotation, np.eye(3))
    np.testing.assert_allclose(action.velocity_setpoints_mps, velocity.generalized_velocity[6:9])
