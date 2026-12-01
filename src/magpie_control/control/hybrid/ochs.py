"""OCHS: optimal hybrid force-velocity control in closed form.

Hou and Mason, "An Efficient Closed-Form Method for Optimal Hybrid
Force-Velocity Control" (arXiv 2011.04872). Equation numbers below are the
paper's. The paper writes the contact Jacobian as J; here it is N.

solve_velocity is Algorithm 1 with the minimal number of velocity-controlled
axes: it picks which actuated directions are velocity controlled (C, R_a) and
their speeds (b_C). solve_force is the QP of Eq. 30: the smallest contact and
robot forces that satisfy Newton's law and the guards.

Null(.) and Row(.) return matrices whose rows are orthonormal bases, as in
the paper.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from magpie_control import config
from magpie_control.control.hybrid.types import HybridAction, VelocitySolution


class InfeasibleGoalError(ValueError):
    """No hybrid action makes every allowed motion reach the goal."""


class InfeasibleForceError(ValueError):
    """No forces satisfy Newton's law and the guards for this action."""


@dataclass(frozen=True)
class OchsSettings:
    rank_tolerance: float
    goal_residual_tolerance: float
    force_solver_max_iterations: int
    force_solver_tolerance: float

    @classmethod
    def from_config(cls):
        return cls(
            rank_tolerance=float(config.value("hybrid.ochs.rank_tolerance")),
            goal_residual_tolerance=float(config.value("hybrid.ochs.goal_residual_tolerance")),
            force_solver_max_iterations=int(config.value("hybrid.ochs.force_solver_max_iterations")),
            force_solver_tolerance=float(config.value("hybrid.ochs.force_solver_tolerance")),
        )


_DEFAULT_SETTINGS = None


def default_settings():
    global _DEFAULT_SETTINGS
    if _DEFAULT_SETTINGS is None:
        _DEFAULT_SETTINGS = OchsSettings.from_config()
    return _DEFAULT_SETTINGS


def _singular_value_cutoff(singular_values, rank_tolerance):
    if singular_values.size == 0:
        return rank_tolerance
    return rank_tolerance * max(1.0, float(singular_values[0]))


def matrix_rank(matrix, rank_tolerance):
    if matrix.size == 0:
        return 0
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    return int(np.sum(singular_values > _singular_value_cutoff(singular_values, rank_tolerance)))


def null_space_rows(matrix, rank_tolerance):
    """Null(matrix): rows are an orthonormal basis of {x : matrix @ x = 0}."""
    n_columns = matrix.shape[1]
    if matrix.shape[0] == 0:
        return np.eye(n_columns)
    _, singular_values, right_vectors = np.linalg.svd(matrix)
    rank = int(np.sum(singular_values > _singular_value_cutoff(singular_values, rank_tolerance)))
    return right_vectors[rank:]


def row_space_rows(matrix, rank_tolerance):
    """Row(matrix): rows are an orthonormal basis of the row space."""
    if matrix.shape[0] == 0:
        return np.zeros((0, matrix.shape[1]))
    _, singular_values, right_vectors = np.linalg.svd(matrix, full_matrices=False)
    rank = int(np.sum(singular_values > _singular_value_cutoff(singular_values, rank_tolerance)))
    return right_vectors[:rank]


def solve_velocity(problem, settings=None):
    """Velocity half of OCHS (Algorithm 1, minimal velocity control).

    Raises InfeasibleGoalError if the goal cannot be reached by controlling
    the robot's velocity in some directions and force in the rest.
    """
    if settings is None:
        settings = default_settings()
    tolerance = settings.rank_tolerance
    constraint_jacobian = problem.constraint_jacobian
    goal_matrix = problem.goal_matrix
    n_unactuated = problem.n_unactuated
    n_actuated = problem.n_actuated
    constraints_and_goal = np.vstack([constraint_jacobian, goal_matrix])

    # Eq. 14-15: free motions, and the robot part of them.
    free_motion = null_space_rows(constraint_jacobian, tolerance)
    free_robot_motion_source = free_motion.copy()
    free_robot_motion_source[:, :n_unactuated] = 0.0
    free_robot_motion = row_space_rows(free_robot_motion_source, tolerance)

    # Eq. 17, 21: the fewest velocity axes that pin down the goal.
    n_velocity_axes = (matrix_rank(constraints_and_goal, tolerance)
                       - matrix_rank(constraint_jacobian, tolerance))
    # Eq. 18: the robot must be free to move in that many directions.
    if free_robot_motion.shape[0] < n_velocity_axes:
        raise InfeasibleGoalError(
            f"goal needs {n_velocity_axes} velocity axes but the contacts leave the robot "
            f"{free_robot_motion.shape[0]} free directions")

    # Eq. 22-25: C = K Ubar, with C annihilating every motion the goal allows.
    goal_null_space = null_space_rows(constraints_and_goal, tolerance)
    if n_velocity_axes == 0:
        velocity_controlled_rows = np.zeros((0, problem.n_generalized))
    else:
        coupling = free_robot_motion @ goal_null_space.T
        selection = null_space_rows(coupling.T, tolerance)
        if selection.shape[0] < n_velocity_axes:
            raise InfeasibleGoalError(
                f"only {selection.shape[0]} velocity axes avoid the goal's free motions; "
                f"{n_velocity_axes} are needed")
        velocity_controlled_rows = selection[:n_velocity_axes] @ free_robot_motion

    # Eq. 26-27: force axes are the orthonormal complement, listed first.
    velocity_axes = velocity_controlled_rows[:, n_unactuated:]
    if n_velocity_axes == 0:
        force_axes = np.eye(n_actuated)
    else:
        force_axes = null_space_rows(velocity_axes, tolerance)
    if force_axes.shape[0] + velocity_axes.shape[0] != n_actuated:
        raise InfeasibleGoalError("could not complete the task frame")
    task_rotation = np.vstack([force_axes, velocity_axes])
    if np.linalg.det(task_rotation) < 0.0:
        # Flip one axis so R_a is a proper rotation; the axis set is unchanged.
        task_rotation[0] = -task_rotation[0]
        if force_axes.shape[0] == 0:
            velocity_controlled_rows[0] = -velocity_controlled_rows[0]

    # Eq. 28-29: any special solution gives the same b_C, because C kills
    # every direction in which the special solutions differ.
    goal_right_hand_side = np.concatenate([np.zeros(constraint_jacobian.shape[0]), problem.goal_vector])
    special_velocity = np.linalg.lstsq(constraints_and_goal, goal_right_hand_side, rcond=None)[0]
    residual = np.linalg.norm(constraints_and_goal @ special_velocity - goal_right_hand_side)
    if residual > settings.goal_residual_tolerance:
        raise InfeasibleGoalError(f"the goal contradicts the contacts (residual {residual:.3g})")
    velocity_setpoints_mps = velocity_controlled_rows @ special_velocity

    return VelocitySolution(
        task_rotation=task_rotation,
        n_force_axes=force_axes.shape[0],
        velocity_setpoints_mps=velocity_setpoints_mps,
        velocity_controlled_rows=velocity_controlled_rows,
        generalized_velocity=special_velocity,
        goal_null_space=goal_null_space,
    )


def _sum_of_squares(variables):
    return float(variables @ variables)


def _sum_of_squares_gradient(variables):
    return 2.0 * variables


def _affine_residual(variables, matrix, vector):
    return matrix @ variables - vector


def _affine_jacobian(variables, matrix, vector):
    return matrix


def _independent_equations(matrix, vector, rank_tolerance):
    """Drop redundant rows of matrix @ x = vector (SLSQP fails on them).

    Projects onto the left singular vectors with nonzero singular values. Also
    returns the part of vector no x can reach, which must be about zero.
    """
    left_vectors, singular_values, _ = np.linalg.svd(matrix, full_matrices=False)
    rank = int(np.sum(singular_values > _singular_value_cutoff(singular_values, rank_tolerance)))
    basis = left_vectors[:, :rank]
    unreachable = vector - basis @ (basis.T @ vector)
    return basis.T @ matrix, basis.T @ vector, float(np.linalg.norm(unreachable))


def solve_force(problem, velocity, settings=None):
    """Force half of OCHS (Eq. 30): the smallest forces that keep every contact.

    Variables are lambda (one per row of N) and eta_a (the robot force on every
    task axis). minimize |lambda|^2 + |eta_a|^2 subject to
        N^T lambda + f + F = 0,   f = [0; R_a^T eta_a]     (Eq. 3)
        guard_matrix @ [lambda; f] <= guard_vector         (Eq. 4)
    The force setpoints are the force-axis entries of eta_a.
    """
    if settings is None:
        settings = default_settings()
    n_contact_forces = problem.n_contact_forces
    n_generalized = problem.n_generalized
    task_rotation = velocity.task_rotation
    n_force_axes = velocity.n_force_axes

    robot_force_map = np.zeros((n_generalized, problem.n_actuated))
    robot_force_map[problem.n_unactuated:, :] = task_rotation.T     # f = map @ eta_a
    newton_matrix = np.hstack([problem.constraint_jacobian.T, robot_force_map])
    newton_vector = -problem.external_force
    equation_matrix, equation_vector, unreachable_force = _independent_equations(
        newton_matrix, newton_vector, settings.rank_tolerance)
    if unreachable_force > settings.goal_residual_tolerance:
        raise InfeasibleForceError(
            f"contacts and robot cannot balance the external force ({unreachable_force:.3g} N left over)")

    guard_matrix = problem.guard_matrix
    guard_on_variables = np.hstack([
        guard_matrix[:, :n_contact_forces],
        guard_matrix[:, n_contact_forces:] @ robot_force_map,
    ])
    # SLSQP wants inequalities as g(x) >= 0: guard_vector - A x >= 0.
    constraints = [
        {"type": "eq", "fun": _affine_residual, "jac": _affine_jacobian,
         "args": (equation_matrix, equation_vector)},
    ]
    if guard_on_variables.shape[0] > 0:
        constraints.append({"type": "ineq", "fun": _affine_residual, "jac": _affine_jacobian,
                            "args": (-guard_on_variables, -problem.guard_vector)})
    initial_guess = np.linalg.lstsq(equation_matrix, equation_vector, rcond=None)[0]
    result = minimize(
        _sum_of_squares, initial_guess, jac=_sum_of_squares_gradient, method="SLSQP",
        constraints=constraints,
        options={"maxiter": settings.force_solver_max_iterations, "ftol": settings.force_solver_tolerance},
    )
    solution = result.x
    newton_error = float(np.max(np.abs(equation_matrix @ solution - equation_vector), initial=0.0))
    guard_error = float(np.max(guard_on_variables @ solution - problem.guard_vector, initial=0.0))
    tolerance = np.sqrt(settings.force_solver_tolerance)
    if not result.success or newton_error > tolerance or guard_error > tolerance:
        raise InfeasibleForceError(
            f"force QP failed: {result.message} (Newton error {newton_error:.3g}, "
            f"guard violation {guard_error:.3g})")

    contact_forces_n = solution[:n_contact_forces]
    robot_axis_forces_n = solution[n_contact_forces:]
    return HybridAction(
        task_rotation=task_rotation,
        n_force_axes=n_force_axes,
        force_setpoints_n=robot_axis_forces_n[:n_force_axes],
        velocity_setpoints_mps=velocity.velocity_setpoints_mps,
        contact_forces_n=contact_forces_n,
        velocity_axis_forces_n=robot_axis_forces_n[n_force_axes:],
    )


def velocity_only_action(velocity):
    """The baseline: all three axes velocity controlled along v*'s fingertip part.

    Same plan and state estimate as the hybrid action, different control
    (design doc, "Velocity-only baseline").
    """
    n_actuated = velocity.task_rotation.shape[0]
    fingertip_velocity_mps = velocity.generalized_velocity[-n_actuated:]
    return HybridAction(
        task_rotation=np.eye(n_actuated),
        n_force_axes=0,
        force_setpoints_n=np.zeros(0),
        velocity_setpoints_mps=fingertip_velocity_mps.copy(),
        velocity_axis_forces_n=np.zeros(n_actuated),
    )
