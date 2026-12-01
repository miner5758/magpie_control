"""Point contacts that stick or slide, as rows of N and guard inequalities.

Generalized coordinates are described in types.py: v = [object body twist
(linear, angular; object frame), fingertip linear velocity (base frame)].

Each contact contributes rows of N, one per constrained direction d:
- environment contact: d . (velocity of the object point)       = 0
- fingertip contact:   d . (fingertip velocity - object point)   = 0
A sticking contact constrains the normal and both tangents (3 rows); a
sliding contact only the normal (1 row), so it carries no friction force.

The contact force lambda on a row is the force the other surface applies
along d. Then N^T lambda is the generalized contact force, and a normal
lambda >= 0 means the surfaces push apart.
"""
import numpy as np

from magpie_control.control.hybrid.types import (
    FINGERTIP_CONTACT,
    FINGERTIP_VELOCITY_SIZE,
    GENERALIZED_SIZE,
    OBJECT_TWIST_SIZE,
    STICKING,
    HybridProblem,
)

GRAVITY_DIRECTION_BASE = np.array([0.0, 0.0, -1.0])


def tangent_basis(normal):
    """Two unit tangents with [t1, t2, normal] a right-handed frame."""
    normal = np.asarray(normal, dtype=float)
    least_aligned_axis = np.zeros(3)
    least_aligned_axis[int(np.argmin(np.abs(normal)))] = 1.0
    first_tangent = np.cross(least_aligned_axis, normal)
    first_tangent = first_tangent / np.linalg.norm(first_tangent)
    second_tangent = np.cross(normal, first_tangent)
    return first_tangent, second_tangent


def object_point_row(object_rotation, point_on_object_m, direction_base):
    """Row r such that r @ v is direction_base . (base-frame velocity of the point).

    The point's base velocity is R (v_body + omega_body x p), so along d it is
    (R^T d) . v_body + (p x R^T d) . omega_body.
    """
    direction_object = object_rotation.T @ np.asarray(direction_base, dtype=float)
    row = np.zeros(GENERALIZED_SIZE)
    row[0:3] = direction_object
    row[3:6] = np.cross(point_on_object_m, direction_object)
    return row


def constrained_directions(contact):
    """Base-frame directions this contact constrains, normal first."""
    normal = contact.surface_normal_base
    if contact.mode == STICKING:
        first_tangent, second_tangent = tangent_basis(normal)
        return [normal, first_tangent, second_tangent]
    return [normal]


def contact_rows(contact, object_rotation):
    rows = []
    for direction in constrained_directions(contact):
        row = object_point_row(object_rotation, contact.point_on_object_m, direction)
        if contact.contact_type == FINGERTIP_CONTACT:
            row = -row
            row[OBJECT_TWIST_SIZE:] = direction
        rows.append(row)
    return np.array(rows)


def contact_jacobian(contacts, object_rotation):
    """Stack every contact's rows into N.

    Returns N (rows x 9) and, per contact, the slice of its rows (and of its
    entries in lambda). The first row of each slice is the normal.
    """
    blocks = []
    row_slices = []
    next_row = 0
    for contact in contacts:
        block = contact_rows(contact, object_rotation)
        blocks.append(block)
        row_slices.append(slice(next_row, next_row + block.shape[0]))
        next_row += block.shape[0]
    if not blocks:
        return np.zeros((0, GENERALIZED_SIZE)), row_slices
    return np.vstack(blocks), row_slices


def contact_guards(contacts, row_slices, n_generalized, friction_facets):
    """Guard inequalities on [lambda; f]: guard_matrix @ [lambda; f] <= guard_vector.

    Every contact keeps its normal force at or above its minimum. A sticking
    contact also keeps its tangential force inside an inscribed polygon of the
    friction cone with friction_facets sides (a safe, slightly smaller cone).
    """
    n_contact_forces = 0
    if row_slices:
        n_contact_forces = row_slices[-1].stop
    guard_rows = []
    guard_bounds = []
    inscribed_scale = np.cos(np.pi / friction_facets)
    for contact, row_slice in zip(contacts, row_slices):
        normal_index = row_slice.start
        minimum_row = np.zeros(n_contact_forces + n_generalized)
        minimum_row[normal_index] = -1.0
        guard_rows.append(minimum_row)
        guard_bounds.append(-contact.min_normal_force_n)
        if contact.mode != STICKING:
            continue
        friction_limit = contact.friction_coefficient_min * inscribed_scale
        for facet in range(friction_facets):
            facet_angle_rad = 2.0 * np.pi * facet / friction_facets
            facet_row = np.zeros(n_contact_forces + n_generalized)
            facet_row[normal_index + 1] = np.cos(facet_angle_rad)
            facet_row[normal_index + 2] = np.sin(facet_angle_rad)
            facet_row[normal_index] = -friction_limit
            guard_rows.append(facet_row)
            guard_bounds.append(0.0)
    if not guard_rows:
        return np.zeros((0, n_contact_forces + n_generalized)), np.zeros(0)
    return np.array(guard_rows), np.array(guard_bounds)


def gravity_generalized_force(object_rotation, centre_of_mass_on_object_m, mass_kg, gravity_mps2):
    """The object's weight in generalized coordinates (the fingertip's is the arm's job)."""
    weight_base_n = mass_kg * gravity_mps2 * GRAVITY_DIRECTION_BASE
    weight_object_n = object_rotation.T @ weight_base_n
    generalized_force = np.zeros(GENERALIZED_SIZE)
    generalized_force[0:3] = weight_object_n
    generalized_force[3:6] = np.cross(centre_of_mass_on_object_m, weight_object_n)
    return generalized_force


def object_rotation_rate_goal(axis_object, rotation_rate_radps):
    """Goal rows asking the object to spin at a rate about an object-frame axis."""
    axis_object = np.asarray(axis_object, dtype=float)
    goal_matrix = np.zeros((1, GENERALIZED_SIZE))
    goal_matrix[0, 3:6] = axis_object / np.linalg.norm(axis_object)
    return goal_matrix, np.array([rotation_rate_radps])


def assemble_problem(contacts, object_rotation, goal_matrix, goal_vector, external_force, friction_facets):
    """Build the HybridProblem for one step from contacts, a goal and gravity."""
    constraint_jacobian, row_slices = contact_jacobian(contacts, object_rotation)
    guard_matrix, guard_vector = contact_guards(contacts, row_slices, GENERALIZED_SIZE, friction_facets)
    return HybridProblem(
        constraint_jacobian=constraint_jacobian,
        goal_matrix=goal_matrix,
        goal_vector=goal_vector,
        external_force=external_force,
        guard_matrix=guard_matrix,
        guard_vector=guard_vector,
        n_unactuated=GENERALIZED_SIZE - FINGERTIP_VELOCITY_SIZE,
    )
