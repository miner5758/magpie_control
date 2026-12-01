"""Data types shared by the OCHS solver, the contact model and the primitives.

Coordinates follow the design doc and the paper's block example:

    v = [object body twist (6), fingertip linear velocity in the base frame (3)]

The object body twist is [linear velocity (3), angular velocity (3)], both in
the object frame. n = 9, n_unactuated = 6, n_actuated = 3. Generalized forces
use the same coordinates, so v . f is power.
"""
from dataclasses import dataclass

import numpy as np

STICKING = "sticking"
SLIDING = "sliding"
CONTACT_MODES = (STICKING, SLIDING)

# A contact between the object and a fixed surface (table, wall).
ENVIRONMENT_CONTACT = "environment"
# The contact between the fingertip and the object.
FINGERTIP_CONTACT = "fingertip"
CONTACT_TYPES = (ENVIRONMENT_CONTACT, FINGERTIP_CONTACT)

OBJECT_TWIST_SIZE = 6
FINGERTIP_VELOCITY_SIZE = 3
GENERALIZED_SIZE = OBJECT_TWIST_SIZE + FINGERTIP_VELOCITY_SIZE


@dataclass
class ContactSpec:
    """One point contact.

    surface_normal_base is the unit normal of the *other* surface, pointing
    out of it: for an environment contact it is the table or wall normal, for
    the fingertip contact it is the object face's outward normal. A positive
    normal force means that surface pushes along this normal.
    """
    name: str
    point_on_object_m: np.ndarray       # object frame
    surface_normal_base: np.ndarray     # unit normal of the other surface
    mode: str                           # "sticking" or "sliding"
    friction_coefficient_min: float     # lower bound on mu, used for sticking
    min_normal_force_n: float
    contact_type: str = ENVIRONMENT_CONTACT

    def __post_init__(self):
        if self.mode not in CONTACT_MODES:
            raise ValueError(f"contact {self.name!r}: mode must be one of {CONTACT_MODES}")
        if self.contact_type not in CONTACT_TYPES:
            raise ValueError(f"contact {self.name!r}: contact_type must be one of {CONTACT_TYPES}")
        self.point_on_object_m = np.asarray(self.point_on_object_m, dtype=float)
        normal = np.asarray(self.surface_normal_base, dtype=float)
        self.surface_normal_base = normal / np.linalg.norm(normal)


@dataclass
class HybridProblem:
    """One OCHS step: N v = 0, G v = b_G, Newton's law and the guards.

    Newton's law (quasi-static): N^T lambda + f + external_force = 0, where
    lambda are the contact forces (one per row of N) and f is the generalized
    force the robot applies, zero on the unactuated coordinates.
    Guards: guard_matrix @ [lambda; f] <= guard_vector.
    """
    constraint_jacobian: np.ndarray     # N, shape (rows, 9)
    goal_matrix: np.ndarray             # G
    goal_vector: np.ndarray             # b_G
    external_force: np.ndarray          # gravity, generalized force coordinates
    guard_matrix: np.ndarray            # inequality rows on [lambda, f]
    guard_vector: np.ndarray
    n_unactuated: int = OBJECT_TWIST_SIZE

    @property
    def n_generalized(self):
        return self.constraint_jacobian.shape[1]

    @property
    def n_actuated(self):
        return self.n_generalized - self.n_unactuated

    @property
    def n_contact_forces(self):
        return self.constraint_jacobian.shape[0]


@dataclass
class VelocitySolution:
    """The velocity half of OCHS (paper Algorithm 1, Eqs. 14-29)."""
    task_rotation: np.ndarray           # R_a, n_a x n_a, force rows first
    n_force_axes: int
    velocity_setpoints_mps: np.ndarray  # w_av = b_C, one per velocity axis
    velocity_controlled_rows: np.ndarray  # C, n_av x n, orthonormal rows
    generalized_velocity: np.ndarray    # v*, satisfies N v* = 0 and G v* = b_G
    goal_null_space: np.ndarray         # rows span Null([N; G]); C @ rows.T = 0

    @property
    def n_velocity_axes(self):
        return self.task_rotation.shape[0] - self.n_force_axes


@dataclass
class HybridAction:
    """What the inner loop holds: axes, which are force axes, and setpoints."""
    task_rotation: np.ndarray           # R_a, 3x3, rows are axes in base, force rows first
    n_force_axes: int
    force_setpoints_n: np.ndarray       # force the fingertip applies, per force axis
    velocity_setpoints_mps: np.ndarray  # per velocity axis
    # From the force QP, for logging: lambda, and the force the plan expects
    # along each velocity axis (not a setpoint; the velocity loop sets it).
    contact_forces_n: np.ndarray = None
    velocity_axis_forces_n: np.ndarray = None

    @property
    def all_axis_forces_n(self):
        """Planned fingertip force on every task axis, force axes first."""
        return np.concatenate([self.force_setpoints_n, self.velocity_axis_forces_n])

    @property
    def n_velocity_axes(self):
        return self.task_rotation.shape[0] - self.n_force_axes

    @property
    def force_axes_base(self):
        return self.task_rotation[:self.n_force_axes]

    @property
    def velocity_axes_base(self):
        return self.task_rotation[self.n_force_axes:]
