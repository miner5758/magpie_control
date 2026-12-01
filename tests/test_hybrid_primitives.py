"""Stage 1 M1: the two hand-coded primitives, stepped in plain Python.

No physics: each step builds the problem from the fingertip position, solves
OCHS, and moves the fingertip by the planned velocity. This checks that the
state estimate, the contacts and the goal fit together over the whole motion.
"""
import time

import numpy as np
import pytest

from magpie_control.control.hybrid import ochs
from magpie_control.control.hybrid.primitives.block_tilt import BlockTilt
from magpie_control.control.hybrid.primitives.lever_up import LeverUp

STEP_DURATION_S = 0.1
MAX_SOLVE_TIME_S = 0.005
MAX_STEPS = 5000
SCENE_PLACEMENTS = [
    (np.zeros(3), 0.0),
    (np.array([-0.15, -0.55, 0.06]), np.radians(35.0)),
]


def make_primitive(primitive_class, scene_origin_base_m, scene_yaw_rad):
    settings = primitive_class.settings_class.from_config()
    return primitive_class(settings, scene_origin_base_m=scene_origin_base_m, scene_yaw_rad=scene_yaw_rad)


@pytest.mark.parametrize("primitive_class", [BlockTilt, LeverUp])
@pytest.mark.parametrize("scene_origin_base_m, scene_yaw_rad", SCENE_PLACEMENTS)
def test_object_angle_estimate_inverts_the_fingertip_position(primitive_class, scene_origin_base_m,
                                                              scene_yaw_rad):
    primitive = make_primitive(primitive_class, scene_origin_base_m, scene_yaw_rad)
    for angle_rad in np.linspace(primitive.start_angle_rad, primitive.goal_angle_rad, 9):
        fingertip_position_m = primitive.fingertip_position_at_angle(angle_rad)
        # 1e-6 rad: lever-up estimates by a bounded 1-D search, not in closed form.
        assert primitive.object_angle_rad(fingertip_position_m) == pytest.approx(angle_rad, abs=1e-6)


@pytest.mark.parametrize("primitive_class", [BlockTilt, LeverUp])
def test_contacts_hold_at_the_estimated_pose(primitive_class):
    """The contact points sit on their surfaces at every angle of the plan."""
    primitive = make_primitive(primitive_class, *SCENE_PLACEMENTS[1])
    for angle_rad in np.linspace(primitive.start_angle_rad, primitive.goal_angle_rad, 9):
        fingertip_position_m = primitive.fingertip_position_at_angle(angle_rad)
        rotation, position_m = primitive.object_pose(fingertip_position_m)
        for contact in primitive.contacts(rotation):
            point_base_m = position_m + rotation @ contact.point_on_object_m
            if contact.contact_type == "fingertip":
                # The ball touches the face one radius below its centre.
                ball_centre_m = point_base_m + primitive.fingertip_radius_m * contact.surface_normal_base
                np.testing.assert_allclose(ball_centre_m, fingertip_position_m, atol=1e-9)
            else:
                surface_point_m = primitive.surface_point_base_m(contact.name)
                gap_m = (point_base_m - surface_point_m) @ contact.surface_normal_base
                assert gap_m == pytest.approx(0.0, abs=1e-9)


def test_lever_up_is_feasible_across_the_whole_angle_range():
    primitive = make_primitive(LeverUp, *SCENE_PLACEMENTS[1])
    angles_rad = np.arange(primitive.start_angle_rad, primitive.goal_angle_rad + 1e-9, np.radians(1.0))
    for angle_rad in angles_rad:
        problem = primitive.build_problem(primitive.fingertip_position_at_angle(angle_rad))
        action = ochs.solve_force(problem, ochs.solve_velocity(problem))
        assert action.n_velocity_axes == 1
        assert action.n_force_axes == 2


def run_kinematic_plan(primitive):
    """Step the plan with the fingertip following v* exactly. Returns the step count."""
    fingertip_position_m = primitive.fingertip_position_at_angle(primitive.start_angle_rad)
    previous_angle_rad = primitive.object_angle_rad(fingertip_position_m)
    for step in range(MAX_STEPS):
        if primitive.is_done(fingertip_position_m):
            return step
        start_s = time.perf_counter()
        problem = primitive.build_problem(fingertip_position_m)
        velocity = ochs.solve_velocity(problem)
        ochs.solve_force(problem, velocity)
        assert time.perf_counter() - start_s < MAX_SOLVE_TIME_S * 4   # median is checked in test_ochs
        fingertip_position_m = fingertip_position_m + velocity.generalized_velocity[6:9] * STEP_DURATION_S
        angle_rad = primitive.object_angle_rad(fingertip_position_m)
        assert angle_rad > previous_angle_rad
        previous_angle_rad = angle_rad
    raise AssertionError(f"{type(primitive).__name__} did not reach its goal in {MAX_STEPS} steps")


@pytest.mark.parametrize("primitive_class", [BlockTilt, LeverUp])
def test_kinematic_plan_reaches_the_goal_angle(primitive_class):
    primitive = make_primitive(primitive_class, *SCENE_PLACEMENTS[1])
    steps = run_kinematic_plan(primitive)
    angle_span_rad = primitive.goal_angle_rad - primitive.start_angle_rad
    expected_steps = angle_span_rad / (primitive.settings.rotation_rate_radps * STEP_DURATION_S)
    assert steps == pytest.approx(expected_steps, rel=0.05, abs=2)


@pytest.mark.parametrize("primitive_class", [BlockTilt, LeverUp])
def test_model_error_shifts_the_geometry(primitive_class):
    """M3 sweeps model error; the primitive must accept a perturbed geometry."""
    settings = primitive_class.settings_class.from_config()
    perturbed = settings.with_model_error(0.005)
    assert perturbed != settings
    primitive = primitive_class(perturbed)
    problem = primitive.build_problem(primitive.fingertip_position_at_angle(primitive.start_angle_rad))
    ochs.solve_force(problem, ochs.solve_velocity(problem))
