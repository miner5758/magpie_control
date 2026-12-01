"""Stage 1 M1: the contact model (control/hybrid/contact_model.py).

Every row of N is checked against the velocity it is meant to measure, so a
sign or frame mistake shows up here rather than as a wrong OCHS axis.
"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from magpie_control.control.hybrid import contact_model
from magpie_control.control.hybrid.types import (
    ContactSpec,
    ENVIRONMENT_CONTACT,
    FINGERTIP_CONTACT,
    SLIDING,
    STICKING,
)

RANDOM_SEED = 7
FRICTION_FACETS = 8


def random_rotation(generator):
    return Rotation.random(random_state=generator).as_matrix()


def object_point_velocity_base(object_rotation, point_on_object_m, generalized_velocity):
    linear_velocity_object = generalized_velocity[0:3]
    angular_velocity_object = generalized_velocity[3:6]
    point_velocity_object = linear_velocity_object + np.cross(angular_velocity_object, point_on_object_m)
    return object_rotation @ point_velocity_object


def test_tangent_basis_is_orthonormal_and_right_handed():
    generator = np.random.default_rng(RANDOM_SEED)
    for _ in range(50):
        normal = generator.normal(size=3)
        normal = normal / np.linalg.norm(normal)
        first_tangent, second_tangent = contact_model.tangent_basis(normal)
        frame = np.vstack([first_tangent, second_tangent, normal])
        np.testing.assert_allclose(frame @ frame.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(frame) == pytest.approx(1.0)


def test_object_point_row_measures_the_point_velocity_along_a_direction():
    generator = np.random.default_rng(RANDOM_SEED)
    for _ in range(50):
        object_rotation = random_rotation(generator)
        point_on_object_m = generator.normal(size=3)
        direction_base = generator.normal(size=3)
        generalized_velocity = generator.normal(size=9)
        row = contact_model.object_point_row(object_rotation, point_on_object_m, direction_base)
        expected = direction_base @ object_point_velocity_base(
            object_rotation, point_on_object_m, generalized_velocity)
        assert row @ generalized_velocity == pytest.approx(expected)
        np.testing.assert_allclose(row[6:9], 0.0)


def test_sticking_environment_contact_stops_the_point():
    generator = np.random.default_rng(RANDOM_SEED)
    object_rotation = random_rotation(generator)
    contact = ContactSpec("corner", generator.normal(size=3), [0.0, 0.0, 1.0], STICKING, 0.5, 1.0)
    jacobian, _ = contact_model.contact_jacobian([contact], object_rotation)
    assert jacobian.shape == (3, 9)
    null_basis = np.linalg.svd(jacobian)[2][3:]
    for generalized_velocity in null_basis:
        point_velocity = object_point_velocity_base(
            object_rotation, contact.point_on_object_m, generalized_velocity)
        np.testing.assert_allclose(point_velocity, 0.0, atol=1e-12)


def test_sliding_environment_contact_only_stops_the_normal_motion():
    generator = np.random.default_rng(RANDOM_SEED)
    object_rotation = random_rotation(generator)
    normal = np.array([0.0, 0.0, 1.0])
    contact = ContactSpec("edge", generator.normal(size=3), normal, SLIDING, 0.5, 1.0)
    jacobian, _ = contact_model.contact_jacobian([contact], object_rotation)
    assert jacobian.shape == (1, 9)
    null_basis = np.linalg.svd(jacobian)[2][1:]
    tangential_speeds = []
    for generalized_velocity in null_basis:
        point_velocity = object_point_velocity_base(
            object_rotation, contact.point_on_object_m, generalized_velocity)
        assert normal @ point_velocity == pytest.approx(0.0, abs=1e-12)
        tangential_speeds.append(np.linalg.norm(point_velocity))
    assert max(tangential_speeds) > 0.1


def test_sticking_fingertip_contact_makes_the_fingertip_follow_the_object_point():
    generator = np.random.default_rng(RANDOM_SEED)
    object_rotation = random_rotation(generator)
    contact = ContactSpec("fingertip", generator.normal(size=3), object_rotation @ [0.0, 0.0, 1.0],
                          STICKING, 0.8, 1.0, contact_type=FINGERTIP_CONTACT)
    jacobian, _ = contact_model.contact_jacobian([contact], object_rotation)
    null_basis = np.linalg.svd(jacobian)[2][3:]
    for generalized_velocity in null_basis:
        point_velocity = object_point_velocity_base(
            object_rotation, contact.point_on_object_m, generalized_velocity)
        np.testing.assert_allclose(generalized_velocity[6:9], point_velocity, atol=1e-12)


def test_contact_force_on_the_object_is_the_wrench_of_the_normal_push():
    """N^T lambda must do the same work as the physical force at the point."""
    generator = np.random.default_rng(RANDOM_SEED)
    object_rotation = random_rotation(generator)
    normal = np.array([0.0, 0.0, 1.0])
    contact = ContactSpec("edge", generator.normal(size=3), normal, SLIDING, 0.5, 1.0)
    jacobian, _ = contact_model.contact_jacobian([contact], object_rotation)
    normal_force_n = 3.0
    generalized_force = jacobian.T @ [normal_force_n]
    for _ in range(10):
        generalized_velocity = generator.normal(size=9)
        point_velocity = object_point_velocity_base(
            object_rotation, contact.point_on_object_m, generalized_velocity)
        expected_power = (normal_force_n * normal) @ point_velocity
        assert generalized_force @ generalized_velocity == pytest.approx(expected_power)


def test_fingertip_normal_force_pushes_the_fingertip_out_and_the_object_in():
    object_rotation = np.eye(3)
    normal = np.array([0.0, 0.0, 1.0])
    contact = ContactSpec("fingertip", [0.0, 0.0, 0.05], normal, SLIDING, 0.8, 1.0,
                          contact_type=FINGERTIP_CONTACT)
    jacobian, _ = contact_model.contact_jacobian([contact], object_rotation)
    generalized_force = jacobian.T @ [2.0]
    np.testing.assert_allclose(generalized_force[6:9], [0.0, 0.0, 2.0])
    np.testing.assert_allclose(generalized_force[0:3], [0.0, 0.0, -2.0])


def test_gravity_does_the_work_of_the_weight_at_the_centre_of_mass():
    generator = np.random.default_rng(RANDOM_SEED)
    object_rotation = random_rotation(generator)
    centre_of_mass_m = generator.normal(size=3)
    mass_kg = 0.3
    gravity_mps2 = 9.81
    generalized_force = contact_model.gravity_generalized_force(
        object_rotation, centre_of_mass_m, mass_kg, gravity_mps2)
    weight_n = np.array([0.0, 0.0, -mass_kg * gravity_mps2])
    for _ in range(10):
        generalized_velocity = generator.normal(size=9)
        centre_velocity = object_point_velocity_base(object_rotation, centre_of_mass_m, generalized_velocity)
        assert generalized_force @ generalized_velocity == pytest.approx(weight_n @ centre_velocity)
    np.testing.assert_allclose(generalized_force[6:9], 0.0)


def guard_values(contacts, contact_forces_n):
    _, row_slices = contact_model.contact_jacobian(contacts, np.eye(3))
    guard_matrix, guard_vector = contact_model.contact_guards(
        contacts, row_slices, n_generalized=9, friction_facets=FRICTION_FACETS)
    stacked = np.concatenate([contact_forces_n, np.zeros(9)])
    return guard_matrix @ stacked - guard_vector


def sticking_contact():
    return ContactSpec("corner", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], STICKING, 0.5, 1.0)


def test_sticking_guard_accepts_a_force_inside_the_friction_cone():
    first_tangent, second_tangent = 0.3, -0.2   # |t| = 0.36 < 0.5 * 0.924 * 2 N
    assert np.all(guard_values([sticking_contact()], np.array([2.0, first_tangent, second_tangent])) <= 0.0)


def test_sticking_guard_rejects_a_force_outside_the_friction_cone():
    assert np.any(guard_values([sticking_contact()], np.array([2.0, 1.2, 0.0])) > 0.0)


def test_guard_rejects_a_normal_force_below_the_minimum():
    contact = ContactSpec("edge", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], SLIDING, 0.5, 1.0)
    assert np.any(guard_values([contact], np.array([0.5])) > 0.0)
    assert np.all(guard_values([contact], np.array([1.5])) <= 0.0)


def test_contact_spec_rejects_an_unknown_mode():
    with pytest.raises(ValueError):
        ContactSpec("edge", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], "rolling", 0.5, 1.0)


def test_contact_spec_normalizes_the_normal():
    contact = ContactSpec("edge", [0.0, 0.0, 0.0], [0.0, 0.0, 4.0], SLIDING, 0.5, 1.0,
                          contact_type=ENVIRONMENT_CONTACT)
    np.testing.assert_allclose(contact.surface_normal_base, [0.0, 0.0, 1.0])
