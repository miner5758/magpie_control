"""Equivalence gate for merging the duplicated pose conversions (rollout step 6).

The REFERENCE_* functions below are verbatim copies of every former duplicate,
taken from the code as it was before the merge (deligrasp_node.py, notebook
cell 6, vla_recorder.py). The canonical versions in
magpie_control.geometry.ros_conversions are the ur5_node.py copies. Each pair
must give bitwise-identical output on random and edge-case inputs; that is the
condition the Restructure Plan set for merging them.
"""
import sys
import types

import numpy as np
import pytest

from magpie_control.geometry import poses
from magpie_control.geometry import ros_conversions


# ── Reference copies (verbatim, pre-merge) ─────────────────────────────────────

class ReferencePose:
    """Stand-in for geometry_msgs/Pose: position and orientation fields only."""

    def __init__(self):
        self.position = types.SimpleNamespace(x=0.0, y=0.0, z=0.0)
        self.orientation = types.SimpleNamespace(w=1.0, x=0.0, y=0.0, z=0.0)


Pose = ReferencePose  # the name the copied code below refers to


# deligrasp_node.py
def deligrasp_axisangle_to_quat(rv):
    angle = np.linalg.norm(rv)
    if angle < 1e-10:
        return (1.0, 0.0, 0.0, 0.0)
    axis = rv / angle
    s = np.sin(angle / 2.0)
    return (np.cos(angle / 2.0), axis[0] * s, axis[1] * s, axis[2] * s)


def deligrasp_quat_to_axisangle(w, x, y, z):
    angle = 2.0 * np.arccos(np.clip(w, -1.0, 1.0))
    s = np.sin(angle / 2.0)
    if s < 1e-10:
        return np.zeros(3)
    return angle * np.array([x, y, z]) / s


def deligrasp_pose_msg_to_matrix(pose):
    rv = deligrasp_quat_to_axisangle(
        pose.orientation.w, pose.orientation.x,
        pose.orientation.y, pose.orientation.z,
    )
    return poses.pose_vec_to_mtrx([
        pose.position.x, pose.position.y, pose.position.z,
        rv[0], rv[1], rv[2],
    ])


def deligrasp_matrix_to_pose_msg(matrix):
    vec = poses.pose_mtrx_to_vec(np.array(matrix))
    w, x, y, z = deligrasp_axisangle_to_quat(np.array(vec[3:]))
    msg = Pose()
    msg.position.x, msg.position.y, msg.position.z = vec[0], vec[1], vec[2]
    msg.orientation.w, msg.orientation.x = w, x
    msg.orientation.y, msg.orientation.z = y, z
    return msg


# notebook cell 6
def cell6_quat_to_rv(w, x, y, z):
    a = 2.0 * np.arccos(np.clip(w, -1, 1))
    s = np.sin(a / 2)
    return np.zeros(3) if s < 1e-10 else a * np.array([x, y, z]) / s


def cell6_rv_to_quat(rv):
    a = np.linalg.norm(rv)
    if a < 1e-10:
        return (1., 0., 0., 0.)
    ax = rv / a
    return (np.cos(a/2), ax[0]*np.sin(a/2), ax[1]*np.sin(a/2), ax[2]*np.sin(a/2))


def cell6_mat_to_pose(mat):
    v = poses.pose_mtrx_to_vec(np.array(mat))
    w, x, y, z = cell6_rv_to_quat(np.array(v[3:]))
    p = Pose()
    p.position.x, p.position.y, p.position.z = v[0], v[1], v[2]
    p.orientation.w, p.orientation.x = w, x
    p.orientation.y, p.orientation.z = y, z
    return p


# vla_recorder.py
def vla_quat_to_rotvec(w, x, y, z):
    a = 2.0 * np.arccos(np.clip(w, -1., 1.))
    s = np.sin(a / 2.)
    return np.zeros(3) if s < 1e-10 else a * np.array([x, y, z]) / s


# ── Inputs ─────────────────────────────────────────────────────────────────────

def rotation_vectors():
    generator = np.random.default_rng(20261116)
    vectors = [np.zeros(3), np.array([1e-12, 0.0, 0.0]), np.array([np.pi, 0.0, 0.0]),
               np.array([0.0, np.pi - 1e-9, 0.0]), np.array([0.3, -0.2, 0.1])]
    for _ in range(200):
        axis = generator.normal(size=3)
        axis = axis / np.linalg.norm(axis)
        vectors.append(axis * generator.uniform(0.0, np.pi))
    return vectors


def quaternions():
    generator = np.random.default_rng(116)
    quats = [(1.0, 0.0, 0.0, 0.0), (-1.0, 0.0, 0.0, 0.0), (1.0 + 1e-12, 0.0, 0.0, 0.0),
             (0.0, 1.0, 0.0, 0.0), (np.cos(0.5), 0.0, 0.0, np.sin(0.5))]
    for _ in range(200):
        raw = generator.normal(size=4)
        quats.append(tuple(raw / np.linalg.norm(raw)))
    return quats


def pose_matrices():
    generator = np.random.default_rng(6)
    matrices = []
    for rv in rotation_vectors():
        translation = generator.uniform(-0.8, 0.8, size=3)
        matrices.append(poses.pose_vec_to_mtrx([*translation, *rv]))
    return matrices


def pose_from_matrix_fields(matrix):
    pose = ReferencePose()
    vec = poses.pose_mtrx_to_vec(np.array(matrix))
    pose.position.x, pose.position.y, pose.position.z = vec[0], vec[1], vec[2]
    w, x, y, z = ros_conversions.axisangle_to_quat(np.array(vec[3:]))
    pose.orientation.w, pose.orientation.x = w, x
    pose.orientation.y, pose.orientation.z = y, z
    return pose


def pose_fields(pose):
    return np.array([pose.position.x, pose.position.y, pose.position.z,
                     pose.orientation.w, pose.orientation.x,
                     pose.orientation.y, pose.orientation.z])


@pytest.fixture
def fake_geometry_msgs(monkeypatch):
    """Let ros_conversions.matrix_to_pose_msg import Pose without ROS installed."""
    message_module = types.ModuleType("geometry_msgs.msg")
    message_module.Pose = ReferencePose
    package_module = types.ModuleType("geometry_msgs")
    package_module.msg = message_module
    monkeypatch.setitem(sys.modules, "geometry_msgs", package_module)
    monkeypatch.setitem(sys.modules, "geometry_msgs.msg", message_module)


# ── Equivalence ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("reference", [deligrasp_axisangle_to_quat, cell6_rv_to_quat])
def test_axisangle_to_quat_is_bitwise_equal(reference):
    for rv in rotation_vectors():
        assert np.array_equal(np.array(ros_conversions.axisangle_to_quat(rv)), np.array(reference(rv)))


@pytest.mark.parametrize("reference", [deligrasp_quat_to_axisangle, cell6_quat_to_rv, vla_quat_to_rotvec])
def test_quat_to_axisangle_is_bitwise_equal(reference):
    for quat in quaternions():
        assert np.array_equal(ros_conversions.quat_to_axisangle(*quat), reference(*quat))


def outcome(function, argument):
    """The function's result, or the type of exception it raised.

    Known bug, recorded not fixed: poses.pose_mtrx_to_vec raises
    UnboundLocalError ('kx') for an identity rotation. Every copy calls it the
    same way, so for those inputs the copies must fail identically.
    """
    try:
        return ("value", function(argument))
    except Exception as error:
        return ("raised", type(error))


def test_pose_msg_to_matrix_is_bitwise_equal():
    for matrix in pose_matrices():
        pose_outcome = outcome(pose_from_matrix_fields, matrix)
        if pose_outcome[0] == "raised":
            continue
        pose = pose_outcome[1]
        assert np.array_equal(ros_conversions.pose_msg_to_matrix(pose), deligrasp_pose_msg_to_matrix(pose))


@pytest.mark.parametrize("reference", [deligrasp_matrix_to_pose_msg, cell6_mat_to_pose])
def test_matrix_to_pose_msg_is_bitwise_equal(reference, fake_geometry_msgs):
    for matrix in pose_matrices():
        canonical_kind, canonical_result = outcome(ros_conversions.matrix_to_pose_msg, matrix)
        reference_kind, reference_result = outcome(reference, matrix)
        assert canonical_kind == reference_kind
        if canonical_kind == "raised":
            assert canonical_result is reference_result
        else:
            assert np.array_equal(pose_fields(canonical_result), pose_fields(reference_result))


def test_rotvec_from_matrix_round_trips():
    for rv in rotation_vectors()[5:]:
        matrix = poses.pose_vec_to_mtrx([0.0, 0.0, 0.0, *rv])
        recovered = ros_conversions.rotvec_from_matrix(matrix[:3, :3])
        assert np.allclose(recovered, rv, atol=1e-6)
