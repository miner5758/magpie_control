"""Conversions between rotation representations and ROS ``geometry_msgs/Pose``.

One home for helpers that were duplicated in ur5_node.py, deligrasp_node.py,
vla_recorder.py and notebook cell 6 (rollout step 6). The canonical versions
below are the ur5_node.py copies, unchanged except for their names;
tests/test_ros_conversions.py checks that every former copy gives bitwise-
identical output.

Quaternions are (w, x, y, z). Rotation vectors are axis * angle (radians).
"""
import numpy as np

from magpie_control.geometry import poses

try:
    import cv2
except Exception:                                   # pragma: no cover
    cv2 = None


def axisangle_to_quat(rv):
    """Convert axis-angle rotation vector to (w, x, y, z) quaternion."""
    angle = np.linalg.norm(rv)
    if angle < 1e-10:
        return (1.0, 0.0, 0.0, 0.0)
    axis = rv / angle
    s = np.sin(angle / 2.0)
    return (np.cos(angle / 2.0), axis[0] * s, axis[1] * s, axis[2] * s)


def quat_to_axisangle(w, x, y, z):
    """Convert (w, x, y, z) quaternion to axis-angle rotation vector."""
    angle = 2.0 * np.arccos(np.clip(w, -1.0, 1.0))
    s = np.sin(angle / 2.0)
    if s < 1e-10:
        return np.zeros(3)
    return angle * np.array([x, y, z]) / s


def pose_msg_to_matrix(pose):
    """Convert geometry_msgs/Pose to 4x4 homogeneous matrix."""
    rv = quat_to_axisangle(
        pose.orientation.w,
        pose.orientation.x,
        pose.orientation.y,
        pose.orientation.z,
    )
    vec = [pose.position.x, pose.position.y, pose.position.z,
           rv[0], rv[1], rv[2]]
    return poses.pose_vec_to_mtrx(vec)


def matrix_to_pose_msg(matrix):
    """Convert 4x4 homogeneous matrix to geometry_msgs/Pose."""
    from geometry_msgs.msg import Pose
    vec = poses.pose_mtrx_to_vec(np.array(matrix))
    w, x, y, z = axisangle_to_quat(np.array(vec[3:]))
    msg = Pose()
    msg.position.x = vec[0]
    msg.position.y = vec[1]
    msg.position.z = vec[2]
    msg.orientation.w = w
    msg.orientation.x = x
    msg.orientation.y = y
    msg.orientation.z = z
    return msg


def rotvec_from_matrix(R):
    """3x3 rotation matrix -> axis-angle rotation vector (3,).

    Moved from vla_recorder.py (was ``_rotvec``); uses cv2.Rodrigues when
    OpenCV is available, otherwise the closed-form fallback.
    """
    R = np.asarray(R, dtype=float)
    if cv2 is not None:
        return cv2.Rodrigues(R)[0].flatten()
    a = np.arccos(np.clip((np.trace(R) - 1.) / 2., -1., 1.))
    if a < 1e-8:
        return np.zeros(3)
    return (a / (2. * np.sin(a))) * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
