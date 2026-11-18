"""The gripper's finger angles come from config/robot.yaml.

Builds the real Gripper against a fake servo bus (no hardware) and checks the
servo positions open_gripper() and close_gripper() send, and the aperture read
back at the parallel pose. The expected positions are the ones the code sent
before the angles moved to robot.yaml; changing them is a behaviour change.
"""
import pytest

from magpie_control.hardware import gripper as gripper_module

EXPECTED_OPEN_POSITIONS = {1: 303, 2: 1023}
EXPECTED_CLOSE_POSITIONS = {1: 586, 2: 757}


class FakeServo:
    """Stands in for Ax12: remembers the last goal and reports it as the present position."""

    DEVICENAME = None
    BAUDRATE = None

    def __init__(self, motor_id, debug=False):
        self.motor_id = motor_id
        self.goal_position = None

    @classmethod
    def connect(cls):
        return None

    def set_moving_speed(self, moving_speed):
        return None

    def set_torque_limit(self, torque_limit):
        return None

    def set_goal_position(self, goal_position):
        self.goal_position = goal_position

    def get_present_position(self):
        return self.goal_position


@pytest.fixture
def gripper(monkeypatch):
    monkeypatch.setattr(gripper_module, "Ax12", FakeServo)
    return gripper_module.Gripper(servoport="fake-port")


def goal_positions(gripper):
    return {1: gripper.Finger1.goal_position, 2: gripper.Finger2.goal_position}


def test_open_sends_the_configured_positions(gripper):
    gripper.open_gripper()
    assert goal_positions(gripper) == EXPECTED_OPEN_POSITIONS


def test_close_sends_the_configured_positions(gripper):
    gripper.close_gripper()
    assert goal_positions(gripper) == EXPECTED_CLOSE_POSITIONS


def test_parallel_pose_reads_as_the_centre_offset_aperture(gripper):
    parallel_left = int(gripper.Finger1theta_90 * 1023 / 300)
    parallel_right = int(gripper.Finger2theta_90 * 1023 / 300)
    gripper.Finger1.set_goal_position(parallel_left)
    gripper.Finger2.set_goal_position(parallel_right)
    centre_offset_mm = gripper.offset_servo_x + gripper.offset_finger_x
    assert gripper.get_aperture() == pytest.approx(2 * centre_offset_mm, abs=1.0)
