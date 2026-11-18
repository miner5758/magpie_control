"""The gripper's finger angles come from config/robot.yaml.

Builds the real Gripper against a fake servo bus (no hardware) and checks the
servo positions open_gripper() and close_gripper() send, and the aperture read
back at the parallel pose. Changing the expected positions is a behaviour
change.

The new gripper (calibrated 2026-11-18) refuses goals outside its servos'
stored angle limits, so every commanded position must stay inside them.
(The original gripper sent open 303/1023 and close 586/757.)
"""
import pytest

from magpie_control.hardware import gripper as gripper_module

EXPECTED_OPEN_POSITIONS = {1: 298, 2: 717}
EXPECTED_CLOSE_POSITIONS = {1: 570, 2: 444}
SERVO_ANGLE_LIMITS = {1: (295, 574), 2: (441, 721)}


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


@pytest.mark.parametrize("command", ["open_gripper", "close_gripper"])
def test_commands_stay_inside_the_servo_angle_limits(gripper, command):
    getattr(gripper, command)()
    for servo_id, position in goal_positions(gripper).items():
        lowest, highest = SERVO_ANGLE_LIMITS[servo_id]
        assert lowest <= position <= highest


def test_parallel_pose_reads_as_the_centre_offset_aperture(gripper):
    parallel_left = int(gripper.Finger1theta_90 * 1023 / 300)
    parallel_right = int(gripper.Finger2theta_90 * 1023 / 300)
    gripper.Finger1.set_goal_position(parallel_left)
    gripper.Finger2.set_goal_position(parallel_right)
    centre_offset_mm = gripper.offset_servo_x + gripper.offset_finger_x
    assert gripper.get_aperture() == pytest.approx(2 * centre_offset_mm, abs=1.0)
