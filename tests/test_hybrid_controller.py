"""Stage 1 M2: the inner force-velocity loop (control/hybrid/controller.py) with fakes.

No simulator: a fake robot integrates the commanded velocity and a fake sensor
models a spring floor. The MuJoCo checks are in test_hybrid_sim.py.
"""
import dataclasses

import numpy as np
import pytest

from magpie_control.control.hybrid import controller as hybrid_controller
from magpie_control.control.hybrid.controller import ControllerAbort, ControllerSettings, HybridController
from magpie_control.control.hybrid.types import HybridAction

CONTROL_RATE_HZ = 125.0
FLOOR_STIFFNESS_N_PER_M = 5000.0
PRESS_DOWN_ROTATION = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def make_settings(**changes):
    settings = ControllerSettings(
        force_gain_mps_per_n=0.0005,
        speed_limit_mps=0.02,
        force_limit_n=15.0,
        control_rate_hz=CONTROL_RATE_HZ,
        workspace_min_m=(-1.0, -1.0, -0.1),
        workspace_max_m=(1.0, 1.0, 1.0),
    )
    return dataclasses.replace(settings, **changes)


class FakeRobot:
    def __init__(self, start_position_m):
        self.position_m = np.asarray(start_position_m, dtype=float)
        self.commands = []
        self.stop_count = 0

    def fingertip_position_m(self):
        return self.position_m.copy()

    def command_fingertip_velocity(self, velocity_mps):
        self.commands.append(np.asarray(velocity_mps, dtype=float))

    def stop(self):
        self.stop_count += 1
        self.commands.append(np.zeros(3))

    def wait_for_next_tick(self):
        self.position_m = self.position_m + self.commands[-1] / CONTROL_RATE_HZ


class SpringFloorSensor:
    """The floor at z = 0 pushes up in proportion to how far the fingertip is below it."""

    def __init__(self, robot, extra_force_n=None):
        self.robot = robot
        if extra_force_n is None:
            extra_force_n = np.zeros(3)
        self.extra_force_n = np.asarray(extra_force_n, dtype=float)

    def zero(self):
        pass

    def read_contact_force_base_n(self):
        depth_m = max(0.0, -self.robot.position_m[2])
        return np.array([0.0, 0.0, FLOOR_STIFFNESS_N_PER_M * depth_m]) + self.extra_force_n


class BrokenSensor:
    def zero(self):
        pass

    def read_contact_force_base_n(self):
        raise OSError("sensor timed out")


def press_action(force_n, velocity_x_mps=0.0):
    return HybridAction(PRESS_DOWN_ROTATION, 1, np.array([force_n]), np.array([velocity_x_mps, 0.0]))


def test_force_axis_moves_toward_more_force_when_below_the_setpoint():
    velocity_mps, applied_force_n = hybrid_controller.task_frame_command(
        press_action(5.0), np.array([0.0, 0.0, 2.0]), 0.0005)
    assert applied_force_n[0] == pytest.approx(2.0)       # 2 N up on the tip = pressing 2 N down
    np.testing.assert_allclose(velocity_mps, [0.0, 0.0, -0.0005 * 3.0])


def test_velocity_axes_pass_their_setpoints_through():
    velocity_mps, _ = hybrid_controller.task_frame_command(
        press_action(5.0, velocity_x_mps=0.01), np.array([0.0, 0.0, 5.0]), 0.0005)
    np.testing.assert_allclose(velocity_mps, [0.01, 0.0, 0.0], atol=1e-12)


def test_zero_newton_axis_is_force_controlled_and_gives_way():
    """The old get_control_update() skipped 0 N goals; this loop must not."""
    action = HybridAction(np.eye(3), 1, np.array([0.0]), np.array([0.0, 0.0]))
    push_on_tip_n = np.array([3.0, 0.0, 0.0])
    velocity_mps, _ = hybrid_controller.task_frame_command(action, push_on_tip_n, 0.0005)
    assert velocity_mps[0] > 0.0                           # moves with the push


def test_speed_is_clipped_to_the_cap():
    clipped = hybrid_controller.clip_speed(np.array([0.03, 0.04, 0.0]), 0.02)
    assert np.linalg.norm(clipped) == pytest.approx(0.02)
    np.testing.assert_allclose(clipped / np.linalg.norm(clipped), [0.6, 0.8, 0.0])


def test_loop_settles_on_the_force_setpoint():
    robot = FakeRobot([0.0, 0.0, 0.002])
    controller = HybridController(robot, SpringFloorSensor(robot), make_settings())
    log = controller.run(press_action(5.0), duration_s=6.0)
    np.testing.assert_allclose(log.applied_force_task_n[-50:, 0], 5.0, atol=0.05)


def test_force_over_the_limit_stops_the_robot_and_raises():
    robot = FakeRobot([0.0, 0.0, 0.002])
    controller = HybridController(robot, SpringFloorSensor(robot), make_settings(force_limit_n=3.0))
    with pytest.raises(ControllerAbort) as raised:
        controller.run(press_action(5.0), duration_s=10.0)
    assert "force" in raised.value.reason
    assert robot.stop_count == 1
    np.testing.assert_allclose(robot.commands[-1], 0.0)
    assert raised.value.log.abort_reason == raised.value.reason


def test_leaving_the_workspace_stops_the_robot_and_raises():
    robot = FakeRobot([0.0, 0.0, 0.5])
    settings = make_settings(workspace_max_m=(0.01, 1.0, 1.0))
    controller = HybridController(robot, SpringFloorSensor(robot), settings)
    action = HybridAction(np.eye(3), 0, np.zeros(0), np.array([0.01, 0.0, 0.0]))
    with pytest.raises(ControllerAbort) as raised:
        controller.run(action, duration_s=5.0)
    assert "workspace" in raised.value.reason
    np.testing.assert_allclose(robot.commands[-1], 0.0)


def test_an_exception_stops_the_robot_before_it_propagates():
    robot = FakeRobot([0.0, 0.0, 0.1])
    controller = HybridController(robot, BrokenSensor(), make_settings())
    with pytest.raises(OSError):
        controller.run(press_action(5.0), duration_s=1.0)
    assert robot.stop_count == 1
    np.testing.assert_allclose(robot.commands[-1], 0.0)
