"""Stage 1 M4: the real control path (control/hybrid/robot_backend.py), offline.

A fake RTDE control interface records every call, so the abort paths, the
pre-flight refusals and the period timer are checked here without an arm.
The same checks against URSim are in test_robot_backend_ursim.py
(integration).
"""
import numpy as np
import pytest

from magpie_control.control.hybrid import robot_backend
from magpie_control.control.hybrid.controller import ControllerAbort, ControllerSettings, HybridController
from magpie_control.control.hybrid.robot_backend import (
    DryRunRobot,
    PeriodTimer,
    PreflightError,
    RobotBackendSettings,
    UR5FingertipRobot,
    ZeroForceSensor,
)
from magpie_control.control.hybrid.runner import run_primitive
from magpie_control.control.hybrid.types import HybridAction

CONTROL_RATE_HZ = 125.0
OFFSET_M = (0.012, 0.006, 0.231)
FLANGE_DOWN = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])   # tool pointing down
WORKSPACE_MIN_M = (-0.5, -0.8, 0.0)
WORKSPACE_MAX_M = (0.2, -0.3, 0.5)


class FakeControl:
    def __init__(self):
        self.calls = []

    def speedL(self, twist, acceleration, time_s):
        self.calls.append(("speedL", list(twist), acceleration, time_s))

    def speedStop(self, deceleration):
        self.calls.append(("speedStop", deceleration))


class FakeUR5:
    """The two things UR5FingertipRobot uses: get_tcp_pose() and ctrl."""

    def __init__(self, flange_position_m):
        self.flange_position_m = np.asarray(flange_position_m, dtype=float)
        self.ctrl = FakeControl()

    def get_tcp_pose(self):
        pose = np.eye(4)
        pose[:3, :3] = FLANGE_DOWN
        pose[:3, 3] = self.flange_position_m
        return pose

    def follow_last_command(self, period_s):
        for call in reversed(self.ctrl.calls):
            if call[0] == "speedL":
                self.flange_position_m = self.flange_position_m + np.asarray(call[1][:3]) * period_s
                return


class FakeClock:
    def __init__(self):
        self.now_s = 0.0

    def __call__(self):
        return self.now_s

    def sleep(self, seconds):
        self.now_s += seconds


class FakeProcess:
    def __init__(self, pid, cmdline):
        self.info = {"pid": pid, "cmdline": cmdline}


def processes(*command_lines):
    def process_iter(attributes):
        return [FakeProcess(1000 + index, line.split()) for index, line in enumerate(command_lines)]
    return process_iter


def backend_settings():
    return RobotBackendSettings("127.0.0.1", OFFSET_M, 0.5, 2.0)


def make_robot(flange_position_m=(-0.17, -0.55, 0.40)):
    ur5 = FakeUR5(flange_position_m)
    clock = FakeClock()
    timer = PeriodTimer(CONTROL_RATE_HZ, clock=clock, sleep=clock.sleep)
    robot = UR5FingertipRobot(ur5, backend_settings(), CONTROL_RATE_HZ, timer=timer)
    return robot, ur5


def controller_settings(**changes):
    values = dict(force_gain_mps_per_n=0.0005, speed_limit_mps=0.02, force_limit_n=15.0,
                  control_rate_hz=CONTROL_RATE_HZ, workspace_min_m=WORKSPACE_MIN_M, workspace_max_m=WORKSPACE_MAX_M)
    values.update(changes)
    return ControllerSettings(**values)


def assert_ended_with_zero_speedl(ur5):
    speedl_calls = [call for call in ur5.ctrl.calls if call[0] == "speedL"]
    assert speedl_calls[-1][1] == [0.0] * 6
    assert ur5.ctrl.calls[-1][0] == "speedStop"


# ---- the adapter -----------------------------------------------------------

def test_fingertip_is_the_flange_plus_the_offset_in_the_flange_frame():
    robot, _ = make_robot((-0.17, -0.55, 0.40))
    expected_m = np.array([-0.17, -0.55, 0.40]) + FLANGE_DOWN @ OFFSET_M
    np.testing.assert_allclose(robot.fingertip_position_m(), expected_m)


def test_velocity_command_is_a_linear_speedl_with_no_rotation():
    robot, ur5 = make_robot()
    robot.command_fingertip_velocity([0.01, -0.002, 0.003])
    name, twist, acceleration, time_s = ur5.ctrl.calls[-1]
    assert name == "speedL"
    assert twist == pytest.approx([0.01, -0.002, 0.003, 0.0, 0.0, 0.0])
    assert acceleration == 0.5
    assert time_s == 0.0


def test_stop_sends_zero_speedl_then_brakes():
    robot, ur5 = make_robot()
    robot.command_fingertip_velocity([0.01, 0.0, 0.0])
    robot.stop()
    assert_ended_with_zero_speedl(ur5)
    np.testing.assert_allclose(robot.last_commanded_velocity_mps, 0.0)


# ---- the period timer ------------------------------------------------------

def test_timer_holds_the_period_when_ticks_are_quick():
    clock = FakeClock()
    timer = PeriodTimer(CONTROL_RATE_HZ, clock=clock, sleep=clock.sleep)
    for _ in range(125):
        clock.now_s += 0.002          # 2 ms of work per tick
        timer.wait()
    summary = timer.summary()
    assert summary["overruns"] == 0
    assert summary["mean_rate_hz"] == pytest.approx(CONTROL_RATE_HZ, rel=1e-6)


def test_timer_counts_an_overrun_and_does_not_burst_to_catch_up():
    clock = FakeClock()
    timer = PeriodTimer(CONTROL_RATE_HZ, clock=clock, sleep=clock.sleep)
    timer.wait()
    clock.now_s += 0.050              # a 50 ms stall
    timer.wait()
    assert timer.overrun_count == 1
    clock.now_s += 0.001
    timer.wait()
    assert timer.tick_periods_s[-1] == pytest.approx(1.0 / CONTROL_RATE_HZ, rel=1e-6)


# ---- every abort path ends with speedL at zero -----------------------------

class SpikeSensor(ZeroForceSensor):
    def __init__(self, spike_after_reads):
        super().__init__()
        self.reads = 0
        self.spike_after_reads = spike_after_reads

    def read_contact_force_base_n(self):
        self.reads += 1
        if self.reads > self.spike_after_reads:
            return np.array([0.0, 0.0, 40.0])
        return np.zeros(3)


class FailingSensor(ZeroForceSensor):
    def read_contact_force_base_n(self):
        raise TimeoutError("NetFT timed out")


def moving_action(velocity_mps):
    return HybridAction(np.eye(3), 0, np.zeros(0), np.asarray(velocity_mps, dtype=float))


def test_force_abort_ends_with_zero_speedl():
    robot, ur5 = make_robot()
    controller = HybridController(robot, SpikeSensor(spike_after_reads=10), controller_settings())
    with pytest.raises(ControllerAbort):
        controller.run(moving_action([0.005, 0.0, 0.0]), duration_s=5.0)
    assert_ended_with_zero_speedl(ur5)


def test_workspace_abort_ends_with_zero_speedl():
    robot, ur5 = make_robot()

    class FollowingRobot(UR5FingertipRobot):
        def wait_for_next_tick(self):
            super().wait_for_next_tick()
            ur5.follow_last_command(1.0 / CONTROL_RATE_HZ)

    following = FollowingRobot(ur5, backend_settings(), CONTROL_RATE_HZ, timer=robot.timer)
    controller = HybridController(following, ZeroForceSensor(), controller_settings())
    with pytest.raises(ControllerAbort) as raised:
        controller.run(moving_action([0.0, 0.0, -0.02]), duration_s=60.0)   # descend to the floor
    assert "workspace" in raised.value.reason
    assert_ended_with_zero_speedl(ur5)


def test_exception_ends_with_zero_speedl():
    robot, ur5 = make_robot()
    controller = HybridController(robot, FailingSensor(), controller_settings())
    with pytest.raises(TimeoutError):
        controller.run(moving_action([0.005, 0.0, 0.0]), duration_s=1.0)
    assert_ended_with_zero_speedl(ur5)


class NeverDone:
    """A primitive that never reaches its goal, to make the outer loop time out."""

    def is_done(self, fingertip_position_m):
        return False

    def build_problem(self, fingertip_position_m):
        raise AssertionError("not used: the test passes its own planner")

    def object_angle_rad(self, fingertip_position_m):
        return 0.0


def still_planner(primitive, fingertip_position_m, mode):
    return moving_action([0.0, 0.0, 0.0]), 0.0


def test_timeout_ends_with_zero_speedl():
    robot, ur5 = make_robot()
    controller = HybridController(robot, ZeroForceSensor(), controller_settings())
    run = run_primitive(NeverDone(), controller, "hybrid", outer_period_s=0.1, timeout_s=0.5,
                        planner=still_planner)
    assert run.abort_reason.startswith("timeout")
    assert_ended_with_zero_speedl(ur5)


# ---- pre-flight -------------------------------------------------------------

def test_preflight_refuses_while_ur5_node_is_running():
    robot, _ = make_robot()
    sensor = ZeroForceSensor()
    running = processes("python3 /opt/ros/lib/magpie_control/ur5_node --ros-args", "bash")
    with pytest.raises(PreflightError, match="ur5_node"):
        robot_backend.preflight(robot, sensor, WORKSPACE_MIN_M, WORKSPACE_MAX_M, process_iter=running)
    assert not sensor.zeroed


def test_ur5_node_check_needs_no_robot():
    """It runs before connecting, so it must not touch the arm at all."""
    with pytest.raises(PreflightError, match="ur5_node"):
        robot_backend.check_no_ur5_node(processes("ros2 run magpie_control ur5_node"))
    robot_backend.check_no_ur5_node(processes("bash", "python3 other_node"))


def test_ft_sensor_node_check():
    with pytest.raises(PreflightError, match="ft_sensor_node"):
        robot_backend.check_no_ft_sensor_node(processes("ros2 run magpie_control ft_sensor_node"))
    robot_backend.check_no_ft_sensor_node(processes("ros2 run magpie_control ur5_node"))


def test_live_script_checks_for_ur5_node_before_connecting():
    import pathlib
    script = pathlib.Path(__file__).resolve().parents[1] / "tools/experiments/hybrid/m4_control_path.py"
    source = script.read_text(encoding="utf-8")
    assert source.index("check_no_ur5_node()") < source.index("ur5 = UR5_Interface(")


def test_preflight_refuses_outside_the_workspace_box():
    robot, _ = make_robot((-0.17, -0.55, 0.90))
    with pytest.raises(PreflightError, match="workspace"):
        robot_backend.preflight(robot, ZeroForceSensor(), WORKSPACE_MIN_M, WORKSPACE_MAX_M,
                                process_iter=processes("bash"))


def test_preflight_zeroes_the_sensor_when_all_is_well():
    robot, _ = make_robot()
    sensor = ZeroForceSensor()
    robot_backend.preflight(robot, sensor, WORKSPACE_MIN_M, WORKSPACE_MAX_M, process_iter=processes("bash"))
    assert sensor.zeroed


# ---- dry run -----------------------------------------------------------------

def test_dry_run_prints_and_sends_nothing():
    printed = []
    robot = DryRunRobot([0.0, -0.5, 0.2], CONTROL_RATE_HZ, print_every=1, printer=printed.append)
    controller = HybridController(robot, ZeroForceSensor(), controller_settings())
    controller.run(moving_action([0.01, 0.0, 0.0]), duration_s=0.1)
    controller.stop()
    assert any("speedL" in line for line in printed)
    assert printed[-1].startswith("[dry run] speedL([0, 0, 0")
    assert robot.fingertip_position_m()[0] == pytest.approx(0.01 * 0.1, rel=0.1)


def test_the_whole_m4_check_suite_runs_against_the_dry_run_robot():
    from magpie_control.control.hybrid import control_path_checks
    robot = DryRunRobot([0.0, -0.5, 0.2], CONTROL_RATE_HZ, printer=lambda_free_sink)
    settings = controller_settings(workspace_min_m=(-0.1, -0.6, 0.1), workspace_max_m=(0.1, -0.4, 0.3))

    def commanded_speed_mps():
        return float(np.linalg.norm(robot.last_commanded_velocity_mps))

    def no_sleep(seconds):
        pass

    results = control_path_checks.run_all(robot, settings, commanded_speed_mps, rate_duration_s=4.0, sleep=no_sleep)
    by_name = {result.name: result for result in results}
    assert by_name["loop rate"].passed is None                     # nothing to time in a dry run
    for name in ("force abort", "workspace abort", "timeout", "exception stop"):
        assert by_name[name].passed, by_name[name].detail


def lambda_free_sink(line):
    pass
