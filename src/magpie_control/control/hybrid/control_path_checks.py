"""M4: the checks on the real control path, run against URSim (or the arm).

Design doc, M4 check: the loop holds its rate for 60 s; every abort path ends
with speedL at zero; the workspace box and the timeout both fire; the runner
refuses to start while ur5_node is up (preflight, in robot_backend).

Each check takes the robot (a UR5FingertipRobot, or a DryRunRobot) and a
function reading the arm's actual TCP linear speed, which is how "speedL at
zero" is confirmed on the arm itself rather than only in what was sent. The
force sensor is a stand-in: URSim has no contact, so every reading is made up.

Every check moves the fingertip at most about a centimetre, and they
alternate direction so the arm ends near where it started.
"""
import dataclasses
import time

import numpy as np

from magpie_control.control.hybrid.controller import ControllerAbort, HybridController
from magpie_control.control.hybrid.robot_backend import ZeroForceSensor
from magpie_control.control.hybrid.runner import run_primitive
from magpie_control.control.hybrid.types import HybridAction

CHECK_SPEED_MPS = 0.005
STOPPED_SPEED_MPS = 0.001
SETTLE_AFTER_STOP_S = 0.5
RATE_TOLERANCE = 0.02
SPIKE_FORCE_N = 40.0


@dataclasses.dataclass
class CheckResult:
    name: str
    passed: bool        # None: skipped (nothing to measure, e.g. in a dry run)
    detail: str


def velocity_action(velocity_mps):
    return HybridAction(np.eye(3), 0, np.zeros(0), np.asarray(velocity_mps, dtype=float))


class SpikeAfterSensor(ZeroForceSensor):
    """Reads zero, then a large force after a number of reads (a fake collision)."""

    def __init__(self, spike_after_reads):
        super().__init__()
        self.reads = 0
        self.spike_after_reads = spike_after_reads

    def read_contact_force_base_n(self):
        self.reads += 1
        if self.reads > self.spike_after_reads:
            return np.array([0.0, 0.0, SPIKE_FORCE_N])
        return np.zeros(3)


class FailAfterSensor(ZeroForceSensor):
    """Reads zero, then raises, like a NetFT socket timing out."""

    def __init__(self, fail_after_reads):
        super().__init__()
        self.reads = 0
        self.fail_after_reads = fail_after_reads

    def read_contact_force_base_n(self):
        self.reads += 1
        if self.reads > self.fail_after_reads:
            raise TimeoutError("force sensor stopped answering (simulated)")
        return np.zeros(3)


class NeverDonePrimitive:
    """A primitive that never reaches its goal, so the outer loop times out."""

    def is_done(self, fingertip_position_m):
        return False

    def object_angle_rad(self, fingertip_position_m):
        return 0.0


class ConstantPlanner:
    def __init__(self, velocity_mps):
        self.velocity_mps = np.asarray(velocity_mps, dtype=float)

    def __call__(self, primitive, fingertip_position_m, mode):
        return velocity_action(self.velocity_mps), 0.0


def _stopped(read_tcp_speed_mps, robot, sleep):
    sleep(SETTLE_AFTER_STOP_S)
    speed_mps = float(read_tcp_speed_mps())
    sent_zero = bool(np.allclose(robot.last_commanded_velocity_mps, 0.0))
    return sent_zero and speed_mps < STOPPED_SPEED_MPS, speed_mps, sent_zero


def _stop_detail(speed_mps, sent_zero):
    return f"last speedL zero: {sent_zero}; actual speed {1e3 * speed_mps:.2f} mm/s after {SETTLE_AFTER_STOP_S} s"


def check_loop_rate(robot, settings, read_tcp_speed_mps, duration_s=60.0, sleep=time.sleep):
    """Hold the control rate for duration_s, moving back and forth 1 cm along x."""
    controller = HybridController(robot, ZeroForceSensor(), settings)
    segment_s = 2.0
    direction = 1.0
    elapsed_s = 0.0
    try:
        while elapsed_s < duration_s:
            controller.run(velocity_action([direction * CHECK_SPEED_MPS, 0.0, 0.0]), segment_s)
            direction = -direction
            elapsed_s += segment_s
    finally:
        controller.stop()
    timer = getattr(robot, "timer", None)
    if timer is None:
        return CheckResult("loop rate", None, "dry run: no timing to check")
    summary = timer.summary()
    rate_error = abs(summary["mean_rate_hz"] - settings.control_rate_hz) / settings.control_rate_hz
    passed = summary["overruns"] == 0 and rate_error < RATE_TOLERANCE
    return CheckResult("loop rate", passed,
                       f"{summary['ticks']} ticks, mean {summary['mean_rate_hz']:.1f} Hz "
                       f"(target {settings.control_rate_hz:.0f}), max period {summary['max_period_ms']:.1f} ms, "
                       f"p99 {summary['p99_period_ms']:.1f} ms, overruns {summary['overruns']}")


def _expect_abort(name, controller, action, duration_s, expected_words, robot, read_tcp_speed_mps, sleep):
    try:
        controller.run(action, duration_s)
    except ControllerAbort as abort:
        stopped, speed_mps, sent_zero = _stopped(read_tcp_speed_mps, robot, sleep)
        passed = stopped and expected_words in abort.reason
        return CheckResult(name, passed, f"aborted: {abort.reason}; {_stop_detail(speed_mps, sent_zero)}")
    controller.stop()
    return CheckResult(name, False, f"no abort within {duration_s} s")


def check_force_abort(robot, settings, read_tcp_speed_mps, sleep=time.sleep):
    spike_after_reads = int(settings.control_rate_hz)          # one second in
    controller = HybridController(robot, SpikeAfterSensor(spike_after_reads), settings)
    return _expect_abort("force abort", controller, velocity_action([CHECK_SPEED_MPS, 0.0, 0.0]), 5.0,
                         "force", robot, read_tcp_speed_mps, sleep)


def check_workspace_abort(robot, settings, read_tcp_speed_mps, sleep=time.sleep):
    """Shrink the box to 5 mm behind the fingertip, then move toward that face."""
    position_m = np.asarray(robot.fingertip_position_m(), dtype=float)
    tight_min_m = np.asarray(settings.workspace_min_m, dtype=float).copy()
    tight_min_m[0] = position_m[0] - 0.005
    tight = dataclasses.replace(settings, workspace_min_m=tuple(tight_min_m))
    controller = HybridController(robot, ZeroForceSensor(), tight)
    return _expect_abort("workspace abort", controller, velocity_action([-CHECK_SPEED_MPS, 0.0, 0.0]), 5.0,
                         "workspace", robot, read_tcp_speed_mps, sleep)


def check_timeout(robot, settings, read_tcp_speed_mps, sleep=time.sleep):
    controller = HybridController(robot, ZeroForceSensor(), settings)
    run = run_primitive(NeverDonePrimitive(), controller, "velocity", outer_period_s=0.1, timeout_s=1.0,
                        planner=ConstantPlanner([CHECK_SPEED_MPS, 0.0, 0.0]))
    stopped, speed_mps, sent_zero = _stopped(read_tcp_speed_mps, robot, sleep)
    passed = run.abort_reason.startswith("timeout") and stopped
    return CheckResult("timeout", passed, f"{run.abort_reason or 'no timeout'}; {_stop_detail(speed_mps, sent_zero)}")


def check_exception_stop(robot, settings, read_tcp_speed_mps, sleep=time.sleep):
    controller = HybridController(robot, FailAfterSensor(int(settings.control_rate_hz)), settings)
    try:
        controller.run(velocity_action([-CHECK_SPEED_MPS, 0.0, 0.0]), 5.0)
    except TimeoutError as error:
        stopped, speed_mps, sent_zero = _stopped(read_tcp_speed_mps, robot, sleep)
        return CheckResult("exception stop", stopped, f"raised: {error}; {_stop_detail(speed_mps, sent_zero)}")
    controller.stop()
    return CheckResult("exception stop", False, "the sensor error never reached the loop")


def run_all(robot, settings, read_tcp_speed_mps, rate_duration_s=60.0, sleep=time.sleep):
    results = [check_loop_rate(robot, settings, read_tcp_speed_mps, rate_duration_s, sleep)]
    for check in (check_force_abort, check_workspace_abort, check_timeout, check_exception_stop):
        results.append(check(robot, settings, read_tcp_speed_mps, sleep))
    return results
