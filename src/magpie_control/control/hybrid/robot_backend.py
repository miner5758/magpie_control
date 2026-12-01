"""The real control path: HybridController's robot interface on the UR5 (or URSim).

Nothing here goes through ROS. The process owns the RTDE control connection
directly, so ur5_node must not be running (design doc, "Design"); the
pre-flight check refuses to start if it is.

UR5FingertipRobot wraps a started magpie_control.hardware.ur5.UR5_Interface.
UR5_Interface pins the robot TCP to the flange, so the fingertip is the
flange pose plus a fixed tool offset. The tool orientation never changes in
stage 1, so the fingertip's linear velocity is the flange's: speedL with zero
angular velocity.

Safety (design doc, "Safety rules for every hardware script"): scripts dry-run
by default (DryRunRobot prints every command), sending needs --live, every
live run passes preflight() first, and every exit path ends with speedL at
zero (HybridController and run_primitive guarantee that through stop()).
"""
import dataclasses
import os
import time

import numpy as np
import psutil

from magpie_control import config

UR5_NODE_MARKER = "ur5_node"
FT_SENSOR_NODE_MARKER = "ft_sensor_node"


@dataclasses.dataclass(frozen=True)
class RobotBackendSettings:
    robot_ip: str
    fingertip_offset_flange_m: tuple
    speedl_acceleration_mps2: float
    stop_deceleration_mps2: float

    @classmethod
    def from_config(cls):
        section = "hybrid.robot"
        return cls(
            robot_ip=str(config.value(f"{section}.robot_ip")),
            fingertip_offset_flange_m=tuple(float(value) for value in
                                            config.value(f"{section}.fingertip_offset_flange_m")),
            speedl_acceleration_mps2=float(config.value(f"{section}.speedl_acceleration_mps2")),
            stop_deceleration_mps2=float(config.value(f"{section}.stop_deceleration_mps2")),
        )


class PeriodTimer:
    """Holds a fixed control period on the wall clock and counts overruns.

    The loop's own clock, rather than RTDE's waitPeriod, so the period is the
    configured control rate whatever frequency RTDE negotiated (125 Hz on a
    CB3, 500 Hz on e-Series). An overrun is a tick that started late by more
    than one period; the schedule then restarts from now instead of
    bursting to catch up.
    """

    def __init__(self, control_rate_hz, clock=time.perf_counter, sleep=time.sleep):
        self.period_s = 1.0 / control_rate_hz
        self._clock = clock
        self._sleep = sleep
        self._deadline_s = None
        self.tick_count = 0
        self.overrun_count = 0
        self.tick_periods_s = []
        self._last_tick_s = None

    def wait(self):
        now_s = self._clock()
        if self._deadline_s is None:
            self._deadline_s = now_s
        self._deadline_s += self.period_s
        remaining_s = self._deadline_s - now_s
        if remaining_s > 0.0:
            self._sleep(remaining_s)
        elif -remaining_s > self.period_s:
            self.overrun_count += 1
            self._deadline_s = now_s
        tick_s = self._clock()
        if self._last_tick_s is not None:
            self.tick_periods_s.append(tick_s - self._last_tick_s)
        self._last_tick_s = tick_s
        self.tick_count += 1

    def summary(self):
        periods_s = np.asarray(self.tick_periods_s)
        if periods_s.size == 0:
            return {"ticks": self.tick_count, "overruns": self.overrun_count}
        return {
            "ticks": self.tick_count,
            "overruns": self.overrun_count,
            "mean_rate_hz": float(1.0 / periods_s.mean()),
            "max_period_ms": float(1e3 * periods_s.max()),
            "p99_period_ms": float(1e3 * np.percentile(periods_s, 99)),
        }


class UR5FingertipRobot:
    """HybridController's robot interface on a started UR5_Interface."""

    def __init__(self, ur5_interface, settings, control_rate_hz, timer=None):
        self.ur5 = ur5_interface
        self.settings = settings
        self._offset_flange_m = np.asarray(settings.fingertip_offset_flange_m, dtype=float)
        if timer is None:
            timer = PeriodTimer(control_rate_hz)
        self.timer = timer
        self.last_commanded_velocity_mps = np.zeros(3)
        self.sent_commands = 0

    def fingertip_position_m(self):
        flange_pose = np.asarray(self.ur5.get_tcp_pose(), dtype=float)
        return flange_pose[:3, 3] + flange_pose[:3, :3] @ self._offset_flange_m

    def flange_rotation(self):
        """3x3 flange orientation in the base frame (the ATI adapter's frame at zero())."""
        return np.asarray(self.ur5.get_tcp_pose(), dtype=float)[:3, :3]

    def command_fingertip_velocity(self, velocity_mps):
        velocity_mps = np.asarray(velocity_mps, dtype=float)
        twist = [float(velocity_mps[0]), float(velocity_mps[1]), float(velocity_mps[2]), 0.0, 0.0, 0.0]
        self.ur5.ctrl.speedL(twist, self.settings.speedl_acceleration_mps2, 0.0)
        self.last_commanded_velocity_mps = velocity_mps.copy()
        self.sent_commands += 1

    def stop(self):
        """speedL to zero, then speedStop to brake at a known deceleration."""
        self.ur5.ctrl.speedL([0.0] * 6, self.settings.stop_deceleration_mps2, 0.0)
        self.last_commanded_velocity_mps = np.zeros(3)
        self.ur5.ctrl.speedStop(self.settings.stop_deceleration_mps2)

    def wait_for_next_tick(self):
        self.timer.wait()


class DryRunRobot:
    """Prints every command instead of sending it; the fingertip follows them exactly.

    Used whenever --live is absent. It can start from the arm's real pose
    (read-only) so the printed plan is the one a live run would begin with.
    """

    def __init__(self, start_position_m, control_rate_hz, print_every=25, printer=print):
        self.position_m = np.asarray(start_position_m, dtype=float).copy()
        self.period_s = 1.0 / control_rate_hz
        self.print_every = print_every
        self._print = printer
        self.last_commanded_velocity_mps = np.zeros(3)
        self.sent_commands = 0

    def fingertip_position_m(self):
        return self.position_m.copy()

    def command_fingertip_velocity(self, velocity_mps):
        self.last_commanded_velocity_mps = np.asarray(velocity_mps, dtype=float).copy()
        if self.sent_commands % self.print_every == 0:
            velocity_text = ", ".join(f"{value:+.4f}" for value in self.last_commanded_velocity_mps)
            self._print(f"[dry run] speedL([{velocity_text}, 0, 0, 0]) at fingertip "
                        f"{np.round(self.position_m, 4).tolist()}")
        self.sent_commands += 1

    def stop(self):
        self.last_commanded_velocity_mps = np.zeros(3)
        self._print("[dry run] speedL([0, 0, 0, 0, 0, 0]); speedStop()")

    def wait_for_next_tick(self):
        self.position_m = self.position_m + self.last_commanded_velocity_mps * self.period_s


class ZeroForceSensor:
    """M4's stand-in for the ATI: always reads zero (URSim has no contact)."""

    def __init__(self):
        self.zeroed = False

    def zero(self):
        self.zeroed = True

    def read_contact_force_base_n(self):
        return np.zeros(3)


class PreflightError(RuntimeError):
    """A live run must not start."""


def running_processes(marker, process_iter=psutil.process_iter, own_pid=None):
    """Command lines of running processes containing marker (not this one)."""
    if own_pid is None:
        own_pid = os.getpid()
    found = []
    for process in process_iter(["pid", "cmdline"]):
        info = process.info
        if info.get("pid") == own_pid:
            continue
        command_line = " ".join(info.get("cmdline") or [])
        if marker in command_line:
            found.append(command_line)
    return found


def running_ur5_nodes(process_iter=psutil.process_iter, own_pid=None):
    """Command lines of running processes that look like ur5_node (not this one)."""
    return running_processes(UR5_NODE_MARKER, process_iter, own_pid)


def check_no_ft_sensor_node(process_iter=psutil.process_iter):
    """Refuse if ft_sensor_node is polling the NetFT box too.

    Whether two request-response clients can share the box is an open
    question in the design doc; until M5 answers it, the controller reads the
    sensor alone.
    """
    nodes = running_processes(FT_SENSOR_NODE_MARKER, process_iter)
    if nodes:
        raise PreflightError(f"ft_sensor_node is polling the force sensor too; stop it first: {nodes}")


def check_no_ur5_node(process_iter=psutil.process_iter):
    """Refuse if ur5_node is running. Call BEFORE connecting to the arm.

    UR5_Interface.start() stops whatever script the controller is running
    (via the dashboard) and takes the RTDE control connection, so connecting
    first would already knock out a running ur5_node (found in M4 on URSim:
    the refusal came after the connect).
    """
    nodes = running_ur5_nodes(process_iter)
    if nodes:
        raise PreflightError(f"ur5_node is running and would fight over the arm; stop it first: {nodes}")


def preflight(robot, force_sensor, workspace_min_m, workspace_max_m, process_iter=psutil.process_iter):
    """Design doc: every live run zeroes the sensor, checks ur5_node is not
    running, and checks the fingertip is inside the workspace box.

    Live scripts call check_no_ur5_node() before connecting as well; it is
    repeated here in case ur5_node was started in the meantime.
    """
    check_no_ur5_node(process_iter)
    position_m = np.asarray(robot.fingertip_position_m(), dtype=float)
    if np.any(position_m < np.asarray(workspace_min_m)) or np.any(position_m > np.asarray(workspace_max_m)):
        raise PreflightError(f"fingertip {np.round(position_m, 4).tolist()} is outside the workspace box "
                             f"{list(workspace_min_m)} to {list(workspace_max_m)}")
    force_sensor.zero()
