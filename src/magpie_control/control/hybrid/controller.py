"""The inner loop: hold one HybridAction at the control rate.

Every tick (design doc, "Inner loop"):

    f_meas = -R_a F_base                 force the fingertip applies, task frame
    u_i    = w_i                         velocity axes
    u_j    = k_f (f*_j - f_meas_j)       force axes
    v_base = R_a^T u                     clipped to the speed cap, sent as speedL

The controller only talks to two small interfaces, so the same code runs on
MuJoCo (sim/) and on the arm:

robot
    fingertip_position_m() -> (3,)      base frame
    command_fingertip_velocity(v_mps)   speedL, no rotation
    stop()                              speedL to zero
    wait_for_next_tick()                block until the next control period
force_sensor
    read_contact_force_base_n() -> (3,) force the outside world applies to
                                        the tool, base frame, after zeroing
    zero()

Safety (design doc, "Safety rules"): any abort or exception stops the robot
before anything else happens.
"""
import dataclasses

import numpy as np

from magpie_control import config


class ControllerAbort(RuntimeError):
    """The loop stopped the robot on purpose. .reason says why; .log holds the run so far."""

    def __init__(self, reason, log):
        super().__init__(reason)
        self.reason = reason
        self.log = log


@dataclasses.dataclass(frozen=True)
class ControllerSettings:
    force_gain_mps_per_n: float
    speed_limit_mps: float
    force_limit_n: float
    control_rate_hz: float
    workspace_min_m: tuple
    workspace_max_m: tuple

    @classmethod
    def from_config(cls):
        section = "hybrid.controller"
        return cls(
            force_gain_mps_per_n=float(config.value(f"{section}.force_gain_mps_per_n")),
            speed_limit_mps=float(config.value(f"{section}.speed_limit_mps")),
            force_limit_n=float(config.value(f"{section}.force_limit_n")),
            control_rate_hz=float(config.value(f"{section}.control_rate_hz")),
            workspace_min_m=tuple(float(value) for value in config.value(f"{section}.workspace_min_m")),
            workspace_max_m=tuple(float(value) for value in config.value(f"{section}.workspace_max_m")),
        )


@dataclasses.dataclass
class StepLog:
    """One row per tick. Arrays once finish() has run."""
    tick: list = dataclasses.field(default_factory=list)
    fingertip_position_m: list = dataclasses.field(default_factory=list)
    contact_force_base_n: list = dataclasses.field(default_factory=list)
    applied_force_task_n: list = dataclasses.field(default_factory=list)
    commanded_velocity_base_mps: list = dataclasses.field(default_factory=list)
    abort_reason: str = ""

    def append(self, tick, position_m, contact_force_base_n, applied_force_task_n, velocity_base_mps):
        self.tick.append(tick)
        self.fingertip_position_m.append(position_m)
        self.contact_force_base_n.append(contact_force_base_n)
        self.applied_force_task_n.append(applied_force_task_n)
        self.commanded_velocity_base_mps.append(velocity_base_mps)

    def finish(self):
        for field in ("tick", "fingertip_position_m", "contact_force_base_n",
                      "applied_force_task_n", "commanded_velocity_base_mps"):
            setattr(self, field, np.asarray(getattr(self, field), dtype=float))
        return self


def task_frame_command(action, contact_force_base_n, force_gain_mps_per_n):
    """The per-axis law. Returns (velocity in base, applied force in the task frame)."""
    task_rotation = np.asarray(action.task_rotation, dtype=float)
    applied_force_task_n = -task_rotation @ contact_force_base_n
    task_velocity_mps = np.zeros(task_rotation.shape[0])
    n_force_axes = action.n_force_axes
    force_error_n = np.asarray(action.force_setpoints_n, dtype=float) - applied_force_task_n[:n_force_axes]
    task_velocity_mps[:n_force_axes] = force_gain_mps_per_n * force_error_n
    task_velocity_mps[n_force_axes:] = action.velocity_setpoints_mps
    return task_rotation.T @ task_velocity_mps, applied_force_task_n


def clip_speed(velocity_mps, speed_limit_mps):
    speed_mps = float(np.linalg.norm(velocity_mps))
    if speed_mps <= speed_limit_mps:
        return velocity_mps
    return velocity_mps * (speed_limit_mps / speed_mps)


class HybridController:
    def __init__(self, robot, force_sensor, settings):
        self.robot = robot
        self.force_sensor = force_sensor
        self.settings = settings
        self._workspace_min_m = np.asarray(settings.workspace_min_m, dtype=float)
        self._workspace_max_m = np.asarray(settings.workspace_max_m, dtype=float)

    def stop(self):
        self.robot.stop()

    def _abort_reason(self, position_m, contact_force_base_n):
        force_n = float(np.linalg.norm(contact_force_base_n))
        if force_n > self.settings.force_limit_n:
            return f"force {force_n:.2f} N over the {self.settings.force_limit_n:.2f} N limit"
        if np.any(position_m < self._workspace_min_m) or np.any(position_m > self._workspace_max_m):
            return f"fingertip {np.round(position_m, 4).tolist()} left the workspace box"
        return ""

    def run(self, action, duration_s):
        """Hold action for duration_s. Raises ControllerAbort if a limit trips.

        The robot keeps the last command when this returns normally, so
        consecutive OCHS steps blend without stopping; call stop() at the end.
        """
        log = StepLog()
        n_ticks = max(1, int(round(duration_s * self.settings.control_rate_hz)))
        try:
            for tick in range(n_ticks):
                position_m = np.asarray(self.robot.fingertip_position_m(), dtype=float)
                contact_force_base_n = np.asarray(self.force_sensor.read_contact_force_base_n(), dtype=float)
                abort_reason = self._abort_reason(position_m, contact_force_base_n)
                if abort_reason:
                    self.robot.stop()
                    log.abort_reason = abort_reason
                    raise ControllerAbort(abort_reason, log.finish())
                velocity_base_mps, applied_force_task_n = task_frame_command(
                    action, contact_force_base_n, self.settings.force_gain_mps_per_n)
                velocity_base_mps = clip_speed(velocity_base_mps, self.settings.speed_limit_mps)
                self.robot.command_fingertip_velocity(velocity_base_mps)
                log.append(tick, position_m, contact_force_base_n, applied_force_task_n, velocity_base_mps)
                self.robot.wait_for_next_tick()
        except ControllerAbort:
            raise
        except BaseException:
            self.robot.stop()
            raise
        return log.finish()
