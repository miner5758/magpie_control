"""Stage 1 M4: check the real control path against URSim (or, later, the arm).

    # URSim: docker run --rm -it -p 30001-30004:30001-30004 -p 29999:29999 universalrobots/ursim_cb3
    # then, in URSim's web/VNC UI, power on and release the brakes.
    python tools/experiments/hybrid/m4_control_path.py --robot-ip 127.0.0.1            # dry run
    python tools/experiments/hybrid/m4_control_path.py --robot-ip 127.0.0.1 --live     # sends speedL
    # URSim's folded default pose is outside the config's workspace box; to box it
    # +/-10 cm around wherever the simulated arm is (refused for any other IP):
    python tools/experiments/hybrid/m4_control_path.py --robot-ip 127.0.0.1 --live --workspace-around-start

Checks (design doc, M4): the loop holds its rate for 60 s; force, workspace,
timeout and exception exits all end with speedL at zero and the arm actually
stopped; the runner refuses to start while ur5_node is running.

Without --live nothing is sent: the checks run against a dry-run robot that
prints its commands. With --live, the pre-flight checks run first (ur5_node
not running, fingertip inside the workspace box, sensor zeroed). The force
sensor is always a stand-in here: URSim has no contact.
"""
import argparse
import dataclasses
import sys

import numpy as np

from magpie_control.control.hybrid import control_path_checks
from magpie_control.control.hybrid.controller import ControllerSettings
from magpie_control.control.hybrid.robot_backend import (
    DryRunRobot,
    PreflightError,
    RobotBackendSettings,
    UR5FingertipRobot,
    ZeroForceSensor,
    check_no_ur5_node,
    preflight,
)

DRY_RUN_START_M = (-0.17, -0.55, 0.18)
WORKSPACE_AROUND_START_M = 0.1
# --workspace-around-start loosens the safety box, so only for URSim on this PC.
SIMULATOR_IPS = ("127.0.0.1", "localhost")


STATUS_TEXT = {True: "PASS", False: "FAIL", None: "SKIP"}


def print_results(results):
    """Print each check; True unless one failed (skipped checks do not fail the run)."""
    for result in results:
        print(f"[{STATUS_TEXT[result.passed]}] {result.name}: {result.detail}")
    return all(result.passed is not False for result in results)


def dry_run(controller_settings, rate_duration_s):
    robot = DryRunRobot(DRY_RUN_START_M, controller_settings.control_rate_hz, print_every=250)
    workspace_settings = dataclasses.replace(
        controller_settings,
        workspace_min_m=tuple(np.asarray(DRY_RUN_START_M) - 0.1),
        workspace_max_m=tuple(np.asarray(DRY_RUN_START_M) + 0.1),
    )

    def commanded_speed_mps():
        return float(np.linalg.norm(robot.last_commanded_velocity_mps))

    def no_sleep(seconds):
        pass

    print("DRY RUN: nothing is sent to the arm. Add --live to run on URSim or the arm.")
    return control_path_checks.run_all(robot, workspace_settings, commanded_speed_mps,
                                       rate_duration_s, sleep=no_sleep)


def live_run(controller_settings, backend_settings, rate_duration_s, workspace_around_start=False):
    from magpie_control.hardware.ur5 import UR5_Interface

    check_no_ur5_node()     # before connecting: start() would stop ur5_node's script
    ur5 = UR5_Interface(robotIP=backend_settings.robot_ip)
    robot = None
    try:
        ur5.start()
        robot = UR5FingertipRobot(ur5, backend_settings, controller_settings.control_rate_hz)
        if workspace_around_start:
            start_m = robot.fingertip_position_m()
            controller_settings = dataclasses.replace(
                controller_settings,
                workspace_min_m=tuple(start_m - WORKSPACE_AROUND_START_M),
                workspace_max_m=tuple(start_m + WORKSPACE_AROUND_START_M),
            )
            print(f"URSim: workspace box is +/-{WORKSPACE_AROUND_START_M} m around the start "
                  f"{np.round(start_m, 4).tolist()}")
        preflight(robot, ZeroForceSensor(), controller_settings.workspace_min_m, controller_settings.workspace_max_m)

        def actual_speed_mps():
            return float(np.linalg.norm(np.asarray(ur5.recv.getActualTCPSpeed())[:3]))

        return control_path_checks.run_all(robot, controller_settings, actual_speed_mps, rate_duration_s)
    finally:
        if robot is not None:
            robot.stop()
        if ur5.ctrl is not None:
            ur5.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot-ip", default=None, help="default: hybrid.robot.robot_ip; URSim: 127.0.0.1")
    parser.add_argument("--rate-duration-s", type=float, default=60.0)
    parser.add_argument("--live", action="store_true", help="actually send speedL to the arm or URSim")
    parser.add_argument("--workspace-around-start", action="store_true",
                        help="URSim only: box the workspace +/-10 cm around wherever the arm starts")
    arguments = parser.parse_args()

    controller_settings = ControllerSettings.from_config()
    backend_settings = RobotBackendSettings.from_config()
    if arguments.robot_ip is not None:
        backend_settings = dataclasses.replace(backend_settings, robot_ip=arguments.robot_ip)

    if arguments.workspace_around_start and backend_settings.robot_ip not in SIMULATOR_IPS:
        sys.exit(f"--workspace-around-start is only for URSim ({', '.join(SIMULATOR_IPS)}); "
                 f"refusing to loosen the workspace box for {backend_settings.robot_ip}.")
    if not arguments.live:
        results = dry_run(controller_settings, arguments.rate_duration_s)
    else:
        try:
            results = live_run(controller_settings, backend_settings, arguments.rate_duration_s,
                               arguments.workspace_around_start)
        except PreflightError as error:
            sys.exit(f"REFUSED: {error}")
    if not print_results(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
