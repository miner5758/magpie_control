"""Stage 1 M4 against URSim: the real control path, end to end.

Integration tests: they need ur_rtde and a running URSim CB3 container,
powered on with the brakes released, at the address in URSIM_IP:

    docker run --rm -it -p 30001-30004:30001-30004 -p 29999:29999 universalrobots/ursim_cb3
    URSIM_IP=127.0.0.1 python -m pytest tests/test_robot_backend_ursim.py -m integration -v

Never point URSIM_IP at the real arm: these tests move it.
"""
import dataclasses
import os

import numpy as np
import pytest

pytestmark = pytest.mark.integration

URSIM_IP_VARIABLE = "URSIM_IP"


@pytest.fixture(scope="module")
def ursim_rig():
    robot_ip = os.environ.get(URSIM_IP_VARIABLE, "")
    if not robot_ip:
        pytest.skip(f"set {URSIM_IP_VARIABLE} to a running URSim to run these")
    pytest.importorskip("rtde_control")
    from magpie_control.control.hybrid.controller import ControllerSettings
    from magpie_control.control.hybrid.robot_backend import (
        RobotBackendSettings,
        UR5FingertipRobot,
        ZeroForceSensor,
        check_no_ur5_node,
        preflight,
    )
    from magpie_control.hardware.ur5 import UR5_Interface

    backend_settings = dataclasses.replace(RobotBackendSettings.from_config(), robot_ip=robot_ip)
    check_no_ur5_node()     # before connecting
    ur5 = UR5_Interface(robotIP=robot_ip)
    ur5.start()
    robot = UR5FingertipRobot(ur5, backend_settings, ControllerSettings.from_config().control_rate_hz)
    # URSim's arm starts wherever its program left it; build the box around it.
    position_m = robot.fingertip_position_m()
    settings = dataclasses.replace(ControllerSettings.from_config(),
                                   workspace_min_m=tuple(position_m - 0.1),
                                   workspace_max_m=tuple(position_m + 0.1))
    preflight(robot, ZeroForceSensor(), settings.workspace_min_m, settings.workspace_max_m)

    def actual_speed_mps():
        return float(np.linalg.norm(np.asarray(ur5.recv.getActualTCPSpeed())[:3]))

    yield robot, settings, actual_speed_mps
    robot.stop()
    ur5.stop()


def test_loop_holds_its_rate_for_sixty_seconds(ursim_rig):
    from magpie_control.control.hybrid import control_path_checks
    robot, settings, actual_speed_mps = ursim_rig
    result = control_path_checks.check_loop_rate(robot, settings, actual_speed_mps, duration_s=60.0)
    assert result.passed, result.detail


@pytest.mark.parametrize("check_name", ["check_force_abort", "check_workspace_abort", "check_timeout",
                                        "check_exception_stop"])
def test_every_exit_leaves_the_arm_stopped(ursim_rig, check_name):
    from magpie_control.control.hybrid import control_path_checks
    robot, settings, actual_speed_mps = ursim_rig
    result = getattr(control_path_checks, check_name)(robot, settings, actual_speed_mps)
    assert result.passed, result.detail
