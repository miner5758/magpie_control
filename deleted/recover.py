"""Go home and reset the gripper: run any time things go wrong.

Moved from notebook cell 7 (rollout step 8). The statements are the cell's,
unchanged; they are wrapped in functions that take the ROS client (``node``)
and the notebook's process registry (``PROCS``) instead of reading notebook
globals. The ROS source command comes from config/robot.yaml.

CANONICAL collection home = the median start pose of the V0 dataset (the pose
every episode should begin from). Two-stage move (vertical first), servo
release included.
"""
import subprocess as _gr_sp
import time

import numpy as np

from magpie_control import config as robot_config
from magpie_control.geometry import poses

GRIPPER_LOG = '/tmp/log_gripper.txt'


def go_home(node, home_pose_vec):
    """Release stale servo state, then move home (vertical first). Returns the residual error in mm."""
    from std_srvs.srv import Trigger as _TrigH
    if not hasattr(node, '_arm_stop_cli'):
        node._arm_stop_cli = node.create_client(_TrigH, '/arm/stop')
    if node._arm_stop_cli.wait_for_service(timeout_sec=3.):
        node._call(node._arm_stop_cli, _TrigH.Request())   # release any stale servo state
    node.unteach(); node.clear_err(); node.spin(4)
    _home = poses.pose_vec_to_mtrx(home_pose_vec)
    _st1 = node.tcp.copy(); _st1[2, 3] = _home[2, 3]
    node.move(_st1, spd=0.08); time.sleep(0.3)
    node.move(_home, spd=0.08); time.sleep(0.3); node.spin(4)
    _err = np.linalg.norm(node.tcp[:3, 3] - _home[:3, 3]) * 1000.
    return _err


# ── gripper reset: FULL DRIVER REBOOT, then verified open ────────────────────
# Why a reboot and not the calibrate service: 'calibrate' is just open/close and never
# re-zeros anything (AX-12 encoders are absolute). Worse, clear_error re-enables torque
# at 2N — too weak to move the fingers — so those calibrate strokes stalled silently and
# could leave the gripper stuck closed. Re-running Gripper.__init__ rewrites speed +
# torque=200 on both servos and reopens the USB port: every bad state cleared, ~10s.
def reboot_gripper_driver(procs=None):
    """Restart gripper_node; record the new process in ``procs`` (the notebook's PROCS) if given."""
    _gr_sp.run('pkill -f gripper_node', shell=True); time.sleep(1.5)
    _gr_sp.run('pkill -9 -f gripper_node', shell=True); time.sleep(1.0)
    _ros = robot_config.value('ros.setup_command')  # source /opt/ros/humble/setup.bash && source ~/ws_ctrl/install/setup.bash
    open(GRIPPER_LOG, 'w').close()
    _p = _gr_sp.Popen(f'{_ros} && ros2 run magpie_control gripper_node',
                      shell=True, executable='/bin/bash',
                      stdout=open(GRIPPER_LOG, 'a'), stderr=_gr_sp.STDOUT)
    if procs is not None:
        procs['gripper'] = _p          # keep the driver registry accurate if it exists
    return _p


def reset_gripper_verified(node, procs=None, attempts=2):
    """Reboot the gripper driver and confirm the fingers actually reach open."""
    for _attempt in range(1, attempts + 1):
        reboot_gripper_driver(procs)
        if not node.opn.wait_for_service(timeout_sec=25.):
            print(f'  [gripper] driver not up after reboot {_attempt}/{attempts} — see /tmp/log_gripper.txt')
            continue
        node.spin(3)
        node.set_force(16.); node.open_g()       # open at healthy force (init leaves torque=200)
        time.sleep(2.0); node.spin(4)            # let the fingers travel, refresh state
        _ap = float(node.gs.position) if node.gs else -1.
        if _ap > 80.:                            # full open reads ~90-104mm
            print(f'  [gripper] driver rebooted, open VERIFIED ({_ap:.1f}mm)')
            return True
        print(f'  [gripper] open NOT verified (ap={_ap:.1f}mm) — attempt {_attempt}/{attempts}')
    print('  [gripper] ⚠ STILL not open after reboots — check USB cable / servo horn')
    return False
