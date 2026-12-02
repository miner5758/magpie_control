"""Running a robot session: start and stop every process, load libraries, go home, reset the gripper.

- start_all() / stop_all(): the ROS nodes (UR5, gripper, F/T, camera, slip guard), the SAM3
  server and the GraspGenX server; start_all() also loads grasp memory (notebook cells 1, 12).
- load_ros_libraries(): makes rclpy importable in the notebook kernel (cell 4).
- load_grasp_memory(): GraspMemory on the configured grasp_log directory.
- go_home(), reboot_gripper_driver(), reset_gripper_verified(): recovery (cell 7).
Formerly pipeline/services.py and pipeline/recover.py.
"""
import ctypes
import glob
import os
import subprocess
import subprocess as _gr_sp
import sys
import time

import numpy as np

from magpie_control import config as robot_config
from magpie_control.geometry import poses

# processes cell 1 killed before starting (pkill -f patterns)
STALE_PROCESS_PATTERNS = ['ur5_node', 'gripper_node', 'realsense2_camera', 'sam3_infer',
                          'slip_guard_node', 'ft_sensor_node', 'graspgenx_server']


def ros_proc(cmd, log):
    """Run `cmd` in a shell with ROS and the workspace sourced; stdout+stderr to `log`."""
    ROS = robot_config.value('ros.setup_command')  # source /opt/ros/humble/setup.bash && source ~/ws_ctrl/install/setup.bash
    open(log, 'w').close()
    return subprocess.Popen(f'{ROS} && {cmd}', shell=True, executable='/bin/bash',
                            stdout=open(log, 'a'), stderr=subprocess.STDOUT)


def stop_all():
    """Stop every process start_all() starts (and any stale copies)."""
    print('Killing stale processes...')
    _procs = STALE_PROCESS_PATTERNS
    for p in _procs:
        subprocess.run(f'pkill -f {p}', shell=True)      # SIGTERM: ur5_node catches it and releases its RTDE script cleanly
    time.sleep(2.5)                                       # let nodes shut down gracefully
    for p in _procs:
        subprocess.run(f'pkill -9 -f {p}', shell=True)    # force-kill any stragglers that ignored SIGTERM
    subprocess.run(f"rm -f {robot_config.value('sam3.socket')}", shell=True)  # /tmp/sam3.sock
    time.sleep(3)


def load_grasp_memory(announce=True):
    """GraspMemory on the configured grasp_log directory (force priors + DINO RAG)."""
    from magpie_control.grasping.grasp_memory import GraspMemory
    gm = GraspMemory(os.path.expanduser(robot_config.value('paths.grasp_log')))  # ~/magpie_control/data/grasp_log
    if announce:
        print(f'GraspMemory loaded — {len(gm._priors)} known objects')
    return gm


def start_all():
    """Notebook cell 1: (re)start everything the pickup needs. Returns (PROCS, gm)."""
    SAM3_PY  = os.path.expanduser(robot_config.value('sam3.python'))   # ~/sam3_env/bin/python3
    SAM3_SCR = os.path.expanduser(robot_config.value('sam3.script'))   # ~/magpie_control/servers/sam3/sam3_infer.py
    sam3_socket = robot_config.value('sam3.socket')                    # /tmp/sam3.sock

    stop_all()

    PROCS = {}
    PROCS['ur5']     = ros_proc('ros2 run magpie_control ur5_node',     '/tmp/log_ur5.txt')
    PROCS['gripper'] = ros_proc('ros2 run magpie_control gripper_node', '/tmp/log_gripper.txt')
    PROCS['ft']      = ros_proc('ros2 run magpie_control ft_sensor_node', '/tmp/log_ft.txt')
    PROCS['camera']  = ros_proc(
        'ros2 run realsense2_camera realsense2_camera_node --ros-args -r __ns:=/camera/gripper_camera',
        '/tmp/log_camera.txt')
    PROCS['slip_guard'] = ros_proc(
        'ros2 run magpie_control slip_guard_node',
        '/tmp/log_slip_guard.txt')
    PROCS['sam3']    = subprocess.Popen(
        [SAM3_PY, SAM3_SCR, '--socket'],
        stdout=open('/tmp/log_sam3.txt', 'w'), stderr=subprocess.STDOUT)

    # ── Grasp memory (force priors + DINO RAG) ──────────────────────────
    gm = load_grasp_memory()

    print('Waiting for SAM3 (up to 90s)...')
    for i in range(90):
        time.sleep(1)
        if os.path.exists(sam3_socket):
            print(f'  SAM3 ready after {i+1}s')
            break
        if PROCS['sam3'].poll() is not None:
            print('  SAM3 crashed:'); print(open('/tmp/log_sam3.txt').read()[-600:])
            break
        if (i+1) % 20 == 0:
            print(f'  {i+1}s...')

    time.sleep(3)
    print()
    # Auto-retry ur5 if it didn't come up — the dashboard-clear in ur5.start() means a retry
    # almost always succeeds WITHOUT a pendant controller restart.
    for _try in range(2):
        if PROCS['ur5'].poll() is None: break
        print(f'  ur5 EXITED — auto-retrying ({_try+1}/2, self-clearing stuck script)...')
        subprocess.run('pkill -9 -f ur5_node', shell=True); time.sleep(2)
        PROCS['ur5'] = ros_proc('ros2 run magpie_control ur5_node', '/tmp/log_ur5.txt')
        time.sleep(6)

    # ── Preload GraspGenX server in background ────────────────────────────────────
    # GraspGenX (~0.8 GB) coexists with SAM3 (~3.9 GB) on the 8 GB card — measured
    # ~3 GB headroom. Start the ZMQ server now (loads in ~10s) so it's warm for the
    # first grasp and stays warm all session (no per-grasp swap).
    _ggx_sh = os.path.expanduser(robot_config.value('graspgenx.launcher'))  # ~/magpie_control/servers/graspgenx/run_graspgenx_server.sh
    if os.path.exists(_ggx_sh):
        PROCS['graspgenx'] = subprocess.Popen(
            ['bash', _ggx_sh],
            stdout=open('/tmp/log_graspgenx.txt', 'w'), stderr=subprocess.STDOUT)
        print('  graspgenx  STARTING (loading model in background, ~60s — see /tmp/log_graspgenx.txt)')
    else:
        print('  graspgenx  script not found — will auto-start if GRASP_METHOD=graspgenx')
    for n, p in PROCS.items():

        status = 'OK' if p.poll() is None else f'EXITED  -> tail /tmp/log_{n}.txt'
        print(f'  {n:<10} {status}')
    return PROCS, gm


def load_ros_libraries():
    """Notebook cell 4: load ROS shared libraries so rclpy imports in any VS Code kernel."""
    for _d in robot_config.value('ros.shared_library_dirs'):
        for _so in sorted(glob.glob(_d + '/*.so*')):
            try:
                ctypes.CDLL(_so, mode=ctypes.RTLD_GLOBAL)
            except Exception:
                pass

    for _p in robot_config.value('ros.notebook_python_paths'):
        if _p not in sys.path:
            sys.path.insert(0, _p)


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
