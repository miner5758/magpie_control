"""config/robot.yaml must hold exactly the values the code expects; changing one changes robot behaviour.

Each expected value below is the literal the code used before it moved to robot.yaml
(the gripper angles are the new gripper's calibration). If a value here changes, robot
behaviour changes: that is a behaviour commit, and this test must be updated in that
same commit.
"""
import pytest

from magpie_control import config

EXPECTED_VALUES = {
    # ur5.py magpie_tooltip; z = deligrasp_node GRIPPER_LENGTH and notebook GRIPPER_LEN
    "gripper.tooltip_offset_m": [0.012, 0.006, 0.231],
    # hardware/gripper.py Finger1theta_* / Finger2theta_* and the open/close margin,
    # calibrated for the new gripper on 2026-11-18 (original: 85/150/176, 218/245/304, 4)
    "gripper.finger_angles_deg.left.min": 86.6,
    "gripper.finger_angles_deg.left.parallel": 148.4,
    "gripper.finger_angles_deg.left.max": 168.3,
    "gripper.finger_angles_deg.right.min": 129.4,
    "gripper.finger_angles_deg.right.parallel": 145.2,
    "gripper.finger_angles_deg.right.max": 211.4,
    "gripper.open_close_margin_deg": 1,
    # ur5.py _CAMERA_XFORM, deligrasp_node _TCP_TO_CAM, tools/calibration/auto_calibrate.py z_off default
    "camera.tcp_to_camera_z_m": 0.120,
    # notebook cell 5 _TCP_TO_CAM (0.120 + 0.024 measured mount error)
    "camera.tcp_to_camera_z_measured_m": 0.144,
    # notebook cell 5 HARD_FLOOR_Z, APPROACH_H, CAMERA_MOUNT_Z_OFFSET_M, _CAM_XY_OFFSET_M
    "pickup.hard_floor_default_z_m": 0.060,
    "pickup.approach_height_m": 0.10,
    "camera.mount_z_offset_m": 0.024,
    "camera.xy_offset_m": [0.0, 0.0],
    # deligrasp_node HARD_FLOOR_Z (legacy node)
    "pickup.deligrasp_hard_floor_z_m": 0.030,
    # notebook cell 7 CANON_HOME_VEC and cell 8 _CANON_HOME_VEC
    "arm.home_pose_vec": [-0.1696, -0.5568, 0.4071, -3.1184, 0.0469, -0.0387],
    # notebook cell 5 SAM3_SOCK, server_clients.sam3_query, deligrasp_node
    "sam3.socket": "/tmp/sam3.sock",
    # deligrasp_node SAM3 launch
    "sam3.python": "~/sam3_env/bin/python3",
    "sam3.script": "~/magpie_control/servers/sam3/sam3_infer.py",
    # data paths used by package and tools code
    "paths.data": "~/magpie_control/data",
    "paths.grasp_log": "~/magpie_control/data/grasp_log",
    "paths.lerobot_magpie": "~/magpie_control/data/lerobot_magpie",
    "paths.lerobot_v1": "~/magpie_control/data/lerobot_v1",
    "paths.scenes": "~/magpie_control/data/scenes",
    # pickup, judge, grid sequencer and audit tool data paths
    "paths.lerobot_v2": "~/magpie_control/data/lerobot_v2",
    "paths.last_calibration": "~/magpie_control/data/last_calibration.json",
    "paths.v1_coverage": "~/magpie_control/data/v1_coverage.json",
    "paths.v1_collect_log": "~/magpie_control/data/v1_collect_log.txt",
    "paths.lerobot_v1_attempts": "~/magpie_control/data/lerobot_v1_attempts.jsonl",
    "paths.gsnet_io": "~/magpie_control/data/gsnet_io",
    "paths.gsnet_weights": "~/GSNetModels/graspness_realsense.tar",
    # notebook cell 1 ros_proc / cell 7 gripper reboot (pipeline.session)
    "ros.setup_command": "source /opt/ros/humble/setup.bash && source ~/ws_ctrl/install/setup.bash",
    # notebook cell 1 GraspGenX preload (pipeline.session.start_all)
    "graspgenx.launcher": "~/magpie_control/servers/graspgenx/run_graspgenx_server.sh",
    # notebook cell 4 (pipeline.session.load_ros_libraries)
    "ros.shared_library_dirs": [
        "/opt/ros/humble/lib/x86_64-linux-gnu",
        "/opt/ros/humble/lib",
        "/home/user/ws_ctrl/install/magpie_msgs/lib",
        "/home/user/ws_ctrl/install/magpie_control/lib",
    ],
    "ros.notebook_python_paths": [
        "/opt/ros/humble/local/lib/python3.10/dist-packages",
        "/opt/ros/humble/lib/python3.10/site-packages",
        "/home/user/ws_ctrl/install/magpie_msgs/local/lib/python3.10/dist-packages",
        "/home/user/ws_ctrl/install/magpie_control/lib/python3.10/site-packages",
        "/home/user/.local/lib/python3.10/site-packages",
        "/home/user/magpie_control/src",
    ],
    # slip_guard_node sys.path list
    "ros.python_paths": [
        "/opt/ros/humble/local/lib/python3.10/dist-packages",
        "/home/user/ws_ctrl/install/magpie_control/lib/python3.10/site-packages",
        "/home/user/ws_ctrl/install/magpie_msgs/local/lib/python3.10/dist-packages",
    ],
}


@pytest.mark.parametrize("dotted_key", sorted(EXPECTED_VALUES))
def test_value_equals_the_literal_it_replaced(dotted_key):
    assert config.value(dotted_key) == EXPECTED_VALUES[dotted_key]


def test_config_is_read_from_this_checkout():
    assert config.CONFIG_PATH.resolve() == (config.pathlib.Path(__file__).resolve().parents[1]
                                            / "config" / "robot.yaml")


def test_environment_variable_takes_precedence(tmp_path, monkeypatch):
    override = tmp_path / "robot.yaml"
    override.write_text("sam3:\n  socket: /tmp/other.sock\n", encoding="utf-8")
    monkeypatch.setenv(config.CONFIG_ENV_VARIABLE, str(override))
    found = config.find_config_path()
    assert found == override
    assert config.load_config(found)["sam3"]["socket"] == "/tmp/other.sock"


def test_missing_config_fails_loudly(tmp_path, monkeypatch):
    missing = tmp_path / "nowhere" / "robot.yaml"
    monkeypatch.setattr(config, "candidate_config_paths", lambda_free_candidates(missing))
    with pytest.raises(FileNotFoundError):
        config.find_config_path()


def test_unknown_key_raises():
    with pytest.raises(KeyError):
        config.value("gripper.no_such_key")


def lambda_free_candidates(path):
    def candidates():
        return [path]
    return candidates
