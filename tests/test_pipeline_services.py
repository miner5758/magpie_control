"""pipeline.services must be importable before rclpy (notebook cell 4 runs it to make rclpy importable)."""
import subprocess
import sys


def test_services_does_not_import_rclpy():
    probe = ("import sys\n"
             "import magpie_control.pipeline.services\n"
             "print('rclpy' in sys.modules)\n")
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"


def test_stop_all_targets_every_process_start_all_starts():
    from magpie_control.pipeline import services
    started = ["ur5_node", "gripper_node", "ft_sensor_node", "realsense2_camera", "slip_guard_node",
               "sam3_infer", "graspgenx_server"]
    for pattern in started:
        assert pattern in services.STALE_PROCESS_PATTERNS
