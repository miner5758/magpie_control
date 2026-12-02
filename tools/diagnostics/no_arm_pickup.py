#!/usr/bin/env python3
"""Run one pickup with no UR5 connected: every pipeline stage, real camera and gripper.

Real: the wrist camera, the gripper, SAM3, GraspGenX, Gemini (object naming,
DeliGrasp, angle arbiter and, with --judge, the grasp judge), and every stage of
pipeline.run.STAGES, run exactly as run_pickup() runs them.

Stood in for: the arm. NoArmClient reports the arm at the home pose and logs
each move instead of sending it. The camera does not move either, so the pose
the pipeline believes stays consistent with what the camera sees.

Data: every data path in config/robot.yaml is redirected to a scratch copy
(default /tmp/magpie_no_arm) through $MAGPIE_ROBOT_CONFIG, and recording is
off, so the real grasp memory, camera calibration and datasets are not written.
Figures the stages draw are saved under <scratch>/figures/.

Before running:
- start everything (the notebook's first cell, or: python3 -c "from magpie_control.pipeline
  import session; session.start_all()") so the camera, gripper, slip guard,
  SAM3 and GraspGenX are up;
- export GEMINI_API_KEY;
- point the camera straight down at the object from 30-45 cm, object centred.

Usage:
    python3 tools/diagnostics/no_arm_pickup.py [--object "red block"] [--judge]
                                               [--grasp-method graspgenx|graspgen|pca]
                                               [--scratch-dir /tmp/magpie_no_arm]
"""
import argparse
import json
import os
import pathlib
import shutil
import sys
import traceback

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "v2_collect.ipynb"
REAL_DATA_PREFIX = "~/magpie_control/data"
# Notebook cells reproduced here: 2 (memory/settings), 3 (grasp method), 4 (ROS libs), 5 (constants).
SETTINGS_CELL_INDICES = (2, 3, 4, 5)
SUMMARY_KEYS = ("object", "held", "grasp_strategy", "init_force_pred", "true_force_label",
                "final_force", "final_aperture", "sg_fires", "grasp_quality")


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--object", default="", help="lock the object name (ACTIVE_OVERRIDE); default: Gemini names it")
    parser.add_argument("--judge", action="store_true", help="also run the Gemini grasp judge (notebook cell 9, first half)")
    parser.add_argument("--grasp-method", default=None, choices=["graspgenx", "graspgen", "pca"],
                        help="override GRASP_METHOD (notebook default: graspgenx)")
    parser.add_argument("--scratch-dir", default="/tmp/magpie_no_arm", help="where the redirected data and figures go")
    return parser.parse_args()


def prepare_scratch_config(scratch_directory):
    """Copy grasp memory and calibration into scratch; write a robot.yaml whose data paths point there."""
    scratch_data = scratch_directory / "data"
    real_data = pathlib.Path(REAL_DATA_PREFIX).expanduser()
    real_grasp_log = real_data / "grasp_log"
    scratch_grasp_log = scratch_data / "grasp_log"
    if real_grasp_log.is_dir():
        image_patterns = shutil.ignore_patterns("*.jpg", "*.jpeg", "*.png")
        shutil.copytree(real_grasp_log, scratch_grasp_log, ignore=image_patterns, dirs_exist_ok=True)
    else:
        scratch_grasp_log.mkdir(parents=True, exist_ok=True)
    real_calibration = real_data / "last_calibration.json"
    if real_calibration.is_file():
        shutil.copy2(real_calibration, scratch_data / "last_calibration.json")

    with open(REPO_ROOT / "config" / "robot.yaml", encoding="utf-8") as config_file:
        robot_settings = yaml.safe_load(config_file)
    for path_name, path_value in robot_settings["paths"].items():
        if isinstance(path_value, str) and path_value.startswith(REAL_DATA_PREFIX):
            relative_part = path_value[len(REAL_DATA_PREFIX):].lstrip("/")
            robot_settings["paths"][path_name] = str(scratch_data / relative_part)
    scratch_config_path = scratch_directory / "robot.yaml"
    with open(scratch_config_path, "w", encoding="utf-8") as config_file:
        yaml.safe_dump(robot_settings, config_file, sort_keys=False)
    return scratch_config_path


def settings_cell_sources():
    """The notebook's settings cells, with IPython magics (%...) and shell lines (!...) removed."""
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    sources = []
    for cell_index in SETTINGS_CELL_INDICES:
        cell_lines = "".join(notebook["cells"][cell_index]["source"]).splitlines()
        kept_lines = []
        for line in cell_lines:
            stripped = line.lstrip()
            if stripped.startswith("%") or stripped.startswith("!"):
                continue
            kept_lines.append(line)
        sources.append((cell_index, "\n".join(kept_lines)))
    return sources


class NullRecorder:
    """Accepts every VLARecorder call and does nothing: recording is off in a no-arm run."""

    def __getattr__(self, attribute_name):
        return self.ignore_call

    def ignore_call(self, *args, **kwargs):
        return None


def make_no_arm_client_class(magpie_client_class):
    class NoArmClient(magpie_client_class):
        """MagpieClient with the arm stood in for: fixed at home, moves logged and skipped."""

        def __init__(self, home_pose):
            super().__init__()
            self.home_pose = home_pose.copy()
            self.tcp = home_pose.copy()
            self.skipped_moves = []

        def _tcp_cb(self, message):
            return None

        def move(self, mat, spd=0.08, acc=0.2):
            target = [round(float(coordinate), 4) for coordinate in mat[:3, 3]]
            self.skipped_moves.append(target)
            print(f"  [no-arm] move skipped -> xyz {target}")
            return None

        def unteach(self):
            return None

    return NoArmClient


def save_open_figures(figure_directory, stage_name, pyplot_module):
    figure_directory.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    for figure_number in pyplot_module.get_fignums():
        figure_path = figure_directory / f"{stage_name}_{figure_number}.png"
        pyplot_module.figure(figure_number).savefig(figure_path)
        saved_paths.append(figure_path)
    pyplot_module.close("all")
    return saved_paths


def main():
    arguments = parse_arguments()
    scratch_directory = pathlib.Path(arguments.scratch_dir)
    scratch_directory.mkdir(parents=True, exist_ok=True)
    scratch_config_path = prepare_scratch_config(scratch_directory)
    os.environ["MAGPIE_ROBOT_CONFIG"] = str(scratch_config_path)
    os.environ["MPLBACKEND"] = "Agg"
    sys.path.insert(0, str(REPO_ROOT / "src"))

    if not os.environ.get("GEMINI_API_KEY"):
        print("GEMINI_API_KEY is not set: export it first.")
        return 1

    from magpie_control import config as robot_config
    if robot_config.CONFIG_PATH.resolve() != scratch_config_path.resolve():
        print(f"Refusing to run: config came from {robot_config.CONFIG_PATH}, not the scratch copy.")
        return 1
    print(f"Data redirected to {scratch_directory / 'data'} (config {scratch_config_path})")

    import matplotlib.pyplot as pyplot_module
    from magpie_control.pipeline import session

    namespace = {"__name__": "__no_arm_pickup__", "os": os, "sys": sys}
    namespace["gm"] = session.load_grasp_memory()
    namespace["PROCS"] = {}
    for cell_index, cell_source in settings_cell_sources():
        print(f"--- notebook cell {cell_index}")
        exec(compile(cell_source, f"v2_collect.ipynb cell {cell_index}", "exec"), namespace)

    namespace["ACTIVE_OVERRIDE"] = arguments.object
    if arguments.grasp_method is not None:
        namespace["GRASP_METHOD"] = arguments.grasp_method
    namespace["VLA_RERUN"] = None
    namespace["AUTO_RECORD"] = False
    namespace["vla_rec"] = NullRecorder()

    import rclpy
    from magpie_control.client import MagpieClient
    from magpie_control.geometry import poses
    rclpy.init()
    home_pose = poses.pose_vec_to_mtrx(robot_config.value("arm.home_pose_vec"))
    no_arm_client_class = make_no_arm_client_class(MagpieClient)
    node = no_arm_client_class(home_pose)
    namespace["node"] = node
    sensors_ready = node.wait_sensors(20.)
    print(f"Sensors ready: {sensors_ready} | color: {node.color is not None} | depth: {node.depth is not None}"
          f" | gripper state: {node.gs is not None}")
    if not sensors_ready:
        print("Camera not publishing: check the camera node (tail /tmp/log_camera.txt).")
        node.destroy_node()
        rclpy.shutdown()
        return 1

    from magpie_control.pipeline.run import STAGES
    stages_to_run = list(STAGES)
    if arguments.judge:
        from magpie_control.pipeline import judge
        stages_to_run.append(judge.run)

    figure_directory = scratch_directory / "figures"
    failed_stage = None
    for stage_function in stages_to_run:
        stage_name = f"{stage_function.__module__.rsplit('.', 1)[-1]}.{stage_function.__name__}"
        print(f"\n========== {stage_name} ==========")
        try:
            stage_function(namespace)
        except Exception:
            traceback.print_exc()
            failed_stage = stage_name
        saved_paths = save_open_figures(figure_directory, stage_name.replace(".", "_"), pyplot_module)
        for saved_path in saved_paths:
            print(f"  figure saved: {saved_path}")
        if failed_stage is not None:
            break

    print("\n========== no-arm pickup summary ==========")
    if failed_stage is None:
        print("All stages ran.")
    else:
        print(f"Stopped at {failed_stage} (traceback above).")
    print(f"Arm moves skipped: {len(node.skipped_moves)}")
    result = namespace.get("result")
    if isinstance(result, dict):
        for key in SUMMARY_KEYS:
            if key in result:
                print(f"  {key}: {result[key]}")
    print(f"Figures: {figure_directory}")
    node.destroy_node()
    rclpy.shutdown()
    if failed_stage is None:
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
