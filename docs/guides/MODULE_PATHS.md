# Module paths: old → new

Rollout step 5 of the Auto-Grasp restructure (2026-11-16) turned the flat
`magpie_control` package and the importable files in `scripts/` into subpackages.
**The old import paths no longer work**: there are no compatibility aliases. Use this
table to update code that still imports the old paths, including anything synced
from the upstream `correlllab/magpie_control`, which keeps the flat layout.

## Package modules

Several right-hand entries were merged or renamed again in phase 2; see
[Phase 2 renames and merges](#phase-2-renames-and-merges) at the end.

| Old import path | New import path |
|---|---|
| `magpie_control.ax12` | `magpie_control.hardware.ax12` |
| `magpie_control.gripper` | `magpie_control.hardware.gripper` |
| `magpie_control.gripper_arc` | `magpie_control.hardware.gripper_arc` |
| `magpie_control.eflesh` | `magpie_control.hardware.eflesh` |
| `magpie_control.ur5` | `magpie_control.hardware.ur5` |
| `magpie_control.arm_utils` | `magpie_control.hardware.arm_utils` |
| `magpie_control.ft_sensor` | `magpie_control.hardware.ft_sensor` |
| `magpie_control.poses` | `magpie_control.geometry.poses` |
| `magpie_control.homog_utils` | `magpie_control.geometry.homog_utils` |
| `magpie_control.utils` | `magpie_control.geometry.utils` |
| `magpie_control.gripper_node` | `magpie_control.nodes.gripper_node` |
| `magpie_control.ur5_node` | `magpie_control.nodes.ur5_node` |
| `magpie_control.ft_sensor_node` | `magpie_control.nodes.ft_sensor_node` |
| `magpie_control.deligrasp_node` | `magpie_control.nodes.deligrasp_node` |
| `magpie_control.v2.grasp_ladder` | `magpie_control.grasping.grasp_ladder` |
| `magpie_control.v2.grasp_planner` | `magpie_control.grasping.grasp_planner` |
| `magpie_control.v2.weight_estimate` | `magpie_control.grasping.weight_estimate` |
| `magpie_control.v2.deformation_check` | `magpie_control.grasping.deformation_check` |
| `magpie_control.v2.state_builder` | `magpie_control.recording.state_builder` |
| `magpie_control.v2.episode_meta` | `magpie_control.recording.episode_meta` |

## Former `scripts/` modules (imported via `sys.path` before)

| Old (`sys.path` + bare import) | New import path |
|---|---|
| `pointcloud_utils` | `magpie_control.perception.pointcloud_utils` |
| `auto_calib` | `magpie_control.perception.auto_calib` |
| `grasp_detectors.base`, `.socket_detector`, `.graspgenx_zmq`, `.graspgen_zmq`, `.gsnet_docker`, `.pca_baseline` | `magpie_control.perception.grasp_detectors.<same name>` |
| `grasp_memory` | `magpie_control.grasping.grasp_memory` |
| `vla_recorder` | `magpie_control.recording.vla_recorder` |
| `slip_guard_node` (run by file path) | `magpie_control.nodes.slip_guard_node`; run with `ros2 run magpie_control slip_guard_node` |

## Removed or moved out of the package

| Old | Where it went |
|---|---|
| `magpie_control.BT`, `.grasp`, `.motor_code`, `.realsense_wrapper`, `.realsense_device_manager`, `.tactile_sensor_node` | Retired to `deleted/` (step 2); see `deleted/INDEX.md` |
| `magpie_control.dxl_setup` | `tools/setup/dxl_setup.py`, a hand-run script (step 4) |
| Hand-run scripts, servers and cluster jobs from `scripts/` | `tools/`, `servers/`, `cluster/` (step 4); see the repository map in [../index.html](../index.html) |

## ROS executables

The executable names are unchanged (`gripper_node`, `ur5_node`, `ft_sensor_node`,
`deligrasp_node`), and `slip_guard_node` is new. After pulling, run `colcon build` in
`~/ws_ctrl` so the installed entry points point at the new modules.

## Phase 2 renames and merges

Phase 2 of the cleanup (December 2026) merged small modules and renamed confusing ones.
The old paths no longer work; files that were merged away are kept in `deleted/`
(see `deleted/INDEX.md`).

| Old | New |
|---|---|
| `magpie_control.geometry.ros_conversions` | `magpie_control.geometry.poses` (same function names) |
| `magpie_control.geometry.utils` (`transform_6d`, `skew_sym`, `vec_unit`) | `magpie_control.geometry.poses`; the rest of utils.py is in `deleted/utils.py` |
| `magpie_control.geometry.homog_utils` (`homog_xform`, `R_krot`) | `magpie_control.geometry.poses`; the rest of homog_utils.py is in `deleted/homog_utils.py` |
| `magpie_control.hardware.arm_utils` | `magpie_control.hardware.ur5` (same names) |
| `magpie_control.hardware.gripper_arc` | `magpie_control.hardware.fingertip_geometry` (same names) |
| `magpie_control.perception.grasp_detectors.base`, `.socket_detector` | `magpie_control.perception.grasp_detection` (same names) |
| `magpie_control.perception.grasp_detectors.graspgen_zmq`, `.graspgenx_zmq`, `.gsnet_docker` | `magpie_control.perception.server_clients` (same names) |
| `magpie_control.perception.grasp_detectors.pca_baseline` | Retired to `deleted/pca_baseline.py` (unused) |
| `magpie_control.perception.sam3_client` | `magpie_control.perception.server_clients` (same names) |
| `magpie_control.perception.auto_calib` | `tools/calibration/auto_calibrate.py`, a hand-run tool (load it with `runpy.run_path`) |
| `magpie_control.grasping.grasp_ladder` (`propose`, `GraspProposal`, `all_rungs`) | `magpie_control.grasping.grasp_shape_selector` (`select_grasp`, `ShapeGrasp`, `all_candidates`) |
| `magpie_control.grasping.grasp_planner` | `magpie_control.grasping.grasp_shape_selector` (same names) |
| `magpie_control.grasping.weight_estimate` (`assess`, ...) | `magpie_control.grasping.grasp_checks` (`assess_weight`; other names unchanged) |
| `magpie_control.grasping.deformation_check` (`assess`, `DeformResult`) | `magpie_control.grasping.grasp_checks` (`assess_deformation`, `DeformResult`) |
| `magpie_control.recording.state_builder`, `magpie_control.recording.episode_meta` | `magpie_control.recording.episode_schema` (same names) |
| `magpie_control.recording.reward_gate` | `magpie_control.pipeline.reward_gate` |
| `magpie_control.pipeline.lift.run` | `magpie_control.pipeline.grasp.lift` |
| `magpie_control.pipeline.services`, `magpie_control.pipeline.recover` | `magpie_control.pipeline.session` (same names) |
| `tools/diagnostics/smoke_test_graspgen.py`, `smoke_test_graspgenx.py`, `smoke_test_gsnet.py` | `tools/diagnostics/smoke_test_detector.py <graspgen|graspgenx|gsnet> [scene.npy]` |
| `cluster/nsf_push_v0.sh`, `cluster/nsf_push_v1.sh` | `cluster/nsf_push.sh <v0|v1>` |
| `cluster/nsf_train_v0.slurm`, `cluster/nsf_train_v1.slurm` | `cluster/nsf_train.slurm <tag> <steps>` |
| `magpie_control.prompts...` | `magpie_prompts.prompts...` (same module and names; magpie_prompts pinned to 68bd3a6) |
