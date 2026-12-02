# Retired files

Files retired during the Auto-Grasp restructure (see the Restructure Plan, rollout
step 2). Nothing here is packaged, imported, installed or tested. Each file was moved
with `git mv`, so `git log --follow deleted/<name>` shows its full history.

To restore a file: `git mv deleted/<name> <original path>` (and undo any reference
removal listed under Notes). The tag `pre-cleanup` also holds the whole tree as it
was before the restructure.

| File | Original path | Why retired | Step |
|---|---|---|---|
| `gripper_node` | `scripts/gripper_node` | 7-line wrapper duplicating the `gripper_node` console_scripts entry point in setup.py | 2.2 |
| `ft_sensor_node` | `scripts/ft_sensor_node` | 7-line wrapper duplicating the `ft_sensor_node` console_scripts entry point in setup.py | 2.2 |
| `BT.py` | `src/magpie_control/BT.py` | Behaviour-tree helpers (522 lines); imported by nothing; only user of py-trees | 2.3 |
| `grasp.py` | `src/magpie_control/grasp.py` | Imported by nothing; import already broken on v2-dev (imports `motor_code` and a nonexistent `gripper.gr`) | 2.4 |
| `motor_code.py` | `src/magpie_control/motor_code.py` | Only user was `grasp.py`; import already broken on v2-dev (`from magpie.ax12 import Ax12`, no `magpie` package). ur5.py has only a commented-out import | 2.4 |
| `grasp_runner.py` | `scripts/grasp_runner.py` | Written for `grasp_compare.ipynb`, which no longer exists; referenced only by its own docstring | 2.5 |
| `README.md` | `src/magpie_control/README.md` | Two-line stub ("breakout of submodule for ur5 and gripper control"); the repo README covers the package | 2.6 |
| `realsense_wrapper.py` | `src/magpie_control/realsense_wrapper.py` | Direct pyrealsense2 camera wrapper. Its only import was in utils.py's `try` block as `rsw`, which was never used; the camera runs through the ROS `realsense2_camera` node. The `rsw` lines were removed from utils.py in the same commit | 2.7 |
| `realsense_device_manager.py` | `src/magpie_control/realsense_device_manager.py` | Used only by `realsense_wrapper.py`; the only other user of pyrealsense2, which drops out of the dependencies | 2.7 |
| `flesh.png` | `src/magpie_control/flesh.png` | Image referenced nowhere in the repo | 2.8 |
| `settings.json` | `.vscode/settings.json` | One machine's VS Code settings (`/home/user/...` and a Downloads folder as analysis paths). `.vscode/` is now gitignored; copy this back to `.vscode/` locally if wanted | 2.9 |
| `tactile_sensor_node.py` | `src/magpie_control/tactile_sensor_node.py` | 59-line E-flesh stub ("disabled" per PROCEDURE.md); never implemented. **Behaviour change (approved):** references removed, see Notes | 2.10 |
| `tactile_sensor_node` | `scripts/tactile_sensor_node` | 7-line wrapper for the stub above | 2.10 |
| `requirements.txt` | `requirements.txt` | Replaced by `pyproject.toml` + `uv.lock` (step 2.11). Its torch-index and SAM3-venv notes moved to the README's Installation section. Its numpy<2 / matplotlib 3.7.5 / spatialmath 1.0.0 pins were unsatisfiable with lerobot 0.4.4 | 2.12 |
| `EXECUTION_PLAN.md` | `docs/EXECUTION_PLAN.md` | Dated plan (2026-07-13), superseded; git history keeps it | 3.2 |
| `NEXT_WEEK_PLAN.md` | `docs/NEXT_WEEK_PLAN.md` | Dated plan (2026-07-16), superseded; git history keeps it | 3.2 |
| `SESSION_LOG_2026-07-14.md` | `docs/SESSION_LOG_2026-07-14.md` | One-day session log | 3.2 |
| `NSF_TRAINING.md` | `docs/NSF_TRAINING.md` (briefly `docs/guides/`) | Terse V0 DeltaAI runbook; merged into `docs/guides/DELTAAI_TRAINING.md` | 3.6 |
| `NSF_TUTORIAL.md` | `docs/NSF_TUTORIAL.md` (briefly `docs/guides/`) | Step-by-step DeltaAI tutorial; merged into `docs/guides/DELTAAI_TRAINING.md` | 3.6 |
| `PROJECT_CONTEXT.md` | `docs/PROJECT_CONTEXT.md` | Brief written to paste into an AI chat (last updated 2026-07-08); `docs/index.html` and the README take over its job | 3.7 |
| `v2__init__.py` | `src/magpie_control/v2/__init__.py` | The `v2` subpackage's one-line `__init__` (a comment pointing at the V2 plan). The package was dissolved: its modules moved to `magpie_control.grasping` and `magpie_control.recording`. Renamed on retirement so the flat folder doesn't hold a bare `__init__.py` | 5.3 |
| `compare_grasp_angles_visual.py` | function in `src/magpie_control/perception/pointcloud_utils.py` | Uncalled A-vs-B grasp-angle arbiter and its Gemini prompt; retired instead of moving its prompt | 7.2 |
| `cell09_grip_summary_disabled.py` | last block of notebook cell 9 | Disabled (`and False`) one-sentence grip description and its Gemini prompt; never ran | 7.2 |
| `ros_conversions.py` | `src/magpie_control/geometry/ros_conversions.py` | Merged into `geometry/poses.py` (all five functions, unchanged except `poses.` prefixes) | P2 2.1 |
| `utils.py` | `src/magpie_control/geometry/utils.py` | 2019 general helper collection; only `transform_6d`, `skew_sym` and `vec_unit` were used (by poses.py and ur5.py) and moved to `geometry/poses.py`. The rest (timers, a duplicate `HeartRate`, ping, CPU temperature, ...) was unused | P2 2.2 |
| `homog_utils.py` | `src/magpie_control/geometry/homog_utils.py` | Only `homog_xform` and `R_krot` were used; they moved to `geometry/poses.py` with their helpers `ver` and the zero-safe `vec_unit` (renamed `_unit_vector_or_zeros`, it differs from poses' `vec_unit`), plus the import-time `np.set_printoptions(precision=3)`. The other ~28 helpers were unused | P2 2.3 |
| `arm_utils.py` | `src/magpie_control/hardware/arm_utils.py` | Merged into `hardware/ur5.py`, its only importer (`_NETPAUSE_S`, `HeartRate`, `RunUntilAnyT`, `Runner`, `FTCondition`, unchanged) | P2 3.1 |
| `base.py` | `src/magpie_control/perception/grasp_detectors/base.py` | Merged into `perception/grasp_detection.py` (detector interface, unchanged) | P2 4.2 |
| `socket_detector.py` | `src/magpie_control/perception/grasp_detectors/socket_detector.py` | Merged into `perception/grasp_detection.py` (SocketDetector and factories; factories now import the clients from `perception/server_clients.py`) | P2 4.2 |
| `graspgen_zmq.py` | `src/magpie_control/perception/grasp_detectors/graspgen_zmq.py` | Merged into `perception/server_clients.py` (unchanged) | P2 4.2 |
| `graspgenx_zmq.py` | `src/magpie_control/perception/grasp_detectors/graspgenx_zmq.py` | Merged into `perception/server_clients.py` (unchanged) | P2 4.2 |
| `gsnet_docker.py` | `src/magpie_control/perception/grasp_detectors/gsnet_docker.py` | Merged into `perception/server_clients.py` (unchanged) | P2 4.2 |
| `pca_baseline.py` | `src/magpie_control/perception/grasp_detectors/pca_baseline.py` | PCA method wrapped in the detector interface; imported by nothing | P2 4.2 |
| `grasp_detectors__init__.py` | `src/magpie_control/perception/grasp_detectors/__init__.py` | Package marker of the merged `grasp_detectors/` package | P2 4.2 |
| `sam3_client.py` | `src/magpie_control/perception/sam3_client.py` | Merged into `perception/server_clients.py` (`SAM3_SOCK`, `sam3_query`, unchanged) | P2 4.3 |
| `grasp_planner.py` | `src/magpie_control/grasping/grasp_planner.py` | Merged into `grasping/grasp_shape_selector.py` (`GraspPlan`, `plan`, `priors_from_memory` and its two constants, unchanged); it was the selector's only wrapper | P2 5.3 |
| `weight_estimate.py` | `src/magpie_control/grasping/weight_estimate.py` | Merged into `grasping/grasp_checks.py` (unchanged; `assess` renamed `assess_weight`) | P2 5.4 |
| `deformation_check.py` | `src/magpie_control/grasping/deformation_check.py` | Merged into `grasping/grasp_checks.py` (unchanged; `assess` renamed `assess_deformation`) | P2 5.4 |
| `state_builder.py` | `src/magpie_control/recording/state_builder.py` | Merged into `recording/episode_schema.py` (unchanged) | P2 6.1 |
| `episode_meta.py` | `src/magpie_control/recording/episode_meta.py` | Merged into `recording/episode_schema.py` (unchanged) | P2 6.1 |
| `lift.py` | `src/magpie_control/pipeline/lift.py` | Merged into `pipeline/grasp.py` as `lift()` / `_lift_stage()` (stage body unchanged) | P2 6.4 |
| `services.py` | `src/magpie_control/pipeline/services.py` | Merged into `pipeline/session.py` (unchanged) | P2 6.5 |
| `recover.py` | `src/magpie_control/pipeline/recover.py` | Merged into `pipeline/session.py` (unchanged) | P2 6.5 |
| `smoke_test_graspgen.py` | `tools/diagnostics/smoke_test_graspgen.py` | Merged into `tools/diagnostics/smoke_test_detector.py` (run `... graspgen`); its `get_scene` and `main` are now `get_graspgen_scene` and `run_graspgen`, unchanged | P2 6.6 |
| `smoke_test_graspgenx.py` | `tools/diagnostics/smoke_test_graspgenx.py` | Merged into `tools/diagnostics/smoke_test_detector.py` (run `... graspgenx`); its `get_scene` and `main` are now `get_graspgenx_scene` and `run_graspgenx`, unchanged | P2 6.6 |
| `smoke_test_gsnet.py` | `tools/diagnostics/smoke_test_gsnet.py` | Merged into `tools/diagnostics/smoke_test_detector.py` (run `... gsnet`); its `get_scene` and `main` are now `get_gsnet_scene` and `run_gsnet`, unchanged | P2 6.6 |
| `nsf_push_v0.sh` | `cluster/nsf_push_v0.sh` | Merged into `cluster/nsf_push.sh` (run `bash cluster/nsf_push.sh v0`; same commands) | P2 6.7 |
| `nsf_push_v1.sh` | `cluster/nsf_push_v1.sh` | Merged into `cluster/nsf_push.sh` (run `bash cluster/nsf_push.sh v1`; same commands) | P2 6.7 |
| `nsf_train_v0.slurm` | `cluster/nsf_train_v0.slurm` | Merged into `cluster/nsf_train.slurm` (run `sbatch --job-name=act_v0 --output=act_v0_%j.log nsf_train.slurm v0 100000`; same job) | P2 6.8 |
| `nsf_train_v1.slurm` | `cluster/nsf_train_v1.slurm` | Merged into `cluster/nsf_train.slurm` (run `sbatch --job-name=act_v1 --output=act_v1_%j.log nsf_train.slurm v1 150000`; same job) | P2 6.8 |
| `prompts__init__.py` | `src/magpie_control/prompts/__init__.py` | Package marker and notes of the interim prompts folder: not copied; it described the interim home | P2 7b |
| `autograsp__init__.py` | `src/magpie_control/prompts/autograsp/__init__.py` | Package marker of the AutoGrasp prompts: now `magpie_prompts/prompts/autograsp/__init__.py` (byte-identical, magpie_prompts 68bd3a6) | P2 7b |
| `force_estimation.py` | `src/magpie_control/prompts/autograsp/force_estimation.py` | DeliGrasp force-estimation prompts: now `magpie_prompts/prompts/autograsp/force_estimation.py` (byte-identical, magpie_prompts 68bd3a6) | P2 7b |
| `grasp_angle.py` | `src/magpie_control/prompts/autograsp/grasp_angle.py` | Grasp-angle prompts: now `magpie_prompts/prompts/autograsp/grasp_angle.py` (byte-identical, magpie_prompts 68bd3a6) | P2 7b |
| `grasp_judge.py` | `src/magpie_control/prompts/autograsp/grasp_judge.py` | Grasp-judge prompt and captions: now `magpie_prompts/prompts/autograsp/grasp_judge.py` (byte-identical, magpie_prompts 68bd3a6) | P2 7b |
| `object_naming.py` | `src/magpie_control/prompts/autograsp/object_naming.py` | Object-naming prompts: now `magpie_prompts/prompts/autograsp/object_naming.py` (byte-identical, magpie_prompts 68bd3a6) | P2 7b |
| `dg_bbox_detection.py` | `src/magpie_control/prompts/dg_bbox_detection.py` | Legacy DeliGrasp bounding-box prompt: now `magpie_prompts/prompts/dg_bbox_detection.py` (byte-identical, magpie_prompts 68bd3a6) | P2 7b |
| `dg_grasp_descriptor.py` | `src/magpie_control/prompts/dg_grasp_descriptor.py` | Legacy DeliGrasp descriptor prompt: now `magpie_prompts/prompts/dg_grasp_descriptor.py` (byte-identical, magpie_prompts 68bd3a6) | P2 7b |

## Notes

### 2.10: references removed with the tactile stub
Restoring the stub also means putting these back:

- `setup.py`, `console_scripts`:
  `'tactile_sensor_node = magpie_control.tactile_sensor_node:main',`
- `launch/gripper_control.launch.py`: a `Node(package='magpie_control',
  executable='tactile_sensor_node', name='tactile_sensor_node', output='screen',
  parameters=[LaunchConfiguration('gripper_config')])` and its entry in the
  `LaunchDescription` list, between `ft_sensor_node` and `ur5_node`.
- `config/gripper_config.yaml`:
  ```yaml
  tactile_sensor_node:
    ros__parameters:
      enable: false
      auto_detect_ports: true
  ```
