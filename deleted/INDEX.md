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
