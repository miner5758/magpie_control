# Installation, SAM3 and common issues

> Moved from the repository README (rollout step 3). Cell names such as `c01`, `c04`,
> `mem_manager` and `17ea9af9` refer to the original `magpie_demo.ipynb` walkthrough,
> not to the current `notebooks/v2_collect.ipynb`; this guide is updated when the
> notebook is split (rollout step 10).

## Installation

```bash
git clone https://github.com/correlllab/magpie_control.git
cd magpie_control
pip install . --user
```

All Python dependencies are in `pyproject.toml` (locked in `uv.lock`); `requirements.txt` is retired. The core install covers the drivers and nodes. The V2 notebook also needs the optional groups:

```bash
pip install ".[perception,vlm,recording,dev]" --user
```

`legacy` is only for `deligrasp_node.py` (not used by V2). It pulls in `opencv-python`, which replaces the headless `cv2`, so keep it out of the V2 environment.

PyTorch (`perception` group). For GPU-accelerated Grounding DINO (RTX 2070 / CUDA 12.x), or CPU-only:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # GPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu     # CPU-only
```

SAM3 runs in its own Python 3.12 venv. Its packages must NOT go into the ROS environment:

```bash
python3.12 -m venv ~/sam3_env
~/sam3_env/bin/pip install -r servers/sam3/requirements.txt
```

Build ROS2 packages:

```bash
cd ~/ws_ctrl
colcon build --packages-select magpie_msgs magpie_control
source install/setup.bash
```

### Environment variables (`.env` in repo root)

```
GEMINI_API_KEY=your_key_here
HF_TOKEN=your_huggingface_token
```

### Notebook output filter (once per clone)

`.gitattributes` strips notebook outputs on commit through the `nbstripout` filter, but the
filter command itself lives in each clone's git config. Run this once in every new clone
(`nbstripout` comes with the `dev` extra):

```bash
git config filter.nbstripout.clean "nbstripout --keep-id"
git config filter.nbstripout.smudge cat
git config filter.nbstripout.required true
git config diff.ipynb.textconv "nbstripout -t --keep-id"
```

`--keep-id` matters: without it nbstripout renumbers every cell id. With `required true`, git
refuses to stage a notebook if the filter is missing, so outputs cannot be committed by
accident. Your working copy keeps its outputs; only the committed copy is stripped.

### Robot constants and machine paths (`config/robot.yaml`)

The gripper tooltip offset, the TCP-to-camera offsets, the home pose, the pickup
tuning values (approach height, default floor), the SAM3 socket and launch paths,
the GraspGenX launcher, data directories, the ROS source command, the ROS library
and Python paths the notebook loads, and the slip guard's ROS paths are written
once, in `config/robot.yaml`, and read through `magpie_control.config`:

```python
from magpie_control import config as robot_config
robot_config.value("camera.tcp_to_camera_z_m")   # 0.120
```

The loader looks for the file at `$MAGPIE_ROBOT_CONFIG`, then in this checkout
(`config/robot.yaml`), then in the colcon share directory (`colcon build` copies
`config/*.yaml` there). If it finds none, importing it fails with the list of places
it searched. To try different values on one machine, point `MAGPIE_ROBOT_CONFIG` at a
copy instead of editing the tracked file. `tests/test_config.py` pins the tracked
values, so changing one there is a deliberate, reviewed change.

Not in the file yet: the machine paths in notebook cells 8-11 (they move with their
cells in step 9; cells 1, 4, 5 and 7 already read the file),
shell scripts, and the SAM3 server, which runs in its own environment and keeps its
own default socket (`/tmp/sam3.sock`; keep it equal to `sam3.socket`).

## SAM3 segmentation

SAM3 runs as a subprocess (`sam3_infer.py`) and communicates via Unix socket at `/tmp/sam3.sock`. The notebook sends a JPEG path + text query; SAM3 returns boxes, scores, and a RLE-encoded binary mask.

- Model requires HuggingFace token (`HF_TOKEN` in `.env`) for first download
- Float32 patch applied automatically in `sam3_infer.py` for RTX 2070 compatibility
- If socket is missing: re-run c01 to restart the subprocess
- SAM3 and the GraspGenX grasp-pose server coexist in VRAM (measured ~3.9GB + ~0.8GB, ~3GB headroom on an 8GB card) and both stay resident for the whole session — SAM3 is never killed to make room for GraspGenX, so it stays available for the pre-descent centering check and live recalibration mid-pickup

## Common issues

| Symptom | Fix |
|---|---|
| `AttributeError: NoneType.success` | UR5 RTDE dropped — re-run c01, check pendant (external control program must be running) |
| Gripper closes but doesn't hold / immediately drops | AX-12 overload: `ros2 service call /gripper/clear_error std_srvs/srv/Trigger` then `open` |
| SAM3 no detection | Move arm 2cm closer (auto-retry does this); or check `/tmp/sam3.sock` exists (re-run c01) |
| `TABLE_Z not set` | Run `measure_table` cell on a clear table before placing the object |
| All grasp attempts show "slip" but object is held | Normal when DeliGrasp overcalls force — "slip" in the loop means `force < slip_thresh`, not physical sliding. The slip guard during lift handles real slips. |
| Force is 0.000N across multiple attempts | Caused by extra `set_pos` call between attempts — each retry should start from `close_g()` fresh, not a manually set intermediate position |
| Wrong object detected | Set `ACTIVE_OVERRIDE = "object name"` in `mem_manager` and re-run it before `17ea9af9` |
| Object crushed (too much force) | Check `gp_k` — low k (soft object) gets 12mm deform cap, so force_cap should be low. If memory n≥3 is overriding cap too high, reset: `del gm._priors['name']; gm._save_priors()` in mem_manager |
| Memory prior wrong for this object | In `mem_manager`: `del gm._priors['object name']; gm._save_priors()` resets to cold start |
| DINOv2 slow on first load | Downloads ~84MB once to `~/.cache/torch/hub`; subsequent loads are instant |
| F/T sensor timeout | Check ethernet cable to 192.168.0.5; `ping 192.168.0.5` |
| PCA shows table surface | Spatial crop not isolating object — check SAM3 mask is tight; verify `measure_table` was run on a clear scene |
