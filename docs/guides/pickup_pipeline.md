# MAGPIE Pickup Pipeline

## Overview

The pickup pipeline takes a single command, "pick up the object", and runs a full grasp
cycle: detect, estimate force, localise, choose the angle, grasp, lift, and record training
data. It lives in `src/magpie_control/pipeline/`, one module per stage, and runs from
cell 8 of `notebooks/v2_collect.ipynb`:

```python
run_pickup(globals())     # pipeline/run.py
```

`run_pickup` runs `context.prepare` and then each stage in `STAGES` order. Every stage
runs with the notebook's namespace as its globals (`pipeline/context.py`), so the values
one stage sets are what the next one reads, and all of them can be inspected in the
notebook afterwards. Cell 9 then runs the judge (`pipeline/judge.py`) and the reward gate
(`recording/reward_gate.py`).

```
context.prepare → detect → estimate_force → localise → choose_angle → grasp → lift → wrap_up
                                                               (cell 9) → judge → reward_gate
```

---

## Hardware

| Component | Role |
|---|---|
| UR5e arm | 6-DOF manipulator |
| MAGPIE gripper | Custom 2-finger parallel jaw (AX-12 servos) |
| RealSense D435i | Wrist-mounted RGBD camera (10 Hz colour, depth aligned) |
| ATI force/torque sensor | Wrist wrench at 250 Hz |

---

## Software Stack

```
Gemini (vlm.GEMINI_MODEL) — object naming, DeliGrasp physics priors, angle arbiter, judge
SAM3 (Segment Anything 3) — pixel-accurate object mask from a text query (servers/sam3/)
GraspGenX (NVlabs)        — cross-embodiment 6-DOF grasp proposals for the MAGPIE gripper
                            (servers/graspgenx/)
Open3D                    — point cloud build, denoise, PCA
DeliGrasp                 — grip force from estimated object physics
LeRobot                   — 10 Hz episode recorder for VLA training
Rerun                     — live + offline trajectory viewer
```

Physical constants (heights, offsets, sockets, data paths) come from `config/robot.yaml`.

---

## Pipeline stages

### 0. Setup: `context.prepare`
- Loads the saved camera calibration from `data/last_calibration.json` (clocking angle Rz,
  z-offset, lateral offset `_CAM_XY_OFFSET_M`), so no calibration cell is needed after the
  first session
- Fills in defaults for the settings a manual run does not set (for example
  `AUTO_PLACE_RANDOM = False`)

### 1. Detect: `detect.py`
- **Gemini** names the main graspable object from the wrist image (`ACTIVE`);
  `ACTIVE_OVERRIDE` (cell 2) wins if set
- **SAM3** turns the name into a pixel mask. If it misses, the arm moves 2 cm closer
  (`CLOSE_STEP_M`) and retries, up to 3 times (`MAX_DET_RETRIES`), then asks Gemini for a
  better description
- Depth validity check on the mask
- `TABLE_Z` is measured from a ring of depth around the object, so no clear-table step is
  needed; the detection crop is kept for the memory lookup

![Detection](../../data/grasp_log/20260629_143039_image_detect.jpg)

### 2. Estimate force: `estimate_force.py`
- Memory prior from `GraspMemory.get_prior`: the object's named Kalman state, or a DINOv2
  nearest-neighbour lookup for objects not in memory
- If memory is confident (n≥2 and force std < 0.6 N) DeliGrasp is skipped and the force
  parameters come from memory
- Otherwise **DeliGrasp** runs in a background thread: Gemini estimates mass, friction μ
  and stiffness k, which give `fi = clip(m·9.81/μ, 0.15, 16)` N and
  `fc = clip(k·0.008, 1, 16)` N. A spec lookup can override mass, μ and k; the force cap is
  then `clip(k·0.012, 1, 16)` N for soft objects (k < 400 N/m) or `clip(k·0.025, 1, 16)` N
  for stiff ones

### 3. Localise: `localise.py`
- Rough XY from the mask centroid's depth, in world frame
- Workspace guard: the pickup stops if the detection is more than 0.15 m from home
- Top-down scan above the object (second SAM3 call)
- The VLA episode starts recording here
- Centre over the object, merge the side and top-down scans, filter stray points

### 4. Choose the angle: `choose_angle.py`
PCA on the top layer of the point cloud gives the object's major and minor axes and the
width the gripper spans (`obj_w_mm`). A shape model in grasp memory adds past extents.

**GraspGenX** (conditioned on the MAGPIE gripper's swept volume) proposes 6-DOF grasps,
clustered into candidate angles. It runs in a **background thread started as soon as the
point cloud is built**, overlapping the PCA work on the main thread, and the stage joins it
(30 s timeout) before the arbiter.

The **Gemini arbiter** (`rank_grasp_angles_visual`) sees the PCA angle and up to two
GraspGenX clusters drawn on the live wrist image and picks one. With a single candidate it
only verifies and nudges it.

The **V1 angle contract** has the final word: the grasp angle must match the object's
flat-face orientation from `minAreaRect`. A safety net catches elongated objects. The
shape-gated check (box → minAreaRect, apple/lemon → polygon, banana → skeleton) runs on
roughly square masks and logs a `[ladder]` line; its method is saved with the episode, but
it never changes the angle.

The stage ends with the offsets: `grasp_off = clip(obj_height/2, 10 mm, 40 mm)`, the
fingertip-arc compensation, and the approach and grasp poses.

**VRAM: SAM3 and GraspGenX coexist** on the 8 GB card (measured: SAM3 ≈3.9 GB + GraspGenX
≈0.8 GB, peak ≈4.8 GB, ≈3 GB headroom). Cell 1 starts both and they stay warm for the whole
session, so SAM3 is available for the centring check below.

![PCA Plot](../../data/grasp_log/20260629_143039_pca_plot.jpg)

### 5. Grasp: `grasp.py`
- Starting force `cf_gp = clip(max(GP.initial_force, F_min·1.5), 0.5, force_cap)`, with
  `F_min = m·9.81 / (2μ)`; blended with memory when n≥2 (`_w = min(0.9, n/4)`); after 3
  grasps memory can raise the cap to `memory_mean·1.5`
- `slip_thresh = clip(F_min·0.9, 0.15, force_cap·0.9)`

```
open gripper
→ approach above the object (APPROACH_H) and rotate the wrist to the grasp angle
→ pre-descent check: SAM3 re-detects the object at the grasp angle and the target XY is
  re-localised in world frame (ignored if it disagrees with the top-down position by
  >80 mm). If the correction is too large to trust (>60 mm), auto_calibrate() runs live,
  then the object is re-localised. If that fails, the episode is flagged 'unreliable'
→ descend to grasp Z; snapshot snap_grasp
→ pre-position the gripper to max(10, obj_w_mm + 8) mm
→ up to 4 close attempts, 2.5 s each; force below slip_thresh → cf += 1.0 N (capped)
```

![Grasp](../../data/grasp_log/20260629_143039_image_grasp.jpg)

### 6. Lift: `lift.py`
- `lift_force = min(force_cap, cf + 0.5)` is set before the arm moves
- The slip guard runs during the rise with `force_step = clip(k/2000, 0.15, 1.0)` N
  (0.5 N without k); it re-clamps if the object slips
- Hold check at the top: force ≥ `slip_thresh·0.6` and aperture ≥ `obj_w_mm·0.4`

![Held](../../data/grasp_log/20260629_143039_image_held.jpg)

### 7. Wrap up: `wrap_up.py`
- The VLA episode ends at the lift
- Slip-guard re-clamp events give `true_force_label`, the force training target
- Grasp offset measurement
- Memory write-back: point cloud, outcome, and `gm.update` with `true_force_label`
- Result dict, then place-down: at `AUTO_PLACE_TARGET` (grid sequencer), else a random
  spot within `PLACE_HALF_M` (`AUTO_PLACE_RANDOM`), else back at the centre; lowered to
  grasp Z + 8 mm and released
- Summary print

### 8. Judge and reward gate (cell 9)
- **Judge** (`pipeline/judge.py`): Gemini at temperature 0 scores the grasp from 0 to 1
  using `snap_grasp`, `snap_held` and the PCA plot
- **Reward gate** (`recording/reward_gate.py`): the episode is committed to the LeRobot
  dataset only if the object is held, quality ≥ 0.6, the measured angle deviation from the
  flat face is ≤ 10°, the deformation check passes, and centring was not `unreliable`.
  Everything else goes to the attempts log, never the trainable set. Each episode is
  written to disk as soon as it is committed

---

## VLA data recording

From the localise stage until the lift, `VLARecorder` (`recording/vla_recorder.py`)
samples at 10 Hz:
- **State**: TCP pose (x, y, z, rx, ry, rz), gripper aperture (mm), grip force (N), wrist Fz (N)
- **Action**: commanded TCP pose + grip open/close
- **Image**: wrist camera RGB

---

## Calibration

### Camera clocking (Rz)
`auto_calibrate()` jogs the arm ±30 mm in world X and Y, measures the pixel shift of the
detected object, and finds the rotation angle that best predicts those shifts. Two-stage
search: coarse 4-quadrant, then fine ±45° at 1° resolution. The result is saved to
`data/last_calibration.json`. It also runs live from the grasp stage when the pre-descent
correction is too large (see above).

### Z-offset
Camera-to-TCP distance = 0.144 m (0.120 m nominal + 0.024 m measured mount offset;
`tcp_to_camera_z_measured_m` in `config/robot.yaml`).

### Lateral offset
`_CAM_XY_OFFSET_M` compensates for the colour lens not being centred in the camera
housing. It is loaded with the calibration; tune it by watching for a consistent grasp
miss direction.

---

## Running it

```
notebooks/v2_collect.ipynb
  Cells 1–7: startup (services, settings, ROS libraries, constants, client, go home)
  Cell 8:    full pickup  ← run this each grasp
  Cell 9:    judge + reward gate  ← run after each grasp
  Cell 10:   grid sequencer (many pickups, optional)
  Cell 12:   shutdown
```

Between grasps: reset the object, re-run cells 8 → 9. Full session steps:
[RUNNING.md](RUNNING.md).

---

## Dataset

| Field | Value |
|---|---|
| Format | LeRobot v3 (parquet + MP4 video) |
| repo_id | `magpie/v1` |
| Root | `~/magpie_control/data/lerobot_v2/` (`paths.lerobot_v2`) |
| Attempts log | `~/magpie_control/data/lerobot_v2_attempts.jsonl` |
| FPS | 10 Hz |
| State dim | 9 (x, y, z, rx, ry, rz, grip_mm, grip_force, wrist_fz) |
| Action dim | 7 (x, y, z, rx, ry, rz, grip_cmd) |

Visualise a recorded episode:
```bash
python -m lerobot.scripts.lerobot_dataset_viz \
  --repo-id magpie/v1 \
  --root ~/magpie_control/data/lerobot_v2 \
  --episode-index 0
```
