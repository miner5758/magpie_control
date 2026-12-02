# How to run

How to run a collection session with `notebooks/v2_collect.ipynb`. The notebook is a thin
driver: each code cell calls `src/magpie_control/`, and one pickup is
`pipeline.run.run_pickup(globals())`. Physical settings (heights, offsets, sockets, data
paths) are in `config/robot.yaml`.

## Prerequisites (check once per session)

```bash
# Source ROS2 + workspace
source /opt/ros/humble/setup.bash
source ~/ws_ctrl/install/setup.bash

# Verify nodes are up
ros2 topic list | grep -E "gripper|ur5|camera|slip"
```

If any nodes are missing, re-run **cell 1**. It stops old processes and restarts all of
them, including SAM3, GraspGenX and the slip guard.

---

## Step 1: Seed grasp memory (once, or after clearing `data/`)

```bash
cd ~/magpie_control
python3 tools/data/seed_ycb_priors.py
```

Seeds `force_priors.json` with physics-based starting estimates for 50 common objects
(YCB masses and measured friction coefficients, with an `F_min * 1.5` safety margin).
Safe to re-run: it skips objects that already have n≥2 real grasps.

---

## Step 2: Open the notebook

```bash
cd ~/magpie_control
jupyter notebook notebooks/v2_collect.ipynb
```

Run cells 1 to 7 in order at the start of every session:

| Cell | What it does | Must run? |
|---|---|---|
| 1 | `pipeline.services.start_all()`: stops old processes; launches the UR5, gripper, F/T, camera and slip-guard nodes, the SAM3 and GraspGenX servers; creates `GraspMemory` (`gm`) | **Yes** |
| 2 | Settings: `ACTIVE_OVERRIDE`; prints every object in memory with n, force mean and std | **Yes** |
| 3 | Settings: `GRASP_METHOD` (`graspgenx` / `graspgen` / `pca`), `VLA_RERUN`, the method-comparison log `CMP_RESULTS` | **Yes** |
| 4 | `pipeline.services.load_ros_libraries()`, then `import rclpy` | **Yes** |
| 5 | Imports, and constants read from `config/robot.yaml` (`APPROACH_H`, `GRIPPER_LEN`, `HARD_FLOOR_Z`, `_TCP_TO_CAM`, the SAM3 socket, …) | **Yes** |
| 6 | Creates the ROS client `node = MagpieClient()` (`client.py`, wraps every ROS service) and waits for sensors | **Yes** |
| 7 | `pipeline.recover`: go home and reset the gripper. Run it any time things go wrong | **Yes** |
| 8 | **One full pickup**: `run_pickup(globals())` (Step 3 below) | Each pickup |
| 9 | Judge, then reward gate (Step 4 below) | After each pickup |
| 10 | Grid sequencer: many pickups over a position × angle grid (`pipeline/grid_sequencer.py`; edit `PROBE` and the other settings in that module) | Optional |
| 11 | Dataset audit before pushing to the cluster (`tools/data/audit_dataset.py`) | Optional |
| 12 | Shutdown: `pipeline.services.stop_all()` stops everything cell 1 started | End of session |

`TABLE_Z` no longer needs its own cell: the detect stage measures it from a ring of depth
around each object.

**Switching objects mid-session:** set `ACTIVE_OVERRIDE = "object name"` in cell 2 and
re-run it before cell 8. Set it back to `''` to go back to Gemini naming the object.

---

## Step 3: Full pickup (cell 8)

Run **cell 8**. `run_pickup` runs these stages in order, all against the notebook's
namespace (`pipeline/context.py`), so every value they set can be inspected in the
notebook afterwards:

```
context.prepare → detect → estimate_force → localise → choose_angle → grasp → lift → wrap_up
──────────────────────────────────────────────────────────────────────────────────────────

detect  (pipeline/detect.py)
   - Snapshot: stable colour + depth frame
   - Gemini names the main graspable object → ACTIVE (ACTIVE_OVERRIDE wins if set)
   - SAM3 segmentation over the Unix socket: box, score, mask
   - No detection: move 2 cm closer (CLOSE_STEP_M) and retry, up to 3× (MAX_DET_RETRIES),
     then ask for a better description
   - Depth validity check on the mask
   - TABLE_Z set automatically from a depth ring around the object
   - Detection crop (_det_crop) saved for memory lookup

estimate_force  (pipeline/estimate_force.py)
   - Memory prior: gm.get_prior(ACTIVE, _det_crop) — named Kalman state first,
     DINO RAG fallback for objects not in memory
   - Skip DeliGrasp when memory is confident: n≥2 AND force_std < 0.6 N; the grasp
     parameters then come from memory (force_cap = clip(mean·2.5, mean·1.1, 16) N)
   - Otherwise DeliGrasp runs in a background thread (Gemini descriptor):
       mass, μ, k  →  fi = clip(m·9.81/μ, 0.15, 16) N,  fc = clip(k·0.008, 1, 16) N
     A spec lookup can override mass / μ / k; then
       force_cap = clip(k·0.012 (k<400 N/m, soft) or k·0.025 (stiff), 1, 16) N

localise  (pipeline/localise.py)
   - Rough XY from the mask centroid's depth → world frame
   - Workspace guard: stop if the detection is more than 0.15 m from home
   - Top-down scan above the object; second SAM3 call
   - VLA episode recording starts
   - Centre over the object, merge the side and top-down scans, filter stray points

choose_angle  (pipeline/choose_angle.py)
   - PCA of the top layer → axes, centroid, obj_w_mm (gripper spans the minor axis)
   - Shape model, GraspGenX proposals (background thread), arbiter between methods
   - V1 angle contract (minAreaRect flat face); safety net for elongated objects
   - Shape-gated check (roughly square masks only) logs "[shape] ..."; the method is
     saved with the episode, but it never changes the angle
   - grasp_off = clip(obj_height/2, 10 mm, 40 mm); approach and grasp poses

grasp  (pipeline/grasp.py)
   - Starting force: cf_gp = clip(max(GP.initial_force, F_min·1.5), 0.5, force_cap)
   - Blend with memory when n≥2: _w = min(0.9, n/4)
       cf = clip(_w·memory + (1-_w)·cf_gp, 0.5, force_cap)
       n≥3: force_cap = max(force_cap, memory_mean·1.5)
   - slip_thresh = clip(F_min·0.9, 0.15, force_cap·0.9),  F_min = m·9.81 / (2μ)
   - Open, approach, descend; snapshot at the grasp pose (snap_grasp)
   - Pre-position gripper to max(10, obj_w_mm + 8) mm so the AX-12 has a short travel
   - Up to 4 close attempts, 2.5 s each; force < slip_thresh → cf += 1.0 N (capped), retry
     ("slip" here means force below threshold; the slip guard handles real slips in lift)

lift  (pipeline/grasp.py, lift())
   - lift_force = min(force_cap, cf + 0.5), set before the arm moves
   - force_step = clip(k/2000, 0.15, 1.0) N (0.5 N without k): soft objects get smaller steps
   - Slip guard on during the rise, off at the top; snapshot snap_held
   - Hold check: force ≥ slip_thresh·0.6 AND aperture ≥ obj_w_mm·0.4

wrap_up  (pipeline/wrap_up.py)
   - VLA episode ends at the lift
   - Slip-guard RECLAMP events → true_force_label (the training target)
   - Grasp offset measurement
   - Memory write-back: record_cloud, record_outcome, gm.update(ACTIVE, true_force_label, ...)
   - Result dict (full state for training; see VLA_DATA_FORMAT.md)
   - Place: AUTO_PLACE_TARGET (grid sequencer), else random within ±PLACE_HALF_M
     (AUTO_PLACE_RANDOM), else back at the centre; lower to grasp Z + 8 mm, open, rise
   - Summary print
```

---

## Step 4: Judge and reward gate (cell 9, right after cell 8)

```
judge  (pipeline/judge.py)
  - Sends snap_grasp, snap_held and the PCA plot to Gemini (temperature 0)
  - 0.0–1.0 quality score with strict calibration:
      1.0       = perfect grip, object undeformed, centred in fingers
      0.7–0.9   = good grip, minor misalignment, no deformation
      0.4–0.6   = marginal: visible deformation or poor contact
      0.0–0.3   = crushing, failed contact, or object clearly slipped
  - Patches the last record of today's data/grasp_log/grasps_YYYY-MM-DD.jsonl
    (known bug: nothing in V2 appends to that file any more, so this patches whatever
     line is last; see the comment in judge.py)

reward gate  (pipeline/reward_gate.py)
  - Commits the VLA episode to the trainable LeRobot dataset only if held AND
    quality ≥ 0.6 and the geometric checks pass (angle deviation ≤ 10°, deformation;
    a centring flag is also checked, but nothing sets it today); everything else goes
    to the attempts log only
  - Optional Rerun replay
```

---

## Step 5: After several grasps of the same object

The force blends towards memory and DeliGrasp is eventually skipped:

```
[FAST] Memory confident (n=3, std=0.28N) — skipping DeliGrasp
Blended force: 3.8N (memory 75% + GP 25%)
```

Blend weight = `min(0.9, n/4)`:
- n=2: 50% memory, 50% DeliGrasp
- n=3: 75% memory
- n=4+: 90% memory, 10% DeliGrasp

DeliGrasp is skipped as soon as n≥2 and the memory std is below 0.6 N.

---

## Teach mode (move arm by hand)

```bash
source /opt/ros/humble/setup.bash && source ~/ws_ctrl/install/setup.bash
ros2 service call /arm/teach_mode std_srvs/srv/Trigger
# move arm freely, then call again to disable
ros2 service call /arm/teach_mode std_srvs/srv/Trigger
```

From the notebook, `node.unteach()` turns teach mode off if it is on.

---

## Open gripper manually

```python
node.open_g()          # from notebook
```

```bash
ros2 service call /gripper/open std_srvs/srv/Trigger
```

---

## Emergency / recovery

Cell 7 (go home + gripper reset) is the first thing to try.

```bash
# Gripper stuck closed (AX-12 overload: torque shuts off after ~1–2 s of overload)
ros2 service call /gripper/clear_error std_srvs/srv/Trigger
ros2 service call /gripper/open std_srvs/srv/Trigger

# UR5 RTDE connection dropped ("End of file" or NoneType errors)
# → re-run cell 1 in the notebook
# → on pendant: ensure external control program is running (play button)

# Slip guard manual control
ros2 service call /slip_guard/enable std_srvs/srv/Trigger
ros2 service call /slip_guard/disable std_srvs/srv/Trigger
ros2 topic echo /slip_guard/events
```

---

## VLM consistency test

The old guide described `scripts/vlm_consistency.py` (N repeated Gemini calls, mean/std
per field). That script is not in the repository.

---

## Sensor poll rates

```bash
source /opt/ros/humble/setup.bash && source ~/ws_ctrl/install/setup.bash
python3 tools/diagnostics/measure_poll_rates.py
```

Expected: arm ~500Hz, gripper 10Hz, camera 10Hz. Results saved to `tests/poll_rates.md`.
