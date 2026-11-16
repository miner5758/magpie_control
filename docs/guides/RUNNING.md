# How to run

> Moved from the repository README (rollout step 3). Cell names such as `c01`, `c04`,
> `mem_manager` and `17ea9af9` refer to the original `magpie_demo.ipynb` walkthrough,
> not to the current `notebooks/v2_collect.ipynb`; this guide is updated when the
> notebook is split (rollout step 10).

## Prerequisites — check once per session

```bash
# Source ROS2 + workspace
source /opt/ros/humble/setup.bash
source ~/ws_ctrl/install/setup.bash

# Verify nodes are up
ros2 topic list | grep -E "gripper|ur5|camera|slip"
```

If any nodes are missing, re-run **cell c01** — it kills and restarts all processes including SAM3 and the slip guard.

---

## Step 1 — Seed grasp memory (once ever, or after clearing data/)

```bash
cd ~/magpie_control
python3 scripts/seed_ycb_priors.py
```

Seeds `force_priors.json` with physics-based initial estimates for 50 common objects. Uses `F_min * 1.5` safety margin from YCB masses + empirical friction coefficients. Safe to re-run — skips objects that already have n≥2 real grasps.

---

## Step 2 — Open the notebook

```bash
cd ~/magpie_control
jupyter notebook notebooks/magpie_demo.ipynb
```

**Required cells — run in order at the start of every session:**

| Cell | What it does | Must run? |
|---|---|---|
| `c01` | Kills old processes; launches ur5_node, gripper_node, realsense2, sam3_infer.py, slip_guard_node; initialises GraspMemory | **Yes** |
| `mem_manager` | Sets `ACTIVE_OVERRIDE`; prints all objects currently in memory with n, force mean, std | **Yes** |
| `c02` | Loads ROS2 Python libs into kernel namespace | **Yes** |
| `c03` | Sets `APPROACH_H`, `GRIPPER_LEN`, `TABLE_Z`, `HARD_FLOOR_Z`, `_TCP_TO_CAM`, `SAM3_SOCK` | **Yes** |
| `c04` | Creates `MagpieNode` Python client (wraps all ROS services) | **Yes** |
| `measure_table` | Drives arm to clear-table position, records `TABLE_Z` from median depth — **run before placing object** | **Yes, before object** |
| `c14` | Runs DeliGrasp manually + plots radar chart — useful for inspection/tuning | No — runs inline in 17ea9af9 |

**Switching objects mid-session:**
Set `ACTIVE_OVERRIDE = "object name"` in `mem_manager` and re-run it before `17ea9af9`. Set it back to `""` to resume auto-detection.

---

## Step 3 — Full grasp (main flow)

Run **17ea9af9** directly. Every sub-step runs automatically.

```
17ea9af9 — full pickup sequence
──────────────────────────────────────────────────────────────────────

1. SNAPSHOT + GEMINI DETECTION
   - node.spin(8) → get stable color + depth frame
   - Gemini 2.5 Flash: "What is the main graspable object? 2–4 words."
   - ACTIVE = first 4 words of response, lowercased
   - If ACTIVE_OVERRIDE is set in mem_manager, overrides Gemini result

2. SAM3 SEGMENTATION (with close-up retry)
   - Sends frame + ACTIVE query to SAM3 via Unix socket (/tmp/sam3.sock)
   - Returns bounding box, confidence score, binary mask
   - If no detection: moves arm 2cm closer, retries up to 3×
   - Saves detection crop (_det_crop) immediately — fp_color is overwritten later

3. ROUGH XY POSITION
   - Median depth at mask centroid → camera-frame 3D point → world frame
   - Used only to position arm above object for top-down scan
   - Also builds Scan 1 PCD from detection position (side view)

4. TOP-DOWN SCAN + POINT CLOUD MERGE
   - Arm moves directly above object at APPROACH_H + GRIPPER_LEN
   - Second SAM3 call from top-down → mask2
   - Builds Scan 2 PCD (top-down)
   - If both scans have ≥10 points: merge → denoise → pts_use  [merged]
   - If scan 2 blocked: use whichever scan has more points          [side-only]
   - Spatial crop: 12cm radius + Z bounds — removes table bleed-through

5. PCA → GRASP ANGLE
   - top_layer(pts_use): top 30% of points by Z (avoids table surface)
   - PCA of top layer → major/minor axes, centroid, extent_mm
   - obj_w_mm = minor axis length (gripper spans this)
   - Gemini smart_grasp_angle(): vision + geometry → strategy
       symmetric: grip at centroid along minor axis
       rotated:   grip at angle offset from minor axis
       custom:    Gemini specifies angle directly from image
   - PCA figure saved to bytes (_pca_plot_bytes) for quality assessment

6. FORCE PARAMETERS
   a. Fast path (skip DeliGrasp):
      - Triggers if n≥5 AND std<1.0N for this specific object
      - Synthesises GP from memory: initial_force = memory_mean,
        force_cap = clip(memory_mean * 2.5, memory_mean * 1.1, 16N)
      - Saves ~3–5s Gemini API call

   b. DeliGrasp inline (if c14 not run):
      - Sends frame + object name to Gemini with structured template
      - Extracts: mass_g, k (N/m), mu (friction coefficient)
      - Search-grounded override: second call with Google Search tool
        to retrieve real specs; overwrites mass/mu/k if found
      - k-based deformation cap:
            soft  (k < 400 N/m): force_cap = k × 0.012  [12mm crush limit]
            stiff (k ≥ 400 N/m): force_cap = k × 0.025  [25mm — structure holds]
        clipped to [1.0, 16.0] N

   c. Memory prior (always retrieved):
      - Named Kalman state first (exact object name match)
      - DINO RAG fallback for new objects: k=5 nearest by cosine similarity,
        min similarity 0.5, weighted-mean force. Returns n=0 so DeliGrasp
        is never skipped on a new object's first grasp.

   d. Blend (when n≥2):
      _w = min(0.9, n / 4.)          # 90% memory weight at n=4, stays there
      cf = clip(_w * memory + (1-_w) * DeliGrasp, 0.5, force_cap)
      if n≥3: force_cap = max(k-cap, memory_mean * 1.5)   # memory can raise cap

   e. Slip threshold:
      slip_thresh = clip(F_min * 0.9, 0.15, force_cap * 0.9)
      where F_min = mass_g/1000 * 9.81 / (2 * mu)

7. APPROACH + DESCEND
   - Open gripper fully
   - Move to approach pose (above object, correct rotation)
   - Descend to grasp_pose Z = p_obj[2] - grasp_off + GRIPPER_LEN
     where grasp_off = clip(obj_height / 2, 10mm, 40mm)
   - Snapshot at grasp position (snap_grasp) before closing

8. GRASP LOOP (up to 4 attempts)
   - Pre-position: node.set_pos(obj_w_mm + 8mm) before first attempt
     Parks gripper just above contact so AX-12 has short travel → better torque
   - Each attempt: clear_error → set_force(cf) → close_g()
   - Wait 2.5s for motor to settle, spin ROS 8×
   - Contact check: force ≥ slip_thresh → contact, else slip
   - On slip: cf += 1.0N (capped at force_cap), retry
   Note: "slip" in the loop means force below threshold, NOT physical sliding.
   The slip guard handles real slips during lift.

9. LIFT WITH SLIP GUARD
   - lift_force = min(force_cap, cf + 0.5)
   - set_force(lift_force) before moving — tightens grip before arm rises
   - force_step = clip(k / 2000, 0.15, 1.0) N — soft objects get smaller increments
   - slip_guard_enable(lift_force, slip_thresh, obj_u, obj_v, force_step)
   - Arm rises to ap_rot (approach height)
   - slip_guard_disable() + capture snap_held

10. SLIP GUARD EVENTS → TRUE FORCE LABEL (DAgger/HER)
    - Parses RECLAMP events from slip guard log
    - true_force_label = final force after all corrections
    - force_label_error = true_force_label - init_force_pred
    - This is the training target, not the initial prediction

11. HOLD CHECK
    - force_ok:    s_lift.force ≥ slip_thresh
    - aperture_ok: s_lift.position ≥ obj_w_mm * 0.4
    - held = force_ok AND aperture_ok

12. CONTROLLED PLACE-DOWN (if held)
    - Carry to home_pick (arm home height, same XY)
    - Lower to grasp_pose[2,3] + 8mm (just above pickup Z)
    - open_g() → wait 0.8s for object to settle
    - Rise back to home_pick

13. RESULT DICT
    Full state captured for VLA training — see VLA data format section.
    → vla_logger saves to JSONL + images
    → dg_summary patches with Gemini quality score
```

---

## Step 4 — After logging (run immediately after 17ea9af9)

```
vla_logger cell:
  - Writes result to data/grasp_log/grasps_YYYY-MM-DD.jsonl
  - Saves snap_grasp, snap_held, PCA plot as JPG files
  - Calls gm.update(ACTIVE, true_force_label, _det_crop) → Kalman update
  - grasp_quality written as null (placeholder)

dg_summary cell:
  - Sends snap_grasp + snap_held + _pca_plot_bytes to Gemini 2.5 Flash
  - Prompt asks for 0.0–1.0 quality score with strict calibration:
      1.0       = perfect grip, object undeformed, centred in fingers
      0.7–0.9   = good grip, minor misalignment, no deformation
      0.4–0.6   = marginal — visible deformation or poor contact
      0.0–0.3   = crushing, failed contact, or object clearly slipped
  - Patches last JSONL record: grasp_quality, grasp_quality_reason, grasp_quality_category
  - Prints full summary: force prediction vs truth, memory state, quality score
```

---

## Step 5 — After 4+ grasps of the same object

System blends heavily toward memory and eventually skips DeliGrasp:

```
Memory confident (n=5, std=0.28N) — skipping DeliGrasp
Blended force: 3.8N (memory 90% + GP 10%)
```

Blend weight = `min(0.9, n/4)`:
- n=1: 25% memory, 75% DeliGrasp
- n=2: 50% memory, 50% DeliGrasp
- n=4+: 90% memory, 10% DeliGrasp

At n≥5 with std<1N, DeliGrasp API call is skipped entirely.

---

## Teach mode (move arm by hand)

```bash
source /opt/ros/humble/setup.bash && source ~/ws_ctrl/install/setup.bash
ros2 service call /arm/teach_mode std_srvs/srv/Trigger
# move arm freely, then call again to disable
ros2 service call /arm/teach_mode std_srvs/srv/Trigger
```

Or from the notebook: `node.teach()` / `node.unteach()`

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

```bash
# Gripper stuck closed (AX-12 overload — torque shuts off after ~1–2s of overload)
ros2 service call /gripper/clear_error std_srvs/srv/Trigger
ros2 service call /gripper/open std_srvs/srv/Trigger

# UR5 RTDE connection dropped ("End of file" or NoneType errors)
# → re-run cell c01 in the notebook
# → on pendant: ensure external control program is running (play button)

# Slip guard manual control
ros2 service call /slip_guard/enable std_srvs/srv/Trigger
ros2 service call /slip_guard/disable std_srvs/srv/Trigger
ros2 topic echo /slip_guard/events
```

---

## VLM consistency test

```bash
# Capture live frame and test N=20 calls
python3 scripts/vlm_consistency.py --capture --n 20

# Or use a saved image
python3 scripts/vlm_consistency.py path/to/image.jpg --object "red cube" --n 20
```

Tests Gemini stability: runs N repeated calls for object detection, grasp strategy, and DeliGrasp parameters. Reports mean/std per field. Results saved to `tests/vlm_consistency_YYYY-MM-DD_HHMM.md`.

---

## Sensor poll rates

```bash
source /opt/ros/humble/setup.bash && source ~/ws_ctrl/install/setup.bash
python3 scripts/measure_poll_rates.py
```

Expected: arm ~500Hz, gripper 10Hz, camera 10Hz. Results saved to `tests/poll_rates.md`.
