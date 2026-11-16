# Architecture and history

> Moved from the repository README (rollout step 3). Cell names such as `c01`, `c04`,
> `mem_manager` and `17ea9af9` refer to the original `magpie_demo.ipynb` walkthrough,
> not to the current `notebooks/v2_collect.ipynb`; this guide is updated when the
> notebook is split (rollout step 10).

Grasp pose planning runs both **PCA** (point-cloud principal axes) and **GraspGenX** (NVlabs cross-embodiment 6-DOF grasp model) in parallel, with a deterministic **flat-face angle contract** having the final word (see below). See [docs/pickup_pipeline.md](pickup_pipeline.md) for the pickup pipeline internals, including the GraspGenX/SAM3 VRAM coexistence design. The diagram and cell names below describe the original `magpie_demo.ipynb` walkthrough.

## 🍓 AutoGrasp V2 — any object, delicately (current work, branch `v2-dev`)

V1 grasped one rigid red cube to a 97% policy. **V2 generalizes collection to arbitrary
objects — banana, strawberry, apple, cup — picked *delicately* and *consistently*, with
placement recorded for later.** No hardware change: delicacy is software on the existing
rubber-tipped AX-12 gripper (DeliGrasp adaptive force, min 0.15 N). V1 is frozen and
recoverable at tag `v1-pipeline` ([docs/V1_FREEZE.md](../reports/V1_FREEZE.md)).

- **Plan + full-pipeline reconsideration:** [docs/V2_AUTOGRASP_PLAN.md](../plans/V2_AUTOGRASP_PLAN.md)
  (every stage, chosen/rejected/why)
- **Collection notebook (object-agnostic):** [notebooks/v2_collect.ipynb](../../notebooks/v2_collect.ipynb)
  — set `OBJECT_NAME`, run the no-motion perception dry-run, collect
- **Modules** (`src/magpie_control/v2/`, 30 unit tests + a 60-check offline self-test):
  shape-gated grasp **ladder** (routes minAreaRect / polygon / skeleton *by shape*),
  **planner** (fuses ladder + GraspMemory priors), **state_builder** (records real
  `wrist_fz` — a V1 all-zero bug), **deformation_check** + **weight_estimate** (don't crush,
  don't drop), **episode_meta** (phase labels + task strings).
- **Offline gate:** `python3 tools/diagnostics/v2_selftest.py` → exercises the whole decision pipeline
  on six object shapes with no robot.

Status: decision layer built + offline-verified against live SAM3; robot cells reuse V1's
hardware-proven grasp cell with the object name swapped and the ladder injected.

## Policy training pipeline (V0 → V1, July 2026)

The scripted pipeline above doubles as a **MimicGen-style data generator** for training
end-to-end policies. The full loop — collect on the arm → train on NSF ACCESS → deploy →
measure → improve the data — closed in July 2026:

```
DEFINE support → CONTRACT consistency → COVER (grid) → GATE+AUDIT → train → MAP (heat-map) → FILL
```
*(the 6-step method: [docs/DATA_STANDARD.md](DATA_STANDARD.md) · **the complete
end-to-end record — every stage, option explored, and failure→fix:
[docs/FULL_PIPELINE.md](FULL_PIPELINE.md)**)*

| Stage | Notebook / doc |
|---|---|
| **V0 collection** (random scatter, 60 eps) | [notebooks/v0_collect.ipynb](notebooks/v0_collect.ipynb) |
| **V1 collection** (5×5 grid × 7 angles, aperture-mm actions, angle contract, ~225 eps) | [notebooks/v1_collect.ipynb](notebooks/v1_collect.ipynb) |
| **Training on NSF ACCESS (DeltaAI)** | step-by-step tutorial: [docs/NSF_TUTORIAL.md](DELTAAI_TRAINING.md) · terse runbook: [docs/NSF_TRAINING.md](DELTAAI_TRAINING.md) · slides: [docs/NSF_ACCESS_SLIDES.md](../../archive/talks/NSF_ACCESS_SLIDES.md) |
| **Deployment** — 10 Hz closed-loop ACT with safety envelope | [notebooks/v0_test.ipynb](notebooks/v0_test.ipynb) |
| **Results & analysis** | [docs/V1_EVAL_REPORT.md](../reports/V1_EVAL_REPORT.md) (97/100) · [docs/OFFLINE_TEST_REPORT.md](../reports/2026-07-13_OFFLINE_TEST_REPORT.md) · [docs/V0_ANALYSIS.md](../reports/V0_ANALYSIS.md) · research: [docs/V1_data_research.md](../reports/V1_data_research.md) |
| **Decisions & paper** | [docs/DECISION_LEDGER.md](../plans/DECISION_LEDGER.md) (every gate + scoreboard) · [docs/WORKSHOP_PAPER_DRAFT.md](../../archive/paper/WORKSHOP_PAPER_DRAFT.md) · [docs/V1_1_PLAN.md](../reports/V1_1_PLAN.md) · [docs/EXECUTION_PLAN.md](../../deleted/EXECUTION_PLAN.md) |

**V0 result:** 60 episodes → ACT (51.6M) trained in 62 min on one GH200 (~1 GPU-hour) →
**autonomous picks on the real arm the same day** (visual reach, self-rotation, grasp, lift).
Offline replay error 1.9 mm — the model was never the bottleneck; the data was.

**What V0's data got wrong (and V1 fixes)** — full post-mortem in
[docs/V0_ANALYSIS.md](../reports/V0_ANALYSIS.md):

![angle collapse](../figures/v0/fig1_angle_collapse.png)

*71% of V0 grasps executed at ~90° despite uniformly random block angles → the deployed
policy froze on rotated blocks (imitation averages conflicting modes). V1 enforces a
deterministic flat-face angle contract and gates on measured deviation.*

![support vs grid](../figures/v0/fig2_support_vs_grid.png)

*Policy competence stopped at the edge of the data support (interpolation-only
generalization). V1 replaces random scatter with systematic grid coverage — and evaluates
on the same grid, producing a per-cell success heat-map.*

## Architecture overview

```
┌──────────────────────────────────────────────────────────────────────┐
│  magpie_demo.ipynb  (primary interface)                              │
│                                                                      │
│  c01         Launch nodes + GraspMemory                              │
│  mem_manager ACTIVE_OVERRIDE + per-object memory management          │
│  c02         Import ROS shared libs into kernel                      │
│  c03         Constants (APPROACH_H, GRIPPER_LEN, TABLE_Z, _TCP_TO_CAM …)│
│  c04         MagpieNode ROS client (arm + gripper + slip guard)      │
│  measure_table  Measure TABLE_Z on clear table (before placing obj)  │
│  c14         [optional] DeliGrasp manual run + radar chart           │
│  17ea9af9    Full pickup — DeliGrasp inline, slip guard, place-down  │
│  vla_logger  Save result + true_force_label + quality placeholder    │
│  dg_summary  Post-grasp Gemini quality score (0–1) + JSONL patch     │
└──────────────────────────────────────────────────────────────────────┘
         │                    │                    │
    ROS2 nodes          scripts/               data/
  ur5_node             slip_guard_node.py     grasp_log/
  gripper_node         grasp_memory.py          force_priors.json
  realsense2           pointcloud_utils.py      embeddings.npz
  sam3_infer.py        seed_ycb_priors.py        grasps_YYYY-MM-DD.jsonl
  slip_guard_node.py   measure_poll_rates.py     *_image_detect.jpg
                       vlm_consistency.py        *_image_grasp.jpg
                                                 *_image_held.jpg
                                                 *_pca_plot.jpg
```

### Key scripts

| Script | Purpose |
|---|---|
| `magpie_control.nodes.slip_guard_node` | ROS2 node — depth-primary slip detection at 10Hz; re-clamps grip if object drops >1mm during lift |
| `magpie_control.grasping.grasp_memory` | Persistent force priors: named Kalman filter per object + DINOv2 RAG for new objects |
| `magpie_control.perception.pointcloud_utils` | Depth→world point cloud, dual-scan merge, spatial crop, PCA grasp angle, multi-candidate Gemini arbiter (`rank_grasp_angles_visual`) |
| `magpie_control.perception.grasp_detectors.graspgenx_zmq` | ZMQ client for the GraspGenX server (cross-embodiment 6-DOF grasp poses, MAGPIE gripper conditioning) |
| `servers/graspgenx/run_graspgenx_server.sh` | Launches the GraspGenX ZMQ server (`:5557`); preloaded at notebook startup, coexists with SAM3 in VRAM all session |
| `tools/data/seed_ycb_priors.py` | Pre-populate force priors from YCB dataset (50 objects) — so first grasp isn't cold |
| `tools/diagnostics/measure_poll_rates.py` | Measure actual ROS publish rates for all sensors |
| `vlm_consistency.py` | Test Gemini detection/DeliGrasp stability across N repeated calls |

## AX-12 gripper behaviour

The MAGPIE gripper uses Dynamixel AX-12A servo motors with a 4-bar linkage.

- **Overload shutdown:** if torque exceeds limit for ~1–2s (e.g., gripping too tight or object wedged), the AX-12 shuts off torque. Recovery: `node.clear_err()` re-enables the motor at current position, then `node.set_force()` + `node.close_g()`.
- **Low force at wide apertures:** the linkage geometry means the motor produces less grip force when the fingers are far apart. Pre-positioning to `obj_w_mm + 8mm` before `close_g()` gives the motor a short travel and better mechanical advantage at contact.
- **Force units:** `set_force(N)` sets max motor torque in Newtons of grip force (calibrated). `gripper/state.force` is the current grip force in N.
