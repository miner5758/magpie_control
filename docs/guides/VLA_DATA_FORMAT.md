# VLA data format

> Moved from the repository README (rollout step 3).

Each row in `data/grasp_log/grasps_YYYY-MM-DD.jsonl`:

> In V2 nothing appends rows to this file any more (the old `vla_logger` notebook cell did);
> the training data is the LeRobot dataset written by `recording/vla_recorder.py`. The judge
> (`pipeline/judge.py`) still patches the last row of today's file; see the known-bug comment
> there.

```json
{
  "object":              "measuring tape",
  "held":                true,
  "grasp_log": [
    {"attempt": 1, "ap": 27.8, "force": 7.09, "cmd_force": 14.4, "status": "contact"},
    {"attempt": 2, "ap": 28.1, "force": 7.71, "cmd_force": 14.4, "status": "contact"}
  ],
  "final_force":         8.10,
  "final_aperture":      27.6,
  "slip_thresh":         6.48,
  "lift_force_cmd":      14.9,
  "obj_pos_world":       [-0.186, -0.621, 0.074],
  "grasp_angle_deg":     12.3,
  "grasp_strategy":      "symmetric",
  "obj_width_mm":        27.8,
  "gp_mass_g":           250.0,
  "gp_mu":               0.5,
  "gp_k":                1200.0,
  "sg_fires":            0,
  "sg_events":           [],
  "true_force_label":    8.1,
  "init_force_pred":     14.4,
  "force_label_error_n": -6.3,
  "image_detect_path":   "data/grasp_log/20260609_143201_image_detect.jpg",
  "image_grasp_path":    "data/grasp_log/20260609_143201_image_grasp.jpg",
  "image_held_path":     "data/grasp_log/20260609_143201_image_held.jpg",
  "pca_plot_path":       "data/grasp_log/20260609_143201_pca_plot.jpg",
  "tcp_grasp":           [[...], [...], [...], [...]],
  "grasp_quality":       0.85,
  "grasp_quality_reason":"Firm grip, object centred, no visible deformation",
  "grasp_quality_category": "good",
  "timestamp":           "2026-06-09T14:32:05.123"
}
```

**Key fields:**

| Field | Description |
|---|---|
| `true_force_label` | Force after all slip-guard corrections — use as training target |
| `init_force_pred` | Initial DeliGrasp/memory prediction before grasp |
| `force_label_error_n` | `true - pred` (positive = underestimated, negative = overestimated) |
| `sg_fires` | Number of slip-guard re-clamps during lift |
| `grasp_quality` | Gemini visual quality score 0–1 (written by the judge, `pipeline/judge.py`; see the note above) |
| `grasp_strategy` | `symmetric`, `rotated`, or `custom` |
| `image_grasp_path` | Camera image right before gripper closes (pre-contact) |
| `image_held_path` | Camera image post-lift (shows actual grip quality) |
| `pca_plot_path` | PCA overlay figure (major/minor axes on point cloud) |
