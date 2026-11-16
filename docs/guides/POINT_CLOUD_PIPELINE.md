# Point cloud pipeline

> Moved from the repository README (rollout step 3). Cell names such as `c01`, `c04`,
> `mem_manager` and `17ea9af9` refer to the original `magpie_demo.ipynb` walkthrough,
> not to the current `notebooks/v2_collect.ipynb`; this guide is updated when the
> notebook is split (rollout step 10).

```
depth image + SAM3 mask
        │
        ├─ Scan 1: detection position (side view)
        │   build_segmented_pcd() → raw PCD in world frame
        │   denoise_pcd() → pts_cln1
        │
        ├─ Scan 2: top-down position (arm directly above object)
        │   second SAM3 call from new viewpoint → mask2
        │   build_segmented_pcd() → raw PCD
        │   denoise_pcd() → pts_cln2
        │   check_view_quality() → fill ratio, point count, ok flag
        │
        ├─ Merge strategy:
        │   both scans OK + ≥10pts each → vstack → denoise → [merged]
        │   only scan 2 OK             →                      [top-down]
        │   scan 2 blocked             → larger of scans      [side-only]
        │
        ├─ top_layer(): top 30% by Z — avoids table surface in PCA
        │
        └─ analyse_pcd(): PCA of top layer
               centroid, major axis, minor axis, extent_m
               │
               └─ smart_grasp_angle(): PCA → angle + Gemini strategy override
                     Returns: angle_deg, strategy, reason
```

`obj_w_mm = pca['extent_m'][1] * 1000` — minor axis is gripper span.

`grasp_off = clip(obj_height / 2, 10mm, 40mm)` — finger centre at object equator.

**Important:** run `measure_table` on an empty scene to capture `TABLE_Z`. This is used to compute `obj_height_est = max(p_obj[2] - TABLE_Z, 10mm)`. Re-estimating from a scene with the object present is unreliable.
