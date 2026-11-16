# Slip guard

> Moved from the repository README (rollout step 3). Cell names such as `c01`, `c04`,
> `mem_manager` and `17ea9af9` refer to the original `magpie_demo.ipynb` walkthrough,
> not to the current `notebooks/v2_collect.ipynb`; this guide is updated when the
> notebook is split (rollout step 10).

## Operation

Depth-primary slip detection running on the wrist/palm RealSense D405 at 10Hz during the lift phase only (never during approach/descend).

- **Reference depth** locked on the first camera frame after `enable` — object pixel location `(obj_u, obj_v)` passed from notebook so depth is sampled at the correct spot, not image centre.
- **Depth channel (primary):** if `current_depth - ref_depth > 1.0mm` → re-clamp
- **Force channel (secondary):** if `force < slip_thresh * 0.6` → re-clamp
- **Re-clamp:** `clear_error → set_force(target + force_step) → close_g` (async, non-blocking)
- **Reference shift:** after each depth re-clamp, reference is shifted forward to avoid cascading triggers on accumulated slip

## Parameters

```
SLIP_DEPTH_MM        = 1.0mm   depth increase that triggers re-clamp
FORCE_SLIP_RATIO     = 0.6     force below thresh * this → re-clamp (backup)
FORCE_STEP_N         = 1.0N    default re-clamp increment (overridden per object)
MIN_RECLAMP_INTERVAL = 0.3s    minimum gap between re-clamps (avoids thrashing)
DEPTH_SAMPLE_RADIUS  = 25px    radius around object pixel for depth sampling
```

`force_step` is set per object via the config topic: `clip(k / 2000, 0.15, 1.0)` N — soft objects (low k) get smaller increments to avoid overcorrecting.

## Config topic

`/slip_guard/config` — `Float32MultiArray` with 5 elements:
```
[force_n, slip_thresh, obj_u, obj_v, force_step]
```
Published by `node.slip_guard_enable(...)` in c04 before the arm rises.
