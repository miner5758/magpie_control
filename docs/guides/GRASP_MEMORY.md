# Grasp memory system

> Moved from the repository README (rollout step 3). Cell names such as `c01`, `c04`,
> `mem_manager` and `17ea9af9` refer to the original `magpie_demo.ipynb` walkthrough,
> not to the current `notebooks/v2_collect.ipynb`; this guide is updated when the
> notebook is split (rollout step 10).

## Storage

- `data/grasp_log/force_priors.json` — one Kalman state per object: `{x, P, n}`
  - `x` = force estimate (N)
  - `P` = uncertainty (N²)
  - `n` = number of real grasps
- `data/grasp_log/embeddings.npz` — DINOv2 ViT-S/14 embeddings + force labels + object names

## Kalman filter parameters

```
Q  = 0.25 N²   process noise  — force can vary between placements
R  = 0.50 N²   measurement noise — slip-guard + placement variability
P0 = 4.00 N²   initial uncertainty — wide prior on first real grasp
```

Update equations:
```
P_pred = P + Q
K      = P_pred / (P_pred + R)
x_new  = x + K * (true_force - x)
P_new  = (1 - K) * P_pred
n     += 1
```

## Query priority

1. **Named Kalman state** — exact object name match (lowercased). Always preferred for known objects.
2. **DINO RAG** — for truly new objects (no named prior): embed detection crop with DINOv2 ViT-S/14 (384-dim, L2-normalised), cosine similarity against all stored embeddings. Top-5 by similarity (min threshold 0.5), weighted-mean force. Returns `n=0` so DeliGrasp is never skipped on a new object.
3. **None** — returns `{force_mean: None, n: 0, source: 'none'}`

## Blend logic

```python
_w = min(0.9, n / 4.)                         # 0.25 at n=1 → 0.90 at n=4+
cf = clip(_w * memory_mean + (1-_w) * cf_gp, 0.5, force_cap)
if n >= 3:
    force_cap = max(force_cap, memory_mean * 1.5)  # real data overrides physics
```

## Skip DeliGrasp

Triggers when `n >= 5 AND std < 1.0N` for this specific object. Saves ~3–5s Gemini call. A minimal GP is synthesised from memory so force_cap is still computed.

## Training labels (DAgger / HER)

`true_force_label` = force reported by slip guard after all re-clamps during lift. This is the corrected label — what force was actually needed, not what was predicted. Use this as the VLA training target. `force_label_error_n = true_force_label - init_force_pred` measures prediction quality.
