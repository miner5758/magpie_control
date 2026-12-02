"""Shape-gated grasp selector: picks a minAreaRect, polygon or skeleton grasp from the mask's shape.

Design: docs/plans/V2_AUTOGRASP_PLAN.md, C1/C2.

V1 used cv2.minAreaRect on the SAM3 mask. That won the live bake-off on the
cube (4.5 deg vs mask-PCA 11.5 / depth-PCA 12.7 / fixed-90 22.5) because a
cube IS a rotated rectangle. On non-box masks the model mismatch produces
silent ~70 deg errors (measured on a crescent, 2026-07-22), so V2 gates by
shape and routes:

    rectangularity = mask_area / minAreaRect_area
      high (>= 0.88)             -> minAreaRect        (boxes: measured best)
      elongated + not box        -> skeleton-perp      (banana: local tangent
                                                        at the THICKEST ridge
                                                        point, not global PCA)
      otherwise                  -> polygon-antipodal  (blobby: opposing
                                                        near-parallel edges)

Also fixes V1's centering bug for irregular objects (plan C2): V1 centered on
the MASK CENTROID, which for a strawberry includes the leaves. Every candidate here
returns the actual GRASP CENTER (pair midpoint / thickest ridge point / rect
center), which the expert should servo to instead of the centroid.

Angle convention (matches V1 usage): `axis_deg` is the object axis the fingers
should straddle, in image degrees [0, 180). The gripper yaw that places the
finger line PERPENDICULAR to that axis is `grasp_yaw_deg = (axis_deg + 90) % 180`.
Width is measured along the finger-close direction (perpendicular to axis).

Zero new dependencies: cv2 + numpy only (skeleton = distance-transform ridge).

plan() combines the selected grasp with per-object
force and width priors from GraspMemory into one GraspPlan; priors_from_memory() pulls
those priors from a live GraspMemory.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

RECT_GATE = 0.88          # >= this -> the mask really is a box; keep V1's winner
ELONG_GATE = 1.60         # aspect ratio >= this (and not a box) -> skeleton candidate
_PAR_COS = 0.94           # polygon candidate: |cos| between edges to count as parallel
_MIN_EDGE_PX = 8          # polygon candidate: ignore tiny edges


@dataclass
class ShapeGrasp:
    method: str                     # 'minAreaRect' | 'polygon' | 'skeleton'
    axis_deg: float                 # object axis in [0,180) — see module docstring
    grasp_yaw_deg: float            # (axis_deg + 90) % 180
    center_px: tuple[float, float]  # GRASP point (not the mask centroid)
    width_px: float                 # object extent along the finger-close direction
    rectangularity: float
    aspect: float
    # every candidate's raw answer, for bake-off logging / cross-checks:
    all_candidates: dict = field(default_factory=dict)

    def width_mm(self, mm_per_px: float) -> float:
        return self.width_px * mm_per_px


def _largest_contour(mask: np.ndarray):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        raise ValueError('grasp_shape_selector: empty mask')
    return max(cnts, key=cv2.contourArea)


def _candidate_min_area_rect(c):
    (cx, cy), (w, h), ang = cv2.minAreaRect(c)
    # normalize: axis_deg follows the LONG side
    axis = ang if w >= h else ang + 90.0
    return dict(axis_deg=axis % 180.0, center=(cx, cy),
                width_px=float(min(w, h)), long_px=float(max(w, h)))


def _candidate_polygon(c, dt, max_width_px=None):
    """Antipodal near-parallel edge pairs on the simplified polygon.

    Pairs are scored by parallelism x edge support x MASK THICKNESS at the
    pair midpoint (distance transform). The thickness term is what routes the
    grasp onto the object's BODY: without it the narrowest pair wins, which on
    a strawberry is the leaves (caught by test_strawberry_center 2026-07-22).
    Width feasibility is a constraint, never a reward.
    """
    poly = cv2.approxPolyDP(c, 0.01 * cv2.arcLength(c, True), True)[:, 0, :].astype(np.float64)
    n = len(poly)
    h, w_img = dt.shape
    best = None
    for i in range(n):
        e1 = poly[(i + 1) % n] - poly[i]
        l1 = np.linalg.norm(e1)
        if l1 < _MIN_EDGE_PX:
            continue
        for j in range(i + 1, n):
            e2 = poly[(j + 1) % n] - poly[j]
            l2 = np.linalg.norm(e2)
            if l2 < _MIN_EDGE_PX:
                continue
            cosang = abs(float(np.dot(e1, e2)) / (l1 * l2))
            if cosang < _PAR_COS:
                continue
            m1 = (poly[i] + poly[(i + 1) % n]) / 2.0
            m2 = (poly[j] + poly[(j + 1) % n]) / 2.0
            wpx = float(np.linalg.norm(m2 - m1))
            if wpx < 5 or (max_width_px is not None and wpx > max_width_px):
                continue
            mid = (m1 + m2) / 2.0
            mx, my = int(round(mid[0])), int(round(mid[1]))
            thick = float(dt[my, mx]) if (0 <= my < h and 0 <= mx < w_img) else 0.0
            if thick <= 0:                     # midpoint off the object: not a grasp
                continue
            score = cosang * min(l1, l2) * thick
            if best is None or score > best['score']:
                close_dir = m2 - m1                    # fingers close along this
                axis = (np.degrees(np.arctan2(close_dir[1], close_dir[0])) + 90.0) % 180.0
                best = dict(score=score, axis_deg=axis,
                            center=tuple(mid.tolist()), width_px=wpx)
    return best  # may be None (no parallel pair found)


def _candidate_skeleton(mask):
    """Grasp at the THICKEST ridge point, perpendicular to the LOCAL spine.

    Distance-transform ridge stands in for the medial axis (no skimage dep).
    Local (not global) tangent handles curved objects: a banana's global PCA
    axis is meaningless, its local spine direction is exactly right.
    """
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    peak = np.unravel_index(int(np.argmax(dt)), dt.shape)   # (y, x) thickest point
    ridge = np.argwhere(dt > 0.60 * dt.max()).astype(np.float64)
    # local neighborhood of the peak on the ridge
    d = np.linalg.norm(ridge - np.array(peak, np.float64), axis=1)
    local = ridge[d < max(6.0, 2.5 * dt[peak])]
    if len(local) < 5:
        local = ridge
    local = local - local.mean(0)
    _, _, vt = np.linalg.svd(local, full_matrices=False)
    spine = np.degrees(np.arctan2(vt[0, 0], vt[0, 1])) % 180.0   # (y,x) -> deg
    return dict(axis_deg=spine, center=(float(peak[1]), float(peak[0])),
                width_px=float(2.0 * dt[peak]))


def select_grasp(mask: np.ndarray, max_width_px: float | None = None) -> ShapeGrasp:
    """Run the gate, return the chosen candidate's proposal (all candidates logged)."""
    c = _largest_contour(mask)
    area = cv2.contourArea(c)
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    r_rect = _candidate_min_area_rect(c)
    rectangularity = float(area / max(r_rect['width_px'] * r_rect['long_px'], 1.0))
    aspect = float(r_rect['long_px'] / max(r_rect['width_px'], 1.0))

    r_poly = _candidate_polygon(c, dt, max_width_px)
    r_skel = _candidate_skeleton(mask)
    candidates = dict(minAreaRect=r_rect, polygon=r_poly, skeleton=r_skel)

    if rectangularity >= RECT_GATE:
        method, r = 'minAreaRect', r_rect
    elif aspect >= ELONG_GATE:
        method, r = 'skeleton', r_skel
    elif r_poly is not None:
        method, r = 'polygon', r_poly
    else:                                   # blobby but no parallel pair: skeleton
        method, r = 'skeleton', r_skel

    return ShapeGrasp(
        method=method,
        axis_deg=float(r['axis_deg']) % 180.0,
        grasp_yaw_deg=(float(r['axis_deg']) + 90.0) % 180.0,
        center_px=tuple(map(float, r['center'])),
        width_px=float(r['width_px']),
        rectangularity=rectangularity,
        aspect=aspect,
        all_candidates=candidates,
    )


# Fallbacks for a brand-new object with no prior. The SEED is deliberately LOW:
# DeliGrasp starts gentle (its adaptive_grasp init_force is 1.5N) and RAMPS UP
# only until the object stops slipping, so a low seed cannot crush produce — the
# gripper resolves force down to 0.15N and V1 learned holds as low as 0.5N. A
# high seed (the old 8N) would clamp a strawberry before DeliGrasp adapts.
_DEFAULT_FORCE_N = 1.5        # == DeliGrasp init_force; adaptive control ramps up
_DELICATE_FORCE_CAP_N = 12.0  # hard ceiling DeliGrasp may not exceed on delicate objs


@dataclass
class GraspPlan:
    # geometry (from the shape selector)
    method: str
    grasp_yaw_deg: float
    center_px: tuple[float, float]
    width_mm: float
    # force (from prior, DeliGrasp refines live)
    prepos_width_mm: float       # open to a bit wider than the object
    seed_force_n: float
    # gate params handed to the deformation check (D2) + physical verify (D1)
    expected_width_mm: float     # for deform_ratio
    aperture_band_mm: tuple[float, float]   # per-object seated band (D1)
    # bookkeeping / bake-off
    rectangularity: float
    have_prior: bool
    all_candidates: dict


def plan(mask,
         mm_per_px: float,
         *,
         object_name: str = 'object',
         force_prior_n: float | None = None,
         width_prior_mm: float | None = None,
         max_width_mm: float | None = None,
         prepos_margin_mm: float = 8.0,
         delicate: bool = True) -> GraspPlan:
    """Produce a full grasp plan from a SAM3 mask + optional priors.

    mask         : binary object (or PART) mask — same interface for
                   "strawberry" and "cup handle"
    mm_per_px    : depth-derived scale at the object
    force_prior_n / width_prior_mm : from GraspMemory, or None for a new object
    max_width_mm : gripper max aperture (feasibility clamp for the polygon candidate)
    """
    max_w_px = (max_width_mm / mm_per_px) if (max_width_mm and mm_per_px > 0) else None
    prop: ShapeGrasp = select_grasp(mask, max_width_px=max_w_px)
    perceived_w = prop.width_mm(mm_per_px)

    # expected width: trust the PRIOR once we have enough history (it's measured
    # from real seated grasps), else the perceived width from this frame.
    have_prior = width_prior_mm is not None and width_prior_mm > 1.0
    expected_w = float(width_prior_mm) if have_prior else perceived_w

    # force seed
    if force_prior_n is not None and force_prior_n > 0:
        seed_force = float(force_prior_n)
    else:
        seed_force = _DEFAULT_FORCE_N
    if delicate:
        seed_force = min(seed_force, _DELICATE_FORCE_CAP_N)

    # seated aperture band for the physical verify (D1): centered on expected
    # width, +/- a tolerance that scales with the object (wider objects, wider
    # band). Replaces V1's hardcoded cube-specific 20-40mm.
    tol = max(4.0, 0.20 * expected_w)
    band = (max(0.0, expected_w - tol), expected_w + tol)

    prepos = expected_w + prepos_margin_mm
    if max_width_mm:
        prepos = min(prepos, max_width_mm)

    return GraspPlan(
        method=prop.method,
        grasp_yaw_deg=prop.grasp_yaw_deg,
        center_px=prop.center_px,
        width_mm=round(perceived_w, 1),
        prepos_width_mm=round(prepos, 1),
        seed_force_n=round(seed_force, 2),
        expected_width_mm=round(expected_w, 1),
        aperture_band_mm=(round(band[0], 1), round(band[1], 1)),
        rectangularity=round(prop.rectangularity, 3),
        have_prior=have_prior,
        all_candidates=prop.all_candidates,
    )


def priors_from_memory(gm, object_name: str):
    """Adapter: pull (force_prior_n, width_prior_mm) from a live GraspMemory.

    Kept separate + defensive so the planner stays testable and a memory miss
    just yields (None, None) -> the plan falls back to perception + safe seeds.
    """
    force = width = None
    try:
        p = gm.get_prior(object_name)
        if isinstance(p, dict):
            force = p.get('x')
        elif p is not None:
            force = float(p)
    except Exception:
        pass
    try:
        shapes = gm._load_shapes() if hasattr(gm, '_load_shapes') else {}
        s = shapes.get(object_name) or shapes.get(object_name.lower())
        if isinstance(s, dict):
            # shape model stores a minor axis (grasp-width) in mm if present
            width = s.get('width_mm') or s.get('minor_mm') or s.get('minor')
    except Exception:
        pass
    return force, width
