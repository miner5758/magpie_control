"""Physical checks on a grasp: the object's weight from the wrist F/T, and whether it was squished.

- assess_weight() (formerly weight_estimate.assess): weight from the wrist Fz drop at lift,
  the grip force that weight needs, and whether it exceeds a delicate force cap;
  weight_from_fz() and reconcile_force() are its helpers.
- assess_deformation() (formerly deformation_check.assess): a 0..1 gentleness score from
  how far the fingers closed past the object's width and from excess force; the reward
  gate uses it beside the Gemini judge.
"""
from __future__ import annotations

from dataclasses import dataclass

G = 9.81
_DEFAULT_MU = 0.4          # BARE AX-12 fingers on produce (conservative fallback).
                          # DeliGrasp/LLM infers per-object friction live; this is
                          # only the anti-slip sanity floor when no estimate exists.
_SAFETY = 1.5             # grip-force margin over the slip threshold


@dataclass
class WeightEstimate:
    weight_n: float           # object weight in newtons (>=0)
    mass_g: float             # grams, for readability
    grip_force_min_n: float   # to not slip under its own weight
    conflict: bool            # needed force exceeds the delicate cap
    note: str


def weight_from_fz(fz_baseline: float, fz_holding: float) -> float:
    """Object weight (N) from empty vs holding wrist-z force.

    Sign convention: downward load is NEGATIVE (episode_schema keeps it raw), so
    holding is more negative than baseline and weight = baseline - holding.
    Clipped at 0 (noise / mis-measure never yields a negative weight)."""
    return max(0.0, float(fz_baseline) - float(fz_holding))


def assess_weight(fz_baseline: float,
           fz_holding: float,
           *,
           mu: float = _DEFAULT_MU,
           delicate_force_cap_n: float | None = None) -> WeightEstimate:
    w = weight_from_fz(fz_baseline, fz_holding)
    grip_min = (w / (2.0 * mu)) * _SAFETY if mu > 1e-6 else float('inf')
    conflict = (delicate_force_cap_n is not None and grip_min > delicate_force_cap_n)
    if conflict:
        note = (f'needs {grip_min:.1f}N to hold {w/G*1000:.0f}g but delicate cap '
                f'is {delicate_force_cap_n:.1f}N — heavy+delicate, flag')
    elif w < 1e-3:
        note = 'no measurable weight (not lifted clear, or FT not live)'
    else:
        note = f'{w/G*1000:.0f}g -> >= {grip_min:.1f}N to hold'
    return WeightEstimate(
        weight_n=round(w, 3),
        mass_g=round(w / G * 1000.0, 1),
        grip_force_min_n=round(grip_min, 2),
        conflict=conflict,
        note=note,
    )


def reconcile_force(seed_force_n: float,
                    weight: WeightEstimate,
                    delicate_force_cap_n: float) -> tuple[float, bool]:
    """Combine the delicate seed with the anti-slip minimum.

    Returns (force_to_use, ok). The grip must be at least enough to hold the
    weight; if that exceeds the delicate cap, we clamp to the cap and report
    ok=False so the loop knows this object is at the edge of what is safe (the
    grasp may slip — better a logged slip than a crush)."""
    need = weight.grip_force_min_n
    force = max(seed_force_n, min(need, delicate_force_cap_n))
    ok = need <= delicate_force_cap_n
    return round(force, 2), ok


@dataclass
class DeformResult:
    gentleness: float          # 0..1, higher is gentler
    deform_ratio: float        # fraction of expected width the fingers overran
    force_overrun: float       # applied/target force ratio - 1, clipped >=0
    ok: bool
    reason: str


def assess_deformation(expected_width_mm: float,
           seated_aperture_mm: float,
           applied_force_n: float | None = None,
           target_force_n: float | None = None,
           max_deform_ratio: float = 0.25,
           max_force_overrun: float = 0.75,
           min_gentleness: float = 0.6) -> DeformResult:
    """Grade how gently an object was grasped.

    expected_width_mm : object width from perception/prior (finger-close axis)
    seated_aperture_mm: gripper aperture once seated on the object
    applied/target_force_n : optional DeliGrasp forces for the force signal

    A NEGATIVE-or-tiny expected width is treated as unknown -> geometric term
    is skipped (falls back to force-only, or passes if neither is available,
    so a missing measurement never fabricates a squish).
    """
    reasons = []

    # --- geometric term ---
    if expected_width_mm and expected_width_mm > 1.0:
        deform_ratio = max(0.0, (expected_width_mm - seated_aperture_mm) / expected_width_mm)
    else:
        deform_ratio = 0.0
        reasons.append('no-width')
    geo_gentle = 1.0 - min(1.0, deform_ratio / max_deform_ratio) if max_deform_ratio > 0 else 1.0

    # --- force term ---
    if applied_force_n is not None and target_force_n and target_force_n > 1e-6:
        force_overrun = max(0.0, applied_force_n / target_force_n - 1.0)
        force_gentle = 1.0 - min(1.0, force_overrun / max_force_overrun) if max_force_overrun > 0 else 1.0
    else:
        force_overrun = 0.0
        force_gentle = 1.0
        reasons.append('no-force')

    # combined gentleness = the WORSE of the two signals (a squish on either
    # axis is a squish); missing signals default to 1.0 so they don't dominate.
    gentleness = min(geo_gentle, force_gentle)
    ok = gentleness >= min_gentleness
    if not ok:
        if geo_gentle <= force_gentle:
            reasons.append(f'over-closed {deform_ratio*100:.0f}% past width')
        else:
            reasons.append(f'over-forced {force_overrun*100:.0f}% past target')
    return DeformResult(
        gentleness=round(gentleness, 3),
        deform_ratio=round(deform_ratio, 3),
        force_overrun=round(force_overrun, 3),
        ok=ok,
        reason=('ok' if ok else '; '.join(r for r in reasons if not r.startswith('no-'))
                or 'insufficient-signal'),
    )
