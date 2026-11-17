"""run_pickup(): one full V2 pickup, the stages of former notebook cell 8 in order.

Rollout step 9. Each stage's code is the cell's, verbatim, and runs with the
notebook namespace as its globals (see pipeline/context.py), so state flows
between stages, and on to the judge (cell 9) and the grid sequencer, exactly as
it did inside the single cell. The `result` dict and every other value the cell
set end up in the namespace passed in.
"""
from magpie_control.pipeline import (
    choose_angle,
    context,
    detect,
    estimate_force,
    grasp,
    lift,
    localise,
    wrap_up,
)

STAGES = [
    context.prepare,       # setup: timer, calibration, pre-flight, speed-up, counters
    detect.run,            # 1-2: Gemini naming, SAM3, fallbacks, depth check, table height
    estimate_force.run,    # DeliGrasp in the background
    localise.run,          # 3-4: rough position, guard, recording start, centring, scans
    choose_angle.run,      # 5-8: PCA, GraspGenX, arbiter, angle contract, offsets
    grasp.run,             # 9: await DeliGrasp, approach, descend, squeeze
    lift.run,              # lift with slip guard, true force label, hold check
    wrap_up.run,           # episode end, offsets, memory, result dict, place, summary
]


def run_pickup(ns):
    """Run every pickup stage in order against the notebook namespace ``ns`` (pass globals())."""
    for stage in STAGES:
        stage(ns)
