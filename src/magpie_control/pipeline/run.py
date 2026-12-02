"""run_pickup(): one full pickup, every stage in order against the notebook namespace.

STAGES lists them: context.prepare, detect.run, estimate_force.run, localise.run,
choose_angle.run, grasp.run, grasp.lift, wrap_up.run. They share state through the
namespace (see pipeline/context.py), so the `result` dict and every other value they set
end up in the namespace passed in, for the judge, the reward gate and the grid sequencer.
"""
from magpie_control.pipeline import (
    choose_angle,
    context,
    detect,
    estimate_force,
    grasp,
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
    grasp.lift,            # lift with slip guard, true force label, hold check
    wrap_up.run,           # episode end, offsets, memory, result dict, place, summary
]


def run_pickup(ns):
    """Run every pickup stage in order against the notebook namespace ``ns`` (pass globals())."""
    for stage in STAGES:
        stage(ns)
