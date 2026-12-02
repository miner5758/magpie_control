"""Pickup lift: lift with the slip guard armed, parse its corrections into training labels.

Moved verbatim from notebook cell 8 in rollout step 9. The code runs with
the notebook's namespace as its globals (see pipeline/context.py); the names it
assigns are declared `global` so they land in that namespace, exactly as when this
was part of the cell.
"""
from magpie_control.pipeline.context import run_in_namespace


def run(ns):
    """Pickup lift: lift with the slip guard armed, parse its corrections into training labels: run against the notebook namespace ``ns`` (the notebook passes globals())."""
    run_in_namespace(_run_stage, ns)


def _run_stage():
    global _, _force_step, _gp_k, _init_pred, _m, _re, _sg_reclamps, aperture_ok
    global force_label_error, force_ok, held, lift_force, s_lift, sg_fires, snap_held
    global true_force_label
    # ── Lift ──────────────────────────────────────────────────────────────────────
    # Slip guard watches depth at object pixel during lift.
    # Re-clamps autonomously if object drops >1mm relative to camera.
    lift_force = min(force_cap, cf + 0.5)
    # AX-12 torque cuts out after ~1-2s of holding and drops the object mid-lift. REFRESH the
    # servo torque right before lifting (clear_err re-enables torque but resets the force limit
    # to 2N, so re-assert set_force AFTER it), then lift INCREMENTALLY, re-gripping each step so
    # the servo never sits overloaded long enough to trip.
    node.clear_err()                    # re-enable AX-12 torque (decays while positioning)
    node.set_force(lift_force)          # clear_err reset force to 2N — re-assert the real grip
    time.sleep(0.15)
    # Scale reclamp step with stiffness: soft objects (low k) get smaller increments
    _gp_k = float(GP['k']) if 'GP' in globals() and GP and GP.get('k') else None
    _force_step = float(np.clip(_gp_k / 2000., 0.15, 1.0)) if _gp_k else 0.5
    node.slip_guard_enable(lift_force, slip_thresh, obj_u=int(u), obj_v=int(v), force_step=_force_step)
    print('Lifting...')
    vla_rec.set_action(ap_rot, grip=20.)      # V1: hold at 20mm through the lift
    # Smooth single lift (torque was already refreshed via clear_err + set_force just above).
    node.move(ap_rot, spd=0.05); time.sleep(0.5); node.spin(8)
    s_lift = node.gs
    node.slip_guard_disable()
    for _ in range(5): rclpy.spin_once(node, timeout_sec=0.1)
    snap_held = node.color.copy() if node.color is not None else None

    _tick('lift')
    # ── Parse slip guard corrections (DAgger-style training labels) ──────────
    import re as _re
    _sg_reclamps = [e for e in getattr(node, '_sg_events', []) if 'RECLAMP' in e]
    sg_fires = len(_sg_reclamps)
    true_force_label = lift_force  # default: no correction needed
    if sg_fires:
        _m = _re.search(r'force now ([\d.]+)N', _sg_reclamps[-1])
        if _m:
            true_force_label = float(_m.group(1))
    _init_pred = GP.get('initial_force', cf) if 'GP' in globals() and GP else cf
    force_label_error = true_force_label - _init_pred
    if sg_fires:
        print(f'  Slip guard fired {sg_fires}x — true force label: {true_force_label:.1f}N '
              f'(predicted {_init_pred:.1f}N, error {force_label_error:+.1f}N)')

    # Held force floor = 0.6*slip_thresh, NOT the full threshold: the grip SETTLES at ~slip_thresh
    # (both ~cf*0.5), so requiring the full value flips a perfectly-held grasp to DROPPED by a hair
    # (7.9N vs 8.0N). Aperture is the real discriminator (held ~26mm vs a drop's near-closed read).
    force_ok    = s_lift is not None and s_lift.force >= slip_thresh * 0.6
    aperture_ok = s_lift is not None and s_lift.position >= obj_w_mm * 0.4
    held        = force_ok and aperture_ok
