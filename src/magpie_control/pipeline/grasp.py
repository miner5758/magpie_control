"""Pickup grasp: await the DeliGrasp force result, approach, centring checks, re-localise at the grasp angle, descend, squeeze.

Also the lift stage, lift(): lift with the slip guard armed and parse its corrections into
training labels (formerly pipeline/lift.py).

Moved verbatim from notebook cell 8 in rollout step 9. The code runs with
the notebook's namespace as its globals (see pipeline/context.py); the names it
assigns are declared `global` so they land in that namespace, exactly as when this
was part of the cell.
"""
from magpie_control.pipeline.context import run_in_namespace


def run(ns):
    """Pickup grasp: await the DeliGrasp force result, approach, centring checks, re-localise at the grasp angle, descend, squeeze: run against the notebook namespace ``ns`` (the notebook passes globals())."""
    run_in_namespace(_run_stage, ns)


def _run_stage():
    global F_min, GP, _, _Kc, _Pg, _centering_flag, _corr_mm, _ctr_err, _cxg, _cyg
    global _deform_m, _dmag, _dmg, _dx, _dy, _fxg, _fyg, _gmask, _gpts, _gwg, _gxy
    global _have_ref, _k, _kk, _mem_confident, _msim, _msim_str, _nx, _ny, _pcg, _pm
    global _pre_col, _pre_dep, _pre_mask, _prepos_mm, _prior, _rdx, _rdy, _rre, _ug
    global _vdg, _vg, _w, _xs_p, _ys_p, attempt, cf, cf_gp, force_cap, grasp_log
    global grip_refresh, s, slip_thresh, snap_close, snap_grasp, status
    # ── 9. Execute ────────────────────────────────────────────────────────────────
    # This section is a general execution primitive — no task-specific policy.
    # Force parameters come from GP (c14 / DeliGrasp). The operator or a future
    # VLA policy decides whether to re-run with different parameters.

    # ── Await DeliGrasp result (fired at detection time, ran in background) ──────
    if _dg_thread is not None:
        _dg_thread.join(timeout=20.)
        if _dg_thread.is_alive():
            print('  [DeliGrasp] timed out after 20s — using memory prior only')
        elif _dg_result.get('search_warn'):
            print(f'  [search grounding failed: {_dg_result["search_warn"]}]')
    GP = _dg_result.get('GP')
    if GP and not _skip_deligrasp:
        print(f'  DeliGrasp: mass={GP.get("mass_g")}g  k={GP.get("k")}N/m  '
              f'mu={GP.get("mu")}  F0={GP.get("initial_force",0):.2f}N  '
              f'cap={GP.get("force_cap",16):.2f}N')

    # Retrieve force prior from memory (DINO RAG → string → none)
    _prior = gm.get_prior(ACTIVE, _det_crop) if 'gm' in globals() else {'force_mean': None, 'n': 0, 'source': 'none'}
    if _prior.get('mismatch'):
        print(f'  ⚠ "{ACTIVE}" has a stored prior, but this object looks DIFFERENT '
              f'(visual match {_prior.get("match_sim") or 0:.2f}) — treating as a NEW '
              f'item: gripping cautiously, no memory shortcut.')
    elif _prior['force_mean'] is not None:
        _msim = _prior.get('match_sim')
        _msim_str = f'  visual match {_msim:.2f}' if _msim is not None else ''
        print(f'  Memory prior: {_prior["force_mean"]:.1f}N ± {_prior["force_std"]:.2f}N '
              f'(n={_prior["n"]} grasps, source={_prior["source"]}){_msim_str}')

    if 'GP' in globals() and GP and GP.get('mass_g') and GP.get('mu'):
        F_min       = (GP['mass_g'] / 1000. * 9.81) / (2. * max(GP['mu'], 1e-6))
        force_cap   = float(GP.get('force_cap', 16.))
        if GP.get('k'):
            _k = float(GP['k'])
            # Soft (k<400): 12mm crush limit. Stiff (k≥400): 25mm — structure handles it.
            _deform_m = 0.012 if _k < 400 else 0.025
            force_cap = float(np.clip(_k * _deform_m, 1.0, 16.))
        cf_gp       = float(np.clip(max(GP['initial_force'], F_min * 1.5), 0.5, force_cap))
        # Blend: weight memory heavier as n grows (trust prior more after 5+ grasps)
        if _prior['force_mean'] is not None and _prior['n'] >= 2:
            _w = min(0.9, _prior['n'] / 4.)   # 90% memory weight at n=4; GP is sanity-check only
            # Memory can raise force_cap — after ≥3 real grasps it's more reliable than k formula
            if _prior['n'] >= 3:
                force_cap = max(force_cap, _prior['force_mean'] * 1.5)
            cf = float(np.clip(_w * _prior['force_mean'] + (1 - _w) * cf_gp, 0.5, force_cap))
            print(f'  Blended force: {cf:.1f}N (memory {_w:.0%} + GP {1-_w:.0%})')
        else:
            cf = cf_gp
        slip_thresh = float(np.clip(F_min * 0.9, 0.15, force_cap * 0.9))
    else:
        F_min = 0.
        if _skip_deligrasp and _prior.get('force_mean'):
            # Fast path: GP was intentionally bypassed — use memory force
            cf         = float(_prior['force_mean'])
            force_cap  = float(np.clip(cf * 2.5, cf * 1.1, 16.))
            slip_thresh = float(np.clip(cf * 0.5, 0.15, force_cap * 0.9))
        elif _prior.get('force_mean'):
            # No GP and no skip flag — best we have is the memory prior
            print('  [!] GP missing — run c14 first. Using memory prior.')
            cf         = float(_prior['force_mean'])
            force_cap  = 8.   # no GP, no memory — conservative cap for unknown object
            slip_thresh = float(np.clip(cf * 0.5, 0.15, force_cap * 0.9))
        else:
            print('  [!!!] No GP and no memory — fallback cf=8N.')
            cf = 4.; force_cap = 8.; slip_thresh = 0.5

    print(f'\nGrasp params: force={cf:.1f}N  cap={force_cap:.1f}N  thresh={slip_thresh:.2f}N')

    # ── VLA episode already started at the first manipulation move (the reach), above ──

    _tick('deligrasp wait + force + poses')
    # ── V1 RECOVERY EPISODES: inject a small deliberate offset into the approach; the
    # re-localise below then CORRECTS it — recording correction behavior the policy can
    # imitate (RaC/IntervenGen). Set by the sequencer on ~15% of episodes.
    if 'RECOVERY_OFFSET_M' in globals() and RECOVERY_OFFSET_M:
        _rdx, _rdy = float(RECOVERY_OFFSET_M[0]), float(RECOVERY_OFFSET_M[1])
        for _pm in (ap, ap_rot, grasp_pose):
            _pm[0, 3] += _rdx; _pm[1, 3] += _rdy
        print(f'  [recovery] injected ({_rdx*1000:+.0f},{_rdy*1000:+.0f})mm approach offset — re-localise will correct it')
    # ── Approach ──────────────────────────────────────────────────────────────────
    vla_rec.set_action(ap, grip=104.)
    node.clear_err(); node.open_g(); time.sleep(0.5)
    print('Approach...')
    node.move(ap,       spd=0.08); time.sleep(0.4); node.spin(4)
    vla_rec.set_action(ap_rot, grip=104.)
    node.move(ap_rot,   spd=0.05); time.sleep(0.4); node.spin(4)

    _tick('approach + rotate moves')
    # ── Pre-descent centering check ──────────────────────────────────────────────
    # Re-detect the object after wrist rotation. If its centroid drifted off image
    # centre, re-localise in world frame from THIS view and CORRECT grasp_pose's XY
    # before descending — previously this only printed a warning and still
    # descended on the old (possibly off-centre) XY, so the gripper closed lopsided.
    # _centering_flag is read by the reward gate ('unreliable' fails the episode), but
    # this stage only ever sets it to 'ok'. There is no live recalibration here:
    # auto_calibrate() is a hand-run tool (tools/calibration/auto_calibrate.py).
    # ── Re-localise the object AT the grasp angle, then descend ──────────────
    # THE FIX for left/right drift: the object used to be localised at the SCAN wrist angle,
    # but the grasp happens at the GRASP angle. The camera is bolted OFF the rotation axis,
    # so its localisation error is frozen at the angle it measured — it does NOT rotate with
    # the grasp, while the finger offset DOES. One offset then only cancels at a single angle,
    # so the grasp drifts by an angle- (hence position-) dependent amount. Re-measuring the
    # object HERE, at the grasp angle, makes the camera error co-rotate with the finger offset
    # → one constant offset lands centred at EVERY angle, everywhere on the table.
    # This is a WORLD-frame re-localise (node.tcp @ _TCP_TO_CAM), which ACCOUNTS for the camera
    # swing — NOT the old pixel-space "centering" that mistook the swing for drift and missed.
    # Guarded: if it disagrees with the top-down position by >80mm it is a bad detection/depth,
    # so keep the top-down target.
    _centering_flag = 'ok'
    try:
        node.spin(4)
        _pre_col = node.color.copy(); _pre_dep = node.depth.copy()
        _, _, _pre_mask = sam3_query(_pre_col, ACTIVE)
        if _pre_mask is not None and _pre_mask.any():
            _ys_p, _xs_p = np.where(_pre_mask)
            _kk = node.caminfo.k; _fxg, _fyg, _cxg, _cyg = _kk[0], _kk[4], _kk[2], _kk[5]
            _vdg = _pre_dep[_pre_mask].astype(float); _vdg = _vdg[_vdg > 0]
            if len(_vdg) >= 30:
                _dmg = float(np.median(_vdg)) / 1000.
                _ug, _vg = float(_xs_p.mean()), float(_ys_p.mean())
                _pcg = np.array([(_ug - _cxg) * _dmg / _fxg, (_vg - _cyg) * _dmg / _fyg, _dmg])
                _Pg = (node.tcp @ _TCP_TO_CAM @ np.array([*_pcg, 1.]))[:3]
                # DELTA, not absolute: how far the SAME feature (mask centroid) shifts between the
                # scan-angle view (_xy_mask, from line ~718) and this grasp-angle view. That shift is
                # purely the camera-error rotation (R_grasp-R_scan)*dt. Apply it to the TUNED PCA-
                # centroid target (p_obj) so we keep the "perfect" PCA localisation and add ONLY the
                # rotation correction. Using the raw mask centroid here instead injects the known
                # mask-vs-PCA ~4mm bias (that was the small downward off-centre).
                _have_ref = ('_xy_mask' in globals())
                _dx = float(_Pg[0] - _xy_mask[0]) if _have_ref else 0.0
                _dy = float(_Pg[1] - _xy_mask[1]) if _have_ref else 0.0
                _dmag = float(np.hypot(_dx, _dy))
                if _have_ref and _dmag < 0.080:
                    _nx = float(p_obj[0]) + _dx; _ny = float(p_obj[1]) + _dy
                    if 'GRIPPER_OFFSET_TCP_M' in globals():
                        _gwg = R_grasp[:3, :3] @ np.array([GRIPPER_OFFSET_TCP_M[0], GRIPPER_OFFSET_TCP_M[1], 0.])
                        _nx -= float(_gwg[0]); _ny -= float(_gwg[1])
                    ap_rot[0, 3] = _nx; ap_rot[1, 3] = _ny
                    grasp_pose[0, 3] = _nx; grasp_pose[1, 3] = _ny
                    node.move(ap_rot, spd=0.05); time.sleep(0.3); node.spin(3)   # translate above corrected XY, then descend straight down
                    print(f'  grasp-angle correction: camera swing {_dmag*1000:.0f}mm -> target ({_nx:+.3f},{_ny:+.3f})')
                elif _dmag >= 0.080:
                    print(f'  grasp-angle swing {_dmag*1000:.0f}mm (>80) — bad detection, keeping top-down target')
                else:
                    print('  grasp-angle correction: no scan-angle reference — keeping top-down target')
            else:
                print('  grasp-angle re-localise: depth too sparse — keeping top-down target')
        else:
            print('  grasp-angle re-localise: object not re-detected — keeping top-down target')
    except Exception as _ctr_err:
        print(f'  grasp-angle re-localise skipped ({_ctr_err})')

    print('Descend...')
    vla_rec.set_action(grasp_pose, grip=104.)
    node.move(grasp_pose, spd=0.05); time.sleep(0.5); node.spin(4)

    # Snapshot at grasp position — what the gripper camera sees right before closing
    node.spin(4)
    snap_grasp = node.color.copy()

    # ── Post-descent centering re-check (right before closing) ───────────────────
    # The approach-height check (10cm up) can pass, yet the descent still lands the
    # fingers off-centre (residual calib/kinematics) — then the first finger to touch
    # SHOVES the object (visible as the object moving on close). Re-verify at grasp
    # height with the depth-robust mask centroid; if off, lift, correct XY, re-descend,
    # then close. Lifting first avoids dragging the open fingers across the object.
    # DIAGNOSTIC ONLY (no arm move): 2 weeks ago there was no recentre and grasps landed
    # centred, so we don't move the grasp off the PCA centroid here. Just report how far the
    # grasp-height re-detection sits from the target, so we can SEE residual drift.
    _Kc = node.caminfo.k
    try:
        _, _, _gmask = sam3_query(snap_grasp, ACTIVE)
        if _gmask is not None and _gmask.any():
            _gpts, _ = build_segmented_pcd(_gmask, node.depth.copy(), _Kc, node.tcp, _TCP_TO_CAM)
            if len(_gpts) >= 30:
                _gxy = _obb_centre(_gpts[:, :2])
                _corr_mm = float(np.hypot(_gxy[0]-grasp_pose[0,3], _gxy[1]-grasp_pose[1,3])) * 1000.
                print(f'  [recentre] grasp-height check: {_corr_mm:.0f}mm from PCA target (diagnostic, not moving)')
    except Exception as _rre:
        print(f'  [recentre] check skipped: {_rre}')

    _tick('descend + recentre')
    # ── Grasp ─────────────────────────────────────────────────────────────────────
    # clear_err → set_force → close_g each attempt.
    # +1N per slip is a mechanical characteristic (AX-12 needs authority to seat),
    # not a policy decision. 4 attempts max.
    def grip_refresh(force_n):
        node.clear_err()
        node.set_force(force_n)
        node.close_g()

    # Pre-position gripper just above expected contact — less travel = more AX-12 force
    _prepos_mm = max(10., obj_w_mm + 8.)
    vla_rec.set_action(grasp_pose, grip=float(_prepos_mm))   # V1: pre-position IS an action now
    node.set_force(cf); node.set_pos(_prepos_mm); time.sleep(0.5)

    grasp_log = []
    vla_rec.set_action(grasp_pose, grip=20.)  # V1: close = commanded aperture 20mm (squeeze)
    _mem_confident = _prior.get('n', 0) >= 3  # memory has enough data to trust directly
    for attempt in range(4):
        grip_refresh(cf)
        time.sleep(2.5)
        for _ in range(8): rclpy.spin_once(node, timeout_sec=0.15)
        s = node.gs
        if s is None: break
        status = 'contact' if s.force >= slip_thresh else 'slip'
        print(f'  attempt {attempt+1}: ap={s.position:.1f}mm  F={s.force:.3f}N  → {status}')
        grasp_log.append({'attempt': attempt+1, 'ap': s.position,
                          'force': s.force, 'cmd_force': cf, 'status': status})
        if status == 'contact': break
        cf = min(force_cap, cf + 1.0)

    # Snapshot the instant the gripper has closed on the object (pre-lift) — key evidence
    # for the judge: are the fingers symmetric on the object, or shoved to one side?
    node.spin(3)
    snap_close = node.color.copy() if node.color is not None else None

    _tick('grasp close loop')


def lift(ns):
    """Pickup lift: lift with the slip guard armed, parse its corrections into training labels: run against the notebook namespace ``ns`` (the notebook passes globals())."""
    run_in_namespace(_lift_stage, ns)


def _lift_stage():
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
