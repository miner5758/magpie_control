"""Pickup wrap-up: gripper-offset measurement, memory write-back, result dict, place-down, summary, timing.

Moved verbatim from notebook cell 8 in rollout step 9. The code runs with
the notebook's namespace as its globals (see pipeline/context.py); the names it
assigns are declared `global` so they land in that namespace, exactly as when this
was part of the cell.
"""
from magpie_control.pipeline.context import run_in_namespace


def run(ns):
    """Pickup wrap-up: gripper-offset measurement, memory write-back, result dict, place-down, summary, timing: run against the notebook namespace ``ns`` (the notebook passes globals())."""
    run_in_namespace(_run_stage, ns)


def _run_stage():
    global GRIPPER_OFFSET_TCP_M, _, _CLAMP, _a, _carry, _cc, _ce, _cf, _clean, _cpp
    global _cur, _dcc, _hc, _hd, _hd_mm, _herr, _herr_mm, _hm, _hmeas, _hmed, _hpts
    global _jcc, _lbl, _meas, _nx, _ny, _off_local, _pcc, _place, _place_tgt, _rang
    global _resid, _rx, _ry, _seg, _tang, _tdx, _tdy, _vla_frames, atts, axes, cols
    global fig, last, result
    # ── V1: EPISODE ENDS HERE — task = reach → grasp → lift, verified. Everything below
    # (offset measurement, memory, carry/place) is unrecorded reset & bookkeeping. This
    # removes the carry-tail phase ambiguity that caused V0's post-grasp dithering.
    if AUTO_RECORD:
        _vla_frames = vla_rec.end_episode()
        print(f'  [VLA] episode ended at lift: {_vla_frames} frames (commit decided by reward gate)')

    # ── Gripper-offset auto-measurement (from the HELD block, in mm from depth) ──
    # Once clamped, the (symmetric) block sits at the gripper's mechanical centre, so
    # (camera-measured block XY) − (TCP XY) is the finger offset in WORLD frame at THIS
    # grasp's orientation. Rotate it into the TCP-LOCAL frame (a fixed, orientation-
    # independent constant) → GRIPPER_OFFSET_TCP_M. This is measured precisely from depth,
    # not eyeballed from a screenshot, and it converges in one grasp (block-minus-TCP is
    # the true offset regardless of the correction already applied). Always measured as a
    # diagnostic; committed + saved only when CALIB_MODE=True so a normal run can't be
    # thrown off by one bad grab.
    if held:
        try:
            node.spin(4)
            _hc, _hd = node.color.copy(), node.depth.copy()
            _, _, _hm = sam3_query(_hc, ACTIVE)
            if _hm is not None and _hm.any():
                _hpts, _ = build_segmented_pcd(_hm, _hd, node.caminfo.k, node.tcp, _TCP_TO_CAM)
                if len(_hpts) > 20:   # drop stray points so the held-block centroid is clean
                    _hmed = np.median(_hpts[:, :2], axis=0)
                    _hd_mm = np.hypot(_hpts[:,0]-_hmed[0], _hpts[:,1]-_hmed[1]) * 1000.
                    _hpts = _hpts[_hd_mm <= 60.]
                if len(_hpts) > 20:
                    _hmeas = np.median(_hpts[:, :2], axis=0)
                    _herr  = _hmeas - node.tcp[:2, 3]                     # finger offset, WORLD frame
                    _herr_mm = float(np.hypot(*_herr)) * 1000.
                    _off_local = node.tcp[:3, :3].T @ np.array([_herr[0], _herr[1], 0.])  # -> TCP-local
                    _meas = (float(_off_local[0]), float(_off_local[1]))
                    _cur = GRIPPER_OFFSET_TCP_M if 'GRIPPER_OFFSET_TCP_M' in globals() else (0., 0.)
                    _resid = float(np.hypot(_meas[0]-_cur[0], _meas[1]-_cur[1])) * 1000.
                    # Self-calibrate — but only COMMIT the offset update if the grasp was
                    # actually clean (block centred between the fingers). A near-miss puts the
                    # block off in the jaws, corrupting this measurement — so we STASH the
                    # candidate here and let cell 8 commit it only after the quality judge
                    # confirms the grip was well-centred (issue != centering, good score).
                    # SMALL, STABLE nudge — each grasp gets a bit closer, never a big swing.
                    # Depth gives the true finger offset (block-minus-TCP); take a SMALL step
                    # toward it and HARD-CLAMP the total so it can NEVER diverge (the aggressive
                    # version blew up to +54mm — this cannot). Skip clearly bad grips.
                    _clean = (_herr_mm < 60. and s_lift is not None
                              and s_lift.position > obj_w_mm * 0.6)
                    # V1 CONSISTENCY CONTRACT: the finger offset is a MECHANICAL CONSTANT and is
                    # FROZEN during collection — the self-cal has drifted it away from the known-
                    # good value three times (latest: -15.2mm -> -4.9mm on 07-08 = off-centre
                    # grasps). Measurement still PRINTS as a diagnostic; it never writes.
                    if _clean and False:   # V1: gripcal writes DISABLED
                        _a = 0.2                              # small gentle step
                        _CLAMP = 0.030                        # 30mm hard limit — can't run away
                        _nx = _a*_meas[0] + (1-_a)*_cur[0]
                        _ny = _a*_meas[1] + (1-_a)*_cur[1]
                        GRIPPER_OFFSET_TCP_M = (max(-_CLAMP, min(_CLAMP, _nx)),
                                                max(-_CLAMP, min(_CLAMP, _ny)))
                        try:
                            import json as _jcc, pathlib as _pcc, datetime as _dcc
                            _cpp = _pcc.Path(robot_config.value('paths.last_calibration')).expanduser()  # ~/magpie_control/data/last_calibration.json
                            _cc = _jcc.load(open(_cpp)) if _cpp.exists() else {}
                            _cc['gripper_offset_tcp_m'] = [GRIPPER_OFFSET_TCP_M[0], GRIPPER_OFFSET_TCP_M[1]]
                            _cc['saved_at'] = _dcc.datetime.now().isoformat()
                            _jcc.dump(_cc, open(_cpp, 'w'), indent=2)
                        except Exception: pass
                        print(f'  [gripcal] finger offset {_herr_mm:.1f}mm -> small step, offset now '
                              f'({GRIPPER_OFFSET_TCP_M[0]*1000:+.1f},{GRIPPER_OFFSET_TCP_M[1]*1000:+.1f})mm '
                              + ('✓ close' if _resid < 4. else '(bit closer)'))
                    else:
                        print(f'  [gripcal] offset {_herr_mm:.1f}mm but grip not clean '
                              f'(ap {s_lift.position:.0f} vs {obj_w_mm:.0f}mm) -> NOT updated')
        except Exception as _ce:
            print(f'  [gripcal] measurement skipped: {_ce}')

    # Stage 1 of the per-object 3D model: hoard this grasp's object cloud (world frame)
    # so the offline fitter has multi-orientation views to fuse later. Data only.
    if 'gm' in globals() and len(pts_use) > 40:
        _cf = gm.record_cloud(ACTIVE, pts_use, held=held, angle_deg=ang)
        if _cf: print(f'  [model] saved cloud #{gm.count_clouds(ACTIVE)} for "{ACTIVE}" '
                      f'({len(pts_use)} pts) → fitter dataset')
    # ── Memory write-back — THIS is what makes the system learn across episodes ──
    # Without these, force priors (DeliGrasp skip), angle memory (arbiter skip) and
    # embeddings (novelty guard) never build — n stays 0 forever.
    if 'gm' in globals():
        # angle outcome ALWAYS (so it learns which orientations fail too); quality is
        # patched in cell 8 once the reward score is known.
        gm.record_outcome(ACTIVE, angle_deg=ang, strategy=strategy, held=held,
                          quality=None, pca_angle=_ang_pca)
        # force prior + embedding ONLY on a held grasp (a drop's force is too low to learn).
        if held:
            gm.update(ACTIVE, float(true_force_label), image_crop=_det_crop)
            print(f'  [memory] force prior updated → n={gm.get_prior(ACTIVE)["n"]} '
                  f'@ {true_force_label:.1f}N; angle outcome + embedding stored')
        else:
            print('  [memory] drop — angle outcome stored, force prior NOT updated')
        # keep a reference image of the object in its record (pull-able later)
        if '_det_crop' in globals() and _det_crop is not None and _det_crop.size:
            gm.record_image(ACTIVE, _det_crop, held=held)
    print(f'Post-lift: F={s_lift.force:.3f}N  ap={s_lift.position:.1f}mm  → {"HOLDING" if held else "DROPPED"}')

    # ── Result dict ───────────────────────────────────────────────────────────────
    # Captures full state for VLA training data collection.
    # Policy decisions (retry? different angle? more force?) are made outside this cell.
    result = {
        'object':          ACTIVE,
        'held':            held,
        'centering_flag':  _centering_flag if '_centering_flag' in globals() else 'ok',
        'grasp_log':       grasp_log,
        'final_force':     s_lift.force    if s_lift else 0.,
        'final_aperture':  s_lift.position if s_lift else 0.,
        'slip_thresh':     slip_thresh,
        'lift_force_cmd':  lift_force,
        'obj_pos_world':   p_obj.tolist(),
        'grasp_angle_deg': float(ang),
        'grasp_strategy':  strategy,
        'obj_width_mm':    float(obj_w_mm),
        'angle_dev_flat':  _angle_dev_flat,   # measured deviation from the flat face (deg)
        'symmetric':           bool(_sym) if '_sym' in globals() else None,
        'angle_hist_n':        _adv['n_at_proposed']      if _adv else 0,
        'angle_hist_success':  _adv['success_at_proposed'] if _adv else 0,
        'angle_overridden':    bool(_adv['overridden'])   if _adv else False,
        'orientation_reason':  _adv['reason']             if _adv else 'no memory',
        'image_grasp_check':   _grasp_vis if '_grasp_vis' in globals() else None,
        'grasp_check_verdict': _grasp_verdict if '_grasp_verdict' in globals() else 'none',
        'grasp_check_reason':  _grasp_check_reason if '_grasp_check_reason' in globals() else '',
        'pca_angle':            _ang_pca if '_ang_pca' in globals() else None,
        'graspgenx_angle':      _ang_ggx if '_ang_ggx' in globals() else None,
        'angle_arbiter_choice': _ang_arb_choice if '_ang_arb_choice' in globals() else None,
        'angle_correction_deg': float(ang - _ang_pca) if '_ang_pca' in globals() else 0.,
        'angle_corr_confident': bool(_acorr['confident']) if _acorr else False,
        'image_detect':    fp_color,       # RGB image at detection position
        'image_close':     snap_close,     # RGB image the instant the gripper closed (pre-lift)
        'image_grasp':     snap_grasp,     # RGB image at grasp position (pre-close)
        'image_held':      snap_held,      # RGB image post-lift (shows actual grip)
        'depth_detect':    fp_depth,       # uint16 depth at detection
        'tcp_grasp':       grasp_pose.tolist(),
        'gp_mass_g':       GP.get('mass_g') if 'GP' in globals() and GP else None,
        'gp_mu':           GP.get('mu')     if 'GP' in globals() and GP else None,
        'gp_k':            GP.get('k')      if 'GP' in globals() and GP else None,
        # DAgger / HER training labels
        'sg_fires':            sg_fires,
        'sg_events':           getattr(node, '_sg_events', []).copy(),
        'true_force_label':    true_force_label,
        'force_label_error_n': force_label_error,
        'init_force_pred':     _init_pred,
    }

    result['grasp_method'] = _GMETHOD if '_GMETHOD' in globals() else 'pca'
    if 'CMP_RESULTS' in globals():
        CMP_RESULTS.append(dict(method=result['grasp_method'], held=bool(held),
            final_force=round(float(result['final_force']), 2),
            angle_deg=round(float(ang), 1),
            aperture_mm=round(float(result['final_aperture']), 1),
            sg_fires=result.get('sg_fires', 0)))
        print(f"  [compare] logged {result['grasp_method']}: held={held}  ({len(CMP_RESULTS)} runs)")

    # ALWAYS place the object down — never open the gripper at full height. The force/aperture
    # sensors can read LOW even on a grip that physically held and LIFTED the block (weak AX-12
    # force reading), and the old `else` branch then opened up high and THREW the block. Carry to
    # home, lower to just above the table, release there. If the gripper is genuinely empty this
    # is harmless (opens an empty gripper near the table).
    # If AUTO_PLACE_RANDOM (scatter pass): place at a RANDOM (x,y)+angle in the 6x6cm box centred
    # on the gripper; else place at CENTRE. Approach = above target -> rotate to place angle ->
    # lower -> release (same as the grasp, so no singularity).
    # V1 GRID SEQUENCER: AUTO_PLACE_TARGET = (dx_m, dy_m, angle_deg) relative to home —
    # the place leg of THIS episode sets up the NEXT episode's grid cell (jitter pre-applied
    # by the sequencer). Falls back to random scatter / centre for manual runs.
    if 'AUTO_PLACE_TARGET' in globals() and AUTO_PLACE_TARGET:
        _tdx, _tdy, _tang = AUTO_PLACE_TARGET
        _place_tgt = home_pick.copy()
        _place_tgt[:3, :3] = grasp_rotation_matrix(float(_tang))
        _place_tgt[0, 3] = float(home_pick[0, 3] + _tdx)
        _place_tgt[1, 3] = float(home_pick[1, 3] + _tdy)
        print(f'  [grid] placing at cell offset ({_tdx*1000:+.0f},{_tdy*1000:+.0f})mm @ {_tang:.0f}° (next episode setup)')
    elif AUTO_PLACE_RANDOM:
        _rx = float(home_pick[0, 3] + np.random.uniform(-PLACE_HALF_M, PLACE_HALF_M))
        _ry = float(home_pick[1, 3] + np.random.uniform(-PLACE_HALF_M, PLACE_HALF_M))
        _rang = float(np.random.uniform(0., 90.))
        _place_tgt = home_pick.copy()
        _place_tgt[:3, :3] = grasp_rotation_matrix(_rang)
        _place_tgt[0, 3] = _rx; _place_tgt[1, 3] = _ry
        print(f'  [auto] scatter -> ({_rx:.3f},{_ry:.3f}) @ {_rang:.0f} deg (unrecorded)')
    else:
        _place_tgt = home_pick.copy()
    _carry = _place_tgt.copy()
    vla_rec.set_action(_carry, grip=20.)   # (post-episode; recorder inactive)
    node.move(_carry, spd=0.08)
    time.sleep(0.3)
    print('Placing — lowering to table...' if held else 'Held-check read low — placing gently anyway (not throwing)...')
    _place = _place_tgt.copy()
    _place[2, 3] = grasp_pose[2, 3] + 0.008   # table Z + 8mm clearance
    node.move(_place, spd=0.04)               # slow descent to just above the table
    time.sleep(0.3)
    vla_rec.set_action(_place, grip=104.)     # (post-episode; recorder inactive)
    node.clear_err(); node.open_g()
    time.sleep(0.8)                           # let the object settle before rising
    node.move(home_pick, spd=0.05)            # arm back to the middle
    time.sleep(0.5); node.spin(4)
    print('Done — object placed.' if held else 'Placed (sensors flagged the grip as marginal).')

    # (V1: episode already ended at lift — nothing to do here)

    # ── 10. Final summary ─────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    if grasp_log:
        atts = [str(x['attempt']) for x in grasp_log]
        cols = ['limegreen' if x['status']=='contact' else 'tomato' for x in grasp_log]
        axes[0].bar(atts, [x['force'] for x in grasp_log], color=cols)
        axes[0].axhline(slip_thresh, color='orange', ls='--', lw=2, label=f'thresh {slip_thresh:.2f}N')
        if F_min > 0:
            axes[0].axhline(F_min, color='cyan', ls=':', lw=1.5, label=f'F_min {F_min:.2f}N')
        axes[0].set_ylabel('N'); axes[0].set_title('Grasp Force'); axes[0].legend()
    axes[1].scatter(pts_use[:,0], pts_use[:,1], c=pts_use[:,2], cmap='plasma', s=5, alpha=.6)
    axes[1].plot(*p_obj[:2], 'r+', ms=18, mew=3, label='centroid')
    axes[1].set_xlabel('X m'); axes[1].set_ylabel('Y m')
    axes[1].set_title(f'PCD [{src_label}]  angle={ang:.1f}deg'); axes[1].legend()
    plt.suptitle(f'Full Pickup — "{ACTIVE}"  -> {"HELD" if held else "DROPPED"}')
    plt.tight_layout(); plt.show()
    last = grasp_log[-1] if grasp_log else {}
    print(f'\nResult: {last.get("status","?")}  ap={last.get("ap",0):.1f}mm  F={last.get("force",0):.3f}N  attempts={len(grasp_log)}')
    # No VRAM cycle: SAM3 + GraspGenX coexist (measured ~3 GB headroom on the 8 GB
    # card), so both stay warm between grasps — the GraspGenX server is reused, no
    # per-grasp reload and no SAM3 restart needed.

    # ── Timing summary ───────────────────────────────────────────────────────────
    _tick('place + wrap-up')
    if _timings:
        print('\n──── Section timings (slowest first) ────')
        for _lbl, _seg in sorted(_timings, key=lambda x: -x[1]):
            print(f'  {_seg:6.1f}s  {_lbl}')
        print(f'  {_time.time()-_T0:6.1f}s  TOTAL')
