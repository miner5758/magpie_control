"""Pickup angle choice: PCA, shape model, GraspGenX, feedback loops, width, Gemini arbiter, angle contract, canonicalisation, safety net, offsets.

Moved verbatim from notebook cell 8 in rollout step 9. The code runs with
the notebook's namespace as its globals (see pipeline/context.py); the names it
assigns are declared `global` so they land in that namespace, exactly as when this
was part of the cell.
"""
from magpie_control.pipeline.context import run_in_namespace


def run(ns):
    """Pickup angle choice: PCA, shape model, GraspGenX, feedback loops, width, Gemini arbiter, angle contract, canonicalisation, safety net, offsets: run against the notebook namespace ``ns`` (the notebook passes globals())."""
    run_in_namespace(_run_stage, ns)


def _run_stage():
    global FINGERTIP_TABLE_CLEARANCE_MM, L_a, R_grasp, T, _, _GMETHOD, _GMETHOD_raw
    global _a3, _acorr, _across, _adv, _afloor, _all_sc, _ang_arb, _ang_arb_choice
    global _ang_ggx, _ang_new, _ang_pca, _ang_pca_arb, _angdiff90, _angle_dev_flat
    global _angttl, _arb_candidates, _arc_comp_m, _arc_low_m, _bh, _brect, _bw, _ca
    global _cdir, _ce, _chosen, _ci, _cloud_ratio, _cls, _cmap_sc, _col3, _cperp
    global _cv2ff, _cx, _cy, _d3, _dalong, _dctr_mm, _dflat, _dggx_mm, _dv, _dv_half
    global _dv_ii, _dv_items, _dv_k, _dv_p2px, _dve, _ffe, _ffp, _flat, _flat_cloud
    global _flat_mask, _ga2, _gc_xy, _gfloor, _ggx_clusters, _ggx_ctr_x, _ggx_ctr_y
    global _ggx_result, _ggx_thread, _ggx_worker, _gi2, _goff_world, _gr
    global _grasp_check_reason, _grasp_title, _grasp_verdict, _grasp_vis, _grip_ap_mm
    global _gv, _half, _hm, _hs, _i, _io, _lbl3, _long_px, _mask_ratio, _mask_w_mm, _mh
    global _mmpp, _mp, _mpts, _mrect, _mrh, _mrw, _mw, _mxs, _mys, _near, _new_ext
    global _norm_sc, _obb_centre, _obj_ctr, _obj_rad, _pca_buf, _pca_plot_bytes, _pos
    global _pr3, _r3, _sc, _shape, _short_px, _skip_visual, _sym, _symm, _th3, _topk
    global _tz, _v2_propose, _v2e, _v2p, _v2sys, _valid, _ve, _wdev, _we, _wp, _wrh
    global _wrw, _wz, _xy_mask, afz, ang, ap, ap_rot, ax_g, ax_s, axp1, axp2, c2, cen
    global col, dm, ev, evec, ext, fig, gfz, grasp_off, grasp_pose, i, idx, lbl
    global obj_height_est, obj_w_mm, p2, p_cam, p_obj, pca, ptc, pts_top, reason, s2
    global sc_e, strategy, t_a, u, v, valid, verify_grasp_angle_visual, xs, ys
    # ── 5. PCA + mask-based angle (stripe-free) ───────────────────────────────────
    pts_top  = top_layer(pts_use)  # PCA/angle only — do NOT augment from pts_top; augment_cloud_for_graspgenx uses raw pts_use for correct height
    pca      = analyse_pcd(pts_top)
    cen      = pca['centroid']
    ext      = pca['extent_m']
    obj_w_mm = ext[1] * 1000.
    # ── Shape model: accumulated geometry from past grasps of THIS object ─────────
    # A single top-down scan is noisy; the model is the fuller picture built over many
    # grasps. If it's confident and the current grip-width disagrees a lot, trust it.
    _shape = gm.get_shape(ACTIVE) if 'gm' in globals() else None
    if _shape:
        _hs = f' h={_shape["height_mm"]:.0f}mm' if _shape['height_mm'] is not None else ''
        print(f'  [shape model] n={_shape["n"]}: major={_shape["major_mm"]:.0f}±{_shape["major_std"]:.0f}mm '
              f'minor={_shape["minor_mm"]:.0f}±{_shape["minor_std"]:.0f}mm{_hs} ratio={_shape["ratio"]:.2f}')
        # Recognized object with a STABLE accumulated shape → use it for the whole grasp
        # DECISION, not just width. A cube's shape doesn't change, so one noisy scan giving a
        # spurious major/minor ratio can pick the wrong strategy (symmetric vs short/long-side)
        # and a bad angle. Override the PCA extents with the accumulated ones (keep the CURRENT
        # scan's orientation/angle — only the object's SHAPE is reused, not its rotation).
        if _shape['n'] >= 3 and _shape['minor_std'] < 6. and _shape['major_std'] < 8.:
            _new_ext = np.array(pca['extent_m'], dtype=float).copy()
            _new_ext[0] = _shape['major_mm'] / 1000.
            _new_ext[1] = _shape['minor_mm'] / 1000.
            pca['extent_m'] = _new_ext; ext = _new_ext
            obj_w_mm = float(_shape['minor_mm'])
            print(f'  [shape model] confident (n={_shape["n"]}) — using accumulated shape '
                  f'{_shape["major_mm"]:.0f}x{_shape["minor_mm"]:.0f}mm ratio={_shape["ratio"]:.2f} '
                  f'for the grasp decision (robust to single-scan noise)')
        elif _shape['n'] >= 3 and _shape['minor_std'] < 6. and obj_w_mm > 0:
            _wdev = abs(obj_w_mm - _shape['minor_mm']) / max(_shape['minor_mm'], 1e-6)
            if _wdev > 0.40:
                print(f'  [shape model] current minor {obj_w_mm:.0f}mm is {_wdev*100:.0f}% off model '
                      f'{_shape["minor_mm"]:.0f}mm — scan likely noisy, using model width')
                obj_w_mm = float(_shape['minor_mm'])
    ang, strategy, reason = smart_grasp_angle(
        pca, object_name=ACTIVE, image_rgb=fp_color,
        gemini_client=gc, mask=mask_use)
    print(f'  PCA: major={ext[0]*1e3:.1f}mm  minor={ext[1]*1e3:.1f}mm  angle={ang:.1f}deg  [{strategy}]')
    print(f'  reason: {reason}')
    _ang_pca = float(ang)   # raw PCA angle — baseline for the angle feedback loop
    # ── GraspGenX: fire in background thread IMMEDIATELY — runs concurrently with ──
    # PCA viz + depth centroid + safety check below (~350ms of free GPU time). The
    # server is warm (preloaded at startup, coexists with SAM3 in VRAM), so this is
    # just a ~0.5s ZMQ inference overlapped with the main-thread PCA work.
    _GMETHOD_raw = GRASP_METHOD if 'GRASP_METHOD' in globals() else 'pca'
    _GMETHOD     = _GMETHOD_raw
    _ang_ggx     = None
    _ggx_clusters = []
    _ggx_result  = {}   # thread writes here; main thread reads after join

    def _ggx_worker(_pts=pts_use, _mask=mask_use, _tcp=fp_tcp, _k=fp_ci.k,
                    _tz=TABLE_Z, _cam_h=CAMERA_MOUNT_Z_OFFSET_M, _strat=strategy,
                    _res=_ggx_result):
        try:
            sys.path.insert(0, os.path.expanduser('~/magpie_control/src'))
            from magpie_control.perception.grasp_detectors import socket_detector as _sdc
            _det = {'graspgen': _sdc.graspgen,
                    'graspgenx': _sdc.graspgenx}[_GMETHOD_raw]()
            if not _det.available():
                # Server should be preloaded at startup. If it isn't, give it a bounded
                # wait that covers the measured ~10s cold-start — NOT a 60s stall with
                # the arm staged over the object. If it doesn't come up, fall back to PCA.
                print(f'  [{_GMETHOD_raw}] server not up — starting (≤15s, else PCA fallback)...')
                _ggx_sh = os.path.expanduser(robot_config.value('graspgenx.launcher'))  # ~/magpie_control/servers/graspgenx/run_graspgenx_server.sh
                # PROCS is cell 1's process registry. Fixed in rollout step 8: this used dir(),
                # which inside a function lists only its locals, so the server was never started
                # here (it waited 15 s, then fell back to PCA).
                if 'PROCS' in globals():
                    PROCS['graspgenx'] = subprocess.Popen(
                        ['bash', _ggx_sh],
                        stdout=open('/tmp/log_graspgenx.txt', 'w'), stderr=subprocess.STDOUT)
                for _wi in range(15):
                    time.sleep(1.0)
                    if _det.available(): print(f'  [{_GMETHOD_raw}] ready in {_wi+1}s'); break
                else:
                    _res['error'] = 'server failed to start'; return
            _pts_ggx = augment_cloud_for_graspgenx(_pts, _tz, extra_height_m=_cam_h)
            _gr = _det.detect(_pts_ggx, mask=_mask, tcp=_tcp, intrinsics=_k)
            if not _gr.best:
                _res['no_grasp'] = True; return
            _obj_ctr = np.median(_pts[:, :2], axis=0)
            _obj_rad = float(np.percentile(
                np.hypot(_pts[:,0]-_obj_ctr[0], _pts[:,1]-_obj_ctr[1]), 90)) + 0.005
            _valid = [g for g in _gr.grasps
                      if np.hypot(g.pose[0,3]-_obj_ctr[0], g.pose[1,3]-_obj_ctr[1]) <= _obj_rad]
            # Prefer grasps whose gripper pose lands within the object radius. But GraspGenX
            # gives ANGLED/side grasps whose pose XY sits off to the side of the contact point,
            # so the strict filter can reject them all — in that case DON'T drop GGX; fall back
            # to the grasps CLOSEST to the object centre (still the most on-object candidates).
            if _valid:
                _pool = _valid
            else:
                _pool = sorted(_gr.grasps,
                               key=lambda g: np.hypot(g.pose[0,3]-_obj_ctr[0], g.pose[1,3]-_obj_ctr[1])
                              )[:min(6, len(_gr.grasps))]
            if _strat == 'symmetric':
                _ctr_r = _obj_rad * 0.35
                _ctr_ok = [g for g in _pool
                           if np.hypot(g.pose[0,3]-_obj_ctr[0],
                                       g.pose[1,3]-_obj_ctr[1]) < _ctr_r]
                _pool = _ctr_ok if _ctr_ok else _pool
                print(f'  [ggx sym] {len(_ctr_ok)} centre grasps (r<{_obj_rad*0.35*1000:.0f}mm)')
            _clusters = []
            _used = [False] * len(_pool)
            _near = None
            for _gi, _g in enumerate(sorted(_pool, key=lambda g: -g.score)):
                if _used[_gi]: continue
                _a = float(_g.angle_deg()) % 180.
                if _near is None: _near = _g
                for _gj, _go in enumerate(_pool):
                    if _used[_gj]: continue
                    if min(abs((float(_go.angle_deg())%180.)-_a), 180.-abs((float(_go.angle_deg())%180.)-_a)) < 15.:
                        _used[_gj] = True
                _clusters.append(min(_a, 90.))
                if len(_clusters) >= 2: break   # top 2 clusters only (3rd was consistently the weak/diagonal one)
            _res.update(dict(
                gr=_gr, valid=_valid, obj_ctr=_obj_ctr, obj_rad=_obj_rad,
                clusters=_clusters, ang_ggx=_clusters[0] if _clusters else None,
                near=_near if _near else _gr.best, pool=_pool,
            ))
        except Exception as _e:
            _res['error'] = str(_e)

    _ggx_thread = None
    if _GMETHOD != 'pca':
        _ggx_thread = _threading.Thread(target=_ggx_worker, daemon=True)
        _ggx_thread.start()
        print(f'  [{_GMETHOD}] inference started in background — PCA viz runs concurrently')


    # ── Orientation feedback loop (VLA) — avoid orientations that slipped before ──
    # Symmetric-ish footprint (minor/major > 0.75) means rotating 90deg is a valid
    # alternative grip. If this angle has a losing track record, switch it.
    # Symmetric = square-ish -> flat-face snap is valid. Use BOTH the cloud extent
    # AND the 2D MASK (rotation-invariant minAreaRect). A white/shiny object drops
    # depth, so the partial cloud can look falsely square — the mask sees the whole
    # object and won't. Threshold raised 0.75 -> 0.85 (user: this should NEVER be
    # symmetric). An elongated mask (ratio<=0.7) forces NOT symmetric.
    _cloud_ratio = ext[1] / max(ext[0], 1e-6)
    _mask_ratio = 1.0
    try:
        _mp = np.column_stack(np.where(mask_use)[::-1]).astype(np.int32)   # (x,y) px
        (_mrw, _mrh) = cv2.minAreaRect(_mp)[1]
        _mask_ratio = min(_mrw, _mrh) / max(_mrw, _mrh, 1e-6)
    except Exception:
        pass
    _sym = (_cloud_ratio > 0.85) and (_mask_ratio > 0.70)
    print(f'  [sym] cloud_ratio={_cloud_ratio:.2f} mask_ratio={_mask_ratio:.2f} -> symmetric={_sym}')
    _adv = gm.get_angle_advice(ACTIVE, ang, symmetric=_sym) if ('gm' in globals() and not ANGLE_TEST_MODE) else None
    # DISABLED 2026-07-28: the grasp angle is decided PURELY from the CURRENT object's
    # geometry (analyse_pcd + elongated guard). Past grasps — of this OR any other
    # object — must not steer it: the stored angles were poisoned by the along-grasp
    # bug, and cross-object memory (store is ~99% red block) must never bend a different
    # shape. _adv is still computed for logging; it just no longer overrides.
    if _adv and _adv['overridden']:
        print(f'  [orientation memory] {_adv["reason"]} — NOT overriding (angle from current geometry)')
    elif _adv and _adv['n_at_proposed'] > 0:
        print(f'  [orientation memory] {_adv["reason"]} (advisory only, not applied)')

    # ── Visual grasp verification — draw the grasp axis on the camera image (projected
    #    from world coords so it lines up with the object) and let Gemini confirm or
    #    correct it. Catches degenerate cases (e.g. diagonal grasp on a square cube).
    # ── Gripper-angle feedback loop — apply the learned PCA->good-angle correction.
    #    Pose-invariant delta learned from past HELD grasps of this object. Once
    #    confident, trust it and skip the per-grasp Gemini visual check (like the
    #    DeliGrasp skip for force). The visual check still runs while unconfident,
    #    and every outcome is recorded so the correction keeps improving.
    _skip_visual = False
    _acorr = gm.get_angle_correction(ACTIVE) if ('gm' in globals() and not ANGLE_TEST_MODE) else None
    if _acorr:
        # DISABLED 2026-07-28: do NOT apply a learned angle delta or the mod-90 collapse
        # (that collapse also breaks elongated across/along). Angle stays as current
        # geometry; memory is logged, not applied; the per-grasp visual check still runs.
        print(f'  [angle memory] learned correction {_acorr["delta"]:+.1f}deg from '
              f'{_acorr["n"]} held grasps (advisory only, NOT applied — angle from current geometry)')

    _grasp_vis = None; _grasp_verdict = 'none'; _grasp_check_reason = ''
    # Gemini visual check MOVED below: it now runs AFTER GraspGenX so it arbitrates the
    # FINAL PCA-vs-GraspGenX candidates right before descent (no more verify-then-override).

    # ── Show: PCA ─────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 5))
    axp1 = fig.add_subplot(121, projection='3d')
    axp1.scatter(pts_use[:,0], pts_use[:,1], pts_use[:,2], c=pts_use[:,2], cmap='plasma', s=4, alpha=.3)
    ptc  = pts_use - cen
    ev, evec = np.linalg.eigh(np.cov(ptc.T))
    idx  = np.argsort(ev)[::-1]; evec = evec[:,idx]; sc_e = np.sqrt(np.abs(ev[idx]))
    for i, (lbl, col) in enumerate(zip(['Major','Minor','Normal'],['red','green','blue'])):
        axp1.quiver(*cen, *(evec[:,i]*sc_e[i]), color=col, lw=2.5, label=lbl)
    axp1.scatter(*cen, color='yellow', s=120, zorder=5)
    axp1.set_xlabel('X'); axp1.set_ylabel('Y'); axp1.set_zlabel('Z')
    axp1.set_title(f'PCA  angle={ang:.1f}deg'); axp1.legend(fontsize=8)
    axp2 = fig.add_subplot(122)
    axp2.scatter(pts_use[:,0], pts_use[:,1], c=pts_use[:,2], cmap='plasma', s=5, alpha=.5)
    t_a = np.radians(ang); L_a = sc_e[0]
    axp2.annotate('', xy=(cen[0]+L_a*np.cos(t_a), cen[1]+L_a*np.sin(t_a)),
                  xytext=(cen[0]-L_a*np.cos(t_a), cen[1]-L_a*np.sin(t_a)),
                  arrowprops=dict(arrowstyle='<->', color='red', lw=2))
    axp2.annotate('', xy=(cen[0]+L_a*np.cos(t_a+np.pi/2), cen[1]+L_a*np.sin(t_a+np.pi/2)),
                  xytext=cen[:2], arrowprops=dict(arrowstyle='->', color='lime', lw=2))
    axp2.set_aspect('equal'); axp2.set_xlabel('X m'); axp2.set_ylabel('Y m')
    axp2.set_title('Top-down: major axis + gripper')
    import io as _io
    _pca_buf = _io.BytesIO()
    fig.savefig(_pca_buf, format='jpeg', dpi=80, bbox_inches='tight')
    _pca_plot_bytes = _pca_buf.getvalue()
    plt.tight_layout(); plt.show()

    # ── 6. Depth centroid + TABLE_Z ───────────────────────────────────────────────
    ys, xs = np.where(fp_mask)
    u, v   = int(xs.mean()), int(ys.mean())
    valid  = fp_depth[fp_mask].astype(float); valid = valid[valid > 0]
    dm     = float(np.median(valid)) / 1000.
    p_cam  = np.array([(u-_cx)*dm/_fx, (v-_cy)*dm/_fy, dm])
    T      = fp_tcp @ _TCP_TO_CAM
    p_obj  = (T @ np.array([*p_cam, 1.]))[:3]
    # Grasp XY from the MERGED cloud centroid (anchored to the detection scan), NOT the
    # top-down depth centroid — top-down localisation drifts under calibration error and
    # was missing the object. Keep Z from the depth centroid for the grasp-depth calc.
    # Grasp XY = SAM3 MASK centroid (p_obj above), NOT the point-cloud centroid.
    # Depth drops out on shiny/red surfaces, so the cloud only covers part of the
    # block and its centroid (mean/median) gets pulled to the covered side — that's
    # the 'grips the edge not the centre' bug. The mask sees the full silhouette and
    # only needs ONE median depth for distance, so it stays centred under dropout.
    # Grasp XY = point-cloud PCA centroid (cen) — what centred reliably in the PCA-only
    # era. Reverted from the mask-centroid/OBB experiments that regressed it on a block.
    _xy_mask = (float(p_obj[0]), float(p_obj[1]))
    p_obj[0], p_obj[1] = float(cen[0]), float(cen[1])
    print(f'  grasp XY -> PCA cloud centroid ({p_obj[0]:.3f},{p_obj[1]:.3f})  '
          f'[mask centroid was ({_xy_mask[0]:.3f},{_xy_mask[1]:.3f})]')
    print(f'  p_obj=({p_obj[0]:.3f},{p_obj[1]:.3f},{p_obj[2]:.3f})')

    # Always use TABLE_Z measured at notebook start (before object placed).
    # Re-estimating from live scene is unreliable with object in view.
    _tz = TABLE_Z
    if _tz is None:
        print('  [!] TABLE_Z not set — using HARD_FLOOR_Z. Run the Z-scan cell first.')
        _tz = HARD_FLOOR_Z
    obj_height_est = max(p_obj[2] - _tz, 0.010)
    # Shape model = VISION extents only. Do NOT record the gripper aperture as width — the
    # AX-12 aperture scale is biased ~-20mm vs reality (reads ~26mm on the ~46mm block); mixing
    # scales poisoned the model, shrank the pre-close gap, and the fingers shoved the block
    # during descent (the 2026-07-06 side-grasp relapse).
    if 'gm' in globals() and len(pts_use) > 40:   # decent scan → add to the object's shape model
        gm.record_shape(ACTIVE, ext[0]*1000., ext[1]*1000., obj_height_est*1000.)
    grasp_off      = float(np.clip(obj_height_est / 2., 0.010, 0.040))
    print(f'  TABLE_Z={_tz*1000:.1f}mm  obj_h={obj_height_est*1000:.1f}mm  grasp_off={grasp_off*1000:.1f}mm')

    # ── 7. Safety check ───────────────────────────────────────────────────────────
    afz = p_obj[2] + APPROACH_H
    gfz = p_obj[2] - grasp_off
    # Raise gfz to compensate for fingertip arc-drop during close.
    # Fingers swing down ~21mm fully open→closed; compensate based on expected grip aperture.
    # ── V2 ROBUST GRASP WIDTH ────────────────────────────────────────────────────
    # The gripper closes across the SHORTER cross-dimension and only opens ~90mm.
    # A white/shiny object drops depth -> point-cloud extents get corrupted and
    # obj_w_mm can come out as the LENGTH ('grippers aren't that long'). Derive the
    # width from the 2D MASK (minAreaRect SHORT side), which is robust to dropout.
    try:
        _wp = np.column_stack(np.where(mask_use)[::-1]).astype(np.int32)   # (x,y) px
        (_wrw, _wrh), _ = cv2.minAreaRect(_wp)[1:]
        _short_px, _long_px = min(_wrw, _wrh), max(_wrw, _wrh)
        _wz = fp_depth[fp_depth > 0]
        _mmpp = (float(np.median(_wz)) / fp_ci.k[0]) if _wz.size else 0.
        _mask_w_mm = _short_px * _mmpp
        print(f'  [width] cloud obj_w={obj_w_mm:.0f}mm | mask short={_mask_w_mm:.0f}mm long={_long_px*_mmpp:.0f}mm')
        if _mmpp > 0 and (obj_w_mm > 60. or abs(obj_w_mm - _mask_w_mm) > 15.):
            print(f'  [width] cloud width unreliable -> using MASK short side {_mask_w_mm:.0f}mm')
            obj_w_mm = _mask_w_mm
    except Exception as _we:
        print(f'  [width] mask-width check skipped: {_we}')
    if obj_w_mm > 90.:
        print(f'  [width] WARNING object {obj_w_mm:.0f}mm > gripper max 90mm — too wide to grasp across')
    _grip_ap_mm  = float(np.clip(obj_w_mm + 5., 5., 90.))   # uses model-corrected width
    _arc_comp_m  = fingertip_drop(105., _grip_ap_mm)
    gfz         += _arc_comp_m
    print(f'  arc_comp=+{_arc_comp_m*1000:.1f}mm (close_ap≈{_grip_ap_mm:.0f}mm)  new gfz={gfz*1000:.1f}mm')
    # CLAMP to the floor instead of aborting. A short/flat object (screw) computes a
    # grasp below the table surface — grip at the LOWEST reachable point (1mm above the
    # floor) and let the fingers catch what they can, rather than crashing the grasp.
    # Approach (open gripper, no close): just stay above the floor.
    _afloor = HARD_FLOOR_Z + 0.001
    if afz < _afloor:
        print(f'  [floor] approach {afz*1000:.0f}mm below floor -> clamped to {_afloor*1000:.0f}mm')
        afz = _afloor
    # Grasp: gfz is the PRE-close fingertip; the fingers then swing down ~arc_comp as
    # they close. To have them END 1mm above the table (not smash through it on a small
    # object), the pre-close gfz floor must include that arc-drop.
    # Floor = the deepest the fingertips can reach on THIS close without punching through
    # the table. The 4-bar finger arc does NOT bottom out at full close — it dips lowest
    # partway (peak drop ~31mm aperture) then RISES. So the true lowest fingertip during
    # the close is the MAX fingertip_drop over the aperture path [grip_ap .. fully-open].
    # Set the pre-close descent so that deepest point lands exactly on the table surface:
    # the tips skim the table at the bottom of the arc (scooping a small item), then rise
    # as they close on it. NO tuning constant — it's the geometric lowest reach, derived
    # from the measured linkage (gripper_arc.py).
    _arc_low_m = max(fingertip_drop(105., _a) for _a in np.linspace(_grip_ap_mm, 105., 40))
    # The arc SHAPE above is exact (from the linkage). The one physical offset left is the
    # fingertip PAD thickness: fingertip_drop tracks the linkage point, but the pad's contact
    # face sits a hair below it, so arc-bottom==table presses slightly. FINGERTIP_TABLE_CLEARANCE_MM
    # is that pad-to-table gap — a hardware constant calibrated once (like TABLE_Z), so the tips
    # SKIM the table instead of pressing. Nudge in ~0.5mm steps if it drags or misses.
    if 'FINGERTIP_TABLE_CLEARANCE_MM' not in globals(): FINGERTIP_TABLE_CLEARANCE_MM = 2.5
    _gfloor = HARD_FLOOR_Z + _arc_low_m + (FINGERTIP_TABLE_CLEARANCE_MM / 1000.)
    if gfz < _gfloor:
        print(f'  [floor] grasp+arc would end below table -> clamped so fingers CLOSE 1mm above '
              f'the table (pre-close gfz={_gfloor*1000:.0f}mm, arc-drop {_arc_comp_m*1000:.0f}mm)')
        gfz = _gfloor
    print(f'Safety OK  approach_fz={afz:.3f}m  grasp_fz={gfz:.3f}m  (floor={HARD_FLOOR_Z*1000:.0f}mm)')

    _tick('PCA + angle + viz')
    # ── Join GraspGenX thread + visualise results ────────────────────────────────
    if _ggx_thread is not None:
        _ggx_thread.join(timeout=30.)
        if _ggx_thread.is_alive():
            print(f'  [{_GMETHOD}] timed out — falling back to PCA'); _GMETHOD = 'pca'
        elif _ggx_result.get('error'):
            print(f'  [{_GMETHOD}] error: {_ggx_result["error"]} — falling back to PCA'); _GMETHOD = 'pca'
        elif _ggx_result.get('no_grasp'):
            print(f'  [{_GMETHOD}] no grasp — falling back to PCA'); _GMETHOD = 'pca'
        else:
            _gr      = _ggx_result['gr']
            _valid   = _ggx_result['valid']
            _obj_ctr = _ggx_result['obj_ctr']
            _obj_rad = _ggx_result['obj_rad']
            _ggx_clusters = _ggx_result['clusters']
            _ang_ggx = _ggx_result['ang_ggx']
            _near    = _ggx_result['near']
            # GraspGenX contributes the ANGLE only. Its _obj_ctr is the median of the
            # SAME partial cloud, so it inherits the same depth-dropout side-bias — do
            # NOT move the grasp XY to it. Keep the mask-centroid XY chosen above.
            _ggx_ctr_x, _ggx_ctr_y = float(_obj_ctr[0]), float(_obj_ctr[1])
            _cx, _cy = _ggx_ctr_x, _ggx_ctr_y   # for the GGX scatter plot below only
            _dggx_mm = float(np.linalg.norm([_ggx_ctr_x - p_obj[0], _ggx_ctr_y - p_obj[1]])) * 1000.
            print(f'  [{_GMETHOD}] GraspGenX centre ({_ggx_ctr_x:.3f},{_ggx_ctr_y:.3f}) '
                  f'vs mask centroid ({p_obj[0]:.3f},{p_obj[1]:.3f}) Δ={_dggx_mm:.0f}mm '
                  f'— using MASK centroid for grasp XY')
            print(f'  [{_GMETHOD}] {_gr.n} grasps, {len(_valid)} on-object | '
                  f'{len(_ggx_clusters)} clusters: {[f"{a:.0f}°" for a in _ggx_clusters]} '
                  f'centre=({_cx:.3f},{_cy:.3f}) lat={1000*_gr.latency_s:.0f}ms')
            if not _valid:
                print(f'  [{_GMETHOD}] no grasps strictly on-object — using the {len(_ggx_result.get("pool",[]))} closest to centre instead')
            # Visualise (must be on main thread)
            _topk = _gr.grasps[:min(30, _gr.n)]
            _sc   = np.array([g.score for g in _topk])
            _pos  = np.array([[g.pose[0,3], g.pose[1,3]] for g in _topk])
            _cls  = np.array([[g.pose[0,0], g.pose[1,0]] for g in _topk])
            _norm_sc = plt.Normalize(_sc.min(), _sc.max()); _cmap_sc = plt.cm.RdYlGn
            _hm = 0.018
            fig, (ax_g, ax_s) = plt.subplots(1, 2, figsize=(14, 5))
            ax_g.scatter(pts_use[:,0], pts_use[:,1], c=pts_use[:,2], cmap='Blues', s=4, alpha=0.35)
            for _i, (p2, c2, s2) in enumerate(zip(_pos, _cls, _sc)):
                ax_g.annotate('', xy=(p2[0]+c2[0]*_hm, p2[1]+c2[1]*_hm),
                              xytext=(p2[0]-c2[0]*_hm, p2[1]-c2[1]*_hm),
                              arrowprops=dict(arrowstyle='<->', color=_cmap_sc(_norm_sc(s2)),
                                             lw=3 if _i==0 else 0.8))
            ax_g.plot(_cx, _cy, '+', color='magenta', ms=22, mew=3, label='grasp centre')
            ax_g.add_patch(plt.Circle((_cx,_cy),_obj_rad,fill=False,color='magenta',ls='--',lw=1))
            ax_g.plot(_near.pose[0,3], _near.pose[1,3], '*', color='gold', ms=15,
                      label=f'angle src ({_near.score:.2f})')
            ax_g.set_xlabel('X m'); ax_g.set_ylabel('Y m'); ax_g.set_aspect('equal')
            ax_g.set_title(f'GraspGenX top-{len(_topk)} (best ★)'); ax_g.legend()
            _all_sc = sorted([g.score for g in _gr.grasps], reverse=True)[:30]
            ax_s.bar(range(len(_all_sc)), _all_sc,
                     color=[_cmap_sc(_norm_sc(s)) for s in _all_sc])
            ax_s.axhline(_gr.best.score, color='gold', ls='--', lw=2,
                         label=f'best={_gr.best.score:.3f}')
            ax_s.set_xlabel('rank'); ax_s.set_ylabel('score'); ax_s.set_title('Score dist'); ax_s.legend()
            _angttl = f'{_ang_ggx:.1f}°' if _ang_ggx is not None else 'no on-object angle'
            plt.suptitle(f'GraspGenX — {_gr.n} grasps | {_angttl} | {1000*_gr.latency_s:.0f}ms')
            plt.tight_layout(); plt.show()

    _tick('graspgenx (wait + viz)')
    # (angle-candidates image removed — superseded by the unified ANGLE DECISION view below)
    # ── Gemini MULTI-CANDIDATE ARBITER ──────────────────────────────────────────────
    # Build a pool of up to 4 clamped angle candidates, show them all to Gemini as
    # labelled lines on the real image, and let it rank + fine-tune the best one.
    # Candidates: PCA-short, PCA-long (perpendicular), then up to 2 GraspGenX clusters.
    # All angles are wrist-clamped (0–90°) so Gemini sees exactly what will execute.
    _ang_arb_choice = 'pca-only'
    if 'gc' in globals() and not _skip_visual:
        try:
            from magpie_control.perception.pointcloud_utils import verify_grasp_angle_visual
            _half = float(max(0.03, ext[0] * 0.6))
            _ang_pca_arb = ((float(ang) + 90.) % 180. - 90.)   # wrist-wrapped PCA angle (dir-preserving)
            # Build candidate pool: PCA + GraspGenX clusters (all clamped)
            _arb_candidates = [('PCA', _ang_pca_arb)]
            if '_ggx_clusters' in globals():
                for _ci, _ca in enumerate(_ggx_clusters[:2]):
                    # only add if meaningfully different from existing candidates
                    if all(abs((_ca - _ea + 90.) % 180. - 90.) > 8.
                           for _, _ea in _arb_candidates):
                        _arb_candidates.append((f'GGX-{_ci+1}', _ca))
            print(f'  [arbiter] {len(_arb_candidates)} candidates: '
                  f'{[(l, f"{a:.0f}°") for l, a in _arb_candidates]}')
            if len(_arb_candidates) >= 2:
                _ang_arb, _chosen, _grasp_check_reason, _gv = rank_grasp_angles_visual(
                    fp_color, cen, _arb_candidates, fp_tcp, _TCP_TO_CAM, fp_ci.k,
                    object_name=ACTIVE, gemini_client=gc, half_len_m=_half, mask=mask_use)
                _ang_arb_choice = _chosen; _grasp_verdict = f'CHOSE {_chosen}'
                print(f'  [arbiter] Gemini chose {_chosen} = {_ang_arb:.1f}deg: {_grasp_check_reason}')
                ang = ((float(_ang_arb) + 90.) % 180. - 90.)
                _grasp_title = f'Gemini arbiter ({len(_arb_candidates)} opts) -> {_chosen}'
            else:
                # Only one candidate — just verify/nudge it
                _ang_new, _grasp_verdict, _grasp_check_reason, _gv = verify_grasp_angle_visual(
                    fp_color, cen, ang, fp_tcp, _TCP_TO_CAM, fp_ci.k,
                    object_name=ACTIVE, gemini_client=gc, half_len_m=_half, mask=mask_use)
                _ang_arb_choice = 'pca'
                if _grasp_verdict.startswith('ROTATE') and abs((_ang_new - ang + 90.) % 180. - 90.) > 3.:
                    print(f'  [grasp check] corrected {ang:.1f}deg -> {_ang_new:.1f}deg')
                    ang = ((float(_ang_new) + 90.) % 180. - 90.)
                print(f'  [grasp check] {_grasp_verdict}: {_grasp_check_reason}')
                _grasp_title = f'Grasp check [{_grasp_verdict}] — green=close axis, orange=fingers'
            # (arbiter image folded into the unified ANGLE DECISION view below)
        except Exception as _ve:
            print(f'  [arbiter skipped: {_ve}]')

    _tick('gemini arbiter')
    # ── 8. Poses ──────────────────────────────────────────────────────────────────
    ang = ((float(ang) + 90.) % 180. - 90.)   # wrist safety: WRAP to [-90,90) FIRST, direction-preserving (grasp centre uses it)
    # ── V1 ANGLE CONTRACT: grasp angle MUST match the block's flat-face orientation ──
    # (DATA_STANDARD step 2). V0 let the arbiter pick ~90° regardless of block angle → 42/62
    # episodes at 90° → the policy froze on 45° blocks (mode averaging). minAreaRect gives the
    # true edge orientation; for a square-ish footprint, snap to the nearest flat-face axis.
    try:
        import cv2 as _cv2ff
        def _angdiff90(a, b):
            return min((a - b) % 90., (b - a) % 90.)
        _flat_cloud = _flat_mask = None
        # source 1: world-projected point cloud (same frame as `ang`)
        if len(pts_use) >= 8:
            _ffp = np.asarray(pts_use[:, :2], dtype=np.float32) * 1000.
            (_bw, _bh), _brect = _cv2ff.minAreaRect(_ffp)[1:]
            if min(_bw, _bh) / max(_bw, _bh, 1e-6) > 0.72:
                _flat_cloud = float(_brect) % 90.
        # source 2: SAM3 mask silhouette — clean under depth dropout (red plastic kills IR).
        # minAreaRect angle θ in image coords maps to the pipeline convention as (90−θ)%90
        # (same mapping as mask_grasp_angle: image (dx,dy) -> atan2(−dy,dx)+90°).
        if 'mask_use' in globals() and mask_use is not None and mask_use.any():
            _mys, _mxs = np.where(mask_use)
            if len(_mxs) >= 50:
                _mpts = np.stack([_mxs, _mys], 1).astype(np.float32)
                (_mw, _mh), _mrect = _cv2ff.minAreaRect(_mpts)[1:]
                if min(_mw, _mh) / max(_mw, _mh, 1e-6) > 0.72:
                    _flat_mask = (90. - float(_mrect)) % 90.
                    # ── V2 ladder: measure grasp_yaw + aspect (drive happens later) ──
                    try:
                        import sys as _v2sys
                        if '/home/user/magpie_control/src' not in _v2sys.path:
                            _v2sys.path.insert(0, '/home/user/magpie_control/src')
                        from magpie_control.grasping.grasp_ladder import propose as _v2_propose
                        _v2p = _v2_propose((mask_use > 0).astype('uint8') * 255)
                        globals()['_v2_ladder_method'] = _v2p.method
                        globals()['_v2_grasp_yaw']     = float(_v2p.grasp_yaw_deg)
                        globals()['_v2_aspect']        = float(_v2p.aspect)
                        print(f'  [ladder] {_v2p.method} aspect={_v2p.aspect:.1f} '
                              f'grasp_yaw={_v2p.grasp_yaw_deg:.0f}deg (perpendicular to long axis)')
                    except Exception as _v2e:
                        globals()['_v2_aspect'] = 1.0
                        print(f'  [ladder] measure skipped: {_v2e}')
        # pick the flat-face reference: agree -> cloud; disagree >15° -> MASK wins (dropout-immune)
        _flat = _flat_cloud
        if _flat_cloud is not None and _flat_mask is not None and _angdiff90(_flat_cloud, _flat_mask) > 15.:
            print(f'  [angle contract] cloud rect {_flat_cloud:.0f}° vs mask rect {_flat_mask:.0f}° '
                  f'disagree — trusting the MASK (depth dropout suspected)')
            _flat = _flat_mask
        elif _flat_cloud is None:
            _flat = _flat_mask
        # V2: only SYMMETRIC (cube-like) objects snap to the flat face. For an
        # elongated object (nail/cylinder/screwdriver, _sym=False) the flat face IS
        # the long axis, so snapping grips ALONG the length (on the ends) — wrong.
        # analyse_pcd already gives the correct perpendicular-to-major grasp, so keep
        # it. This is the 'arbiter bias' fix: don't let the flat face override PCA on
        # elongated shapes.
        if _flat is not None and _sym:
            _dflat = _angdiff90(ang, _flat)
            if _dflat > 8.:
                print(f'  [angle contract] {ang:.0f}° is {_dflat:.0f}° off the flat face -> snapping to {_flat:.0f}°')
                ang = _flat
            else:
                print(f'  [angle contract] ✓ within {_dflat:.0f}° of the flat face ({_flat:.0f}°)')
        elif _flat is not None and not _sym:
            print(f'  [angle contract] elongated (minor/major={ext[1]/max(ext[0],1e-6):.2f}<=0.75) '
                  f'-> keep PCA perpendicular grasp {ang:.0f}deg, NO flat-face snap')
    except Exception as _ffe:
        print(f'  [angle contract] snap skipped: {_ffe}')
    # ── V1.1 BOUNDARY CANONICALIZATION (the 0-degree fix) ────────────────────────
    # The mod-90 flat-face angle is DISCONTINUOUS at the 0/90 boundary: a straight block reads
    # 0.3 deg or 89.7 deg on pixel noise alone, so the expert demonstrated BOTH "stay at 0" and
    # "rotate 90" on identical scenes (15 vs 45 episodes) -> imitation mode-averaged -> the
    # policy rotated ~43 deg on straight blocks (all 3 eval failures). For symmetric footprints
    # resolve the boundary deterministically: a reading near 90 executes as ang-90 (~0 rotation,
    # physically identical grasp). Mid-angle conventions are untouched (no new divergence with
    # the existing 229 episodes).
    try:
        _symm = False
        if '_flat_mask' in globals() and _flat_mask is not None: _symm = True
        if '_flat_cloud' in globals() and _flat_cloud is not None: _symm = True
        if _symm and ang > 84.:
            print(f'  [angle canon] symmetric footprint at the 0/90 boundary: {ang:.1f} deg -> {ang-90.:.1f} deg (identical grasp, minimal rotation)')
            ang = ang - 90.
    except Exception as _ce:
        print(f'  [angle canon] skipped: {_ce}')
    _angle_dev_flat = None
    try:
        if '_flat' in globals() and _flat is not None:
            _angle_dev_flat = float(min((ang - _flat) % 90., (_flat - ang) % 90.))
    except Exception: pass
    # Fixed angle-bias correction (consistent per-grasp offset = calibration, self-tuned in
    # cell 8 from the judge's angle read, same idea as the XY offset). Clamp keeps it in range.
    # V1: GRASP_ANGLE_OFFSET bias REMOVED — the flat-face snap above is the deterministic
    # angle authority (a stale +8° bias was skewing snapped angles; the judge-fed anglecal
    # that maintained it is unreliable off-axis and is disabled in V1).
    # Grasp CENTRE = midpoint of the object's extent ALONG THE CLOSING AXIS, not the
    # silhouette centroid. Fingers close along [cos,sin](ang); centring on the extent
    # midpoint seats the object symmetrically BETWEEN the jaws. Equals the centroid for a
    # square, but for irregular shapes the centroid drifts off the closing line → lopsided
    # grip. _cdir/_cperp/_obb_centre are reused by the post-descent recentre below.
    # ── ELONGATED SAFETY NET (2026-07-28h) ──────────────────────────────────────
    # A parallel gripper MUST close ACROSS the short axis of an elongated object.
    # analyse_pcd's perpendicular grasp is proven correct on real clouds; never let the
    # Gemini arbiter or a GraspGenX cluster flip an elongated object to an along-the-
    # length grasp (that grips the two ends -> slips). _ang_pca is smart_grasp_angle's
    # world across-angle, snapshotted before any wrist wrap.
    if ('_sym' in globals() and not _sym) and '_ang_pca' in globals():
        _across = ((float(_ang_pca) + 90.) % 180.) - 90.        # PCA across-angle, wrist-wrapped
        _dalong = abs((ang - _across + 90.) % 180. - 90.)       # 0=across, 90=along
        if _dalong > 25.:
            print(f'  [elongated guard] executed {ang:.0f} deg is {_dalong:.0f} deg off the '
                  f'across-grasp -> forcing PCA perpendicular {_across:.0f} deg '
                  f'(elongated MUST grip across the width, not the ends)')
            ang = _across
        else:
            print(f'  [elongated guard] ok: executed {ang:.0f} deg within {_dalong:.0f} deg of across')

    _ca = np.radians(ang)
    _cdir  = np.array([np.cos(_ca), np.sin(_ca)])     # closing axis (world XY)
    _cperp = np.array([-_cdir[1], _cdir[0]])          # finger-length axis
    def _obb_centre(_xy):
        _pa = _xy @ _cdir; _pp = _xy @ _cperp
        return (0.5*(np.percentile(_pa,2)+np.percentile(_pa,98))) * _cdir + \
               (0.5*(np.percentile(_pp,2)+np.percentile(_pp,98))) * _cperp
    # ── Tunable grasp-position nudge (fix the systematic 'closes in the wrong spot') ──
    # Shifts the grasp target in WORLD XY. Dial it in a few grasps while watching: try
    # ±0.01 on each axis, see which way the fingers move on the block, home in on centre.
    _gc_xy = _obb_centre(pts_use[:, :2])   # diagnostic only; kept for the recentre check
    _dctr_mm = float(np.hypot(_gc_xy[0]-p_obj[0], _gc_xy[1]-p_obj[1]))*1000.
    print(f'  grasp XY = PCA centroid ({p_obj[0]:.3f},{p_obj[1]:.3f})  '
          f'[OBB @ {ang:.0f}° would be ({_gc_xy[0]:.3f},{_gc_xy[1]:.3f}), Δ={_dctr_mm:.0f}mm — NOT applied]')
    ap = tcp2.copy()
    ap[0, 3] = p_obj[0]; ap[1, 3] = p_obj[1]
    ap[2, 3] = p_obj[2] + APPROACH_H + GRIPPER_LEN
    # ── ANGLE DECISION — one image: every candidate + the EXECUTED angle ─────────
    # thin lines = proposals (PCA noise-prone on squares; GGX clusters; arbiter pick);
    # gray = measured flat-face reference; THICK MAGENTA = what actually executes.
    try:
        from magpie_control.perception.pointcloud_utils import project_world_to_pixel as _dv_p2px
        _dv = cv2.cvtColor(fp_color, cv2.COLOR_RGB2BGR).copy()
        _dv_items = []
        if '_ang_pca' in globals():                _dv_items.append((f'PCA {_ang_pca:.0f}', float(_ang_pca) % 180., (0, 200, 0), 2))
        if '_ggx_clusters' in globals():
            for _gi2, _ga2 in enumerate(_ggx_clusters[:2]):
                _dv_items.append((f'GGX-{_gi2+1} {_ga2:.0f}', float(_ga2), (0, 165, 255), 2))
        if '_ang_arb' in globals() and '_ang_arb_choice' in globals() and _ang_arb_choice != 'pca-only':
            _dv_items.append((f'arbiter {_ang_arb:.0f}', float(_ang_arb), (255, 255, 255), 2))
        if '_flat' in globals() and _flat is not None:
            _dv_items.append((f'flat-face {_flat:.0f}', float(_flat), (160, 160, 160), 2))
        _dv_items.append((f'EXECUTED {ang:.0f}', float(ang), (255, 0, 255), 6))
        _dv_half = float(max(0.04, ext[0] * 0.8))
        _dv_ii = lambda q: tuple(np.round(np.asarray(q)).astype(int))
        for _dv_k, (_lbl3, _a3, _col3, _th3) in enumerate(_dv_items):
            _r3 = np.radians(_a3); _d3 = np.array([np.cos(_r3), np.sin(_r3), 0.]) * _dv_half
            _pr3 = _dv_p2px(np.array([cen, cen - _d3, cen + _d3]), fp_tcp, _TCP_TO_CAM, fp_ci.k)
            cv2.line(_dv, _dv_ii(_pr3[1]), _dv_ii(_pr3[2]), _col3, _th3)
            cv2.putText(_dv, _lbl3, (8, 22 + 20 * _dv_k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, _col3, 2)
        plt.figure(figsize=(7, 5)); plt.imshow(cv2.cvtColor(_dv, cv2.COLOR_BGR2RGB))
        plt.title('ANGLE DECISION: proposals (thin) -> flat-face ref (gray) -> EXECUTED (thick magenta)')
        plt.axis('off'); plt.show()
    except Exception as _dve:
        print(f'  [angle-decision viz skipped: {_dve}]')
    R_grasp    = grasp_rotation_matrix(ang)
    ap_rot     = ap.copy(); ap_rot[:3, :3] = R_grasp
    grasp_pose = ap_rot.copy(); grasp_pose[2, 3] = gfz + GRIPPER_LEN

    # ── Gripper mechanical offset correction ──────────────────────────────────────
    # Camera + fingers are RIGIDLY bolted to the wrist — their offset is a FIXED
    # constant in the wrist's OWN rotating frame, not a fixed world-frame delta (a
    # world-frame constant is wrong the moment the wrist grasps at a different angle
    # than whatever angle it was measured at). GRIPPER_OFFSET_TCP_M is that constant,
    # expressed in TCP-local axes (set once by the offset-measurement cell, using only
    # the FIXED camera mounting rotation — never node.tcp's live/instantaneous
    # rotation). Applied HERE, rotated by THIS grasp's actual R_grasp, to whichever
    # poses close the gripper (ap_rot + grasp_pose share R_grasp; the earlier `ap` does
    # not, so it's left alone).
    if 'GRIPPER_OFFSET_TCP_M' in globals():
        _goff_world = R_grasp[:3, :3] @ np.array([GRIPPER_OFFSET_TCP_M[0], GRIPPER_OFFSET_TCP_M[1], 0.])
        # Apply the offset to ALL three poses (including the un-rotated approach `ap`), so the
        # arm TRANSLATES to the corrected XY on the approach move, then ROTATES in place to the
        # grasp angle — one action at a time (no simultaneous move + wrist-spin, easier to see).
        ap[0, 3]         -= float(_goff_world[0]); ap[1, 3]         -= float(_goff_world[1])
        ap_rot[0, 3]     -= float(_goff_world[0]); ap_rot[1, 3]     -= float(_goff_world[1])
        grasp_pose[0, 3] -= float(_goff_world[0]); grasp_pose[1, 3] -= float(_goff_world[1])
        print(f'  gripper offset correction @ {ang:.0f}°: ({-_goff_world[0]*1000:+.1f},{-_goff_world[1]*1000:+.1f})mm '
              f'(arm translates to it first, THEN rotates)')
