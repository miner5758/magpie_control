"""Pickup localisation: rough position, workspace guard, recording start, closed-loop centring, two-scan merge, filters.

Moved verbatim from notebook cell 8 in rollout step 9. The code runs with
the notebook's namespace as its globals (see pipeline/context.py); the names it
assigns are declared `global` so they land in that namespace, exactly as when this
was part of the cell.
"""
from magpie_control.pipeline.context import run_in_namespace


def run(ns):
    """Pickup localisation: rough position, workspace guard, recording start, closed-loop centring, two-scan merge, filters: run against the notebook namespace ``ns`` (the notebook passes globals())."""
    run_in_namespace(_run_stage, ns)


def _run_stage():
    global VLARecorder, _, _NullRec, _R_tot, _ax1, _ax2, _ax3, _bd, _best_off, _big
    global _c1, _c2, _cd, _cfx, _cfy, _ci, _cpx, _cpy, _cvd, _cxs, _cys, _d2, _dist_mm
    global _dm1, _dm2, _drop, _dw, _hint1, _hint2, _keep, _lbl, _m, _med_xy, _moved
    global _off, _ou, _ov, _p_cam1, _p_world1, _pcd_both, _pcd_raw1, _pcf, _rad_mm
    global _reg_err, _rkeep, _sh, _shift, _u1, _u2, _v1, _v2, _vd1, _vd2, _vre, _xs1
    global _xs2, _ys1, _ys2, color2, depth2, fig, fp_color, fp_depth, fp_mask, fp_tcp
    global mask2, mask_use, pcd_raw2, pts_cln1, pts_cln2, pts_cln2a, pts_use, src_label
    global tcp2, vla_rec, vq2
    # ── 3. Rough object XY — used only to position arm above object ───────────────
    _ys1, _xs1 = np.where(fp_mask)
    _u1, _v1   = int(_xs1.mean()), int(_ys1.mean())
    _vd1 = fp_depth[fp_mask].astype(float); _vd1 = _vd1[_vd1 > 0]
    _dm1 = float(np.median(_vd1)) / 1000. if len(_vd1) > 0 else 0.
    _p_cam1   = np.array([(_u1-_cx)*_dm1/_fx, (_v1-_cy)*_dm1/_fy, _dm1])
    _p_world1 = (fp_tcp @ _TCP_TO_CAM @ np.array([*_p_cam1, 1.]))[:3]
    print(f'  Rough object position: ({_p_world1[0]:.3f}, {_p_world1[1]:.3f}, {_p_world1[2]:.3f})')
    # ── WORKSPACE BOUNDS GUARD (safety) ─────────────────────────────────────────
    # Refuse to move to an off-table detection. SAM3 can grab the mat EDGE or a
    # distractor (seen 2026-07-28: generic prompt detected a 'book spine' on the
    # far table edge -> arm drove off the table). The reachable pick zone is within
    # ~15cm of the canonical home; anything past that is a bad mask, not an object.
    _bd = float(np.hypot(_p_world1[0]-home_pick[0,3], _p_world1[1]-home_pick[1,3]))
    if _bd > 0.15:
        raise RuntimeError(
            f'DETECTION OFF WORKSPACE: {_bd*100:.0f}cm from home '
            f'({_p_world1[0]:.3f},{_p_world1[1]:.3f}) — SAM3 likely grabbed the mat edge/'
            f'a distractor, not the object. ABORTED before moving. Fix: set '
            f'ACTIVE_OVERRIDE to the object name, or move the object nearer the centre.')
    print(f'  [bounds] detection {_bd*100:.0f}cm from home — within workspace OK')

    # Build scan 1 PCD from detection position — always, so we can merge later
    _hint1 = (fp_tcp @ _TCP_TO_CAM @ np.array([
        (_u1-_cx)*_dm1/_fx, (_v1-_cy)*_dm1/_fy, _dm1, 1.]))[:3]
    _, _pcd_raw1 = build_segmented_pcd(fp_mask, fp_depth, fp_ci.k, fp_tcp, _TCP_TO_CAM)
    _, pts_cln1  = denoise_pcd(_pcd_raw1, hint=_hint1)
    print(f'  Scan 1 (detection pos): {len(pts_cln1)} pts')

    # ── 4. Move directly above object and scan from top-down ─────────────────────
    tcp2 = fp_tcp.copy()
    tcp2[0, 3] = _p_world1[0]; tcp2[1, 3] = _p_world1[1]
    tcp2[2, 3] = _p_world1[2] + APPROACH_H + GRIPPER_LEN
    # ── Start VLA recording HERE, at the FIRST manipulation move, so the episode captures the
    # full reach (move-above + centering), not just the approach/descent. Perception before this
    # has no arm motion; the short model-compute gap after centering logs as stationary frames,
    # which end_episode already flags via its 'moving' count. ────────────────────────────────
    if 'vla_rec' not in globals():
        try:
            from magpie_control.recording.vla_recorder import VLARecorder
            vla_rec = VLARecorder(node, root=DATASET_ROOT, repo_id=DATASET_REPO_ID, fps=10,
                                  trim_static=True,   # V1: drop arm-idle compute-gap frames
                                  rerun=(VLA_RERUN if 'VLA_RERUN' in globals() else None))
        except Exception as _vre:
            print(f'  [VLA] recorder unavailable: {_vre}')
            class _NullRec:
                def __getattr__(self, _): return lambda *a, **k: None
            vla_rec = _NullRec()
    if AUTO_RECORD:
        vla_rec.start_episode(f'pick up the {ACTIVE}')
    vla_rec.set_action(tcp2, grip=104.)  # V1 aperture-mm action: 104 = open (reach phase)
    node.unteach(); node.move(tcp2, spd=0.08); node.spin(4)

    # ── Closed-loop centering: physically move the arm to put the object under the ──
    # camera before scanning. The per-grasp offset is random (calib drift / depth noise),
    # so servo it out instead of grasping off-centre. Damped (0.7) to avoid overshoot,
    # and divergence-guarded: if the offset stops shrinking (e.g. clocking is badly off),
    # it stops rather than spiralling. Uses the principal point as the centre target.
    _cpx, _cpy = fp_ci.k[2], fp_ci.k[5]
    _cfx, _cfy = fp_ci.k[0], fp_ci.k[4]
    color2 = node.color.copy(); depth2 = node.depth.copy(); mask2 = fp_mask
    _best_off = float('inf'); _moved = False
    for _ci in range(4):
        node.spin(4)
        _c2 = node.color.copy(); _d2 = node.depth.copy()
        _, _, _m = sam3_query(_c2, ACTIVE)
        if _m is None or not _m.any():
            print('  [center] object not seen this view'); break
        # commit a CONSISTENT (mask, depth) pair captured at the current tcp2
        color2, depth2, mask2, _moved = _c2, _d2, _m, False
        _cys, _cxs = np.where(mask2)
        _ou, _ov = float(_cxs.mean()), float(_cys.mean())
        _off = float(np.hypot(_ou - _cpx, _ov - _cpy))
        print(f'  [center] iter {_ci}: object {_off:.0f}px from image centre')
        if _off < 25.:
            print('  [center] centred ✓'); break
        if _off > _best_off + 5.:
            print('  [center] not converging — stopping (consider recalibrating)'); break
        _best_off = min(_best_off, _off)
        _cvd = depth2[mask2].astype(float); _cvd = _cvd[_cvd > 0]
        if len(_cvd) < 30:
            print('  [center] depth too sparse to move — proceeding'); break
        _cd = float(np.median(_cvd)) / 1000.
        # pixel offset -> world XY move that brings the object under the optical axis
        _R_tot = (tcp2 @ _TCP_TO_CAM)[:3, :3]
        _dw = _R_tot @ np.array([(_ou - _cpx) * _cd / _cfx,
                                 (_ov - _cpy) * _cd / _cfy, 0.])
        tcp2 = tcp2.copy()
        tcp2[0, 3] += float(_dw[0]) * 0.7
        tcp2[1, 3] += float(_dw[1]) * 0.7
        node.unteach(); node.move(tcp2, spd=0.05); vla_rec.set_action(tcp2, grip=104.); time.sleep(0.3); _moved = True
    # If we exited right after a move, the committed mask/depth are from the pre-move
    # pose — re-capture once so the scan below is consistent with the settled tcp2.
    if _moved:
        node.spin(4)
        color2 = node.color.copy(); depth2 = node.depth.copy()
        _, _, _m = sam3_query(color2, ACTIVE)
        if _m is not None and _m.any(): mask2 = _m

    _tick('top-down centering')
    _ys2, _xs2 = np.where(mask2)
    _u2, _v2   = int(_xs2.mean()), int(_ys2.mean())
    _vd2 = depth2[mask2].astype(float); _vd2 = _vd2[_vd2 > 0]
    _dm2 = float(np.median(_vd2)) / 1000. if len(_vd2) > 0 else 0.
    _hint2 = (tcp2 @ _TCP_TO_CAM @ np.array([
        (_u2-_cx)*_dm2/_fx, (_v2-_cy)*_dm2/_fy, _dm2, 1.]))[:3]
    _, pcd_raw2 = build_segmented_pcd(mask2, depth2, fp_ci.k, tcp2, _TCP_TO_CAM)
    _, pts_cln2 = denoise_pcd(pcd_raw2, hint=_hint2)
    vq2 = check_view_quality(pts_cln2, mask2, depth2)
    print(f'  Scan (top-down): {vq2["n_pts"]} pts  fill={vq2["fill"]:.0%}  {"OK" if vq2["ok"] else "BLOCKED"}')

    # SAM3 and GraspGenX COEXIST on the 8 GB card (measured: SAM3 ~3.9 GB + GraspGenX
    # ~0.8 GB, peak ~4.8 GB during inference — ~3 GB headroom). Both stay warm all
    # session; no VRAM swap, so SAM3 stays available for the centering check + live
    # recalibration, and the GraspGenX server is reused (no per-grasp reload).

    # ── Merge scan 1 + scan 2 for better coverage on irregular objects ────────
    # Top-down sees the footprint; detection-side sees profile/height.
    # Merged PCA is more accurate for fruits, asymmetric shapes.
    if vq2['ok'] and len(pts_cln1) >= 10 and len(pts_cln2) >= 10:
        # Two scans, two arm poses: the detection scan, then the arm moved CLOSER for a
        # top-down scan. Each is already transformed to world by its own TCP pose, but
        # residual hand-eye calibration drift still offsets the SAME object between them.
        # Align scan 2 onto scan 1 by XY centroid (scan 1 = detection scan = the trusted
        # localisation) so the object OVERLAYS into one dense cloud instead of ghosting,
        # then merge. This accounts for the move-closer difference in the merged result.
        _c1 = pts_cln1.mean(axis=0)
        _c2 = pts_cln2.mean(axis=0)
        _reg_err = float(np.linalg.norm((_c1 - _c2)[:2]))
        _shift = np.array([_c1[0] - _c2[0], _c1[1] - _c2[1], 0.])   # align XY, keep Z
        pts_cln2a = pts_cln2 + _shift
        _pcd_both = o3d.geometry.PointCloud()
        _pcd_both.points = o3d.utility.Vector3dVector(np.vstack([pts_cln1, pts_cln2a]))
        _, pts_use = denoise_pcd(_pcd_both, hint=_c1)
        mask_use = mask2
        src_label = 'merged'
        print(f'  Merged (aligned {_reg_err*1000:.1f}mm pose/calib drift): '
              f'{len(pts_cln1)} + {len(pts_cln2)} → {len(pts_use)} pts, '
              f'anchored to detection scan')
    elif vq2['ok']:
        pts_use = pts_cln2; mask_use = mask2; src_label = 'top-down'
    else:
        print('  Top-down blocked — using detection-position scan only')
        pts_use = pts_cln1 if len(pts_cln1) >= len(pts_cln2) else pts_cln2
        mask_use = fp_mask; src_label = 'side-only'

    # ── Stray-point radius filter (catches what DBSCAN misses) ────────────────────
    # A few misclassified mask pixels (ruler marks, shadow) can survive denoise as a
    # small cluster that BRIDGES into the main blob via noise points — DBSCAN then sees
    # ONE connected cluster and drops nothing, letting the stray pull the centroid off.
    # Fix: use the object's own known size (shape model, or a safe default for an
    # unmeasured object) as a hard radius bound around the ROBUST (median) centre —
    # points further out physically cannot be part of THIS object, regardless of
    # connectivity.
    if len(pts_use) > 20:
        _rad_mm = None
        if 'gm' in globals():
            _sh = gm.get_shape(ACTIVE)
            if _sh: _rad_mm = _sh['major_mm'] * 0.75  # half-diag margin
        if _rad_mm is None:
            _rad_mm = 60.  # generous default before a shape model exists (ext not computed yet here)
        _med_xy = np.median(pts_use[:, :2], axis=0)
        _dist_mm = np.hypot(pts_use[:, 0] - _med_xy[0], pts_use[:, 1] - _med_xy[1]) * 1000.
        _rkeep = _dist_mm <= _rad_mm
        if _rkeep.sum() >= 0.5 * len(pts_use) and (~_rkeep).sum():
            print(f'  Radius filter: dropped {int((~_rkeep).sum())} pts beyond {_rad_mm:.0f}mm '
                  f'of robust centre (stray cluster)')
            pts_use = pts_use[_rkeep]

    # Drop disconnected stray clusters (IR-stereo depth artifacts, table specks) that
    # survive statistical denoise — keep only the largest connected blob (the object),
    # so the centroid and PCA see the object alone, not a phantom clump beside it.
    # Tightened eps (8mm, was 12mm) so a stray cluster doesn't bridge into the main
    # blob through a couple of noise points.
    if len(pts_use) > 40:
        _pcf = o3d.geometry.PointCloud()
        _pcf.points = o3d.utility.Vector3dVector(pts_use)
        _lbl = np.asarray(_pcf.cluster_dbscan(eps=0.008, min_points=10))
        if _lbl.max() >= 0:
            _big  = np.bincount(_lbl[_lbl >= 0]).argmax()
            _keep = _lbl == _big
            if _keep.sum() >= 0.5 * len(pts_use):     # safety: never nuke the object
                _drop = int((~_keep).sum())
                if _drop:
                    pts_use = pts_use[_keep]
                    print(f'  Cluster filter: dropped {_drop} stray pts '
                          f'({_lbl.max()+1} clusters → kept largest)')

    if len(pts_use) < 3:
        raise RuntimeError(f'Too few points after denoise: {len(pts_use)}')

    # ── Show: scan 1 | scan 2 | merged comparison ───────────────────────────
    fig = plt.figure(figsize=(18, 5))
    _ax1 = fig.add_subplot(131, projection='3d')
    if len(pts_cln1) > 0:
        _ax1.scatter(pts_cln1[:,0], pts_cln1[:,1], pts_cln1[:,2],
                     c=pts_cln1[:,2], cmap='plasma', s=4, alpha=.6)
    _ax1.set_title(f'Scan 1 (detection)  {len(pts_cln1)} pts')
    _ax1.set_xlabel('X'); _ax1.set_ylabel('Y'); _ax1.set_zlabel('Z')
    _ax2 = fig.add_subplot(132, projection='3d')
    if len(pts_cln2) > 0:
        _ax2.scatter(pts_cln2[:,0], pts_cln2[:,1], pts_cln2[:,2],
                     c=pts_cln2[:,2], cmap='viridis', s=4, alpha=.6)
    _ax2.set_title(f'Scan 2 (top-down)  {len(pts_cln2)} pts')
    _ax2.set_xlabel('X'); _ax2.set_ylabel('Y'); _ax2.set_zlabel('Z')
    _ax3 = fig.add_subplot(133)
    _ax3.scatter(pts_use[:,0], pts_use[:,1], c=pts_use[:,2], cmap='viridis', s=5, alpha=.7)
    _ax3.set_title(f'Used [{src_label}]  {len(pts_use)} pts')
    _ax3.set_xlabel('X m'); _ax3.set_ylabel('Y m'); _ax3.set_aspect('equal')
    plt.suptitle('Point cloud scans'); plt.tight_layout(); plt.show()


    fp_color = color2; fp_depth = depth2; fp_tcp = tcp2; fp_mask = mask2

    _tick('point cloud (build + merge)')
