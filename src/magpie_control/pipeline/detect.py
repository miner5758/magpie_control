"""Pickup detection: Gemini object naming, SAM3 with close-up retries, description fallback, depth check, table height from a ring.

Moved verbatim from notebook cell 8 in rollout step 9. The code runs with
the notebook's namespace as its globals (see pipeline/context.py); the names it
assigns are declared `global` so they land in that namespace, exactly as when this
was part of the cell.
"""
from magpie_control.pipeline.context import run_in_namespace


def run(ns):
    """Pickup detection: Gemini object naming, SAM3 with close-up retries, description fallback, depth check, table height from a ring: run against the notebook namespace ``ns`` (the notebook passes globals())."""
    run_in_namespace(_run_stage, ns)


def _run_stage():
    global ACTIVE, CLOSE_STEP_M, DEPTH_STEP_M, HARD_FLOOR_Z, MAX_DEPTH_RETRIES
    global MAX_DET_RETRIES, MIN_VALID_DEPTH_PX, TABLE_Z, _, _BAD_NAMES, _CANON_HOME_VEC
    global _DBS, _K, _T_r, _X, _Xc, _Y, _Yc, _Zw, _better, _big, _buf, _cl, _cv2a, _cx
    global _cx_r, _cy, _cy_r, _dbuf, _de, _dep_try, _det_crop, _det_tcp, _det_try, _dil
    global _ds_r, _fb_ok, _fb_prompt, _fbe, _fx, _fx_r, _fy, _fy_r, _hs, _is_surface
    global _lab, _m, _mask_frac, _nb_dep, _nm_dep, _ns_dep, _ok_r, _rd, _ri, _ring, _rz
    global _tbl, _valid, _vd_chk, _why, _xs_r, _xx, _ys_r, _yy, _zz, ax1, ax2, best_i
    global d0, fig, fp_boxes, fp_ci, fp_color, fp_depth, fp_mask, fp_scores, fp_tcp
    global home_pick, r_auto, vis0, x1b, x2b, y1b, y2b
    # ── 1. Snapshot + Gemini detect ───────────────────────────────────────────────
    node.spin(8)
    fp_color  = node.color.copy()
    fp_depth  = node.depth.copy()
    fp_tcp    = node.tcp.copy()
    fp_ci     = node.caminfo
    # V1: home is PINNED to the canonical pose (median V0 start), not 'wherever the arm is'.
    # Over 225 episodes, per-episode drift would otherwise accumulate; and after any miss or
    # interruption, the next episode automatically starts from the exact same home.
    _CANON_HOME_VEC = list(robot_config.value('arm.home_pose_vec'))  # [-0.1696, -0.5568, 0.4071, -3.1184, 0.0469, -0.0387]
    home_pick = poses.pose_vec_to_mtrx(_CANON_HOME_VEC)
    if np.linalg.norm(fp_tcp[:3, 3] - home_pick[:3, 3]) > 0.015:
        print('  [home] arm off canonical home — returning before the episode starts')
        _hs = fp_tcp.copy(); _hs[2, 3] = home_pick[2, 3]
        node.unteach(); node.move(_hs, spd=0.08); node.move(home_pick, spd=0.08); node.spin(6)
        fp_color = node.color.copy(); fp_depth = node.depth.copy(); fp_tcp = node.tcp.copy()

    _, _buf = cv2.imencode('.jpg', cv2.cvtColor(fp_color, cv2.COLOR_RGB2BGR))
    # If the object is locked (ACTIVE_OVERRIDE), DON'T burn a Gemini call to name it —
    # we already know what it is. Saves a round-trip every grasp (no overtrigger).
    # If the object is locked (ACTIVE_OVERRIDE), DON'T burn a Gemini call to name it —
    # we already know what it is. Saves a round-trip every grasp (no overtrigger).
    if 'ACTIVE_OVERRIDE' in globals() and ACTIVE_OVERRIDE.strip():
        ACTIVE = ACTIVE_OVERRIDE.strip().lower()
        print(f'Object locked to "{ACTIVE}" (ACTIVE_OVERRIDE) — skipping Gemini detection call')
    else:
        r_auto = gc.models.generate_content(
            model=vlm.GEMINI_MODEL,
            contents=[
                gtypes.Part.from_bytes(data=_buf.tobytes(), mime_type='image/jpeg'),
                OBJECT_NAMING_PROMPT
            ],
            config=gtypes.GenerateContentConfig(thinking_config=gtypes.ThinkingConfig(thinking_budget=0)))
        ACTIVE = ' '.join(r_auto.text.strip().lower().split()[:4])
        print(f'Gemini detected: "{ACTIVE}"  (set ACTIVE_OVERRIDE="name" to change)')

    # ── 2. SAM3 with close-up retry ──────────────────────────────────────────────
    MAX_DET_RETRIES = 3
    CLOSE_STEP_M    = 0.02
    _det_tcp = fp_tcp.copy()
    fp_boxes = fp_scores = fp_mask = None

    # A valid grasp target is a SMALL object on the mat, not the mat/table itself.
    # Reject a detection that (a) fills too much of the frame (that's the mat) or
    # (b) is named like a surface. On reject, move CLOSER so a small object fills more
    # of the view and the mat falls outside it.
    _BAD_NAMES = ('mat', 'table', 'background', 'grid', 'surface', 'floor', 'desk', 'cutting')
    for _det_try in range(1 + MAX_DET_RETRIES):
        fp_boxes, fp_scores, fp_mask = sam3_query(fp_color, ACTIVE)
        _valid = len(fp_scores) > 0 and fp_mask is not None
        if _valid:
            _mask_frac = float(fp_mask.sum()) / float(fp_mask.size)
            _is_surface = _mask_frac > 0.35 or any(_w in ACTIVE.lower() for _w in _BAD_NAMES)
            if _is_surface:
                _valid = False
                _why = (f'named "{ACTIVE}" (a surface)' if any(_w in ACTIVE.lower() for _w in _BAD_NAMES)
                        else f'mask fills {_mask_frac*100:.0f}% of frame = the MAT, not an object')
                print(f'  detection REJECTED: {_why} — moving closer to find the small object')
        if _valid:
            best_i = int(np.argmax(fp_scores))
            print(f'SAM3:   score={fp_scores[best_i]:.3f}  mask_px={fp_mask.sum()}'
                  + (f'  (moved {_det_try*CLOSE_STEP_M*100:.0f}cm closer)' if _det_try else ''))
            break
        if _det_try < MAX_DET_RETRIES:
            print(f'  SAM3 try {_det_try+1}: no valid object — moving 2cm closer...')
            _det_tcp = _det_tcp.copy(); _det_tcp[2, 3] -= CLOSE_STEP_M
            node.unteach(); node.move(_det_tcp, spd=0.05); node.spin(3)
            fp_color = node.color.copy(); fp_depth = node.depth.copy(); fp_tcp = _det_tcp
    else:
        # BETTER-DESCRIPTION fallback: SAM3 couldn't find "{ACTIVE}" but the object IS
        # there. Ask Gemini to describe it better (ignoring the mat/grid/background),
        # then retry SAM3 with that richer prompt. The workspace bounds guard below
        # rejects any off-table mis-detection, so this is safe.
        _fb_ok = False
        try:
            _, _dbuf = cv2.imencode('.jpg', cv2.cvtColor(fp_color, cv2.COLOR_RGB2BGR))
            _rd = gc.models.generate_content(model=vlm.GEMINI_MODEL, contents=[
                gtypes.Part.from_bytes(data=_dbuf.tobytes(), mime_type='image/jpeg'),
                BETTER_DESCRIPTION_PROMPT],
                config=gtypes.GenerateContentConfig(thinking_config=gtypes.ThinkingConfig(thinking_budget=0)))
            _better = ' '.join(_rd.text.strip().lower().replace('"','').split()[:5])
            print(f'  [fallback] SAM3 could not find "{ACTIVE}" -> Gemini better description: "{_better}"')
            for _fb_prompt in [_better, 'the object on the mat', 'object']:
                if not _fb_prompt or _fb_prompt == ACTIVE:
                    continue
                fp_boxes, fp_scores, fp_mask = sam3_query(fp_color, _fb_prompt)
                if len(fp_scores) > 0 and fp_mask is not None:
                    best_i = int(np.argmax(fp_scores)); ACTIVE = _better or ACTIVE
                    print(f'  SAM3 (fallback "{_fb_prompt}"): score={fp_scores[best_i]:.3f}  mask_px={fp_mask.sum()}')
                    _fb_ok = True
                    break
        except Exception as _fbe:
            print(f'  [fallback] description retry failed: {_fbe}')
        if not _fb_ok:
            # DBSCAN fallback: find the object GEOMETRICALLY by clustering depth points
            # raised above the flat mat — detector-independent, beats re-moving closer
            # when SAM3 simply can't segment it. The bounds guard rejects a bad cluster.
            try:
                from sklearn.cluster import DBSCAN as _DBS
                _K=fp_ci.k; _fx,_fy,_cx,_cy=_K[0],_K[4],_K[2],_K[5]
                _yy,_xx=np.where(fp_depth>0); _zz=fp_depth[_yy,_xx].astype(float)
                _tbl=np.median(_zz); _rz=_zz < _tbl-6.0    # object >6mm above mat (closer to cam)
                if _rz.sum()>=40:
                    _X=(_xx[_rz]-_cx)*_zz[_rz]/_fx; _Y=(_yy[_rz]-_cy)*_zz[_rz]/_fy
                    _lab=_DBS(eps=12.0, min_samples=15).fit_predict(np.column_stack([_X,_Y,_zz[_rz]]))
                    _cl=[l for l in set(_lab) if l!=-1]
                    if _cl:
                        _big=max(_cl, key=lambda l:int((_lab==l).sum()))
                        _m=np.zeros(fp_depth.shape, bool); _ri=np.where(_rz)[0]
                        _m[_yy[_ri[_lab==_big]], _xx[_ri[_lab==_big]]]=True
                        if _m.sum()>=40:
                            fp_mask=_m; fp_scores=np.array([0.5]); fp_boxes=np.array([[0.,0.,0.,0.]])
                            best_i=0; _fb_ok=True
                            print(f'  [DBSCAN] found object by depth clustering: {_m.sum()}px raised above mat')
            except Exception as _de:
                print(f'  [DBSCAN] fallback failed: {_de}')
        if not _fb_ok:
            raise RuntimeError(f'no detection for "{ACTIVE}": SAM3 + description + DBSCAN all failed')


    # ── Depth validity check ──────────────────────────────────────────────────────
    # Detection succeeding doesn't guarantee usable depth under the mask — reflective
    # surfaces (e.g. red plastic) or distance can wipe out IR depth return. If that
    # happens, the rough-position calc below would silently zero out and the arm
    # would move to ~its own position instead of the object's. Move 5cm closer and
    # retry instead of trusting a near-empty depth read.
    MAX_DEPTH_RETRIES  = 2
    DEPTH_STEP_M       = 0.05
    MIN_VALID_DEPTH_PX = 50
    for _dep_try in range(1 + MAX_DEPTH_RETRIES):
        _vd_chk = fp_depth[fp_mask].astype(float)
        _vd_chk = _vd_chk[_vd_chk > 0]
        if len(_vd_chk) >= MIN_VALID_DEPTH_PX:
            break
        if _dep_try == MAX_DEPTH_RETRIES:
            raise RuntimeError(f'Depth under "{ACTIVE}" mask still too sparse '
                                f'({len(_vd_chk)}px) after {MAX_DEPTH_RETRIES} '
                                f'{DEPTH_STEP_M*100:.0f}cm closer-moves — check for a '
                                'reflective surface or sensor occlusion.')
        print(f'  Depth try {_dep_try+1}: only {len(_vd_chk)} valid depth px under mask '
              f'— moving {DEPTH_STEP_M*100:.0f}cm closer...')
        _det_tcp = _det_tcp.copy(); _det_tcp[2, 3] -= DEPTH_STEP_M
        node.unteach(); node.move(_det_tcp, spd=0.05); node.spin(3)
        fp_color = node.color.copy(); fp_depth = node.depth.copy(); fp_tcp = _det_tcp
        _nb_dep, _ns_dep, _nm_dep = sam3_query(fp_color, ACTIVE)
        if len(_ns_dep) > 0 and _nm_dep is not None:
            fp_boxes, fp_scores, fp_mask = _nb_dep, _ns_dep, _nm_dep
            best_i = int(np.argmax(fp_scores))
        else:
            print('  SAM3 lost the object after moving closer — retrying depth check on same mask')

    # ── Auto TABLE_Z from ring around detected object ─────────────────────────────
    # Dilate the SAM3 mask and sample depth from the ring outside it — pure table.
    # This replaces the separate clear-table TABLE_Z cell.
    if TABLE_Z is None:
        import cv2 as _cv2a
        _dil = _cv2a.dilate(fp_mask.astype(np.uint8), np.ones((50,50), np.uint8)).astype(bool)
        _ring = _dil & ~fp_mask
        _ys_r, _xs_r = np.where(_ring)
        _ds_r = fp_depth[_ring].astype(float)
        _ok_r = _ds_r > 0
        if _ok_r.sum() > 100:
            _xs_r, _ys_r, _ds_r = _xs_r[_ok_r], _ys_r[_ok_r], _ds_r[_ok_r] / 1000.
            _fx_r, _fy_r = fp_ci.k[0], fp_ci.k[4]
            _cx_r, _cy_r = fp_ci.k[2], fp_ci.k[5]
            _Xc = (_xs_r - _cx_r) * _ds_r / _fx_r
            _Yc = (_ys_r - _cy_r) * _ds_r / _fy_r
            _T_r = fp_tcp @ _TCP_TO_CAM
            _Zw = _T_r[2,0]*_Xc + _T_r[2,1]*_Yc + _T_r[2,2]*_ds_r + _T_r[2,3]
            TABLE_Z = float(np.median(_Zw))
            HARD_FLOOR_Z = TABLE_Z
            print(f'  [auto] TABLE_Z={TABLE_Z*1000:.1f}mm  HARD_FLOOR_Z={HARD_FLOOR_Z*1000:.1f}mm')
        else:
            raise RuntimeError('Auto TABLE_Z failed — not enough table visible around object. '
                               'Move arm closer or run cell 8 on a clear table.')
    else:
        print(f'  [TABLE_Z] using pre-measured {TABLE_Z*1000:.1f}mm')

    # ── Show: detection ───────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    vis0 = fp_color.copy()
    vis0[fp_mask] = (vis0[fp_mask]*.4 + np.array([0,200,0])*.6).astype(np.uint8)
    x1b,y1b,x2b,y2b = fp_boxes[best_i].astype(int)
    # Save detection crop NOW — fp_color will be overwritten with scan 2 image later
    _det_crop = fp_color[
        max(0,y1b):min(fp_color.shape[0],y2b),
        max(0,x1b):min(fp_color.shape[1],x2b)]
    ax1.imshow(vis0)
    ax1.add_patch(patches.Rectangle((x1b,y1b),x2b-x1b,y2b-y1b,lw=3,ec='lime',fc='none'))
    ax1.set_title(f'Detection: "{ACTIVE}"  score={fp_scores[best_i]:.3f}'); ax1.axis('off')
    d0 = fp_depth.astype(float); d0[d0==0] = np.nan
    ax2.imshow(d0, cmap='plasma'); ax2.set_title('Depth at detection pos'); ax2.axis('off')
    plt.tight_layout(); plt.show()

    _tick('detect (gemini + sam3 + tableZ)')
