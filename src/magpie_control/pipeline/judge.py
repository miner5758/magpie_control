"""Grasp judge: DeliGrasp summary, Gemini grasp-quality score (the reward), camera-decided held/dropped.

Moved verbatim from notebook cell 9 in rollout step 9. The code runs with
the notebook's namespace as its globals (see pipeline/context.py); the names it
assigns are declared `global` so they land in that namespace, exactly as when this
was part of the cell.
"""
from magpie_control.pipeline.context import run_in_namespace


def run(ns):
    """Grasp judge: DeliGrasp summary, Gemini grasp-quality score (the reward), camera-decided held/dropped: run against the notebook namespace ``ns`` (the notebook passes globals())."""
    run_in_namespace(_run_stage, ns)


def _run_stage():
    global GRASP_ANGLE_OFFSET, _ac, _acur, _align_dx, _align_dy, _angle_off, _ap
    global _astep, _cat, _cv2, _da, _e, _f, _gp_str, _gt, _h, _hn, _issue, _ja, _json2
    global _k, _last_rec, _lf, _line, _lines, _mp, _next, _np_, _ohist, _pa, _parts
    global _pl2, _qr, _reason, _rt_, _score, _seq, _stiff_note, _t, _to_jpg_bytes
    global _visual_held, _w, grasp_judge, vlm
    # ── DeliGrasp Summary ────────────────────────────────────────────────────────
    # Concise post-grasp record: force, aperture, strategy, memory state, outcome.
    # Optionally asks Gemini to describe what it sees in the post-grasp image.

    print('\n' + '='*55)
    print(f'  Object  : {result.get("object","?")}')
    print(f'  Outcome : {"HELD ✓" if result.get("held") else "DROPPED ✗"}  (sensor read — the CAMERA makes the final call below)')
    print(f'  Strategy: {result.get("grasp_strategy","?")}  angle={result.get("grasp_angle_deg",0):.1f}°')
    print(f'  Force   : cmd={result.get("lift_force_cmd",0):.1f}N  '
          f'final={result.get("final_force",0):.3f}N  '
          f'thresh={result.get("slip_thresh",0):.2f}N')
    print(f'  Aperture: {result.get("final_aperture",0):.1f}mm  '
          f'obj_width={result.get("obj_width_mm",0):.1f}mm')
    # Wrist force/torque from the OptoForce FT sensor (degrades gracefully if absent)
    _w = getattr(node, 'wrench', None) if 'node' in globals() else None
    if _w is not None:
        _f, _t = _w.wrench.force, _w.wrench.torque
        print(f'  Wrist FT: Fz={_f.z:+.2f}N (Fx={_f.x:+.2f} Fy={_f.y:+.2f})  '
              f'Tz={_t.z:+.3f}Nm')
    else:
        print(f'  Wrist FT: n/a (FT sensor not publishing — power-cycle OptoForce DAQ)')
    print(f'  Slip guard fired: {result.get("sg_fires",0)}x  '
          f'true_force_label={result.get("true_force_label",0):.1f}N')
    print(f'  Force pred error: {result.get("force_label_error_n",0):+.2f}N  '
          f'(init={result.get("init_force_pred",0):.1f}N)')
    _gp_str = (f'mass={result.get("gp_mass_g","?")}g  '
               f'mu={result.get("gp_mu","?")}  '
               f'k={result.get("gp_k","?")}N/m')
    print(f'  DeliGrasp: {_gp_str}')
    if 'gm' in globals() and ACTIVE:
        _mp = gm._priors.get(ACTIVE.lower().strip(), {})
        print(f'  Memory  : n={_mp.get("n",0)}  x={_mp.get("x",0):.1f}N  '
              f'P={_mp.get("P",4.0)**0.5:.2f}N std')
    print('='*55)

    # ── Grasp quality assessment (reward signal for VLA training) ─────────────────
    # Sends camera + PCA view to Gemini → quality score 0–1 saved to JSONL.
    # This is the reward: did the robot grip the object correctly for its shape?
    if 'gc' in globals() and result.get('image_grasp') is not None:
        try:
            from google.genai import types as _gt
            from magpie_control.prompts.autograsp import grasp_judge
            from magpie_control import vlm
            import cv2 as _cv2, json as _json2, pathlib as _pl2

            def _to_jpg_bytes(rgb_arr):
                _, _b = _cv2.imencode('.jpg', _cv2.cvtColor(rgb_arr, _cv2.COLOR_RGB2BGR))
                return _b.tobytes()

            # Orientation history note → lets the reward reason about repeated slips
            _ohist = ''
            if 'gm' in globals() and ACTIVE:
                _h = gm._orient.get(ACTIVE.lower().strip(), [])
                if len(_h) >= 2:
                    _hn = sum(1 for x in _h if x['held'])
                    _ohist = (grasp_judge.orientation_history_note(_hn, len(_h)))

            _parts = []
            _seq = 1
            _parts.append(_gt.Part.from_bytes(
                data=_to_jpg_bytes(result['image_grasp']), mime_type='image/jpeg'))
            _parts.append(grasp_judge.caption_before_close(_seq))
            if result.get('image_close') is not None:
                _seq += 1
                _parts.append(_gt.Part.from_bytes(
                    data=_to_jpg_bytes(result['image_close']), mime_type='image/jpeg'))
                _parts.append(grasp_judge.caption_at_close(_seq))
            if result.get('image_held') is not None:
                _seq += 1
                _parts.append(_gt.Part.from_bytes(
                    data=_to_jpg_bytes(result['image_held']), mime_type='image/jpeg'))
                _parts.append(grasp_judge.caption_after_lift(_seq))
            if '_pca_plot_bytes' in globals() and _pca_plot_bytes:
                _seq += 1
                _parts.append(_gt.Part.from_bytes(
                    data=_pca_plot_bytes, mime_type='image/jpeg'))
                _parts.append(grasp_judge.caption_pca_plot(_seq))
            if result.get('image_grasp_check') is not None:
                _seq += 1
                _parts.append(_gt.Part.from_bytes(
                    data=_to_jpg_bytes(result['image_grasp_check']), mime_type='image/jpeg'))
                _parts.append(grasp_judge.caption_closing_axis(_seq))
            _k = result.get('gp_k')
            _stiff_note = grasp_judge.stiffness_note(_k)
            _parts.append(
                grasp_judge.grasp_judge_prompt(result["object"], result["grasp_strategy"], result["grasp_angle_deg"], result["held"], _stiff_note, _ohist)
            )
            # temperature=0: this score is the training reward gate — it must be as
            # deterministic as possible. Without it, the same grasp images can flip
            # between 0.4 and 1.0 across calls, silently losing good episodes.
            _qr = gc.models.generate_content(
                model=vlm.GEMINI_MODEL, contents=_parts,
                config=_gt.GenerateContentConfig(temperature=0., thinking_config=_gt.ThinkingConfig(thinking_budget=0))).text.strip()

            _score = None; _cat = '?'; _reason = ''; _issue = 'none'; _align_dx = None; _align_dy = None; _angle_off = None; _visual_held = None
            for _line in _qr.split('\n'):
                if _line.startswith('SCORE:'):
                    try: _score = float(_line.split(':',1)[1].strip())
                    except: pass
                elif _line.startswith('HELD:'):
                    _visual_held = ('yes' in _line.split(':',1)[1].strip().lower())
                elif _line.startswith('CATEGORY:'): _cat = _line.split(':',1)[1].strip()
                elif _line.startswith('ISSUE:'): _issue = _line.split(':',1)[1].strip().lower()
                elif _line.startswith('ALIGN_DX:'):
                    try: _align_dx = float(_line.split(':',1)[1].strip().split()[0])
                    except: pass
                elif _line.startswith('ALIGN_DY:'):
                    try: _align_dy = float(_line.split(':',1)[1].strip().split()[0])
                    except: pass
                elif _line.startswith('ANGLE_OFF:'):
                    try: _angle_off = float(_line.split(':',1)[1].strip().split()[0])
                    except: pass
                elif _line.startswith('REASON:'): _reason = _line.split(':',1)[1].strip()

            print(f'  Quality : {_score:.2f} [{_cat}]  issue={_issue} — {_reason}')

            # ── (VLM alignment: diagnostic only) ─────────────────────────────────────
            # The judge's ALIGN_DX/DY is logged for insight but does NOT drive the offset —
            # the aggressive VLM-driven version diverged (blew the offset to +54mm). The
            # calibration is now the small, clamped depth step in the pickup cell.
            if _align_dx is not None and _align_dy is not None:
                print(f'  [align] judge sees object {_align_dx:+.2f},{_align_dy:+.2f} of width '
                      f'off finger-centre (info only)')
            # ── Angle-bias self-calibration (small, clamped — same safe pattern as XY) ──
            # A consistent angle error is a fixed calibration bias; nudge GRASP_ANGLE_OFFSET a
            # SMALL step toward squaring up, hard-clamped so it cannot run away.
            if False and _angle_off is not None:   # V1: anglecal DISABLED — flat-face snap is the angle authority
                _acur = GRASP_ANGLE_OFFSET if 'GRASP_ANGLE_OFFSET' in globals() else 0.
                _astep = 0.35 * _angle_off          # small step toward correcting the observed error
                GRASP_ANGLE_OFFSET = float(max(-8., min(8., _acur + _astep)))   # clamp ±8° — at ±25° it ran away and rotated every grasp off-centre (2026-07-06)
                try:
                    import json as _ja, pathlib as _pa, datetime as _da
                    _ap = _pa.Path(robot_config.value('paths.last_calibration')).expanduser()  # ~/magpie_control/data/last_calibration.json
                    _ac = _ja.load(open(_ap)) if _ap.exists() else {}
                    _ac['grasp_angle_offset'] = GRASP_ANGLE_OFFSET
                    _ac['saved_at'] = _da.datetime.now().isoformat()
                    _ja.dump(_ac, open(_ap, 'w'), indent=2)
                except Exception: pass
                print(f'  [anglecal] judge: closing axis {_angle_off:+.0f}° off square -> '
                      f'angle bias now {GRASP_ANGLE_OFFSET:+.1f}° '
                      + ('✓ square' if abs(_angle_off) < 4. else '(bit squarer next grasp)'))
    # KNOWN-BUG (found in rollout step 10, not in the Oct 28 catalogue): nothing in V2
    # appends a record to grasps_<date>.jsonl any more (the old vla_logger cell did), so
    # this patches whatever line happens to be last in today's file, if any. Left as is.
    # Update last JSONL record with quality score
            _lf = _pl2.Path(os.path.expanduser(robot_config.value('paths.grasp_log')))  # ~/magpie_control/data/grasp_log
            _lf = _lf / f'grasps_{_dt.datetime.now().strftime("%Y-%m-%d")}.jsonl'
            if _lf.exists():
                _lines = _lf.read_text().splitlines()
                if _lines:
                    _last_rec = _json2.loads(_lines[-1])
                    _last_rec['grasp_quality'] = _score
                    _last_rec['grasp_quality_reason'] = _reason
                    _last_rec['grasp_quality_category'] = _cat
                    _last_rec['grasp_quality_issue'] = _issue
                    _lines[-1] = _json2.dumps(_last_rec, cls=_NpEnc)
                    _lf.write_text('\n'.join(_lines) + '\n')
                    print(f'  JSONL updated with quality score.')

            # Reward feedback into the orientation memory + next-attempt advice
            if 'gm' in globals() and ACTIVE:
                if _score is not None:
                    gm.set_last_quality(ACTIVE, _score)
                _next = gm.get_angle_advice(
                    ACTIVE, result.get('grasp_angle_deg', 0.),
                    symmetric=bool(result.get('symmetric', False)))
                _np_, _rt_ = _next['n_at_proposed'], (_next['rate_at_proposed'] or 0.)
                if _np_ >= 2 and _rt_ < 0.5:
                    print(f'  ⟳ Orientation advice: {_next["reason"]}')
                    if _next['overridden']:
                        print(f'     next grasp will try ~{_next["recommend_angle"]:.1f}°')
        except Exception as _e:
            print(f'  Quality : [skipped: {_e}]')

    # Camera is the ARBITER of held/dropped — the AX-12 force sensor misreads solid grasps as
    # drops, so trust the judge's visual HELD verdict from the after-lift image over the sensor.
    if '_visual_held' in globals() and _visual_held is not None:
        if _visual_held != bool(result.get('held')):
            print(f'  [held] CAMERA says {"HELD" if _visual_held else "DROPPED"} — overriding '
                  f'sensor ({"HELD" if result.get("held") else "DROPPED"})')
        result['held'] = bool(_visual_held)
    print(f'  Outcome : {"HELD ✓" if result.get("held") else "DROPPED ✗"}  (CAMERA — FINAL)'
          + (f'   quality={_score:.2f}' if ('_score' in globals() and _score is not None) else ''))
