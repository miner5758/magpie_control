"""Pickup force estimate: DeliGrasp fired in the background (with its parser), or skipped when grasp memory is confident.

Moved verbatim from notebook cell 8 in rollout step 9. The code runs with
the notebook's namespace as its globals (see pipeline/context.py); the names it
assigns are declared `global` so they land in that namespace, exactly as when this
was part of the cell.
"""
from magpie_control.pipeline.context import run_in_namespace


def run(ns):
    """Pickup force estimate: DeliGrasp fired in the background (with its parser), or skipped when grasp memory is confident: run against the notebook namespace ``ns`` (the notebook passes globals())."""
    run_in_namespace(_run_stage, ns)


def _run_stage():
    global _, _DG_SYS, _NUM, _active_dg, _cx, _cy, _dg_bytes, _dg_raw_buf, _dg_result
    global _dg_thread, _dg_worker, _fast_prior, _fx, _fy, _mf, _parse_dg
    global _skip_deligrasp, _threading
    # ── DeliGrasp: fire in background so it overlaps GraspGenX + arbiter + moves ─
    # It only needs the detection image and object name — no angle, no arm state.
    # By the time we need force params (right before grip), it's already done.
    import threading as _threading
    _NUM = r'([0-9]+(?:\.[0-9]+)?)'
    def _parse_dg(txt):
        import re as _re2
        m = _re2.search(r'\[start of description\](.*?)\[end of description\]', txt, _re2.DOTALL | _re2.IGNORECASE)
        b = m.group(1) if m else txt
        def g(pat): h = _re2.search(pat, b, _re2.IGNORECASE); return float(h.group(1)) if h else None
        mass = g(rf'mass of {_NUM} grams'); k = g(rf'spring constant of {_NUM} Newtons')
        mu = g(rf'friction coefficient of {_NUM}')
        fi = min(16., max(0.15, (mass/1000*9.81)/max(mu,1e-6))) if mass and mu else 3.
        fc = float(np.clip((k or 1000.)*0.008, 1.0, 16.))
        fi = min(fi, fc)
        return dict(mass_g=mass, k=k, mu=mu, initial_force=fi, force_cap=fc)
    _DG_SYS = (
        GRASP_DESCRIPTOR_SYSTEM_PROMPT)
    _fast_prior = gm.get_prior(ACTIVE, _det_crop) if 'gm' in globals() else {'n': 0, 'force_mean': None, 'force_std': None}
    # Progressive: lean on DeliGrasp LESS as records accumulate. Skip it once memory is
    # confident (low Kalman std) — which happens sooner the more consistent the object is,
    # not at a fixed 5-grasp wall. Need >=2 grasps to have a std estimate at all. Combined
    # with the n-weighted blend below, DeliGrasp's influence tapers smoothly: full -> 50%
    # (n=2) -> 25% (n=3) -> skipped once std<0.6.
    _skip_deligrasp = (_fast_prior['n'] >= 2 and
                       _fast_prior.get('force_std') is not None and
                       _fast_prior['force_std'] < 0.6)
    _dg_result = {}
    _dg_thread = None
    if _skip_deligrasp:
        _mf = _fast_prior['force_mean']
        _dg_result['GP'] = {'mass_g': None, 'mu': None, 'k': None,
                            'initial_force': _mf,
                            'force_cap': float(np.clip(_mf * 2.5, _mf * 1.1, 16.))}
        print(f'  [FAST] Memory confident (n={_fast_prior["n"]}, '
              f'std={_fast_prior["force_std"]:.2f}N) — skipping DeliGrasp')
    elif 'gc' in globals():
        _, _dg_raw_buf = cv2.imencode('.jpg', cv2.cvtColor(fp_color, cv2.COLOR_RGB2BGR))
        _dg_bytes = _dg_raw_buf.tobytes()   # copy now before fp_color is overwritten by scan 2
        _active_dg = str(ACTIVE)
        def _dg_worker(_bytes=_dg_bytes, _name=_active_dg, _res=_dg_result):
            try:
                _raw = gc.models.generate_content(
                    model=vlm.GEMINI_MODEL,
                    contents=[gtypes.Part.from_bytes(data=_bytes, mime_type='image/jpeg'),
                              grasp_descriptor_user_prompt(_name)],
                    config=gtypes.GenerateContentConfig(system_instruction=_DG_SYS, thinking_config=gtypes.ThinkingConfig(thinking_budget=0))).text
                _gp = _parse_dg(_raw)
                try:
                    _st = gtypes.Tool(google_search=gtypes.GoogleSearch())
                    _sl = gc.models.generate_content(
                        model=vlm.GEMINI_MODEL,
                        contents=[gtypes.Part.from_bytes(data=_bytes, mime_type='image/jpeg'),
                                  object_spec_lookup_prompt(_name)],
                        config=gtypes.GenerateContentConfig(tools=[_st], thinking_config=gtypes.ThinkingConfig(thinking_budget=0))).text
                    import re as _re3
                    _sm = _re3.search(rf'MASS_G:\s*{_NUM}', _sl, _re3.I)
                    _sf = _re3.search(rf'FRICTION:\s*{_NUM}', _sl, _re3.I)
                    _sk = _re3.search(rf'STIFFNESS:\s*{_NUM}', _sl, _re3.I)
                    if _sm: _gp['mass_g'] = float(_sm.group(1))
                    if _sf: _gp['mu'] = float(np.clip(float(_sf.group(1)), 0.15, 1.0))
                    if _sk: _gp['k'] = float(np.clip(float(_sk.group(1)), 20., 2000.))
                    if _gp.get('mass_g') and _gp.get('mu'):
                        _gp['initial_force'] = min(16., max(0.15, (_gp['mass_g']/1000.*9.81)/max(_gp['mu'],1e-6)))
                        if _gp.get('k'):
                            _ki = float(_gp['k'])
                            _gp['force_cap'] = float(np.clip(_ki * (0.012 if _ki < 400 else 0.025), 1.0, 16.))
                except Exception as _se2:
                    _res['search_warn'] = str(_se2)
                _res['GP'] = _gp
            except Exception as _dge:
                _res['error'] = str(_dge)
        _dg_thread = _threading.Thread(target=_dg_worker, daemon=True)
        _dg_thread.start()
        print('  [DeliGrasp] fired in background — running while GraspGenX + arm move...')

    _fx, _fy = fp_ci.k[0], fp_ci.k[4]; _cx, _cy = fp_ci.k[2], fp_ci.k[5]
