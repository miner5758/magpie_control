# Retired in rollout step 7.2 from src/magpie_control/perception/pointcloud_utils.py
# (lines 554-642). Nothing called this function; it held prompt #7 of the
# Restructure Plan ("Angle compare, A against B"). Kept verbatim; it relied on
# pointcloud_utils globals (np, project_world_to_pixel, draw_grasp_on_image).

def compare_grasp_angles_visual(image_rgb, cen_world, angle_a_deg, angle_b_deg,
                                tcp, tcp_to_cam, K_flat, object_name, gemini_client,
                                label_a='A', label_b='B', gemini_model='gemini-2.5-flash',
                                half_len_m=0.04, mask=None):
    """Draw TWO candidate gripper closing axes (A and B) and let Gemini ARBITRATE.

    Use when two planners disagree (e.g. PCA vs GraspGenX): PCA is unreliable on a
    near-square top, GraspGenX is starved by a flat single-view cloud, so neither is
    trustworthy alone. Gemini looks at the real object and picks the line that grips
    the narrowest width across two flat faces, with a small parallel correction.

    Returns (chosen_angle_deg, chosen_label, reason, annotated_bgr).
    """
    import cv2
    from google.genai import types as gtypes

    center_px = None
    if mask is not None and np.asarray(mask).any():
        _ys, _xs = np.where(np.asarray(mask))
        center_px = (float(_xs.mean()), float(_ys.mean()))

    def _axis_pts(angle):
        a = np.radians(angle)
        d = np.array([np.cos(a), np.sin(a), 0.]) * half_len_m
        return project_world_to_pixel(
            np.array([cen_world, cen_world - d, cen_world + d]), tcp, tcp_to_cam, K_flat)

    _i = lambda p: tuple(np.round(np.asarray(p)).astype(int))
    vis = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR).copy()
    centre_px = np.asarray(center_px, float) if center_px is not None else None
    colours = {'A': (0, 255, 0), 'B': (255, 0, 0)}           # A green, B blue (BGR)
    for lbl, ang in (('A', angle_a_deg), ('B', angle_b_deg)):
        c_proj, p1_proj, p2_proj = _axis_pts(ang)
        direction = p2_proj - p1_proj
        nrm = float(np.linalg.norm(direction)) or 1.
        ctr = centre_px if centre_px is not None else np.asarray(c_proj, float)
        half = direction / 2.
        a1, a2 = ctr - half, ctr + half
        cv2.line(vis, _i(a1), _i(a2), colours[lbl], 3)
        cv2.putText(vis, lbl, _i(a2 + direction / nrm * 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, colours[lbl], 2)
    if centre_px is not None:
        cv2.circle(vis, _i(centre_px), 5, (0, 0, 255), -1)

    ok, buf = cv2.imencode('.jpg', vis)
    prompt = (
        f'Two candidate gripper CLOSING axes are drawn over the "{object_name}": '
        f'line A (GREEN, {angle_a_deg:.0f} deg) and line B (BLUE, {angle_b_deg:.0f} deg). '
        f'The two-finger gripper closes ALONG the chosen line, its fingers pressing the '
        f'two object faces that the line points at.\n'
        f'The BETTER grasp closes across the object NARROWEST width, with the line PARALLEL '
        f'to two flat opposing faces (perpendicular to the long edges). For a near-square '
        f'top either axis can work — pick the one most parallel to a real pair of faces.\n'
        f'Reply in EXACTLY this format:\n'
        f'CHOICE: <A|B>\n'
        f'ROTATE_DEG: <small signed deg to rotate the chosen line parallel to the faces, '
        f'-90 to 90; 0 if already aligned>\n'
        f'REASON: <one short sentence>'
    )
    try:
        txt = gemini_client.models.generate_content(
            model=gemini_model,
            contents=[gtypes.Part.from_bytes(data=buf.tobytes(),
                                             mime_type='image/jpeg'), prompt],
            config=gtypes.GenerateContentConfig(
                thinking_config=gtypes.ThinkingConfig(thinking_budget=0))).text
    except Exception as e:
        return float(angle_a_deg), label_a, f'gemini failed: {e}', vis

    choice, rot, reason = 'A', 0., ''
    for line in txt.splitlines():
        L = line.strip(); up = L.upper()
        if up.startswith('CHOICE:'):
            c = L.split(':', 1)[1].strip().upper()
            choice = 'B' if c.startswith('B') else 'A'
        elif up.startswith('ROTATE_DEG:'):
            try:
                rot = float(L.split(':', 1)[1].strip().split()[0])
            except Exception:
                rot = 0.
        elif up.startswith('REASON:'):
            reason = L.split(':', 1)[1].strip()

    base = angle_a_deg if choice == 'A' else angle_b_deg
    chosen_label = label_a if choice == 'A' else label_b
    chosen = float((base + rot) % 180.)
    vis2 = draw_grasp_on_image(image_rgb, cen_world, chosen,
                               tcp, tcp_to_cam, K_flat, half_len_m, center_px=center_px)
    return chosen, chosen_label, reason, vis2
