"""Grasp-angle prompts (perception/pointcloud_utils.py)."""


def grasp_strategy_prompt(object_name, major, minor, ratio):
    """smart_grasp_angle: classify the gripper strategy. major/minor in metres."""
    return (
        f'Object: "{object_name}"\n'
        f'Point cloud extents: major={major*1000:.0f}mm, minor={minor*1000:.0f}mm '
        f'(ratio={ratio:.2f})\n\n'
        f'Choose the best gripper strategy — reply with EXACTLY one word:\n'
        f'  symmetric  — shape is round/square, any angle works (cube, ball, cylinder, bottle cap)\n'
        f'  short_side — grip perpendicular to longest dimension (box, book, phone, brick)\n'
        f'  long_side  — grip parallel to longest dimension (pen, banana, screwdriver, remote)\n'
    )


def angle_verify_prompt(object_name):
    """verify_grasp_angle_visual: confirm or correct the drawn closing axis."""
    return (
        f'The GREEN line is the axis the two-finger gripper will CLOSE along to grasp '
        f'the "{object_name}". Orange ticks = finger contact faces, red dot = grip centre.\n'
        f'A GOOD grasp line is PARALLEL to the object two flat opposing faces '
        f'(perpendicular to its edges), closing across its narrowest width.\n'
        f'Judge the PRECISE alignment with the object actual orientation. If the line '
        f'is slightly off the faces, give the small rotation that makes it parallel to '
        f'them — this is usually only a FEW degrees to match how the object is sitting. '
        f'Do NOT snap to 90; only use a large rotation if the line is genuinely across '
        f'the wrong (widest/diagonal) dimension.\n'
        f'Reply in EXACTLY this format:\n'
        f'VERDICT: <GOOD|ROTATE>\n'
        f'ROTATE_DEG: <precise signed degrees to rotate the green line so it is parallel '
        f'to the faces, -90 to 90; 0 if already aligned>\n'
        f'REASON: <one short sentence>'
    )


def angle_rank_option_caption(option_number, letter, angle_deg):
    """rank_grasp_angles_visual: caption sent after each candidate image."""
    return f'Image {option_number} = option {letter} ({angle_deg:.0f}°).'


def angle_rank_prompt(object_name, letters):
    """rank_grasp_angles_visual: pick the best of the captioned candidates.

    letters: the option letters shown, e.g. ['A', 'B', 'C'].
    """
    return (
        f'Each image shows ONE candidate grasp for the "{object_name}". The GREEN line is '
        f'the two-finger gripper CLOSING axis; the ORANGE ticks mark where the two fingers '
        f'press. A GOOD grasp closes across the NARROWEST span onto two FLAT opposing faces. '
        f'A BAD grasp runs diagonally into corners, or across the widest span. '
        f'For a square/round top, prefer a grasp square to a pair of faces, never a diagonal. '
        f'If several options are equally face-aligned, any of them is fine — just never pick a diagonal.\n'
        f'Reply EXACTLY:\n'
        f'CHOICE: <{"|".join(letters)}>\n'
        f'ROTATE_DEG: <signed degrees to fine-tune, -15 to 15; 0 if already aligned>\n'
        f'REASON: <one sentence>'
    )
