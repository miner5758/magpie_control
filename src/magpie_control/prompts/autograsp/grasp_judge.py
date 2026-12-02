"""Grasp quality judge: the reward signal for VLA training (magpie_control pipeline/judge.py).

The judge sends the images in order, each followed by its caption, then the
main prompt. Its parser reads HELD / SCORE / CATEGORY / ISSUE / ALIGN_DX /
ALIGN_DY / ANGLE_OFF / REASON lines.
"""

RIGID_STIFFNESS_N_PER_M = 400   # k at or above this counts as rigid (was inline in cell 9)


def caption_before_close(image_number):
    return f'Image {image_number}: just BEFORE the gripper closed.'


def caption_at_close(image_number):
    return (
        f'Image {image_number}: the INSTANT the gripper closed on the object '
        '(pre-lift) — use this to judge whether the object is CENTRED '
        'between the two fingers or shoved toward one finger/edge.'
    )


def caption_after_lift(image_number):
    return f'Image {image_number}: AFTER the lift — still held, level and stable?'


def caption_pca_plot(image_number):
    return f'Image {image_number}: PCA top-down point cloud with gripper axis overlay.'


def caption_closing_axis(image_number):
    return (
        f'Image {image_number}: gripper CLOSING AXIS (green) with orange '
        'finger-contact ticks.'
    )


def orientation_history_note(held_count, grasp_count):
    """Shown when the object has at least two past grasps on record."""
    return (
        f'Orientation history for this object: {held_count}/{grasp_count} past '
        f'grasps held overall.'
    )


def stiffness_note(stiffness):
    """Rigid / soft guidance from the DeliGrasp stiffness estimate k (N/m), or ''."""
    if stiffness is not None and stiffness >= RIGID_STIFFNESS_N_PER_M:
        return (
            f'This object is RIGID (stiffness k={stiffness:.0f} N/m): it physically '
            f'CANNOT compress or deform at normal grip forces. Do NOT report '
            f'deformation/compression for it — any problem is the grasp ANGLE '
            f'or finger PLACEMENT, not squashing.'
        )
    if stiffness is not None:
        return (
            f'This object is SOFT (stiffness k={stiffness:.0f} N/m): visible '
            f'compression or deformation IS possible and should be penalised.'
        )
    return ''


def grasp_judge_prompt(object_name, strategy, angle_deg, sensor_held, stiffness_note, history_note):
    """The main judge prompt, sent after the captioned images."""
    if sensor_held:
        sensor_word = "HELD"
    else:
        sensor_word = "DROPPED"
    return (
        f'Object: "{object_name}"\n'
        f'Strategy: {strategy}  Grasp angle: {angle_deg:.1f}deg\n'
        f'DECIDE HELD YOURSELF from the AFTER-lift image (is the object still gripped between the fingers, lifted off the table?). The force sensor is UNRELIABLE and often flags a solid grasp as dropped — do NOT trust it; it merely reported {sensor_word}.\n'
        f'{stiffness_note}\n{history_note}\n\n'
        'You are the REWARD signal for a robot learning to grasp. Be HARSH — most '
        'grasps are NOT perfect, and a too-generous score teaches the robot that sloppy '
        'grasps are fine. Reserve high scores for genuinely clean grasps.\n\n'
        'The GREEN line (last image) is the gripper closing axis: a GOOD grasp closes '
        'across the NARROWEST width onto two flat opposing faces, never a diagonal/corner '
        'or the widest span.\n\n'
        'Assess independently:\n'
        '  A. ANGLE - green axis across narrow flat faces (good) vs diagonal/corner/widest (bad)?\n'
        '  B. PLACEMENT - fingers on the flat body, not a rim/edge/corner?\n'
        '  C. CENTERING - in the just-closed image, both jaws should sit on the body with the '
        'object between them. SMALL offsets (up to ~1/5 of the object width) are FINE and still '
        'count as centred; only call it off-centre if the object is CLEARLY crowding one finger '
        'or nearly escaping (more than ~1/3 of the width to one side).\n'
        '  D. STABILITY - through the lift, is it level and not tilting/slipping?\n'
        '  E. DEFORMATION - ONLY if soft: visibly compressed?\n\n'
        'Scoring (should this grasp be imitated in training?):\n'
        '  1.0   = ideal: object well-centred, flat-face contact, square angle, stable through '
        'lift; (soft) no deformation.\n'
        '  0.8-0.95 = very good and TRAINABLE: solidly held and centred with at most a SMALL '
        'imperfection (slight angle up to ~10 deg, or a small offset up to ~1/5 width). This is '
        'the TARGET for a clean grasp - do NOT withhold it for tiny or borderline offsets.\n'
        '  0.5-0.7 = marginal: noticeably off - object crowding one finger, edge/corner contact, '
        'or clearly diagonal angle - but still held. Not for imitation.\n'
        '  0.0-0.4 = poor: barely held, badly off, or crushing.\n'
        'RULE: only cap the score at 0.6 if the object is CLEARLY off-centre (visibly crowding '
        'one finger or about to slip out, more than ~1/3 of the width to one side). A small, '
        'well-within-the-jaws offset must NOT be capped.\n\n'
        'Then, from the just-closed image, estimate how the object sits BETWEEN THE '
        'TWO FINGERS (dark jaws): its centre offset from the exact midpoint between '
        'the fingers, as fractions of the object width, in IMAGE axes: ALIGN_DX '
        '(-1..1, negative=object left of finger-centre, positive=right), ALIGN_DY '
        '(-1..1, negative=up, positive=down). 0,0 = perfectly centred. Be precise — '
        'this drives a calibration.\n'
        'Also judge the grasp ANGLE: how many degrees is the closing axis rotated '
        'away from perfectly square to the object\'s flat faces (ANGLE_OFF)?\n'
        'IMPORTANT for symmetric objects (square/cube): gripping across EITHER pair of '
        'flat faces is equally correct - an alignment that differs by exactly 90 degrees '
        'is NOT an angle issue and ANGLE_OFF must be measured to the NEAREST flat face '
        '(so it is always in -45..45). Only report ISSUE angle when the closing axis is '
        'genuinely skewed off every flat face.\n'
        'Name the PRIMARY problem. Reply in EXACTLY this format:\n'
        'HELD: <yes|no — from the AFTER-lift image, is the object still in the gripper (not dropped)?>\n'
        'SCORE: <0.0 to 1.0>\n'
        'CATEGORY: <good|marginal|poor>\n'
        'ISSUE: <none|angle|placement|centering|stability|deformation>\n'
        'ALIGN_DX: <-1.0 to 1.0>\n'
        'ALIGN_DY: <-1.0 to 1.0>\n'
        'ANGLE_OFF: <signed degrees the CLOSING axis is rotated away from square '
        'to the flat faces: 0 if perpendicular, + if it needs to rotate clockwise '
        'to square up, - if counter-clockwise, range -45..45>\n'
        'REASON: <one sentence>'
    )
