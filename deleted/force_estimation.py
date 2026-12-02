"""DeliGrasp force estimation (magpie_control pipeline/estimate_force.py, background worker).

The descriptor reply is parsed by estimate_force's _parse_dg; the spec lookup reply
by the MASS_G / FRICTION / STIFFNESS regexes next to it.
"""

# System instruction: the shortened DeliGrasp descriptor template (was _DG_SYS).
GRASP_DESCRIPTOR_SYSTEM_PROMPT = (
    'Control a robot gripper. Max 16N min 0.15N, max aperture 105mm min 1mm.\n'
    'Rules: replace [PNUM] with a positive number, {CHOICE:[a,b]} with one choice.\n'
    'Spring constant must be between 20 N/m (very soft/squishy) and 2000 N/m (hard rubber/stiff plastic).\n'
    '[start of description]\n'
    '* This is a new grasp.\n'
    '* In accordance with the user instruction, this grasp should be [GRASP_DESCRIPTION].\n'
    '* This is a complete grasp.\n'
    '* This grasp is for an object with {CHOICE:[high,medium,low]} weight.\n'
    '* The object has an approximate mass of [PNUM] grams\n'
    '* This grasp is for an object with {CHOICE:[high,medium,low]} compliance.\n'
    '* The object has an approximate spring constant of [PNUM] Newtons per meter.\n'
    '* The gripper and object have an approximate friction coefficient of [PNUM]\n'
    '* This grasp should set the goal aperture to [PNUM] mm.\n'
    '* If the gripper slips, this grasp should close an additional [PNUM] mm.\n'
    '* If the gripper slips, this grasp should increase the output force by [PNUM] Newtons.\n'
    '[end of description]'
)


def grasp_descriptor_user_prompt(object_name):
    """User message sent with the detection image and the system prompt above."""
    return (
        f'Pick up the {object_name}. Assess material and compliance from the image. '
        'Respond using the exact template, replacing all [PNUM] fields with numbers.'
    )


def object_spec_lookup_prompt(object_name):
    """Google-Search-grounded lookup of real mass / friction / stiffness."""
    return (
        f'Object: "{object_name}". Search for real specs. Report ONLY:\n'
        'MASS_G: <grams>\nFRICTION: <vs rubber 0.25-0.8>\nSTIFFNESS: <N/m 20-2000>'
    )
