"""Naming the object to grasp (magpie_control pipeline/detect.py)."""

# Ask Gemini what the main graspable object is (when ACTIVE_OVERRIDE is empty).
OBJECT_NAMING_PROMPT = 'What is the main graspable object? Reply 2-4 words only, no punctuation.'

# Better-description fallback when SAM3 cannot find the named object.
BETTER_DESCRIPTION_PROMPT = (
    'A segmentation model could not find the object. Describe the single '
    'graspable object on the grey grid cutting-mat in 2-5 words '
    '(colour + shape/type, e.g. "small red screwdriver"). Ignore the mat, '
    'grid lines, shadows and background. Reply with the phrase only.'
)
