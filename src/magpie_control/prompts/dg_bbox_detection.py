"""Gemini bounding-box detection prompt (legacy nodes/deligrasp_node.py, detector_type='gemini')."""


def dg_bbox_detection_prompt(query):
    return (
        f'Find the {query} in this image. '
        'Return ONLY the bounding box as [y_min, x_min, y_max, x_max] '
        'where each value is an integer 0-1000 scaled to image dimensions. '
        'If not visible, return: not found'
    )
