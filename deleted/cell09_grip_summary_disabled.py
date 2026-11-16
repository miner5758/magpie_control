# Retired in rollout step 7.2 from notebooks/v2_collect.ipynb, cell 9 (its last
# block). It was disabled (`... and False`), so it never ran; it held prompt #10
# of the Restructure Plan ("One-sentence grip description"). Kept verbatim.

# Optional: one-sentence grip description
if 'gc' in dir() and result.get('image_grasp') is not None and False:  # disabled — quality above covers this
    try:
        from google.genai import types as _gt
        import cv2 as _cv2
        _, _buf = _cv2.imencode('.jpg',
            _cv2.cvtColor(result['image_grasp'], _cv2.COLOR_RGB2BGR))
        _summary = gc.models.generate_content(
            model='gemini-2.5-flash',
            contents=[
                _gt.Part.from_bytes(data=_buf.tobytes(), mime_type='image/jpeg'),
                'One sentence: describe what the gripper is holding and its grip quality.'
            ]).text.strip()
        print(f'  VLM     : {_summary}')
    except Exception as _e:
        print(f'  VLM     : [skipped: {_e}]')
