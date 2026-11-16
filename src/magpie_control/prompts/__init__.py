"""Gemini prompt text for Auto-Grasp: the words only, no API calls.

INTERIM HOME (rollout step 7a). These modules are laid out exactly as they are
meant to sit inside correlllab/magpie_prompts (src/magpie_prompts/prompts/):
the Auto-Grasp prompts under autograsp/, the two legacy DeliGrasp prompts
beside magpie_prompts' existing dg_* modules. Step 7b copies this folder there,
pins the dependency and switches the imports; tests/test_prompt_snapshots.py
proves the text is byte-for-byte unchanged.

Each prompt is a named constant or a small function that fills in the values
(object name, extents, ...). Reply parsers stay with their callers: each prompt
ends with the exact reply format its parser expects.
"""
