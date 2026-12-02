"""Gemini prompt text for Auto-Grasp: the words only, no API calls.

The modules are laid out as they will sit in correlllab/magpie_prompts
(src/magpie_prompts/prompts/): the Auto-Grasp prompts under autograsp/, the two legacy
DeliGrasp prompts beside its dg_* modules. Moving them there is pending
(docs/plans/PROMPTS_TO_MAGPIE_PROMPTS.md); tests/test_prompt_snapshots.py pins every
rendered prompt byte for byte.

Each prompt is a named constant or a small function that fills in the values
(object name, extents, ...). Reply parsers stay with their callers: each prompt
ends with the exact reply format its parser expects.
"""
