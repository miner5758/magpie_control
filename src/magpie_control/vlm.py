"""Shared vision-language-model (Gemini) call code: the one place the model and client are set.

Rollout step 7 ("repurpose for shared vlm stuff"). Before this, every call site
wrote out 'gemini-2.5-flash' and built its own genai.Client. Prompt text lives in
magpie_control.prompts (and later magpie_prompts); reply parsers stay with their
callers for now. Other backends (Claude, GPT) and a benchmark are out of scope.
"""
import os

GEMINI_MODEL = 'gemini-2.5-flash'
API_KEY_ENV_VARIABLE = 'GEMINI_API_KEY'


def make_client(api_key=None):
    """Create a google-genai client.

    With no api_key, reads GEMINI_API_KEY from the environment ('' if unset),
    exactly as the notebook did; callers that require a key check it first.
    """
    from google import genai
    if api_key is None:
        api_key = os.environ.get(API_KEY_ENV_VARIABLE, '')
    return genai.Client(api_key=api_key)
