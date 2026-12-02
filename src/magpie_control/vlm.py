"""Gemini model and client in one place: GEMINI_MODEL and make_client().

Every Gemini call site uses these instead of writing out the model name or building its
own genai.Client. Prompt text lives in the magpie_prompts package (magpie_prompts.prompts);
reply parsers stay with their callers.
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
