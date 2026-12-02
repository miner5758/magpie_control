"""magpie_control.vlm must give every call site the same model and client it used before."""
import inspect
import sys
import types

import pytest

from magpie_control import vlm
from magpie_control.perception import pointcloud_utils


def test_model_is_the_one_every_call_site_used():
    assert vlm.GEMINI_MODEL == 'gemini-2.5-flash'


@pytest.mark.parametrize("function_name", ["smart_grasp_angle", "verify_grasp_angle_visual",
                                           "rank_grasp_angles_visual"])
def test_pointcloud_defaults_use_the_shared_model(function_name):
    function = getattr(pointcloud_utils, function_name)
    assert inspect.signature(function).parameters["gemini_model"].default == vlm.GEMINI_MODEL


class RecordedClient:
    def __init__(self, api_key):
        self.api_key = api_key


@pytest.fixture
def fake_genai(monkeypatch):
    genai_module = types.ModuleType("google.genai")
    genai_module.Client = RecordedClient
    google_module = types.ModuleType("google")
    google_module.genai = genai_module
    monkeypatch.setitem(sys.modules, "google", google_module)
    monkeypatch.setitem(sys.modules, "google.genai", genai_module)


def test_client_reads_key_from_environment(fake_genai, monkeypatch):
    monkeypatch.setenv(vlm.API_KEY_ENV_VARIABLE, "from-environment")
    assert vlm.make_client().api_key == "from-environment"


def test_client_key_defaults_to_empty_like_the_notebook(fake_genai, monkeypatch):
    monkeypatch.delenv(vlm.API_KEY_ENV_VARIABLE, raising=False)
    assert vlm.make_client().api_key == ""


def test_explicit_key_wins(fake_genai, monkeypatch):
    monkeypatch.setenv(vlm.API_KEY_ENV_VARIABLE, "from-environment")
    assert vlm.make_client("explicit").api_key == "explicit"
