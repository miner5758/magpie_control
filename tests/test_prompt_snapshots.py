"""Byte-for-byte snapshot of every Gemini prompt (rollout step 7).

tests/prompt_snapshots.json holds the exact text each prompt renders to with
fixed inputs, captured from the code BEFORE the prompts moved. Every later
version must render identically, so moving a prompt can never change what the
robot sends to Gemini.

Two ways prompts are rendered here:
- pointcloud_utils functions are called for real with a fake Gemini client
  that records the text it is sent (end-to-end: wiring + prompt text);
- prompts written inline (notebook cells 8 and 9, deligrasp_node) are found
  in the source with the parser and evaluated with fixed inputs.

To refresh a snapshot on purpose (a deliberate prompt change, i.e. a
behaviour change): set MAGPIE_WRITE_PROMPT_SNAPSHOTS=1 and run this file.
"""
import ast
import functools
import json
import os
import pathlib
import types

import numpy as np
import pytest

from magpie_control.perception import pointcloud_utils

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SNAPSHOT_PATH = pathlib.Path(__file__).resolve().parent / "prompt_snapshots.json"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "v2_collect.ipynb"
DELIGRASP_PATH = REPO_ROOT / "src" / "magpie_control" / "nodes" / "deligrasp_node.py"
WRITE_VARIABLE = "MAGPIE_WRITE_PROMPT_SNAPSHOTS"
PART_SEPARATOR = "\n-----PART-----\n"

OBJECT_NAME = "red apple"
RESULT_HELD = {"object": OBJECT_NAME, "grasp_strategy": "short_side", "grasp_angle_deg": 37.25, "held": True}
RESULT_DROPPED = {"object": "foam cube", "grasp_strategy": "symmetric", "grasp_angle_deg": 90.0, "held": False}


# ── Fake Gemini client (records what would be sent) ───────────────────────────

class RecordingModels:
    def __init__(self, reply_text):
        self.reply_text = reply_text
        self.sent_text_parts = []

    def generate_content(self, model=None, contents=None, config=None):
        for part in contents:
            if isinstance(part, str):
                self.sent_text_parts.append(part)
        return types.SimpleNamespace(text=self.reply_text)


class RecordingClient:
    def __init__(self, reply_text):
        self.models = RecordingModels(reply_text)


def camera_setup():
    image_rgb = np.full((120, 160, 3), 128, dtype=np.uint8)
    tcp = np.eye(4)
    tcp[:3, :3] = np.diag([1.0, -1.0, -1.0])
    tcp[2, 3] = 0.40
    tcp_to_cam = np.eye(4)
    tcp_to_cam[2, 3] = 0.12
    k_flat = [200.0, 0.0, 80.0, 0.0, 200.0, 60.0, 0.0, 0.0, 1.0]
    centre_world = np.array([0.0, 0.0, 0.02])
    return image_rgb, tcp, tcp_to_cam, k_flat, centre_world


def render_grasp_strategy(major_m, minor_m):
    client = RecordingClient("short_side")
    pca_result = {"extent_m": [major_m, minor_m, 0.02], "grasp_angle_deg": 37.0}
    image_rgb = camera_setup()[0]
    pointcloud_utils.smart_grasp_angle(pca_result, object_name=OBJECT_NAME, image_rgb=image_rgb,
                                       gemini_client=client)
    return PART_SEPARATOR.join(client.models.sent_text_parts)


def render_angle_verify():
    client = RecordingClient("VERDICT: GOOD\nROTATE_DEG: 0\nREASON: aligned")
    image_rgb, tcp, tcp_to_cam, k_flat, centre_world = camera_setup()
    pointcloud_utils.verify_grasp_angle_visual(image_rgb, centre_world, 30.0, tcp, tcp_to_cam,
                                               k_flat, OBJECT_NAME, client)
    return PART_SEPARATOR.join(client.models.sent_text_parts)


def render_angle_rank(candidate_count):
    client = RecordingClient("CHOICE: A\nROTATE_DEG: 0\nREASON: square")
    image_rgb, tcp, tcp_to_cam, k_flat, centre_world = camera_setup()
    candidates = [("PCA-short", 30.0), ("PCA-long", 120.0), ("GGX-1", 45.4), ("GGX-2", 80.6)]
    pointcloud_utils.rank_grasp_angles_visual(image_rgb, centre_world, candidates[:candidate_count],
                                              tcp, tcp_to_cam, k_flat, object_name=OBJECT_NAME,
                                              gemini_client=client)
    return PART_SEPARATOR.join(client.models.sent_text_parts)


# ── Inline prompts: locate in source, evaluate with fixed inputs ───────────────

def notebook_cell_source(cell_index):
    with open(NOTEBOOK_PATH, encoding="utf-8") as notebook_file:
        notebook = json.load(notebook_file)
    return "".join(notebook["cells"][cell_index]["source"])


def node_source(byte_lines, node):
    """Source text of an AST node (col offsets are UTF-8 byte offsets)."""
    first = node.lineno - 1
    last = node.end_lineno - 1
    if first == last:
        return byte_lines[first][node.col_offset:node.end_col_offset].decode("utf-8")
    pieces = [byte_lines[first][node.col_offset:]]
    for middle in range(first + 1, last):
        pieces.append(byte_lines[middle])
    pieces.append(byte_lines[last][:node.end_col_offset])
    return b"".join(pieces).decode("utf-8")


def inline_prompt(source_text, marker, namespace):
    """Evaluate the innermost string expression in source_text that contains marker."""
    tree = ast.parse(source_text)
    byte_lines = [line.encode("utf-8") for line in source_text.splitlines(keepends=True)]
    # Pieces inside an f-string are not whole prompts (and before Python 3.12
    # their source positions are unreliable), so only whole expressions count.
    nested_in_fstring = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            for child in ast.walk(node):
                if child is not node:
                    nested_in_fstring.add(id(child))
    matches = []
    for node in ast.walk(tree):
        if id(node) in nested_in_fstring:
            continue
        is_text = isinstance(node, ast.JoinedStr)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            is_text = True
        if not is_text:
            continue
        segment = node_source(byte_lines, node)
        if marker in segment:
            matches.append(segment)
    assert matches, f"prompt marker not found: {marker!r}"
    innermost = min(matches, key=len)
    expression = ast.parse("(" + innermost + ")", mode="eval")
    return eval(compile(expression, "<prompt>", "eval"), {}, dict(namespace))


def cell8(marker, namespace=None):
    return inline_prompt(notebook_cell_source(8), marker, namespace or {})


def cell9(marker, namespace=None):
    return inline_prompt(notebook_cell_source(9), marker, namespace or {})


def deligrasp(marker, namespace=None):
    return inline_prompt(DELIGRASP_PATH.read_text(encoding="utf-8"), marker, namespace or {})


def judge_rigid_note():
    return cell9("This object is RIGID", {"_k": 1200.0})


def judge_history_note():
    return cell9("Orientation history for this object", {"_hn": 3, "_h": [0, 0, 0, 0, 0]})


def judge_main(result, stiffness_note, history_note):
    return cell9("You are the REWARD signal",
                 {"result": result, "_stiff_note": stiffness_note, "_ohist": history_note})


def judge_held_rigid_history():
    return judge_main(RESULT_HELD, judge_rigid_note(), judge_history_note())


def judge_dropped_no_notes():
    return judge_main(RESULT_DROPPED, "", "")


partial = functools.partial

SNAPSHOT_CASES = {
    # pointcloud_utils, called for real through a fake client (end-to-end)
    "grasp_strategy__elongated": partial(render_grasp_strategy, 0.0834, 0.0412),
    "grasp_strategy__long_thin": partial(render_grasp_strategy, 0.1500, 0.0300),
    "angle_verify": render_angle_verify,
    "angle_rank__2_candidates": partial(render_angle_rank, 2),
    "angle_rank__3_candidates": partial(render_angle_rank, 3),
    "angle_rank__4_candidates": partial(render_angle_rank, 4),
}
# The inline notebook / deligrasp_node prompts were captured from source in
# rollout step 7.1 (see that commit); since 7.4 their callers use
# magpie_control.prompts, checked by MODULE_CASES and the wiring test below.


def load_snapshots():
    with open(SNAPSHOT_PATH, encoding="utf-8") as snapshot_file:
        return json.load(snapshot_file)


def test_write_snapshots_when_asked():
    if os.environ.get(WRITE_VARIABLE, "") != "1":
        pytest.skip(f"set {WRITE_VARIABLE}=1 to (re)write {SNAPSHOT_PATH.name}")
    rendered = {}
    for case_name, renderer in MODULE_CASES.items():
        rendered[case_name] = renderer()
    for case_name, renderer in SNAPSHOT_CASES.items():
        rendered[case_name] = renderer()
    with open(SNAPSHOT_PATH, "w", encoding="utf-8", newline="\n") as snapshot_file:
        json.dump(rendered, snapshot_file, indent=1, ensure_ascii=False, sort_keys=True)
        snapshot_file.write("\n")


def test_end_to_end_cases_have_snapshots():
    assert set(SNAPSHOT_CASES) <= set(load_snapshots())


@pytest.mark.parametrize("case_name", sorted(SNAPSHOT_CASES))
def test_prompt_matches_snapshot(case_name):
    assert SNAPSHOT_CASES[case_name]() == load_snapshots()[case_name]


# ── The same prompts rendered from magpie_control.prompts (rollout step 7.3) ───

from magpie_control.prompts import dg_bbox_detection, dg_grasp_descriptor  # noqa: E402
from magpie_control.prompts.autograsp import force_estimation, grasp_angle, grasp_judge, object_naming  # noqa: E402

RANK_CANDIDATES = [("PCA-short", 30.0), ("PCA-long", 120.0), ("GGX-1", 45.4), ("GGX-2", 80.6)]
RANK_LETTERS = ["A", "B", "C", "D"]


def module_grasp_strategy(major_m, minor_m):
    return grasp_angle.grasp_strategy_prompt(OBJECT_NAME, major_m, minor_m, major_m / max(minor_m, 1e-6))


def module_angle_rank(candidate_count):
    parts = []
    for index, (label, angle_deg) in enumerate(RANK_CANDIDATES[:candidate_count]):
        parts.append(grasp_angle.angle_rank_option_caption(index + 1, RANK_LETTERS[index], angle_deg))
    parts.append(grasp_angle.angle_rank_prompt(OBJECT_NAME, RANK_LETTERS[:candidate_count]))
    return PART_SEPARATOR.join(parts)


def module_judge(result, stiffness, history_counts):
    if history_counts is None:
        history_note = ""
    else:
        history_note = grasp_judge.orientation_history_note(*history_counts)
    return grasp_judge.grasp_judge_prompt(result["object"], result["grasp_strategy"], result["grasp_angle_deg"],
                                          result["held"], grasp_judge.stiffness_note(stiffness), history_note)


MODULE_CASES = {
    "grasp_strategy__elongated": partial(module_grasp_strategy, 0.0834, 0.0412),
    "grasp_strategy__long_thin": partial(module_grasp_strategy, 0.1500, 0.0300),
    "angle_verify": partial(grasp_angle.angle_verify_prompt, OBJECT_NAME),
    "angle_rank__2_candidates": partial(module_angle_rank, 2),
    "angle_rank__3_candidates": partial(module_angle_rank, 3),
    "angle_rank__4_candidates": partial(module_angle_rank, 4),
    "object_naming": partial(str, object_naming.OBJECT_NAMING_PROMPT),
    "better_description": partial(str, object_naming.BETTER_DESCRIPTION_PROMPT),
    "grasp_descriptor_system": partial(str, force_estimation.GRASP_DESCRIPTOR_SYSTEM_PROMPT),
    "grasp_descriptor_user": partial(force_estimation.grasp_descriptor_user_prompt, OBJECT_NAME),
    "object_spec_lookup": partial(force_estimation.object_spec_lookup_prompt, OBJECT_NAME),
    "judge_caption_before": partial(grasp_judge.caption_before_close, 1),
    "judge_caption_close": partial(grasp_judge.caption_at_close, 2),
    "judge_caption_held": partial(grasp_judge.caption_after_lift, 3),
    "judge_caption_pca": partial(grasp_judge.caption_pca_plot, 4),
    "judge_caption_axis": partial(grasp_judge.caption_closing_axis, 5),
    "judge_history_note": partial(grasp_judge.orientation_history_note, 3, 5),
    "judge_stiffness_rigid": partial(grasp_judge.stiffness_note, 1200.0),
    "judge_stiffness_soft": partial(grasp_judge.stiffness_note, 150.0),
    "judge__held_rigid_history": partial(module_judge, RESULT_HELD, 1200.0, (3, 5)),
    "judge__dropped_no_notes": partial(module_judge, RESULT_DROPPED, None, None),
    "dg_descriptor_system": partial(str, dg_grasp_descriptor.DG_DESCRIPTOR_PROMPT),
    "dg_descriptor_user": partial(dg_grasp_descriptor.dg_descriptor_user_prompt, OBJECT_NAME),
    "dg_bbox_detection": partial(dg_bbox_detection.dg_bbox_detection_prompt, OBJECT_NAME),
}


def test_every_snapshot_has_a_module_renderer():
    assert sorted(MODULE_CASES) == sorted(load_snapshots())


@pytest.mark.parametrize("case_name", sorted(MODULE_CASES))
def test_module_prompt_matches_snapshot(case_name):
    assert MODULE_CASES[case_name]() == load_snapshots()[case_name]


def test_soft_threshold_boundary_matches_the_notebook_rule():
    # cell 9 treated k >= 400 as rigid; k just under is soft; None gives no note
    assert grasp_judge.stiffness_note(400.0).startswith("This object is RIGID")
    assert grasp_judge.stiffness_note(399.9).startswith("This object is SOFT")
    assert grasp_judge.stiffness_note(None) == ""


# Each caller must use its prompt module (guards against re-inlining a prompt).
PIPELINE_SOURCES = [
    REPO_ROOT / "src" / "magpie_control" / "pipeline",
    REPO_ROOT / "src" / "magpie_control" / "recording",
]


def pickup_source(cell_index):
    """A notebook cell plus the pipeline modules its code moved into (rollout step 9)."""
    texts = [notebook_cell_source(cell_index)]
    for folder in PIPELINE_SOURCES:
        for module_path in sorted(folder.glob("*.py")):
            texts.append(module_path.read_text(encoding="utf-8"))
    return "\n".join(texts)


CALLER_WIRING = {
    "notebook cell 8": (partial(pickup_source, 8), [
        "OBJECT_NAMING_PROMPT", "BETTER_DESCRIPTION_PROMPT", "GRASP_DESCRIPTOR_SYSTEM_PROMPT",
        "grasp_descriptor_user_prompt(", "object_spec_lookup_prompt("]),
    "notebook cell 9": (partial(pickup_source, 9), [
        "grasp_judge.caption_before_close(", "grasp_judge.caption_at_close(", "grasp_judge.caption_after_lift(",
        "grasp_judge.caption_pca_plot(", "grasp_judge.caption_closing_axis(",
        "grasp_judge.orientation_history_note(", "grasp_judge.stiffness_note(", "grasp_judge.grasp_judge_prompt("]),
    "deligrasp_node": (DELIGRASP_PATH.read_text, [
        "import DG_DESCRIPTOR_PROMPT", "dg_descriptor_user_prompt(", "dg_bbox_detection_prompt("]),
}


@pytest.mark.parametrize("caller", sorted(CALLER_WIRING))
def test_caller_uses_prompt_module(caller):
    read_source, required = CALLER_WIRING[caller]
    if read_source is DELIGRASP_PATH.read_text:
        source = read_source(encoding="utf-8")
    else:
        source = read_source()
    for reference in required:
        assert reference in source, f"{caller} no longer references {reference}"
