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
    # pointcloud_utils (end-to-end through a fake client)
    "grasp_strategy__elongated": partial(render_grasp_strategy, 0.0834, 0.0412),
    "grasp_strategy__long_thin": partial(render_grasp_strategy, 0.1500, 0.0300),
    "angle_verify": render_angle_verify,
    "angle_rank__2_candidates": partial(render_angle_rank, 2),
    "angle_rank__3_candidates": partial(render_angle_rank, 3),
    "angle_rank__4_candidates": partial(render_angle_rank, 4),
    # notebook cell 8
    "object_naming": partial(cell8, "What is the main graspable object?"),
    "better_description": partial(cell8, "A segmentation model could not find the object."),
    "grasp_descriptor_system": partial(cell8, "Control a robot gripper. Max 16N"),
    "grasp_descriptor_user": partial(cell8, "Assess material and compliance", {"_name": OBJECT_NAME}),
    "object_spec_lookup": partial(cell8, "Search for real specs", {"_name": OBJECT_NAME}),
    # notebook cell 9: grasp quality judge (the reward signal)
    "judge_caption_before": partial(cell9, "just BEFORE the gripper closed", {"_seq": 1}),
    "judge_caption_close": partial(cell9, "the INSTANT the gripper closed", {"_seq": 2}),
    "judge_caption_held": partial(cell9, "AFTER the lift", {"_seq": 3}),
    "judge_caption_pca": partial(cell9, "PCA top-down point cloud", {"_seq": 4}),
    "judge_caption_axis": partial(cell9, "gripper CLOSING AXIS (green)", {"_seq": 5}),
    "judge_history_note": judge_history_note,
    "judge_stiffness_rigid": judge_rigid_note,
    "judge_stiffness_soft": partial(cell9, "This object is SOFT", {"_k": 150.0}),
    "judge__held_rigid_history": judge_held_rigid_history,
    "judge__dropped_no_notes": judge_dropped_no_notes,
    # legacy deligrasp_node
    "dg_descriptor_system": partial(deligrasp, "Control a robot gripper with force control"),
    "dg_descriptor_user": partial(deligrasp, "Pick up the {object_name}", {"object_name": OBJECT_NAME}),
    "dg_bbox_detection": partial(deligrasp, "Return ONLY the bounding box", {"query": OBJECT_NAME}),
}


def load_snapshots():
    with open(SNAPSHOT_PATH, encoding="utf-8") as snapshot_file:
        return json.load(snapshot_file)


def test_write_snapshots_when_asked():
    if os.environ.get(WRITE_VARIABLE, "") != "1":
        pytest.skip(f"set {WRITE_VARIABLE}=1 to (re)write {SNAPSHOT_PATH.name}")
    rendered = {}
    for case_name, renderer in SNAPSHOT_CASES.items():
        rendered[case_name] = renderer()
    with open(SNAPSHOT_PATH, "w", encoding="utf-8", newline="\n") as snapshot_file:
        json.dump(rendered, snapshot_file, indent=1, ensure_ascii=False, sort_keys=True)
        snapshot_file.write("\n")


def test_every_case_has_a_snapshot():
    assert sorted(load_snapshots()) == sorted(SNAPSHOT_CASES)


@pytest.mark.parametrize("case_name", sorted(SNAPSHOT_CASES))
def test_prompt_matches_snapshot(case_name):
    assert SNAPSHOT_CASES[case_name]() == load_snapshots()[case_name]
