"""Path guard for the Auto-Grasp restructure (rollout step 4).

Code, scripts and the notebook start servers and import modules through
hard-coded checkout paths such as ``~/magpie_control/scripts/sam3_infer.py``.
When files move, those paths break silently until the robot runs them. This
test finds every such path and fails if it does not exist in this checkout.

Skipped on purpose:
- ``data/`` and ``models/``: gitignored, they only exist on the robot PC.
- paths with ``{``, ``$`` or ``*``: built at run time (f-strings, shell
  variables, globs).
"""
import json
import pathlib
import re
import subprocess

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCANNED_ROOTS = ["src", "scripts", "tools", "servers", "cluster", "notebooks", "config"]
SCANNED_SUFFIXES = {".py", ".sh", ".slurm", ".ipynb", ".rules", ".md", ".txt", ".yaml", ""}
CHECKOUT_PATH = re.compile(r"(?:~|\$HOME|\$\{HOME\}|/home/user)/magpie_control/([A-Za-z0-9_./{}$*-]+)")
GITIGNORED_TOP_LEVEL = {"data", "models"}
RUNTIME_MARKERS = ("{", "$", "*")

# Paths referenced today that are known not to exist. Recorded here, not fixed.
KNOWN_MISSING_PATHS = {
    # notebook cell 10 (grid sequencer) reads the pickup cell's source from
    # this notebook, which is not on v2-dev. Restructure Plan open decision;
    # cell 10 is rewritten in rollout step 9.
    "notebooks/v1_collect.ipynb": "cell 10 grid sequencer source; not on this branch",
}


def tracked_files():
    listing = subprocess.run(
        ["git", "ls-files", "--", *SCANNED_ROOTS],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    ).stdout
    return listing.splitlines()


def tracked_repo_paths():
    """Every tracked file, plus every folder that contains one.

    Existence is judged against git, not the disk, so an untracked leftover
    (such as a __pycache__ folder in a directory whose files all moved) cannot
    make a vanished path look present.
    """
    listing = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    ).stdout
    tracked_paths = set()
    for tracked_file in listing.splitlines():
        tracked_paths.add(tracked_file)
        parent = pathlib.PurePosixPath(tracked_file).parent
        while str(parent) != ".":
            tracked_paths.add(str(parent))
            parent = parent.parent
    return tracked_paths


def file_text(relative_path):
    full_path = REPO_ROOT / relative_path
    if full_path.suffix == ".ipynb":
        with open(full_path, encoding="utf-8") as notebook_file:
            notebook = json.load(notebook_file)
        cell_sources = []
        for cell in notebook["cells"]:
            cell_sources.append("".join(cell["source"]))
        return "\n".join(cell_sources)
    return full_path.read_text(encoding="utf-8", errors="replace")


def referenced_checkout_paths():
    references = {}
    for relative_path in tracked_files():
        if pathlib.PurePosixPath(relative_path).suffix not in SCANNED_SUFFIXES:
            continue
        if not (REPO_ROOT / relative_path).is_file():
            continue
        for match in CHECKOUT_PATH.finditer(file_text(relative_path)):
            referenced_path = match.group(1).rstrip(".,;:)'\"/")
            references.setdefault(referenced_path, set()).add(relative_path)
    return references


def checkable(referenced_path):
    if referenced_path.split("/")[0] in GITIGNORED_TOP_LEVEL:
        return False
    for marker in RUNTIME_MARKERS:
        if marker in referenced_path:
            return False
    return True


def build_path_params():
    path_params = []
    for referenced_path, users in sorted(referenced_checkout_paths().items()):
        if not checkable(referenced_path):
            continue
        if referenced_path in KNOWN_MISSING_PATHS:
            continue
        label = f"{referenced_path} <- {', '.join(sorted(users))}"
        path_params.append(pytest.param(referenced_path, id=label))
    return path_params


@pytest.mark.parametrize("referenced_path", build_path_params())
def test_checkout_path_exists(referenced_path):
    assert referenced_path in tracked_repo_paths(), (
        f"~/magpie_control/{referenced_path} is referenced but is not tracked in this checkout"
    )


def test_known_missing_paths_are_still_referenced_and_missing():
    references = referenced_checkout_paths()
    for known_path in KNOWN_MISSING_PATHS:
        assert known_path in references, (
            f"{known_path} is no longer referenced; remove it from KNOWN_MISSING_PATHS"
        )
        assert known_path not in tracked_repo_paths(), (
            f"{known_path} exists now; remove it from KNOWN_MISSING_PATHS"
        )
