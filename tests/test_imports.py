"""Import safety net for the Auto-Grasp restructure (rollout step 1).

Every module under src/magpie_control must import. Modules are discovered from
the file system, so files that later steps move or add are picked up with no
edit here. A broken import after a move fails this test.

ROS and hardware libraries are not installed on every machine. When one of
those is the missing module, the test is skipped with the reason shown. On the
robot PC, set MAGPIE_IMPORT_TEST_STRICT=1 so nothing may skip:

    MAGPIE_IMPORT_TEST_STRICT=1 python3 -m pytest tests/test_imports.py -v -rs

scripts/, tools/ and servers/ hold hand-run scripts and servers, many of which
run code at import, so their .py files are only compiled (syntax check), never
imported or executed.
"""
import importlib
import os
import pathlib

import pytest

# Importing gripper.py pulls in matplotlib.pyplot; keep that headless-safe.
os.environ.setdefault("MPLBACKEND", "Agg")

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SOURCE_ROOT = REPO_ROOT / "src"
PACKAGE_ROOT = SOURCE_ROOT / "magpie_control"
COMPILE_ONLY_ROOTS = [REPO_ROOT / "scripts", REPO_ROOT / "tools", REPO_ROOT / "servers"]

STRICT_MODE_VARIABLE = "MAGPIE_IMPORT_TEST_STRICT"

# Top-level module names supplied by ROS 2 or by hardware SDKs. If the missing
# module is one of these, the test skips (unless strict mode is on).
ENVIRONMENT_PROVIDED_MODULES = {
    # ROS 2
    "rclpy",
    "std_msgs",
    "std_srvs",
    "geometry_msgs",
    "sensor_msgs",
    "cv_bridge",
    "magpie_msgs",
    # UR5 (ur-rtde)
    "rtde_control",
    "rtde_receive",
    "dashboard_client",
    # gripper and tactile hardware
    "dynamixel_sdk",
    "anyskin",
    "serial",
    # simulation only (pip install -e .[sim]); not on the robot PC
    "mujoco",
}

# Modules whose import is known to be broken, recorded here instead of fixed:
# {module name: reason}. Each becomes a strict xfail, so the test fails if one
# starts importing. Currently none: the two broken on v2-dev (grasp,
# motor_code) were retired to deleted/ in rollout step 2.4.
KNOWN_IMPORT_FAILURES = {}


def strict_mode_enabled():
    return os.environ.get(STRICT_MODE_VARIABLE, "") == "1"


def module_name_from_path(source_path):
    relative_parts = list(source_path.relative_to(SOURCE_ROOT).with_suffix("").parts)
    if relative_parts[-1] == "__init__":
        relative_parts = relative_parts[:-1]
    return ".".join(relative_parts)


def discover_package_modules():
    module_names = []
    for source_path in sorted(PACKAGE_ROOT.rglob("*.py")):
        if "__pycache__" in source_path.parts:
            continue
        module_names.append(module_name_from_path(source_path))
    return sorted(module_names)


def build_module_params():
    module_params = []
    for module_name in discover_package_modules():
        if module_name in KNOWN_IMPORT_FAILURES:
            known_failure_mark = pytest.mark.xfail(
                strict=True,
                raises=ImportError,
                reason="known broken on v2-dev: " + KNOWN_IMPORT_FAILURES[module_name],
            )
            module_params.append(pytest.param(module_name, marks=known_failure_mark, id=module_name))
        else:
            module_params.append(pytest.param(module_name, id=module_name))
    return module_params


def discover_script_files():
    script_paths = []
    for compile_root in COMPILE_ONLY_ROOTS:
        for script_path in sorted(compile_root.rglob("*.py")):
            if "__pycache__" in script_path.parts:
                continue
            script_paths.append(script_path.relative_to(REPO_ROOT).as_posix())
    return script_paths


def test_known_failures_are_still_present():
    discovered_modules = set(discover_package_modules())
    for module_name in KNOWN_IMPORT_FAILURES:
        assert module_name in discovered_modules, (
            f"{module_name} is no longer in the package; remove it from KNOWN_IMPORT_FAILURES"
        )


def test_package_comes_from_this_checkout():
    package = importlib.import_module("magpie_control")
    imported_from = pathlib.Path(package.__file__).resolve().parent
    assert imported_from == PACKAGE_ROOT.resolve(), (
        f"magpie_control was imported from {imported_from}, not from this checkout's src/"
    )


@pytest.mark.parametrize("module_name", build_module_params())
def test_module_imports(module_name):
    try:
        importlib.import_module(module_name)
    except ModuleNotFoundError as import_error:
        missing_name = import_error.name or ""
        missing_top_level = missing_name.split(".")[0]
        is_environment_module = missing_top_level in ENVIRONMENT_PROVIDED_MODULES
        is_known_failure = module_name in KNOWN_IMPORT_FAILURES
        if is_environment_module and not is_known_failure and not strict_mode_enabled():
            pytest.skip(f"needs {missing_top_level!r} (ROS/hardware library), not installed here")
        raise


@pytest.mark.parametrize("relative_path", discover_script_files())
def test_script_compiles(relative_path):
    script_path = REPO_ROOT / relative_path
    source_text = script_path.read_text(encoding="utf-8")
    compile(source_text, str(script_path), "exec")
