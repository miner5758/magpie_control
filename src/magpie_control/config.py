"""Robot constants and machine paths, loaded once from config/robot.yaml.

Usage:
    from magpie_control.config import value
    tooltip = value("gripper.tooltip_offset_m")

The file is looked for, in order:
1. the path in the MAGPIE_ROBOT_CONFIG environment variable;
2. config/robot.yaml in the checkout this package was imported from
   (also the case under `colcon build --symlink-install`);
3. share/magpie_control/config/robot.yaml in the colcon install, where
   setup.py copies config/*.yaml.
If none exists, importing this module raises FileNotFoundError naming every
place it looked, so a missing config fails loudly rather than silently.
"""
import os
import pathlib

import yaml

CONFIG_ENV_VARIABLE = "MAGPIE_ROBOT_CONFIG"
CONFIG_FILE_NAME = "robot.yaml"
PACKAGE_NAME = "magpie_control"


def candidate_config_paths():
    candidates = []
    environment_path = os.environ.get(CONFIG_ENV_VARIABLE, "")
    if environment_path:
        candidates.append(pathlib.Path(environment_path).expanduser())
    checkout_root = pathlib.Path(__file__).resolve().parents[2]
    candidates.append(checkout_root / "config" / CONFIG_FILE_NAME)
    try:
        from ament_index_python.packages import get_package_share_directory
        share_directory = pathlib.Path(get_package_share_directory(PACKAGE_NAME))
        candidates.append(share_directory / "config" / CONFIG_FILE_NAME)
    except Exception:
        pass
    return candidates


def find_config_path():
    searched = candidate_config_paths()
    for candidate in searched:
        if candidate.is_file():
            return candidate
    searched_list = ", ".join(str(candidate) for candidate in searched)
    raise FileNotFoundError(f"{CONFIG_FILE_NAME} not found; searched: {searched_list}")


def load_config(config_path=None):
    if config_path is None:
        config_path = find_config_path()
    with open(config_path, encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


CONFIG_PATH = find_config_path()
CONFIG = load_config(CONFIG_PATH)


def value(dotted_key):
    """Return the config entry at a dotted key such as "camera.tcp_to_camera_z_m"."""
    current = CONFIG
    for key in dotted_key.split("."):
        if not isinstance(current, dict) or key not in current:
            raise KeyError(f"{dotted_key!r} is not in {CONFIG_PATH}")
        current = current[key]
    return current
