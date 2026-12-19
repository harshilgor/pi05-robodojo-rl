#!/usr/bin/env python3
"""Add the dual YAM robot to a RoboDojo checkout. Safe to run again.

Usage: python install.py /path/to/RoboDojo
Tested against RoboDojo commit 1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e.
"""

import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

CAMERA = '''D405_YAM = {
    # fx = fy = 328 px at 640x360, the mean of the real station's calibrated cameras.
    "resolution": (640, 360),
    "focal_length": 10.0,
    "horizontal_aperture": 19.5122,
    "vertical_aperture": 10.9756,
    "clipping_range": (0.03, 10.0),
}
'''


def insert_before(path: Path, anchor: str, text: str) -> None:
    """Insert text before a unique anchor, unless it is already there."""
    source = path.read_text(encoding="utf-8")
    if text in source:
        return
    if source.count(anchor) != 1:
        raise SystemExit(f"{path} does not match the expected RoboDojo version. Nothing was added to it.")
    path.write_text(source.replace(anchor, text + anchor), encoding="utf-8")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    root = Path(sys.argv[1]).expanduser().resolve()
    manager = root / "env/robot_manager/robot_manager.py"
    if not manager.is_file():
        raise SystemExit(f"{root} is not a RoboDojo checkout")

    shutil.copytree(HERE / "overlay", root, dirs_exist_ok=True)
    insert_before(
        manager, '    "x5": {\n',
        '    "yam": {\n        "module": "yam",\n        "classes": ("YAM",),\n    },\n',
    )
    insert_before(manager, '    "x5": "x5",\n', '    "yam": "yam",\n')
    insert_before(root / "env_cfg/camera/template.py", "PINHOLE = {", CAMERA)
    insert_before(root / "env/camera_manager/camera_manager.py", '    "d435": D435,\n', '    "D405_YAM": D405_YAM,\n')

    info_path = root / "env_cfg/robot/_robot_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["dual_yam"] = {"arm_dim": [6, 6], "ee_dim": [1, 1]}
    info_path.write_text(json.dumps(info, indent=4) + "\n", encoding="utf-8")

    # YAM reuses the X5 object layouts, so both robots are tested on the same scenes.
    layouts = root / "Assets/Eval_Layout/RoboDojo"
    if not (layouts / "arx_x5").is_dir():
        print("Robot files added. Download the RoboDojo assets, then run this again to link the object layouts.")
        return
    link = layouts / "yam"
    if not link.exists():
        link.symlink_to("arx_x5", target_is_directory=True)
    print(f"YAM added to {root}")


if __name__ == "__main__":
    main()
