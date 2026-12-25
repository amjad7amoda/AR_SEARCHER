"""Enumerate camera inputs without starting a capture stream."""
from pathlib import Path
import sys


def linux_cameras(root=Path("/sys/class/video4linux"), database=Path("/run/udev/data")):
    cameras = []
    for node in root.glob("video[0-9]*"):
        try:
            index = int(node.name[5:])
            name = (node / "name").read_text(errors="replace").strip()
            dev = (node / "dev").read_text().strip()
        except (OSError, ValueError):
            continue
        try:
            properties = (database / f"c{dev}").read_text(errors="replace").splitlines()
        except OSError:
            properties = []
        caps = next((p for p in properties if p.startswith("E:ID_V4L_CAPABILITIES=")), None)
        # Exclude metadata nodes. Loopback cameras can report output only
        # until their producer connects, even when later used for capture.
        if caps and ":capture:" not in caps and ":video_output:" not in caps:
            continue
        cameras.append((index, name))
    return sorted(cameras)


def list_cameras():
    if sys.platform.startswith("linux"):
        return linux_cameras()
    from PySide6.QtMultimedia import QMediaDevices
    return [(i, camera.description()) for i, camera in enumerate(QMediaDevices.videoInputs())]
