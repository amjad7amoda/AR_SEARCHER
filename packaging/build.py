"""Build and smoke-test one native portable archive. Run on the target OS."""
from pathlib import Path
from importlib.metadata import distribution
import os
import sysconfig
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
NAME = "AR-Searcher"
WINDOWS = sys.platform == "win32"
SYSTEM = "Windows" if WINDOWS else "Linux"


def include_notices(bundle):
    notices = bundle / "licenses"
    shutil.copytree(ROOT / "packaging/licenses", notices, dirs_exist_ok=True)
    for folder in (Path(sysconfig.get_path("stdlib")), Path(sys.base_prefix)):
        if (folder / "LICENSE.txt").exists():
            shutil.copyfile(folder / "LICENSE.txt", notices / "Python.txt")
            break
    versions = [f"Python {platform.python_version()}"]
    packages = ["numpy", "opencv-python-headless", "matplotlib", "pillow", "shiboken6",
                "PySide6-Essentials", "fonttools", "cycler", "contourpy", "kiwisolver",
                "packaging", "python-dateutil", "pyparsing"]
    if WINDOWS:
        packages.append("PySide6-Addons")
    for package in packages:
        dist = distribution(package)
        versions.append(f"{package} {dist.version}")
        for file in dist.files or []:
            if file.name.lower().startswith(("license", "copying", "notice")) and ".." not in file.parts:
                source = file.locate()
                if source.is_file():
                    dest = notices / package / file
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, dest)
    (notices / "versions.txt").write_text("\n".join(versions), encoding="utf-8")


def build():
    if sys.platform not in ("win32", "linux") or platform.machine().lower() not in ("amd64", "x86_64"):
        raise SystemExit("Build on Windows x64 or Linux x86_64.")
    os.chdir(ROOT)
    dist = ROOT / "dist" / SYSTEM
    work = ROOT / "build" / SYSTEM
    work.mkdir(parents=True, exist_ok=True)
    args = [
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--windowed",
        "--name", NAME, "--paths", "src", "--distpath", str(dist),
        "--workpath", str(work), "--specpath", str(work), "--noupx",
        "--exclude-module", "matplotlib.pyplot", "--exclude-module", "tkinter",
    ]
    if WINDOWS:
        args += ["--icon", str(ROOT / "packaging/app.ico")]
    else:
        args += ["--exclude-module", "PySide6.QtMultimedia"]
    for file in ("en_grids/example_1.png", "videos/test_video.mp4", "ar_grids/1.png",
                 "ar_grids/2.png", "words/arabic_animals.txt", "words/arabic_vocabulary.txt",
                 "words/example.txt"):
        source = ROOT / "data" / file
        args += ["--add-data", f"{source}:data/{source.parent.name}"]
    subprocess.run([*args, "packaging/desktop.py"], check=True)
    executable = dist / NAME / (NAME + ".exe" if WINDOWS else NAME)
    with tempfile.TemporaryDirectory() as cwd:
        subprocess.run([str(executable), "--self-test"], cwd=cwd, check=True, timeout=120,
                       env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    include_notices(dist / NAME)
    archive = ROOT / "dist" / f"{NAME}-{SYSTEM}-x64"
    print(shutil.make_archive(str(archive), "zip" if WINDOWS else "gztar", dist, NAME))


if __name__ == "__main__":
    build()
