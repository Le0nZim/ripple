#!/usr/bin/env python3
"""Build the RIPPLE installer for this computer's operating system.

    Windows   dist/RIPPLE-Windows-x64.exe
    macOS     dist/RIPPLE-macOS-AppleSilicon.dmg or dist/RIPPLE-macOS-Intel.dmg
    Linux     dist/RIPPLE-Linux-x64.deb

An installed RIPPLE carries everything it needs: a Java runtime (jlink), RIPPLE itself,
and a Python with the tracking engine's packages (python-build-standalone), so users
install nothing else. The installed launcher sets -Dripple.installed=true; RIPPLE then
keeps its settings in the user's data folder, starts the engine with its own Python
(RIPPLE_PYTHON), and offers new versions as downloads.

The release workflow (.github/workflows/release.yml) runs this on each OS. Locally:

    mvn -B -DskipTests package
    python3 packaging/build_installer.py --version 1.1.0

Needs JDK 17 or newer with jlink and jpackage (JAVA_HOME, or on PATH). The Windows .exe
is made with Inno Setup 6 (ISCC on PATH, in its default folder, or set ISCC) from the program
folder jpackage makes; a Linux .deb needs dpkg-deb and fakeroot.
Only the standard library is used, so any Python 3.8+ can run this script.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Relocatable CPython builds: https://github.com/astral-sh/python-build-standalone
# Python 3.11 matches the conda environment of source installs (conda/environment.yml).
PBS_RELEASE = "20261110"
PBS_PYTHON = "3.11.18"
PBS_SHA256 = {
    "x86_64-unknown-linux-gnu": "3288c54cea3db350052019b3f8b558dd8a3da8afa6fda573f5fd2bcb37635b4a",
    "aarch64-apple-darwin": "3afb0567b2a2b30b3a7341bd143cb4e8a69f3d8e95d4641218eaa45f0fabbd07",
    "x86_64-apple-darwin": "c2e4b51e535ead2e526b8974909a1b1e00fbc2ebe2281087b9b8b14dad0cad5d",
    "x86_64-pc-windows-msvc": "f31751f4a8483f5ac7cd77ad83f8dfb80d9f2a7245bff1585e27516c777fb46f",
}

# The Java modules RIPPLE uses (Swing, HTTP for update checks, TLS) plus locale and charset data.
JAVA_MODULES = ",".join([
    "java.se", "jdk.crypto.ec", "jdk.charsets", "jdk.localedata", "jdk.unsupported",
    "jdk.zipfs", "jdk.accessibility", "jdk.management",
])

# Not needed by the installed engine: mediapy reads AVI files only through an ffmpeg
# program, which the installers do not ship (video_batch.read_avi uses OpenCV instead).
SKIPPED_REQUIREMENTS = ("mediapy",)

# RIPPLE uses only OpenCV's main modules (DIS optical flow is in the video module), so the
# installers take the main build, about 100 MB smaller than the contrib build source installs
# have. (Swapping the two inside an existing environment can break cv2, so source installs
# keep theirs.)
REPLACED_REQUIREMENTS = {"opencv-contrib-python-headless": "opencv-python-headless"}


def log(message: str) -> None:
    print(f"[build] {message}", flush=True)


def run(cmd, **kwargs) -> None:
    log("$ " + " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True, **kwargs)


def target() -> tuple[str, str, str]:
    """(python-build-standalone triple, jpackage type, installer file name) for this machine."""
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Windows" and machine in ("amd64", "x86_64"):
        return "x86_64-pc-windows-msvc", "exe", "RIPPLE-Windows-x64.exe"
    if system == "Darwin":
        if machine in ("arm64", "aarch64"):
            return "aarch64-apple-darwin", "dmg", "RIPPLE-macOS-AppleSilicon.dmg"
        return "x86_64-apple-darwin", "dmg", "RIPPLE-macOS-Intel.dmg"
    if system == "Linux" and machine in ("x86_64", "amd64"):
        return "x86_64-unknown-linux-gnu", "deb", "RIPPLE-Linux-x64.deb"
    sys.exit(f"There is no RIPPLE installer for {system} {machine}.")


def java_tool(name: str) -> Path:
    exe = name + (".exe" if os.name == "nt" else "")
    home = os.environ.get("JAVA_HOME")
    if home and (Path(home) / "bin" / exe).exists():
        return Path(home) / "bin" / exe
    found = shutil.which(name)
    if found:
        return Path(found)
    sys.exit(f"{name} not found: install JDK 17 or newer and set JAVA_HOME.")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_python(triple: str, cache: Path) -> Path:
    name = f"cpython-{PBS_PYTHON}+{PBS_RELEASE}-{triple}-install_only_stripped.tar.gz"
    archive = cache / name
    if not archive.exists() or sha256(archive) != PBS_SHA256[triple]:
        url = f"https://github.com/astral-sh/python-build-standalone/releases/download/{PBS_RELEASE}/{name}"
        log(f"downloading {url}")
        cache.mkdir(parents=True, exist_ok=True)
        partial = archive.with_suffix(".part")
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=120) as response, open(partial, "wb") as out:
                    shutil.copyfileobj(response, out)
                break
            except OSError as e:
                if attempt == 2:
                    raise
                log(f"download failed ({e}); retrying")
                time.sleep(5)
        partial.replace(archive)
    actual = sha256(archive)
    if actual != PBS_SHA256[triple]:
        sys.exit(f"{name}: SHA-256 {actual} does not match the pinned {PBS_SHA256[triple]}")
    return archive


def bundled_python(stage: Path) -> Path:
    return stage / "python" / ("python.exe" if os.name == "nt" else "bin/python3")


def install_python(stage: Path, archive: Path, build: Path) -> Path:
    log("unpacking Python")
    with tarfile.open(archive) as tar:
        if sys.version_info >= (3, 12):
            tar.extractall(stage, filter="tar")
        else:
            tar.extractall(stage)  # our own pinned archive (checked above)
    python = bundled_python(stage)
    lines = []
    for line in (ROOT / "requirements" / "requirements.txt").read_text(encoding="utf-8").splitlines():
        package = line.strip().split(";")[0].strip().lower()
        if package and not package.startswith("#") and not package.startswith(SKIPPED_REQUIREMENTS):
            for old, new in REPLACED_REQUIREMENTS.items():
                if package.startswith(old):
                    line = new + line.strip()[len(old):]
            lines.append(line)
    requirements = build / "requirements-installer.txt"
    requirements.write_text("\n".join(lines) + "\n", encoding="utf-8")
    run([python, "-m", "pip", "install", "--no-cache-dir", "--no-warn-script-location",
         "--disable-pip-version-check", "-r", requirements])
    # Package test suites are not needed to run (about a third of the size).
    site = next(p for p in (stage / "python").rglob("site-packages") if p.is_dir())
    removed = 0
    for tests in sorted(site.rglob("tests"), key=lambda p: len(p.parts), reverse=True):
        if tests.is_dir():
            shutil.rmtree(tests)
            removed += 1
    log(f"removed {removed} package test folders")
    flatten_symlinks(stage / "python")
    trim_python(stage / "python")
    return python


def python_lib(python_dir: Path) -> Path:
    return python_dir / "Lib" if os.name == "nt" else next((python_dir / "lib").glob("python3.*"))


def trim_python(python_dir: Path) -> None:
    """Drops what the engine never uses (pip, Tk, IDLE, headers): fewer files make installing and
    uninstalling faster. Type stubs (.pyi) stay: scikit-image reads its own at import time."""
    lib = python_lib(python_dir)
    site = lib / "site-packages"
    doomed = [lib / n for n in ("ensurepip", "idlelib", "tkinter", "turtledemo", "test", "lib2to3", "pydoc_data")]
    doomed += [site / n for n in ("pip", "setuptools", "_distutils_hack", "pkg_resources", "distutils-precedence.pth")]
    doomed += list(site.glob("pip-*.dist-info")) + list(site.glob("setuptools-*.dist-info"))
    doomed += [python_dir / n for n in ("include", "share", "libs", "tcl", "Scripts")]
    if os.name == "nt":
        doomed += [python_dir / "DLLs" / n for n in ("_tkinter.pyd", "tcl86t.dll", "tk86t.dll")]
    else:
        doomed += [p for p in (python_dir / "lib").iterdir()
                   if p.name.startswith(("tcl", "tk", "itcl", "thread", "libtcl", "libtk", "pkgconfig"))]
        doomed += list((lib / "lib-dynload").glob("_tkinter*"))
        doomed += [p for p in (python_dir / "bin").iterdir() if p.name != "python3"]
    doomed += [p for p in python_dir.rglob("__pycache__") if p.is_dir()]
    count = 0
    for path in doomed:
        if path.is_dir():
            count += sum(1 for _ in path.rglob("*"))
            shutil.rmtree(path)
        elif path.exists():
            count += 1
            path.unlink()
    left = sum(1 for p in python_dir.rglob("*") if p.is_file())
    log(f"trimmed {count} unused files from the bundled Python; {left} files left")


def compile_python(stage: Path, python: Path) -> None:
    """Hash-based .pyc files stay valid whatever file times an installer sets, so the installed
    engine never compiles into its own folder (it also runs with PYTHONDONTWRITEBYTECODE)."""
    for target in (python_lib(stage / "python"), stage / "src" / "main" / "python"):
        result = subprocess.run([str(python), "-m", "compileall", "-q", "-f", "-j", "0",
                                 "--invalidation-mode", "unchecked-hash", str(target)])
        if result.returncode:
            log(f"note: some files in {target} did not compile (code {result.returncode})")


def files_under(root: Path) -> set:
    return {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}


def flatten_symlinks(python_dir: Path) -> None:
    """jpackage copies each symlink as a full file (bin/python, python3 and python3.11 would be
    three 20 MB copies): make bin/python3 the interpreter itself and drop the symlinks, which
    only serve development (man pages, pkg-config, other command names, the terminal database)."""
    python3 = python_dir / "bin" / "python3"
    if python3.is_symlink():
        real = python3.resolve()
        python3.unlink()
        real.rename(python3)
    links = [p for p in python_dir.rglob("*") if p.is_symlink()]
    for link in links:
        link.unlink()
    log(f"removed {len(links)} symlinks")


def stage_app(stage: Path, version: str) -> None:
    jar = ROOT / "target" / "ripple.jar"
    if not jar.exists():
        sys.exit("target/ripple.jar is missing: run `mvn -B -DskipTests package` first.")
    shutil.copy2(jar, stage / "ripple.jar")
    shutil.copy2(ROOT / "config.properties", stage / "config.properties")
    shutil.copy2(ROOT / "LICENCE", stage / "LICENCE")
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
    shutil.copytree(ROOT / "icons", stage / "icons", ignore=ignore)
    shutil.copytree(ROOT / "src" / "main" / "python", stage / "src" / "main" / "python", ignore=ignore)
    scripts = stage / "scripts"
    scripts.mkdir()
    for name in ("run_persistent_tracking.sh", "run_persistent_tracking.bat"):
        shutil.copy2(ROOT / "scripts" / name, scripts / name)
    shutil.copytree(ROOT / "scripts" / "lib", scripts / "lib", ignore=ignore)
    (scripts / "run_persistent_tracking.sh").chmod(0o755)
    commit = os.environ.get("GITHUB_SHA", "")
    if not commit:
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                    check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            commit = ""
    (scripts / "lib" / "ripple-version.properties").write_text(
        "# RIPPLE installer build\n"
        f"version={version}\n"
        f"commit={commit}\n"
        f"date={datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}\n",
        encoding="utf-8")


def self_test(stage: Path, python: Path) -> None:
    """The installed engine must import, pass the engine's tests, and start and stop."""
    run([python, "-c", "import cv2, numpy, scipy, skimage, tifffile, PIL, psutil; "
                       "print('engine packages:', 'numpy', numpy.__version__, 'opencv', cv2.__version__)"])
    before = files_under(stage)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    run([python, "-m", "unittest", "discover", "-s", ROOT / "src" / "test" / "python", "-p", "test_*.py"],
        cwd=ROOT, env=env)
    log("starting the engine the way installed RIPPLE does")
    with tempfile.TemporaryDirectory(prefix="ripple-selftest-") as tmp:
        env = dict(env, RIPPLE_PYTHON=str(python), LOG_FILE=str(Path(tmp) / "engine.log"))
        if os.name == "nt":
            env.update(RIPPLE_TRANSPORT="tcp", SOCKET_HOST="127.0.0.1", SOCKET_PORT="9871")
            script = ["cmd.exe", "/c", stage / "scripts" / "run_persistent_tracking.bat"]
        else:
            env.update(RIPPLE_TRANSPORT="unix", SOCKET_PATH=str(Path(tmp) / "engine.sock"))
            script = ["bash", stage / "scripts" / "run_persistent_tracking.sh"]
        clip = ROOT / "src" / "main" / "resources" / "tutorial" / "jellyfish_neurons.tif"
        try:
            run(script + ["start"], env=env, timeout=300)
            run(script + ["ping"], env=env, timeout=60)
            # Real work on the tutorial clip: optical flow, then a track from one click.
            run(script + ["compute_flow", "--tiff", clip, "--output-dir", tmp], env=env, timeout=600)
            track = Path(tmp) / "track.json"
            run(script + ["track_seed", "--tiff", clip, "--seed-x", "48", "--seed-y", "72", "--seed-frame", "0",
                          "--output-path", track], env=env, timeout=600)
            if not track.exists() or track.stat().st_size == 0:
                sys.exit("the installed engine did not write a track")
            log(f"installed engine tracked the tutorial neuron: {track.stat().st_size} bytes of track JSON")
        finally:
            subprocess.run([str(c) for c in script + ["stop"]], env=env, timeout=120)
            log_file = Path(env["LOG_FILE"])
            if log_file.exists():
                print(log_file.read_text(encoding="utf-8", errors="replace")[-3000:])
    written = sorted(files_under(stage) - before)
    if written:
        sys.exit("the installed engine wrote into its own folder (uninstalling would leave them): "
                 + ", ".join(written[:20]))
    log("the installed engine wrote nothing into its own folder")


def find_iscc() -> Path:
    candidates = [os.environ.get("ISCC"), shutil.which("iscc")]
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        if base:
            candidates.append(os.path.join(base, "Inno Setup 6", "ISCC.exe"))
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return Path(candidate)
    sys.exit("Inno Setup 6 (ISCC.exe) not found: install it (https://jrsoftware.org/isinfo.php) or set ISCC.")


def package(stage: Path, build: Path, kind: str, version: str) -> Path:
    runtime = build / "runtime"
    run([java_tool("jlink"), "--add-modules", JAVA_MODULES, "--strip-debug", "--no-man-pages",
         "--no-header-files", "--output", runtime])
    out = build / "jpackage"
    common = [java_tool("jpackage"), "--name", "RIPPLE", "--app-version", version,
              "--vendor", "RIPPLE", "--description", "Point tracking and annotation for microscopy videos",
              "--copyright", "MIT License", "--input", stage, "--main-jar", "ripple.jar",
              "--main-class", "com.ripple.VideoAnnotationTool", "--runtime-image", runtime,
              "--java-options", "-Dripple.installed=true", "--dest", out, "--verbose"]
    if kind == "exe":
        # jpackage makes the program folder; Inno Setup packs it into a per-user installer that
        # installs and uninstalls quickly, carries RIPPLE's artwork, and removes everything.
        run(common + ["--type", "app-image", "--icon", ROOT / "icons" / "ripple.ico"])
        inno = build / "inno"
        run([find_iscc(), f"/DAppVersion={version}", f"/DAppImage={out / 'RIPPLE'}", f"/DOutputDir={inno}",
             ROOT / "packaging" / "windows" / "ripple.iss"])
        return inno / "RIPPLE-Windows-x64.exe"
    if kind == "dmg":
        # No click-through licence: the MIT licence asks for no acceptance (it ships inside the app),
        # and opening the disk image should not stop at an agreement.
        run(common + ["--type", "dmg", "--icon", ROOT / "icons" / "ripple.icns",
                      "--mac-package-identifier", "io.github.le0nzim.ripple", "--mac-package-name", "RIPPLE"])
    else:
        run(common + ["--type", "deb", "--license-file", ROOT / "LICENCE", "--icon", ROOT / "icons" / "ripple.png",
                      "--resource-dir", ROOT / "packaging" / "linux", "--linux-shortcut",
                      "--linux-menu-group", "Science", "--linux-app-category", "science",
                      "--linux-package-name", "ripple"])
    made = [p for p in out.iterdir() if p.suffix == "." + kind]
    if len(made) != 1:
        sys.exit(f"expected one .{kind} in {out}, found {made}")
    return made[0]


def main() -> None:
    # Windows consoles default to cp1252, which cannot print the engine's log symbols (such as ✓).
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", required=True, help="numeric version, for example 1.1.0")
    parser.add_argument("--skip-tests", action="store_true", help="do not run the engine self-test")
    args = parser.parse_args()
    version = args.version.lstrip("vV")
    if not all(part.isdigit() for part in version.split(".")):
        sys.exit(f"--version must be numbers and dots (jpackage needs that), not {args.version}")
    triple, kind, file_name = target()
    build = ROOT / "build" / "installer"
    stage = build / "stage"
    if stage.exists():
        shutil.rmtree(stage)
    for old in ("runtime", "jpackage", "inno"):
        if (build / old).exists():
            shutil.rmtree(build / old)
    stage.mkdir(parents=True)
    archive = download_python(triple, ROOT / "build" / "cache")
    python = install_python(stage, archive, build)
    stage_app(stage, version)
    compile_python(stage, python)
    if not args.skip_tests:
        self_test(stage, python)
    installer = package(stage, build, kind, version)
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    final = dist / file_name
    shutil.move(str(installer), final)
    digest = sha256(final)
    (dist / (file_name + ".sha256")).write_text(f"{digest}  {file_name}\n", encoding="utf-8")
    log(f"done: {final} ({final.stat().st_size / 1048576:.0f} MB, SHA-256 {digest})")


if __name__ == "__main__":
    main()
