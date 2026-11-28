"""Build hook that compiles the local browser UI during `pip install`."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
OUT_INDEX = ROOT / "src" / "depthposekit" / "web" / "index.html"


def _web_sources_newer_than(target: Path) -> bool:
    if not target.is_file():
        return True
    target_mtime = target.stat().st_mtime
    watched = [
        WEB_DIR / "index.html",
        WEB_DIR / "package.json",
        WEB_DIR / "package-lock.json",
        WEB_DIR / "vite.config.js",
    ]
    src_dir = WEB_DIR / "src"
    if src_dir.is_dir():
        watched.extend(p for p in src_dir.rglob("*") if p.is_file())
    return any(p.is_file() and p.stat().st_mtime > target_mtime for p in watched)


def _run_npm(args: list[str]) -> None:
    env = os.environ.copy()
    try:
        import nodejs_wheel
        from nodejs_wheel.executable import ROOT_DIR

        bin_dir = ROOT_DIR if os.name == "nt" else os.path.join(ROOT_DIR, "bin")
        env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
        rc = nodejs_wheel.npm(args, env=env)
        if rc != 0:
            raise RuntimeError(f"Bundled npm exited with code {rc}: npm {' '.join(args)}")
        return
    except ImportError:
        pass

    system_npm = shutil.which("npm")
    if system_npm is None:
        raise RuntimeError(
            "Could not find bundled nodejs-wheel-binaries or system `npm` to build the browser UI. "
            "Install with standard build isolation (`pip install \".[depthpro2]\"`), install "
            "`nodejs-wheel-binaries>=22.13`, or install Node.js 22.13+."
        )
    subprocess.run([system_npm, *args], env=env, check=True)


def build_web_ui() -> None:
    if not (WEB_DIR / "package.json").is_file():
        return
    force = os.environ.get("DEPTHPOSEKIT_REBUILD_WEB", "").strip().lower() in {"1", "true", "yes"}
    if not force and not _web_sources_newer_than(OUT_INDEX):
        return
    if not (WEB_DIR / "node_modules").is_dir():
        _run_npm(["--prefix", str(WEB_DIR), "ci", "--no-audit", "--no-fund"])
    _run_npm(["--prefix", str(WEB_DIR), "run", "build"])
    if not OUT_INDEX.is_file():
        raise RuntimeError(f"Expected compiled browser UI at {OUT_INDEX}, but it was not created.")


class BuildPyWithWebUI(_build_py):
    def run(self) -> None:
        build_web_ui()
        # Clear any cached data_files so newly compiled src/depthposekit/web/* assets are included.
        self.__dict__.pop("data_files", None)
        super().run()


setup(cmdclass={"build_py": BuildPyWithWebUI})
