#!/usr/bin/env python3
"""Build the optional Rust numerical kernels and install them for ctypes.

Usage:
    python tools/build_rust.py
    HANDTRACK_RUST=0 python main.py       # force the Python fallback
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_tool(name: str) -> str | None:
    configured = os.environ.get(name.upper())
    if configured:
        return configured
    found = shutil.which(name)
    if found:
        return found
    # Useful in the repository's self-contained development environment.
    candidate = ROOT.parent / ".venv" / "bin" / name
    return str(candidate) if candidate.exists() else None


def main() -> int:
    cargo = find_tool("cargo")
    rustc = find_tool("rustc")
    if not cargo or not rustc:
        print("Rust toolchain not found. Install rustc and cargo, or set CARGO/RUSTC.", file=sys.stderr)
        return 1
    env = os.environ.copy()
    env["RUSTC"] = rustc
    env["CARGO_NET_OFFLINE"] = "true"
    # Some minimal rustc wheels omit rust-lld.  Use the system GNU linker in
    # that case; regular Rust installations keep their default linker setup.
    try:
        sysroot = Path(subprocess.check_output([rustc, "--print", "sysroot"], text=True).strip())
        has_lld = any((sysroot / "lib" / "rustlib").glob("*/bin/rust-lld"))
    except (OSError, subprocess.CalledProcessError):
        has_lld = True
    if sys.platform.startswith("linux") and not has_lld and shutil.which("cc"):
        flags = "-C linker=cc -C linker-flavor=gcc -C linker-features=-lld -C link-self-contained=no"
        env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") + " " + flags).strip()
    manifest = ROOT / "rust" / "Cargo.toml"
    subprocess.run([cargo, "build", "--release", "--manifest-path", str(manifest)], check=True, env=env)
    if sys.platform == "win32":
        library_name = "handtrack_rust.dll"
    elif sys.platform == "darwin":
        library_name = "libhandtrack_rust.dylib"
    else:
        library_name = "libhandtrack_rust.so"
    source = ROOT / "rust" / "target" / "release" / library_name
    destination_dir = ROOT / "handtrack" / "native"
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / library_name
    shutil.copy2(source, destination)
    print(f"Rust kernels built: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
