"""Build the out-of-process DPI-aware C# UI Automation helper (bin/UiaHelper.exe)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from build_launcher import find_csc_compiler

REPO_ROOT = Path(__file__).resolve().parent.parent
HELPER_CS = REPO_ROOT / "scripts" / "UiaHelper.cs"
OUTPUT_EXE = REPO_ROOT / "bin" / "UiaHelper.exe"


def find_wpf_dir() -> Path:
    candidates = [
        Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\WPF"),
        Path(r"C:\Windows\Microsoft.NET\Framework\v4.0.30319\WPF"),
    ]
    ref_base = Path(r"C:\Program Files (x86)\Reference Assemblies\Microsoft\Framework\.NETFramework")
    if ref_base.exists():
        for ver in sorted(ref_base.glob("v4.*"), reverse=True):
            candidates.append(ver)
    for path in candidates:
        if (path / "UIAutomationClient.dll").exists() and (path / "UIAutomationTypes.dll").exists():
            return path
    raise FileNotFoundError("Could not locate UIAutomationClient.dll / UIAutomationTypes.dll.")


def build() -> Path:
    csc = find_csc_compiler()
    wpf_dir = find_wpf_dir()
    OUTPUT_EXE.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(csc),
        "/nologo",
        "/target:exe",
        "/optimize+",
        f"/r:{wpf_dir / 'UIAutomationClient.dll'}",
        f"/r:{wpf_dir / 'UIAutomationTypes.dll'}",
        f"/r:{wpf_dir / 'WindowsBase.dll'}",
        "/r:System.Web.Extensions.dll",
        f"/out:{OUTPUT_EXE}",
        str(HELPER_CS),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"csc.exe failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    return OUTPUT_EXE


def main() -> None:
    exe = build()
    print(f"Built: {exe} ({exe.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
