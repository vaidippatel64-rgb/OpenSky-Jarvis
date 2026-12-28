"""Build the lightweight native Windows Jarvis.exe launcher and Arc-Reactor icon."""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

REPO_ROOT = Path(__file__).resolve().parent.parent
ICON_PATH = REPO_ROOT / "assets" / "jarvis.ico"
LAUNCHER_CS = REPO_ROOT / "scripts" / "JarvisLauncher.cs"
REPO_EXE = REPO_ROOT / "Jarvis.exe"


def generate_jarvis_icon(ico_path: Path = ICON_PATH) -> Path:
    """Render a crisp 256x256 cyan Stark Arc-Reactor icon and save multi-size .ico."""
    size = 256
    cx = cy = size // 2
    base = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(base)

    # Dark circular housing disc with thin metallic rim.
    draw.ellipse((10, 10, size - 10, size - 10), fill=(8, 16, 26, 255), outline=(28, 72, 98, 255), width=6)

    # Soft cyan outer glow layer.
    glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    gdraw.ellipse((32, 32, size - 32, size - 32), outline=(0, 224, 255, 220), width=18)
    gdraw.ellipse((78, 78, size - 78, size - 78), fill=(0, 215, 255, 190))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=12))
    base = Image.alpha_composite(base, glow)
    draw = ImageDraw.Draw(base)

    # Outer precision reactor ring.
    draw.ellipse((34, 34, size - 34, size - 34), outline=(0, 218, 255, 255), width=10)
    draw.ellipse((54, 54, size - 54, size - 54), outline=(110, 244, 255, 210), width=3)

    # 8 segmented radial coil notches.
    for idx in range(8):
        angle = math.radians(idx * 45.0)
        x1 = cx + math.cos(angle) * 62
        y1 = cy + math.sin(angle) * 62
        x2 = cx + math.cos(angle) * 90
        y2 = cy + math.sin(angle) * 90
        draw.line((x1, y1, x2, y2), fill=(8, 16, 26, 255), width=7)

    # Inner reactor core.
    draw.ellipse((80, 80, size - 80, size - 80), fill=(18, 145, 185, 255), outline=(190, 250, 255, 255), width=5)
    draw.ellipse((98, 98, size - 98, size - 98), fill=(215, 252, 255, 255))

    # Crisp subtle triangular core highlight inspired by classic arc reactor.
    tri = [
        (cx, cy - 26),
        (cx + 24, cy + 16),
        (cx - 24, cy + 16),
    ]
    draw.polygon(tri, outline=(0, 175, 220, 235), width=4)

    ico_path.parent.mkdir(parents=True, exist_ok=True)
    sizes = [(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    base.save(ico_path, format="ICO", sizes=sizes)
    return ico_path


def find_csc_compiler() -> Path:
    candidates = [
        Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"),
        Path(r"C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe"),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("Could not locate .NET Framework csc.exe compiler.")


def resolve_desktop_dir() -> Path:
    onedrive_desktop = Path.home() / "OneDrive" / "Desktop"
    if onedrive_desktop.exists():
        return onedrive_desktop
    return Path.home() / "Desktop"


def build() -> tuple[Path, Path]:
    ico = generate_jarvis_icon(ICON_PATH)
    csc = find_csc_compiler()
    cmd = [
        str(csc),
        "/nologo",
        "/target:winexe",
        "/optimize+",
        f"/win32icon:{ico}",
        "/r:System.Windows.Forms.dll",
        f"/out:{REPO_EXE}",
        str(LAUNCHER_CS),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"csc.exe failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    desktop_exe = resolve_desktop_dir() / "Jarvis.exe"
    desktop_exe.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_EXE, desktop_exe)
    return (REPO_EXE, desktop_exe)


def main() -> None:
    repo_exe, desktop_exe = build()
    print(f"Icon: {ICON_PATH} ({ICON_PATH.stat().st_size} bytes)")
    print(f"Built: {repo_exe} ({repo_exe.stat().st_size} bytes)")
    print(f"Desktop: {desktop_exe} ({desktop_exe.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
