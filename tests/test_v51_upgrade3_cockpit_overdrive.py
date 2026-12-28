"""Upgrade 3 tests: Telemetry (GPU temp/drives), Overdrive Crimson Eye mode & HUD settings drawer."""

from __future__ import annotations

import os
from types import SimpleNamespace

from jarvis.commands.registry import create_default_registry
from jarvis.commands.stark_lab import StarkLabPlugin
from jarvis.config import JarvisConfig
from jarvis.services.telemetry import (
    collect_system_telemetry,
    find_low_disk_drives,
    get_gpu_temp_c,
    list_disk_drives,
)


def test_telemetry_gpu_and_drives_helpers() -> None:
    def _fake_smi(*_a, **_kw):
        return SimpleNamespace(returncode=0, stdout="54\n")

    assert get_gpu_temp_c(run_cmd=_fake_smi, use_cache=False) == 54

    def _missing_smi(*_a, **_kw):
        raise FileNotFoundError("nvidia-smi missing")

    assert get_gpu_temp_c(run_cmd=_missing_smi, use_cache=False) is None

    parts = [
        SimpleNamespace(mountpoint="C:\\", opts="rw,fixed"),
        SimpleNamespace(mountpoint="D:\\", opts="rw,fixed"),
        SimpleNamespace(mountpoint="E:\\", opts="cdrom"),
    ]
    usages = {
        "C:\\": SimpleNamespace(free=14 * 1024**3, total=200 * 1024**3, percent=93.0),
        "D:\\": SimpleNamespace(free=120 * 1024**3, total=500 * 1024**3, percent=76.0),
    }
    drives = list_disk_drives(partitions_fn=lambda all=False: parts, usage_fn=lambda m: usages[m])
    assert len(drives) == 2
    low = find_low_disk_drives(20.0, partitions_fn=lambda all=False: parts, usage_fn=lambda m: usages[m])
    assert len(low) == 1 and low[0]["mount"] == "C:\\"

    tel = collect_system_telemetry(
        run_cmd=_fake_smi,
        partitions_fn=lambda all=False: parts,
        usage_fn=lambda m: usages[m],
    )
    assert tel["gpu_temp_c"] == 54
    assert len(tel["drives"]) == 2


def test_stark_lab_overdrive_action_and_regex() -> None:
    states: list[bool] = []
    p = StarkLabPlugin(set_overdrive_fn=lambda en: (states.append(en) or en))
    assert p.execute({"action": "set_overdrive", "enabled": True}).data["overdrive"] is True
    assert p.execute({"action": "set_overdrive", "enabled": False}).data["overdrive"] is False
    assert states == [True, False]

    reg = create_default_registry(JarvisConfig())
    m_on = reg.match_direct("turn on overdrive mode")
    assert m_on is not None and m_on[0].spec.name == "stark_lab" and m_on[1]["enabled"] is True
    m_off = reg.match_direct("disable crimson eye")
    assert m_off is not None and m_off[0].spec.name == "stark_lab" and m_off[1]["enabled"] is False


def test_orb_overdrive_and_hud_settings_drawer_render() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QApplication
    from jarvis.ui.hud import HolographicHUDWidget
    from jarvis.ui.orb import JarvisOrbWidget

    _app = QApplication.instance() or QApplication([])
    orb = JarvisOrbWidget(orb_size=72, persona="jarvis")
    orb.set_overdrive(True)
    pix = QPixmap(orb.width(), orb.height())
    orb.render(pix)
    assert orb._overdrive is True
    orb.stop()

    hud = HolographicHUDWidget(
        persona="jarvis",
        telemetry_provider=lambda: {
            "cpu": 22.0,
            "ram": 48.0,
            "battery": "88%",
            "gpu_temp_c": 46,
            "drives": [{"mount": "C:\\", "free_gb": 84.0, "total_gb": 500.0, "percent": 83.0}],
        },
    )
    hud.refresh_telemetry()
    assert "46°C" in hud._drives_lbl.text()
    assert "84GB free" in hud._drives_lbl.text()

    assert hud._settings_drawer.isVisible() is False
    assert hud.toggle_settings_drawer() is True
    assert hud.height() > 500

    overdrive_events: list[bool] = []
    hud.toggle_overdrive_requested.connect(overdrive_events.append)
    hud._overdrive_chk.setChecked(True)
    assert overdrive_events == [True]

    hud._dimmer_slider.setValue(70)
    assert hud._bg_alpha < 200

    hud.set_overdrive(True)
    assert "OVERDRIVE" in hud._title_lbl.text()
    hpix = QPixmap(hud.width(), hud.height())
    hud.render(hpix)
    hud.stop()
