"""Upgrade 2 tests: ITACHI Visual Explainer card window & Wikipedia plugin."""

from __future__ import annotations

import io
import os
from unittest.mock import MagicMock

from PIL import Image

from jarvis.commands.explainer import VisualExplainerPlugin
from jarvis.commands.registry import create_default_registry
from jarvis.config import JarvisConfig


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (30, 120, 200)).save(buf, format="PNG")
    return buf.getvalue()


def test_visual_explainer_plugin_wikipedia_offline_and_regex() -> None:
    shown: list[dict] = []
    sample_png = _png_bytes()

    def _fake_get(url: str, **_kw):
        resp = MagicMock()
        resp.status_code = 200
        if "wikipedia.org/api/rest_v1" in url:
            resp.json.return_value = {
                "title": "Black hole",
                "extract": "A black hole is a region of spacetime with extreme gravity. Nothing can escape its event horizon. They form from collapsing massive stars.",
                "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Black_hole"}},
                "thumbnail": {"source": "https://upload.wikimedia.org/bh.png"},
            }
        else:
            resp.content = sample_png
        return resp

    plugin = VisualExplainerPlugin(on_show_explainer=shown.append, http_get=_fake_get)
    res = plugin.execute({"topic": "Black holes"})
    assert res.success is True
    assert res.data["title"] == "Black hole"
    assert res.data["has_image"] is True
    assert len(res.data["facts"]) >= 1
    assert shown and shown[-1]["image_bytes"] == sample_png

    # Offline / manual summary + facts mode (no web fetch).
    shown.clear()
    res_manual = plugin.execute(
        {
            "topic": "RTX 5080",
            "summary": "NVIDIA Blackwell flagship GPU.",
            "facts": "16 GB GDDR7 | 10,752 CUDA cores | 360W TGP",
            "fetch_web": False,
        }
    )
    assert res_manual.success is True
    assert len(res_manual.data["facts"]) == 3
    assert shown[-1]["title"] == "RTX 5080"

    # Direct regex matching inside full registry.
    reg = create_default_registry(JarvisConfig())
    m = reg.match_direct("explain RTX 5080 visually")
    assert m is not None and m[0].spec.name == "visual_explainer"
    assert m[1]["topic"].lower() == "rtx 5080"


def test_visual_explainer_widget_renders_and_highlights_cards() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QApplication
    from jarvis.ui.explainer import VisualExplainerWidget

    _app = QApplication.instance() or QApplication([])
    w = VisualExplainerWidget(persona="jarvis")
    w.show_topic(
        "RTX 5080",
        "High-end Blackwell GPU.",
        ["16 GB GDDR7", "360W TGP", "PCIe 5.0"],
        source="Wikipedia",
        image_bytes=_png_bytes(),
    )
    assert w.isVisible() is True
    assert len(w._cards) == 3
    w.highlight_card(1)
    assert w._highlighted_index == 1
    w.set_persona("ultron")
    w.set_overdrive(True)
    pix = QPixmap(w.width(), w.height())
    w.render(pix)
    w.stop()
    assert w.isVisible() is False
