"""右側選項的滑鼠停留說明、可拖曳的右側面板。"""

from __future__ import annotations

from conftest import pump

from apu_astro.studio import tips
from apu_astro.studio.tools import REGISTRY, get


def test_every_control_has_a_tip():
    """每個工具的每個選項（分組標題以外）都有中英文說明。"""
    get("color_cal")                                    # 載入所有工具
    missing = []
    for kind, tool in REGISTRY.items():
        for c in tool.controls():
            if c["type"] == "section":
                continue
            t = tips.get(kind, c.get("key") or c["type"]) or c.get("help")
            if t is None or not t.zh.strip() or not t.en.strip():
                missing.append((kind, c.get("key"), c["type"]))
    assert not missing


def test_tips_have_no_stale_keys():
    """說明表裡的鍵都對得到現有的選項（改名、刪掉選項時一起改）。"""
    get("color_cal")
    keys = {(k, c.get("key") or c["type"]) for k, tool in REGISTRY.items() for c in tool.controls()}
    keys |= {("mask", k) for k in ("mode", "lo", "hi", "pick", "hue", "width", "brush", "feather", "invert")}
    assert set(tips.TIPS) <= keys


def test_inspector_resizable_and_tooltips(app, window, tmp_path):
    import numpy as np
    from astropy.io import fits
    from PySide6.QtWidgets import QSplitter
    from apu_astro.settings import load_settings
    img = tmp_path / "x.fits"
    rng = np.random.default_rng(0)
    fits.writeto(img, (0.1 + 0.01 * rng.standard_normal((3, 120, 160))).astype(np.float32))
    window.step.set("process")
    page = window.page("process")
    page.open_paths([img])
    pump(app, 30.0, lambda: page.chain.source is not None and not page.loading)
    kinds = [s.kind for s in page.chain.steps]
    page.select(kinds.index("color_cal"))
    pump(app, 0.3)
    texts = [w.toolTip() for w in page.inspector.widget().findChildren(type(page.inspector.widget()))
             if w.toolTip()]
    assert any("天空背景" in t for t in texts)       # 背景中性化的說明
    sp = page.inspector.parentWidget()
    assert isinstance(sp, QSplitter)
    last = sp.count() - 1                           # 右側面板左邊那條分隔線
    sp.moveSplitter(sp.width() - 500, last)
    sp.splitterMoved.emit(sp.width() - 500, last)
    widths = load_settings().get("panel_widths") or {}
    assert int(widths.get("process", 0)) >= 400 and "process.left" in widths
    for key in ("pick", "stack"):
        assert window.page(key).findChildren(QSplitter)
