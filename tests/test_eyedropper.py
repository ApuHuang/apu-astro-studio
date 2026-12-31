"""滴管：選擇性色彩做在窄帶色盤之後，取的顏色要先照色盤轉過；這一步的輸入還沒算好時，算好了自動取，不會點了沒反應。"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import pump
from test_studio import _write_xisf

from apu_astro.studio import chain as ch
from apu_astro.studio import ops
from apu_astro.studio.tools import Ctx, get
from apu_astro.studio.tools import color as tcolor

GREEN = (0.33, 0.42, 0.32)          # 不太鮮豔：轉過色相也不會超出色域（被夾掉的話量到的色相會偏）


@pytest.mark.parametrize("palette", ["none", "sho_gold", "sho_orange", "hoo"])
def test_picked_hue_reaches_the_colour_under_the_palette(palette):
    tool = get("color_grade")
    img = np.ones((3, 8, 8), np.float32) * np.array(GREEN, np.float32)[:, None, None]
    hue, chroma = ops.oklab_hue(GREEN)
    params = {**tool.defaults(), "palette": palette, "sel_width": 20.0}
    plain = tool.apply(img, params, Ctx(1.0), False)
    seen = tcolor.hue_after_palette(hue, chroma, palette)
    assert seen == pytest.approx(ops.oklab_hue(tuple(plain[:, 4, 4]))[0], abs=1.0)
    picked = {**params, "sel_on": True, "sel_shift": 40.0, "sel_hue": round(seen)}
    out = tool.apply(img, picked, Ctx(1.0), False)
    assert np.abs(out - plain).max() > 0.03                        # 調得動
    if palette == "sho_gold":                                       # 以前填的是色盤之前的色相：完全沒作用
        old = tool.apply(img, {**picked, "sel_hue": round(hue)}, Ctx(1.0), False)
        assert np.abs(old - plain).max() < 1e-3


def _open(app, window, path, img):
    _write_xisf(path, img)
    window.step.set("process")
    page = window.page("process")
    page.full_preview.set(False)
    page.open_paths([path])
    pump(app, 30, lambda: page.chain.source is not None and not page.loading)
    page.chain.steps = [ch.new_step("stretch", method="stf"), ch.new_step("color_grade", palette="sho_gold")]
    page._structure_changed()
    page.select(1)
    return page


@pytest.fixture
def colour_page(app, window, tmp_path):
    rng = np.random.default_rng(1)
    img = 0.02 + rng.normal(0, 0.0005, (3, 120, 160)).astype(np.float32)
    img[1, 30:90, 40:120] += 0.02                                   # 中間一塊綠的
    page = _open(app, window, tmp_path / "g.xisf", img.astype(np.float32))
    yield page
    page.close_page()
    page.full_preview.set(True)


def test_click_fills_the_hue_after_the_palette(app, colour_page):
    page = colour_page
    pump(app, 30, lambda: page.chain.cached(1, "quick") is not None and page._job is None)
    page._toggle_tool("pick_sel")
    page.image.picked.emit(80.0, 60.0)
    step = page.chain.steps[1]
    raw = ops.oklab_hue(tuple(ch.display_of(page.chain.cached(0, "quick").state)[:, 60, 80]))
    assert step.params["sel_on"] and page._tool_mode is None
    assert step.params["sel_hue"] == pytest.approx(tcolor.hue_after_palette(*raw, "sho_gold"), abs=3)
    assert abs(step.params["sel_hue"] - raw[0]) > 20


def test_click_before_the_preview_is_ready(app, colour_page):
    page = colour_page
    pump(app, 30, lambda: page.chain.cached(1, "quick") is not None and page._job is None)
    page.chain.evaluate(0, "quick", page.chain.steps)
    del page.chain._cache[("quick", 0)]                             # 這一步的輸入沒有現成的
    page._toggle_tool("pick_sel")
    page.image.picked.emit(80.0, 60.0)
    assert page.image.note_text                                     # 看得到正在做事
    pump(app, 20, lambda: page.chain.steps[1].params["sel_on"])
    assert page.chain.steps[1].params["sel_on"] and page._tool_mode is None and not page.image.note_text


def test_mono_image_says_so(app, window, tmp_path):
    img = 0.02 + np.random.default_rng(2).normal(0, 0.0005, (1, 100, 120)).astype(np.float32)
    page = _open(app, window, tmp_path / "m.xisf", img)
    try:
        pump(app, 30, lambda: page.chain.cached(0, "quick") is not None and page._job is None)
        page._toggle_tool("pick_mask")
        page.image.picked.emit(50.0, 50.0)
        assert page._tool_mode is None and page.image.note_text
        assert not page.chain.steps[1].params["sel_on"]
    finally:
        page.close_page()
        page.full_preview.set(True)
