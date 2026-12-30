"""操作時畫面不能停住：完整解析度的畫面在背景轉（先看快速預覽）、遮罩沿用算過的那一張、量星點形狀時不占住步驟鏈。

小圖當大圖用：快速預覽縮小一半，完整解析度、預覽區的都算「大張」。"""

from __future__ import annotations

import threading

import numpy as np
import pytest
from conftest import pump
from test_studio import _star_field, _write_xisf

from apu_astro.pages import studio
from apu_astro.studio import chain as ch
from apu_astro.studio import masks, psf
from apu_astro.studio.tools import gradient


def _busy(page) -> bool:
    timers = (page._quick_timer, page._full_timer, page._region_timer, page._view_timer)
    return page._job is not None or page._converting is not None or any(t.isActive() for t in timers)


def settle(app, page) -> None:
    pump(app, 0.3)
    pump(app, 60, lambda: not _busy(page))
    pump(app, 0.1)
    assert not _busy(page)


@pytest.fixture
def page(app, window, tmp_path, monkeypatch):
    monkeypatch.setattr(ch, "QUICK_LONG_SIDE", 320)
    monkeypatch.setattr(studio, "_heavy", lambda r: r.res not in ch.SMALL)
    _write_xisf(tmp_path / "a.xisf", _star_field(400, 600))
    window.step.set("process")
    page = window.page("process")
    page.open_paths([tmp_path / "a.xisf"])
    pump(app, 30, lambda: page.chain.source is not None and not page.loading)
    page.chain.steps = [ch.new_step(k) for k in ("gradient", "color_cal", "stretch", "color_grade")]
    page._structure_changed()
    page.select(3)
    settle(app, page)
    assert page._shown_res == "full"
    yield page
    page.close_page()


@pytest.fixture
def displays(monkeypatch):
    """記下每一次轉成畫面：(解析度, 是不是在主執行緒)。"""
    log: list[tuple[str, bool]] = []
    real = ch.Chain.display

    def display(self, result, layer="combined", base=None):
        log.append((result.res.split(":")[0], threading.current_thread() is threading.main_thread()))
        return real(self, result, layer, base)

    monkeypatch.setattr(ch.Chain, "display", display)
    return log


def test_clicking_steps_does_not_convert_the_picture_again(app, page, displays):
    for i in range(-1, 4):
        page.select(i)
        pump(app, 0.05)
    page.select(1)
    settle(app, page)
    # 只有看「來源」時是另一張；其他都還是成品那一張
    assert [d for d in displays if d[0] == "full" and d[1]] == []
    assert len([d for d in displays if d[0] == "full"]) <= 1
    assert page._shown_res == "full"
    assert page.histogram.hist                                       # 每點一步右邊都是新的面板，直方圖不能是空的


def test_full_resolution_is_converted_in_the_background(app, page, displays):
    page.chain.steps[3].params["saturation"] = 0.6
    page.schedule(structural=True)
    settle(app, page)
    assert ("full", False) in displays and ("full", True) not in displays
    r = page.chain.cached(3, "full")
    np.testing.assert_array_equal(page.image.full, page.chain.display(r))
    assert page.image.pixel_scale == 1.0


def test_quick_picture_is_shown_while_the_full_one_is_converting(app, page, monkeypatch):
    """完整解析度的還在轉：先看快速預覽；轉好才換上去，這時才說「改用完整解析度的統計」。"""
    gate = threading.Event()
    real = ch.Chain.display

    def slow(self, result, layer="combined", base=None):
        if result.res == "full":
            assert gate.wait(30)
        return real(self, result, layer, base)

    monkeypatch.setattr(ch.Chain, "display", slow)
    notes = []
    monkeypatch.setattr(page.image, "set_note", lambda text, *_a: notes.append(text))
    page.chain.steps[3].params["saturation"] = 0.6
    page.schedule(structural=True)
    pump(app, 60, lambda: page._converting is not None)
    pump(app, 0.2)
    assert page._shown_res == "quick" and page.image.pixel_scale == 2.0
    assert "快速預覽" in page.image.label_text and not [n for n in notes if "統計" in n]
    gate.set()
    settle(app, page)
    assert page._shown_res == "full" and page.image.pixel_scale == 1.0
    assert len([n for n in notes if "統計" in n]) == 1


def test_picture_converted_for_an_older_state_is_dropped(app, page, monkeypatch):
    """轉到一半又改了參數：舊的轉好了也不能換上去。"""
    gate, started = threading.Event(), threading.Event()
    real = ch.Chain.display

    def slow(self, result, layer="combined", base=None):
        if result.res == "full" and not started.is_set():
            started.set()
            assert gate.wait(30)
        return real(self, result, layer, base)

    monkeypatch.setattr(ch.Chain, "display", slow)
    page.chain.steps[3].params["saturation"] = 0.6
    page.schedule(structural=True)
    pump(app, 60, started.is_set)
    page.chain.steps[3].params["saturation"] = -0.6
    page.schedule(structural=True)
    gate.set()
    settle(app, page)
    np.testing.assert_array_equal(page.image.full, real(page.chain, page.chain.cached(3, "full")))


def test_going_back_from_compare_is_sharp_at_once(app, page, displays):
    page.view_mode.set("compare")
    settle(app, page)
    assert page.image.compare is not None and page.image.compare.shape == page.image.full.shape
    assert page._shown_res == "full"
    displays.clear()
    page.view_mode.set("result")
    assert page._shown_res == "full" and page.image.compare is None and not displays
    page.view_mode.set("compare")
    assert page._shown_res == "full" and page.image.compare is not None and not displays


def test_pictures_are_not_kept_when_memory_is_small(app, page):
    page.chain.memory_budget = 1
    page.view_mode.set("compare")
    settle(app, page)
    assert len(page._displays) == 2
    page.view_mode.set("result")
    assert len(page._displays) == 1


def test_compare_uses_the_same_resolution_on_both_sides(app, page):
    """前一步的完整解析度被丟掉了（記憶體不夠）：兩邊都用快速預覽，不會變成沒有對照。"""
    del page.chain._cache[("full", 2)]
    page.chain._layer_cache.pop(("full", page.chain.steps[2].id), None)
    page.full_preview.set(False)
    page.view_mode.set("compare")
    settle(app, page)
    assert page._shown_res == "quick"
    assert page.image.compare is not None and page.image.compare.shape == page.image.full.shape
    assert page.image.compare_scale == page.image.pixel_scale == 2.0
    page.full_preview.set(True)


def test_language_switch_keeps_picture_and_histogram(app, window, page):
    before = page.image.full.copy()
    window._language_clicked("en")
    try:
        pump(app, 0.3)
        page = window.page("process")
        settle(app, page)
        np.testing.assert_array_equal(page.image.full, before)
        assert page.histogram.hist
    finally:
        window._language_clicked("zh")
        pump(app, 0.2)


def test_preview_area_is_converted_in_the_background(app, page, displays):
    page.chain.set_region((100, 150, 260, 380))
    page._region_auto = False
    page._region_timer.start()
    settle(app, page)
    assert ("region", False) in displays and ("region", True) not in displays
    r = page.chain.cached(3, page.chain.region_res())
    want, pos = page.chain.region_display(r)
    np.testing.assert_array_equal(page.image.inset, want)
    assert page.image.inset_pos == pos
    displays.clear()
    page.select(1)
    pump(app, 0.1)
    assert not [d for d in displays if d[0] == "region"]             # 還是同一塊：不用重轉
    assert page.image.inset is not None


# ---------------------------------------------------------------- 遮罩檢視

@pytest.mark.parametrize("spec", [{"mode": "stars"}, {"mode": "bright", "lo": 0.3}, {"mode": "color", "hue": 40.0},
                                  {"mode": "all"}, {"mode": "all", "invert": True},
                                  {"mode": "brush", "strokes": [[200, 150, 40, 1]]}])
def test_mask_view_shows_the_mask_that_was_used(app, page, monkeypatch, spec):
    step = page.chain.steps[3]
    step.mask = {**step.mask, **spec}
    page.schedule(structural=True)
    settle(app, page)
    prev = page.chain.cached(2, "quick").state
    want = masks.build(step.mask, prev.layers["main"], False, 2.0, {}, layer="main")
    want = np.ones(prev.layers["main"].shape[-2:], np.float32) if want is None else want
    built, shown = [], []
    real_build, real_overlay = masks.build, page.image.set_overlay
    monkeypatch.setattr(masks, "build", lambda *a, **kw: (built.append(1), real_build(*a, **kw))[1])
    monkeypatch.setattr(page.image, "set_overlay",
                        lambda m, *a, **kw: (shown.append(m), real_overlay(m, *a, **kw))[1])
    page.view_mode.set("mask")
    np.testing.assert_allclose([m for m in shown if m is not None][-1], want, atol=1e-6)
    if spec["mode"] in ("stars", "bright", "color"):
        assert not built                                            # 要找星、量整張的：沿用算過的，不在這裡重算


def test_mask_view_of_a_disabled_step(app, page):
    """關著的步驟沒有算過遮罩：照樣看得到範圍。"""
    step = page.chain.steps[3]
    step.mask, step.enabled = {**step.mask, "mode": "bright", "lo": 0.3}, False
    page.schedule(structural=True)
    settle(app, page)
    page.view_mode.set("mask")
    pump(app, 0.1)
    assert page.image.overlay is not None


# ---------------------------------------------------------------- 量星點形狀

def test_measuring_stars_does_not_hold_the_chain(monkeypatch):
    """單色大圖量一次約 4 秒：以前這段時間占住步驟鏈，介面查個快取也跟著停。"""
    chain = ch.Chain()
    chain.set_source(ch.Source([], [None], None, _star_field(120, 160), None, [""]))
    gate, started = threading.Event(), threading.Event()

    def slow(*_a, **_kw):
        started.set()
        assert gate.wait(30)
        return "old grid"

    monkeypatch.setattr(psf, "measure_grid", slow)
    got = []
    worker = threading.Thread(target=lambda: got.append(chain.source_psf()))
    worker.start()
    assert started.wait(10)
    free = threading.Event()
    threading.Thread(target=lambda: (chain.cached(-1, "quick"), free.set()), daemon=True).start()
    assert free.wait(5), "量星點形狀的時候，查快取被擋住了"
    chain.source_changed()                                          # 量到一半換了來源
    gate.set()
    worker.join(10)
    assert chain._source_psf is None                                # 舊圖的星點形狀不能留給新圖用
    monkeypatch.setattr(psf, "measure_grid", lambda *_a, **_kw: "new grid")
    assert chain.source_psf() == "new grid" and chain.source_psf() == "new grid"


# ---------------------------------------------------------------- 去光梯度：彈性曲面的取樣點

def _sky_cells(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """n×n 格的天空：彎彎的光害＋每格的誤差（1），中間一塊星雲不取樣。回傳 (量到的, 取樣的格子, 沒有誤差的光害)。"""
    y, x = np.mgrid[0:n, 0:n] / n - 0.5
    sky = 100 + 40 * x - 25 * y + 60 * (x + 0.2) ** 2 + 15 * np.sin(5 * x + 3 * y)
    mask = (x ** 2 + y ** 2) > 0.02
    return sky + np.random.default_rng(seed).normal(0, 1.0, (n, n)), mask, sky


@pytest.mark.parametrize("smooth, allowed", [(0.2, 0.12), (0.5, 0.06), (0.8, 0.02)])
def test_merging_samples_gives_the_same_flexible_surface(monkeypatch, smooth, allowed):
    values, mask, _sky = _sky_cells(48)
    exact = gradient._rbf(values, mask, smooth)
    monkeypatch.setattr(gradient, "MAX_POINTS", 700)
    merged = gradient._rbf(values, mask, smooth)
    assert np.abs(merged - exact).std() > 0                          # 真的走了合併的路
    assert np.abs(merged - exact)[mask].max() < allowed              # 每格的誤差是 1：差別遠小於它


def test_flexible_surface_never_solves_too_many_points(monkeypatch):
    """取樣格 24 px 的大圖有兩三萬格：以前解三萬個未知數的方程式（7 GB、好幾分鐘）。"""
    sizes = []
    real = gradient.RBFInterpolator
    monkeypatch.setattr(gradient, "RBFInterpolator", lambda pts, *a, **kw: (sizes.append(len(pts)), real(pts, *a, **kw))[1])
    monkeypatch.setattr(gradient, "MAX_POINTS", 900)
    values, mask, sky = _sky_cells(180)
    out = gradient._rbf(values, mask, 0.1)
    assert mask.sum() > 25000 and 300 < sizes[0] <= 900
    assert np.abs(out - sky)[mask].mean() < 0.4                      # 光害的樣子還是抓得到（起伏約 60）


def test_default_cells_use_every_sample(monkeypatch):
    """格子數沒超過上限（一般相機的預設）：跟以前一樣每一格都用、結果不變。"""
    monkeypatch.setattr(gradient, "_merge", lambda *_a: pytest.fail("不該合併"))
    values, mask, _sky = _sky_cells(40)
    assert np.isfinite(gradient._rbf(values, mask, 0.5)).all()
