"""步驟結果佔的記憶體不會越用越多：拖滑桿、換預覽區都不累積；上限看電腦記憶體，超過就丟最久沒用的。
（0.6.0 以前拖 30 格去光梯度多 0.7 GB、每換一個預覽區多 90 MB，開新影像才清。）"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import pump
from test_layers import _saturated_field, _small_chain
from test_studio import _star_field, _write_xisf

from apu_astro.studio import backend
from apu_astro.studio import chain as ch
from apu_astro.studio import tools as tools_mod
from apu_astro.studio.tools import Ctx
from apu_astro.studio.tools import gradient as tgradient


def _held(c: ch.Chain) -> int:
    """步驟鏈抓著的陣列一共幾個位元組（共用的只算一次）。"""
    kept = [c._source_states, c._cache, c._layer_cache, c._analysis, c._stats, c._split_full, c._split_ref]
    return sum({id(a): a.nbytes for a in ch._arrays([dict(d) for d in kept])}.values())


def _split_chain(monkeypatch) -> ch.Chain:
    return _small_chain(monkeypatch, [ch.new_step("gradient"), ch.new_step("color_cal"), ch.new_step("star_split"),
                                      ch.new_step("denoise", "starless"), ch.new_step("stretch", "starless"),
                                      ch.new_step("stretch", "stars", method="arcsinh"), ch.new_step("star_merge")],
                        size=(480, 640), image=_saturated_field(480, 640))


def test_dragging_and_moving_the_region_does_not_pile_up(monkeypatch):
    c = _split_chain(monkeypatch)
    last = len(c.steps) - 1
    c.evaluate(last, "quick")
    c.evaluate(last, "full")
    before = _held(c)
    for k in range(100):                                   # 拖去光梯度的滑桿：每一格都是新的參數
        c.steps[0].params["protect"] = 1.0 + 0.02 * k
        c.evaluate(0, "inter")
        c.evaluate(0, "quick")
    assert _held(c) < before * 1.05
    c.steps[0].params["protect"] = 2.0
    c.evaluate(last, "quick")
    sizes = []
    for k in (*range(20), 0):                              # 移動預覽區，最後回到第一塊
        c.set_region((160 + k, 200 + 2 * k, 320 + k, 400 + 2 * k))
        c.evaluate(last, c.region_res())
        sizes.append(_held(c))
    assert max(sizes) < sizes[0] * 1.05                    # 只留目前這一塊的
    c.set_region(None)
    for d in (c._source_states, c._cache, c._layer_cache, c._analysis):
        assert not [k for k in d if "region:" in str(k)]


def test_region_after_dragging_a_slider_back(monkeypatch):
    """前面的滑桿拖走又拖回來：後面幾步的快速結果還在、那一步的已經換掉，開著預覽區以前會出錯（quick result missing）。"""
    c = _split_chain(monkeypatch)
    last = len(c.steps) - 1
    c.evaluate(last, "quick")
    c.evaluate(last, "full")
    c.set_region((60, 80, 260, 320))
    want = c.evaluate(last, c.region_res()).state.layers["main"].copy()
    c.steps[0].params["protect"] = 3.0
    c.evaluate(0, "quick")                                 # 只算到選到的那一步
    c.steps[0].params["protect"] = 2.0
    c.set_region((60, 80, 260, 320))
    got = c.evaluate(last, c.region_res()).state.layers["main"]
    assert np.allclose(got, want, atol=2e-6)


def test_budget_drops_oldest_but_keeps_latest_and_previews(monkeypatch):
    c = _split_chain(monkeypatch)
    last = len(c.steps) - 1
    c.evaluate(last, "quick")
    want = c.evaluate(last, "full").state.layers["main"].copy()
    c.memory_budget = 3 * want.nbytes                      # 放不下每一步的完整解析度
    c._evict()
    full = [i for res, i in c._cache if res == "full"]
    assert last in full and len(full) < last + 1
    assert [i for res, i in c._cache if res == "quick"] == list(range(last + 1))
    c.memory_budget = 1                                    # 再小也留最新的一份，畫面才有東西看
    c.evaluate(last, "quick")
    r = c.evaluate(last, "full")
    assert np.array_equal(r.state.layers["main"], want)    # 丟掉的重算出來一樣
    c._evict()
    assert c.cached(last, "full") is not None or next(reversed(c._cache))[0] in ch.SMALL
    assert c.cached(last, "quick") is not None


def test_evict_counts_views_and_analysis(monkeypatch):
    """給畫面看的東西、分析的暫存也算進上限（以前沒算）；共用的陣列只算一次。"""
    c = _small_chain(monkeypatch)
    c.evaluate(3, "quick")
    c.evaluate(3, "full")
    big = np.zeros((300, 400, 40), np.float32)
    key = next(k for k in c._analysis if k[1] == "full")
    c._analysis[key][1]["extra"] = big
    c.memory_budget = sum(a.nbytes for a in {id(a): a for a in ch._arrays([dict(c._cache), dict(c._analysis)])}.values()) \
        - big.nbytes // 2
    c._evict()
    assert key not in c._analysis                          # 分析的暫存先丟，結果都還在
    assert [i for res, i in c._cache if res == "full"] == [0, 1, 2, 3]


@pytest.mark.parametrize("gb, want", [(None, 8), (4, 2), (8, 3.2), (16, 6.4), (64, 8)])
def test_default_budget_follows_the_machine(monkeypatch, gb, want):
    monkeypatch.setattr(backend, "physical_memory", lambda: None if gb is None else gb * 2 ** 30)
    assert ch.Chain().memory_budget == pytest.approx(want * 2 ** 30, rel=1e-6)


def test_physical_memory_is_read():
    assert backend.physical_memory() > 2 ** 30


@pytest.mark.parametrize("method", ["poly", "rbf"])
@pytest.mark.parametrize("mode", ["subtract", "divide"])
def test_background_is_stored_as_coefficients(method, mode):
    """統計裡只存係數；展開後扣掉，跟擬合當下的一樣，別的解析度、別的區塊讀它也一樣。"""
    img = _star_field(240, 320, color=True)
    tool = tools_mod.get("gradient")
    params = {**tool.defaults(), "method": method, "mode": mode, "cell": 24}
    stats: dict = {}
    first = Ctx(1.0, stats=stats)
    a = tool.apply(img, params, first, True)
    assert sum(x.nbytes for x in ch._arrays(stats)) < 100_000           # 整張是 921,600
    b = tool.apply(img, params, Ctx(1.0, stats=stats), True)
    assert np.array_equal(a, b)
    bg = first.view["background"]
    whole = bg.planes()
    assert whole.shape == img.shape and whole.dtype == np.float32
    shown, scale = bg.shown("model", 4.0)
    assert scale == 4.0 and shown.shape == (3, 60, 80)
    assert np.allclose(shown, whole.reshape(3, 60, 4, 80, 4).mean(axis=(2, 4)), atol=2e-4)
    removed, _ = bg.shown("removed", 1.0)
    assert np.allclose(np.median(removed.reshape(3, -1), axis=1), 0, atol=1e-6)
    small = tool.apply(ch._downsample(img, 2), params, Ctx(2.0, stats=stats), True)
    assert np.allclose(small, ch._downsample(a, 2), atol=1e-5, rtol=1e-5 if mode == "subtract" else 2e-3)


def test_edges_belong_to_the_current_crop(monkeypatch):
    """自動裁邊的邊跟著輸入走：改了裁切框、還沒算好時也換算得對，快速層的結果丟了用完整解析度量的。"""
    img = _star_field(240, 320, color=True)
    img[:, :6] = 0
    img[:, :, -9:] = 0
    c = _small_chain(monkeypatch, [ch.new_step("geometry", auto_edges=True), ch.new_step("gradient")], image=img)
    assert c.map_to_source((0, 0, 50, 60), 1) is None      # 還沒量過
    r = c.evaluate(1, "full")
    top, bottom, left, right = c.cached(0, "full").views["edges_full"]
    assert top >= 6 and right >= 9 and r.res == "full"
    assert c.map_to_source((0, 0, 50, 60), 1) == (top, left, top + 50, left + 60)
    c.steps[0].params["box"] = [20.0, 10.0, 220.0, 170.0]
    assert c.map_to_source((0, 0, 50, 60), 1) == (top + 10, left + 20, top + 60, left + 80)
    c.evaluate(1, "quick")
    assert c.map_to_source((0, 0, 50, 60), 1) == (top + 10, left + 20, top + 60, left + 80)


def test_gradient_views_on_the_page(app, window, tmp_path):
    """背景模型、扣掉的、取樣：完整解析度算好後也用快速預覽的大小展開，位置跟影像對得上。"""
    path = tmp_path / "a.xisf"
    _write_xisf(path, _star_field(160, 200, seed=3))
    window.step.set("process")
    page = window.page("process")
    page.open_paths([path])
    pump(app, 30, lambda: page.chain.source is not None and not page.loading and page.chain.cached(0, "quick"))
    index = next(i for i, s in enumerate(page.chain.steps) if s.kind == "gradient")
    page.select(index)
    pump(app, 30, lambda: page.chain.cached(index, "full") is not None)
    step = page.chain.steps[index]
    shown = {}
    for view in ("result", "model", "removed", "samples"):
        step.params["view"] = view
        page.refresh_view()
        shown[view] = page.image.preview.copy()
        assert np.isfinite(shown[view]).all()
    assert not np.allclose(shown["model"].mean(), shown["removed"].mean())
    assert np.ptp(ch._downsample(shown["removed"], 4)) > 0.3     # 平滑的背景面，拉到 0–1
    assert tgradient.Background is type(page.chain.cached(index, "quick").views["background"])
    page.close_page()
