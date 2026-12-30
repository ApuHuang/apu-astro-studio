"""出圖：跟預覽各算各的。出圖時改參數、放大、開別張圖，檔案一定存得出來、而且跟按下去那時的一樣；
取消不留檔案，失敗說得出原因。（0.6.0 以前動一下畫面出圖就被取消，沒有檔案也沒有說。）"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest
from conftest import pump
from PIL import Image
from test_studio import _chain, _star_field, _write_xisf

from apu_astro.studio import chain as ch
from apu_astro.studio import export
from apu_astro.studio.tools import Cancelled


def _pixels(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im).copy()


def _expected(src: ch.Source, steps: list, path: Path) -> np.ndarray:
    """沒人打擾時的結果：另外一條乾淨的步驟鏈，預覽算好再算完整解析度。"""
    c = ch.Chain()
    c.set_source(src)
    last = len(steps) - 1
    c.evaluate(last, "quick", steps)
    r = c.evaluate(last, "full", steps)
    export.save(ch.display_of(r.state), path, export.ExportOptions())
    return _pixels(path)


@pytest.fixture
def gate(monkeypatch):
    """出圖先停在 30%，等 gate.set() 才繼續算：測試可以在出圖中途做事，不靠時間湊巧。"""
    go = threading.Event()
    real = ch.Chain.evaluate_export

    def held(self, cancel=lambda: False, progress=lambda f, s: None):
        progress(0.3, "")
        while not go.wait(0.01):
            if cancel():
                raise Cancelled()
        return real(self, cancel, progress)

    monkeypatch.setattr(ch.Chain, "evaluate_export", held)
    yield go
    go.set()


@pytest.fixture
def page(app, window, tmp_path):
    p = tmp_path / "m.xisf"
    _write_xisf(p, _star_field(480, 640))
    window.step.set("process")
    pg = window.page("process")
    pg.full_preview.set(False)
    pg.export_opts = export.ExportOptions()
    pg.open_paths([p])
    pump(app, 30, lambda: pg.chain.source is not None and not pg.loading)
    last = len(pg.chain.steps) - 1
    pump(app, 60, lambda: pg.chain.cached(last, "quick") is not None and pg._job is None)
    yield pg
    pg.close_page()
    assert pg.wait_idle(0)
    pg.full_preview.set(True)


def _grade(page) -> ch.Step:
    return next(s for s in page.chain.steps if s.kind == "color_grade")


# ---------------------------------------------------------------------- 引擎


def test_fork_is_not_affected_by_the_original():
    c, ref = _chain(), _chain()                     # ref：預覽算好、沒人動
    for x in (c, ref):
        x.steps = ch.standard_steps(True)
    last = len(c.steps) - 1
    c.evaluate(last, "quick")
    ref.evaluate(last, "quick")
    want = ch.display_of(ref.evaluate(last, "full").state)
    f = c.fork()
    c.steps[-1].params["brightness"] = 0.2                       # 原本那份改參數、換來源、換影像
    c.evaluate(last, "quick")
    c.source.image = c.source.image * 0
    c.set_source(ch.Source([Path("other.fits")], image=_star_field(seed=9)))
    got = f.evaluate_export()
    np.testing.assert_array_equal(ch.display_of(got.state), want)
    assert c.adopt(f) is False and c.cached(last, "full") is None    # 換了來源：什麼都不收


def test_adopt_takes_only_what_matches_the_current_steps():
    c = _chain()
    c.steps = ch.standard_steps(True)
    last = len(c.steps) - 1
    c.evaluate(last, "quick")
    f = c.fork()
    r = f.evaluate_export()
    assert c.adopt(f) is True
    assert c.cached(last, "full").state is r.state and c.full_ready(last)
    ran = c.evaluate(last, "full").timings
    assert ran == []                                               # 收回來了：不用再算
    # 出圖時改了最後一步：前面的收、最後一步不收
    c = _chain()
    c.steps = ch.standard_steps(True)
    c.evaluate(last, "quick")
    f = c.fork()
    f.evaluate_export()
    c.steps[last].params["brightness"] = 0.4
    assert c.adopt(f) is False
    assert c.cached(last, "full") is None and c.cached(last - 1, "full") is not None
    assert [k for _i, k, _s in c.evaluate(last, "full").timings] == ["star_merge"]


def test_fork_drops_stale_full_results():
    """改參數之前算的完整解析度兩邊都不留：不然原本的加上出圖新算的，記憶體會到兩倍。"""
    c = _chain()
    c.steps = ch.standard_steps(True)
    last = len(c.steps) - 1
    c.evaluate(last, "full")
    k = next(i for i, s in enumerate(c.steps) if s.kind == "color_grade")
    c.steps[k].params["saturation"] = 1.7
    f = c.fork()
    for x in (c, f):
        assert sorted(i for res, i in x._cache if res == "full") == list(range(k))


def test_export_without_preview_uses_preview_statistics():
    """預覽還沒算好就出圖，跟預覽算好才出圖的結果一樣（以前完整解析度會自己量，差一點）。"""
    a, b = _chain(), _chain()
    a.steps = ch.standard_steps(True)
    b.steps = [ch.Step.from_dict(s.to_dict()) for s in a.steps]
    a.evaluate(len(a.steps) - 1, "quick")
    ra, rb = a.fork().evaluate_export(), b.fork().evaluate_export()
    np.testing.assert_array_equal(ch.display_of(ra.state), ch.display_of(rb.state))


def test_statistics_in_use_outlive_a_long_drag(monkeypatch):
    """一直拖後面步驟的滑桿，前面幾步量好的統計不能被擠掉（出圖要用它才會跟預覽一致）。"""
    monkeypatch.setattr(ch, "MAX_STATS", 24)
    c = _chain()
    c.steps = ch.standard_steps(True)
    last = len(c.steps) - 1
    c.evaluate(last, "quick")
    info = c._key_info(c.steps)
    early = [(s.id, info["in_base"][i], "quick") for i, s in enumerate(c.steps[:4])]
    had = [k for k in early if c._stats.get(k)]
    assert had
    k = next(i for i, s in enumerate(c.steps) if s.kind == "color_grade")
    for n in range(40):
        c.steps[k].params["saturation"] = 1.0 + n * 0.01
        c.evaluate(last, "quick")
    assert len(c._stats) <= 24
    assert all(c._stats.get(k) for k in had)


def test_save_cancelled_keeps_the_old_file(tmp_path):
    p = tmp_path / "a.png"
    p.write_bytes(b"old")
    img = np.zeros((3, 20, 30), np.float32)
    with pytest.raises(Cancelled):
        export.save(img, p, export.ExportOptions(), cancel=lambda: True)
    assert p.read_bytes() == b"old" and [f.name for f in tmp_path.iterdir()] == ["a.png"]


# ---------------------------------------------------------------------- 介面


def _select(page):
    page.select(0)


def _change(page):
    _grade(page).params["saturation"] = 1.9
    page.schedule()


def _zoom(page):
    page.image.resize(400, 300)
    page.image.set_zoom(2.0 / page.image.devicePixelRatioF())


def _switch_off(page):
    page.chain.steps[0].enabled = False
    page._structure_changed()


@pytest.mark.parametrize("action", [None, _select, _change, _zoom, _switch_off],
                         ids=["none", "select", "change", "zoom", "off"])
def test_export_survives_whatever_happens(app, page, gate, tmp_path, action):
    out = tmp_path / "out.png"
    want = _expected(page.chain.source, page.chain.snapshot(), tmp_path / "want.png")
    page._export(out)
    pump(app, 5, lambda: page.progress and page.progress > 0.2)
    assert page.is_busy() and "out.png" in page.status_text() and page.rail_text().endswith("%")
    if action is not None:
        action(page)
        pump(app, 1.0)                                       # 預覽照常更新、照常算完
        pump(app, 30, lambda: page._job is None and not page._quick_timer.isActive())
    assert page._export_job is not None and not out.exists()
    assert "out.png" in page.status_text()                   # 預覽的訊息不會蓋掉出圖的進度
    gate.set()
    pump(app, 60, lambda: page._export_job is None)
    assert "已出圖" in page.status_text() and page.image.note_text == page.status_text()
    np.testing.assert_array_equal(_pixels(out), want)
    pump(app, 30, lambda: page._job is None and not page._quick_timer.isActive())
    assert page.export_btn.text() == "出圖" and page.export_btn.isEnabled()


def test_open_another_image_while_exporting(app, page, gate, tmp_path):
    """開了別張圖：出的還是原本那張，出圖的結果也不會跑到新的影像上。"""
    out, other = tmp_path / "out.png", tmp_path / "other.xisf"
    _write_xisf(other, _star_field(400, 500, seed=3))
    want = _expected(page.chain.source, page.chain.snapshot(), tmp_path / "want.png")
    page._export(out)
    page.open_paths([other])
    pump(app, 30, lambda: not page.loading and page.chain.source.paths[0] == other)
    last = len(page.chain.steps) - 1
    pump(app, 60, lambda: page.chain.cached(last, "quick") is not None and page._job is None)
    gate.set()
    pump(app, 60, lambda: page._export_job is None)
    np.testing.assert_array_equal(_pixels(out), want)
    assert page.chain.cached(last, "full") is None
    assert page._result_for(last).state.layers["main"].shape[-2:] == (400, 500)


def test_full_preview_waits_for_the_export(app, page, gate, tmp_path):
    """出圖時不另外算一份完整解析度；出完圖收回來，預覽直接是完整解析度。"""
    seen = []
    real = page.chain.evaluate
    page.chain.evaluate = lambda upto, res, *a, **k: seen.append(res) or real(upto, res, *a, **k)
    page._export(tmp_path / "out.png")
    page._request("full")
    pump(app, 0.3)
    assert "full" not in seen and page._job is None
    gate.set()
    last = len(page.chain.steps) - 1
    pump(app, 60, lambda: page._export_job is None)
    assert page.chain.cached(last, "full") is not None and "full" not in seen
    pump(app, 30, lambda: page._job is None and page.chain.cached(last, "quick") is not None)
    assert "已出圖" in page.status_text()                    # 背景重算快速層不蓋掉「已出圖」


def test_cancel_export(app, page, gate, tmp_path):
    """按鈕在出圖時是「取消出圖」：按了不留檔案、說已取消；寬度不變（頁首不會跳）。"""
    out = tmp_path / "out.png"
    width = page.export_btn.width()
    page._export(out)
    pump(app, 0.2)
    assert page.export_btn.text() == "取消出圖" and page.export_btn.width() == width
    page.export_btn.click()
    assert page.export_btn.text() == "取消中…" and not page.export_btn.isEnabled()
    pump(app, 30, lambda: page._export_job is None)
    assert not out.exists() and "已取消出圖" in page.status_text()
    assert page.export_btn.text() == "出圖" and page.export_btn.isEnabled()
    page._export(out)                                        # 取消後可以再出
    gate.set()
    pump(app, 60, lambda: page._export_job is None)
    assert out.exists()


def test_save_shortcut_does_not_cancel_or_restart(app, page, gate, tmp_path):
    page._export(tmp_path / "out.png")
    job = page._export_job
    page.shortcut("save")                                    # 出圖中按 Ctrl+S：只提示，不開對話框、不取消
    assert page._export_job is job and not job.cancelled.is_set()
    assert "out.png" in page.image.note_text
    page._export(tmp_path / "second.png")
    assert page._export_job is job
    gate.set()
    pump(app, 60, lambda: page._export_job is None)
    assert (tmp_path / "out.png").exists() and not (tmp_path / "second.png").exists()


def test_export_failure_says_why(app, page, tmp_path, monkeypatch):
    from apu_astro.pages import studio
    said = []
    monkeypatch.setattr(studio, "error", lambda _parent, text, **_kw: said.append(text))
    page._export(tmp_path / "gone" / "out.png")
    pump(app, 60, lambda: page._export_job is None)
    assert len(said) == 1 and "out.png" in said[0] and "找不到檔案或資料夾" in said[0]
    assert "出圖失敗" in page.status_text() and page.export_btn.text() == "出圖"


def test_export_right_after_changing_the_combination(app, window, tmp_path, monkeypatch):
    """多張單色合成：剛改了強度、畫面還沒換好就出圖，出的是改過的那個合成。"""
    from apu_processing import api as papi
    from astropy.io import fits
    img = _star_field(300, 400)
    paths = []
    for k, name in enumerate(("Ha", "OIII")):
        p = tmp_path / f"{name}.fits"
        papi.save_fits(p, img[k], fits.Header({"FILTER": name}))
        paths.append(p)
    window.step.set("process")
    page = window.page("process")
    page.full_preview.set(False)
    page.export_opts = export.ExportOptions()
    page.open_paths(paths)
    pump(app, 30, lambda: page.chain.source is not None and not page.loading)
    pump(app, 60, lambda: page._job is None)
    page._compose_file(1, strength=2.0)
    page._export(tmp_path / "out.png")                       # 200 ms 的合併計時還沒到
    assert page._unfinished_compose() is not None
    steps = page.chain.snapshot()
    pump(app, 60, lambda: page._export_job is None and page._unfinished_compose() is None and page._job is None)
    assert page.chain.source.compose["channels"][1][2] == 2.0
    want = _expected(page.chain.source, steps, tmp_path / "want.png")
    np.testing.assert_array_equal(_pixels(tmp_path / "out.png"), want)
    page.close_page()
    assert page.wait_idle(0)
    page.full_preview.set(True)
