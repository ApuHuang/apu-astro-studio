"""0.6.1 修的小問題：預覽區被裁掉、游標、用不到的控制項、曲線、出圖格式、換語言、元件更新、合成的提醒、英文介面、名稱被截掉。"""

from __future__ import annotations

import re

import numpy as np
import pytest
from apu_processing import api as papi
from astropy.io import fits
from conftest import pump
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt
from PySide6.QtGui import QFontMetricsF, QMouseEvent
from PySide6.QtWidgets import QLabel, QPushButton, QWidget
from test_studio import _star_field, _write_xisf

from apu_astro import i18n
from apu_astro import window as window_mod
from apu_astro.pages import base, studio
from apu_astro.settings import load_settings
from apu_astro.studio import chain as ch
from apu_astro.studio import compose as mix
from apu_astro.studio import export, presets, psf, xisf
from apu_astro.studio.tools import ai, get
from apu_astro.theme import D
from apu_astro.ui.curves import CurveEditor
from apu_astro.ui.imageview import ImageView
from apu_astro.ui.var import Var
from apu_astro.ui.widgets import ComboBox, ElidedLabel, Inspector, PanelGroup


@pytest.fixture
def page(app, window, tmp_path):
    _write_xisf(tmp_path / "a.xisf", _star_field(300, 420))
    window.step.set("process")
    page = window.page("process")
    page.open_paths([tmp_path / "a.xisf"])
    pump(app, 30, lambda: page.chain.source is not None and not page.loading)
    page.chain.steps = [ch.new_step(k) for k in ("geometry", "gradient", "stretch", "color_grade")]
    page._structure_changed()
    page.select(3)
    page._ask_unsaved = lambda: 1                                           # 問要不要先存：不存（真的對話框會停在那裡等人按）
    pump(app, 30, lambda: page.image.has_image and page._job is None)
    yield page
    page.close_page()


# ---------------------------------------------------------------------- 25 預覽區被裁掉


def test_region_cropped_away_goes_on_with_the_whole_image(app, page):
    page.chain.set_region((200, 300, 260, 380))
    page._region_auto = False
    page._region_timer.start()
    pump(app, 30, lambda: page._inset is not None and page._job is None)
    assert page._inset is not None
    page.chain.steps[0].params["box"] = [10, 10, 200, 150]                # 裁掉右下角：預覽區整塊不見
    page.schedule()
    pump(app, 60, lambda: page.chain.region is None)
    assert page.chain.region is None
    assert page.image.busy_text is None                                     # 「預覽區 … %」不會留在右下角
    assert "預覽區" in page.image.note_text                                  # 影像上說一聲，不是只有最底下的狀態列
    pump(app, 60, lambda: page.chain.cached(3, "full") is not None and page._job is None)
    assert page.chain.cached(3, "full") is not None                         # 接著把整張算完


# ---------------------------------------------------------------------- 26 游標


def test_cursor_follows_the_tool(app):
    v = ImageView()
    shape = lambda: v.cursor().shape()  # noqa: E731
    v.set_image(np.zeros((3, 50, 60), np.float32))
    v.set_tool("pick")
    v.set_crop_mode(False)                       # _set_tool 最後一定會呼叫這個
    assert shape() == Qt.CursorShape.CrossCursor
    v.set_tool("brush", 20)
    v.set_crop_mode(False)
    assert shape() == Qt.CursorShape.BlankCursor
    v.set_tool(None)
    v.set_crop_mode(True)
    assert shape() == Qt.CursorShape.CrossCursor
    v.set_crop_mode(False)
    assert shape() == Qt.CursorShape.ArrowCursor
    v.deleteLater()


def test_cursor_when_picking_a_colour_on_the_page(app, page):
    page._set_tool("pick_sel")
    assert page.image.cursor().shape() == Qt.CursorShape.CrossCursor
    page._set_tool("brush_mask")
    assert page.image.cursor().shape() == Qt.CursorShape.BlankCursor
    page._set_tool(None)
    assert page.image.cursor().shape() == Qt.CursorShape.ArrowCursor


# ---------------------------------------------------------------------- 27、28 用不到的不顯示


def _visible_labels(page) -> set[str]:
    return {w.text() for w in page.inspector.findChildren(QLabel) if w.isVisibleTo(page.inspector) and w.text()}


def test_simple_view_only_shows_sliders_the_method_uses(app, page):
    page.preset, page.view_kind = presets.STANDARD, presets.VIEW_SIMPLE
    page.chain.steps[1].params["method"] = "poly"
    page.select_stage(presets.stage_of(page.chain.steps)[1])
    pump(app, 0.2)
    seen = _visible_labels(page)
    assert "階數" in seen and "平滑度" not in seen
    page.chain.steps[1].params["method"] = "rbf"
    page._build_inspector()
    pump(app, 0.2)
    seen = _visible_labels(page)
    assert "平滑度" in seen and "階數" not in seen


def test_ai_fill_switch_needs_a_model(monkeypatch):
    spec = next(c for c in get("star_split").controls() if c.get("key") == "ai_fill")
    monkeypatch.setattr(ai, "available_inpaint", lambda: False)
    assert not spec["show"]({"ai": False})
    monkeypatch.setattr(ai, "available_inpaint", lambda: True)
    assert spec["show"]({"ai": False}) and not spec["show"]({"ai": True})


# ---------------------------------------------------------------------- 30 曲線


def _double_click(canvas, x: float, y: float) -> None:
    pos = canvas.to_screen(x, y)
    canvas.mouseDoubleClickEvent(QMouseEvent(QEvent.Type.MouseButtonDblClick, pos, canvas.mapToGlobal(pos),
                                             Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                                             Qt.KeyboardModifier.NoModifier))


def test_double_click_does_not_stack_two_points(app, page):
    page.chain.steps.append(ch.new_step("curves"))
    page._structure_changed()
    page.select(4)
    pump(app, 0.2)
    editor = page.inspector.findChild(CurveEditor)
    canvas = editor.canvas
    _double_click(canvas, 0.5, 0.9)                                         # 曲線在 0.5：離得遠，加在曲線上
    assert [round(p[0], 2) for p in editor.points()] == [0, 0.5, 1]
    x = editor.points()[1][0]
    _double_click(canvas, x, 0.9)                                           # 同一個位置、離那個點很遠
    assert len(editor.points()) == 3
    _double_click(canvas, 0.25, 0.9)
    assert len(editor.points()) == 4
    xs = [p[0] for p in editor.points()]
    assert min(np.diff(sorted(xs))) >= 0.01


# ---------------------------------------------------------------------- 31 出圖格式


def test_export_format_is_remembered(app, page, tmp_path, monkeypatch):
    dlg = studio.ExportDialog(page, page.export_opts)
    assert dlg.fmt() == "png"
    dlg.deleteLater()
    asked: list[str] = []

    def accept(self) -> int:
        self.format.setCurrentIndex(self.format.findData("tif"))
        return studio.QDialog.DialogCode.Accepted

    monkeypatch.setattr(studio.ExportDialog, "exec", accept)
    monkeypatch.setattr(studio.QFileDialog, "getSaveFileName",
                        lambda _w, _t, default, filt: (asked.append((default, filt)), ("", ""))[1])
    page.ask_export()
    assert asked[0][0].endswith("_APU.tif") and "TIFF" in asked[0][1]
    assert load_settings()["studio_export"]["fmt"] == "tif"                 # 沒存成也記得選過什麼
    again = studio.ExportDialog(page, export.ExportOptions.from_dict(load_settings()["studio_export"]))
    assert again.fmt() == "tif"
    again.deleteLater()


def test_export_dialog_keeps_what_it_does_not_show(app, page):
    opts = export.ExportOptions(fmt="jpg", jpeg_quality=80, size=0.05)
    dlg = studio.ExportDialog(page, opts)
    assert dlg.options() == opts                                            # 品質、字的大小沒有畫面可以改，以前按一次就變回預設
    dlg.deleteLater()
    odd = studio.ExportDialog(page, export.ExportOptions(fmt="webp"))       # 設定檔被改壞
    assert odd.fmt() == "png"
    odd.deleteLater()


def test_watermark_is_readable_without_any_system_font(monkeypatch):
    """Mac 上可能一個字型都找不到：退回內建字型時大小照影像，不是固定 10 px。"""
    real = export.ImageFont.truetype
    monkeypatch.setattr(export, "FONTS", ("no such font.ttc",))
    opts = export.ExportOptions(watermark="APU", size=0.05)
    out = export._watermark(np.zeros((3, 800, 1200), np.float32), opts)
    rows = np.flatnonzero(out[0].max(axis=1) > 0.05)
    assert rows.max() - rows.min() > 0.05 * 1200 * 0.5                      # 60 px 的字，大寫字母約 43 px 高
    assert export.ImageFont.truetype is real


# ---------------------------------------------------------------------- 32 換語言、拖放


@pytest.fixture
def said(monkeypatch):
    texts: list[str] = []
    monkeypatch.setattr(window_mod, "info", lambda _w, text, *_a: texts.append(text))
    monkeypatch.setattr(base, "info", lambda _w, text, *_a: texts.append(text))
    return texts


@pytest.fixture
def chinese():
    yield
    i18n.set_language("zh")


def test_language_switch_says_why_it_waits(app, window, page, said, chinese, monkeypatch):
    monkeypatch.setattr(page, "loading", True)
    window.lang_var.set("en")
    assert i18n.get_language() == "zh" and window.lang_var.get() == "zh"
    assert len(said) == 1 and "後製" in said[0] and "語言" in said[0]
    monkeypatch.setattr(page, "loading", False)
    window.lang_var.set("en")
    assert i18n.get_language() == "en" and len(said) == 1


def test_language_switch_works_while_previewing(app, window, page, said, chinese):
    """只是在算預覽：不用等，換好的介面照樣收到結果，放大的位置、選好的工具都還在。"""
    page.image.zoom, page.image.cx, page.image.cy = 3.0, 120.0, 80.0
    page._set_tool("pick_sel")
    page.chain.steps[3].params["saturation"] = 0.5
    page.schedule()
    pump(app, 10, lambda: page._job is not None)
    assert page._job is not None
    window.lang_var.set("en")
    assert i18n.get_language() == "en" and said == []
    img = page.image
    assert (img.zoom, img.cx, img.cy) == (3.0, 120.0, 80.0)
    assert img.tool == "pick" and img.cursor().shape() == Qt.CursorShape.CrossCursor
    # 放大看：算的是看得到的那一塊（自動預覽區），沒有的話是整張
    def done() -> bool:
        return page._job is None and page.chain.cached(3, page.chain.region_res() or "full") is not None

    pump(app, 60, done)
    assert done()
    pump(app, 0.5)
    assert page.image is img and img.has_image and img.busy_text is None
    assert (img.zoom, img.cx, img.cy) == (3.0, 120.0, 80.0)


def test_drop_on_a_busy_pick_page_says_so(app, window, tmp_path, said, monkeypatch):
    pick = window.page("pick")
    opened: list = []
    monkeypatch.setattr(pick, "open_folder", opened.append)
    monkeypatch.setattr(pick, "is_busy", lambda: True)
    pick.handle_drop([tmp_path])
    assert opened == [] and len(said) == 1 and "挑片" in said[0]
    monkeypatch.setattr(pick, "is_busy", lambda: False)
    pick.handle_drop([tmp_path])
    assert opened == [tmp_path] and len(said) == 1


# ---------------------------------------------------------------------- 33 元件更新


def test_var_keeps_a_living_owner_after_an_error(app):
    v, owner, got = Var(0), QObject(), []
    child = QWidget()

    def cb(value) -> None:
        if value == 1:
            child.deleteLater()
            app.sendPostedEvents(child, QEvent.Type.DeferredDelete)
            child.setToolTip("x")                 # 元件已經刪掉：RuntimeError
        got.append(value)

    v.subscribe(cb, owner)
    v.set(1)
    assert got == []
    v.set(2)                                      # 以前出錯一次就永遠收不到了
    assert got == [2]


def test_var_does_not_hide_other_errors(app):
    v, seen = Var(0), []

    def broken(value) -> None:
        seen.append(value)
        if value == 1:
            raise RuntimeError("顯示卡記憶體不夠")

    v.subscribe(broken)
    with pytest.raises(RuntimeError, match="記憶體"):
        v.set(1)
    v.set(2)
    assert seen == [1, 2]


def test_var_forgets_a_deleted_owner(app):
    v, got = Var(0), []
    w = QWidget()

    def cb(value) -> None:
        got.append(value)
        w.setToolTip(str(value))

    v.subscribe(cb, w)
    v.set(1)
    w.deleteLater()
    app.sendPostedEvents(w, QEvent.Type.DeferredDelete)
    v.set(2)
    assert got == [1] and v._subs == []


# ---------------------------------------------------------------------- 34、35 合成的提醒


def _mono(tmp_path, name: str, filt: str, seed: int):
    rng = np.random.default_rng(seed)
    img = _star_field(200, 260, seed=3)[0] + rng.normal(0, 0.0004, (200, 260)).astype(np.float32)
    fits.PrimaryHDU(img.astype(np.float32), fits.Header([("FILTER", filt)])).writeto(tmp_path / name)
    return tmp_path / name


def test_extra_luminance_and_colour_files_are_pointed_out(app, window, tmp_path):
    paths = [_mono(tmp_path, n, f, i) for i, (n, f) in enumerate(
        [("L1.fits", "L"), ("R.fits", "R"), ("G.fits", "G"), ("B.fits", "B")])]
    src = ch.open_source(paths)
    assert src.averaged == [] and studio._compose_notes(src) == []
    _write_xisf(tmp_path / "osc.xisf", _star_field(200, 260, seed=3))
    two = ch.open_source([paths[0], tmp_path / "osc.xisf"])
    assert two.averaged == [1]
    note = studio._compose_notes(two)[0]
    assert "osc.xisf" in note and "一次開一張" in note and "L1.fits" not in note


def test_unused_luminance_lists_the_second_one():
    chans = [["L", 0, 1.0, [1, 1, 1]], ["L", 2, 1.0, [1, 1, 1]], ["R", 1, 1.0, [1, 0, 0]], ["L", -1, 1.0, [1, 1, 1]]]
    assert mix.unused_luminance({"preset": "custom", "channels": chans}) == [2]
    assert mix.unused_luminance({"preset": "HOO", "channels": [["Ha", 0, 1.0]]}) == []
    assert mix.unused_luminance(None) == []


def test_notes_reach_the_page(app, window, tmp_path):
    paths = [_mono(tmp_path, "L1.fits", "L", 0)]
    _write_xisf(tmp_path / "osc.xisf", _star_field(200, 260, seed=3))
    window.step.set("process")
    page = window.page("process")
    page.full_preview.set(False)
    page.open_paths([paths[0], tmp_path / "osc.xisf"])
    pump(app, 30, lambda: page.chain.source is not None and not page.loading)
    pump(app, 30, lambda: page.image.note_text is not None and "osc.xisf" in page.image.note_text)
    assert "osc.xisf" in (page.image.note_text or "")
    page.select(-1)
    pump(app, 0.2)
    assert any("osc.xisf" in t and t.startswith("⚠") for t in _visible_labels(page))
    page.full_preview.set(True)
    page.close_page()


# ---------------------------------------------------------------------- 36 兩種語言


def test_messages_have_both_languages(app, tmp_path, chinese):
    assert mix.label({"preset": "custom"}) == "自訂"
    bad = tmp_path / "a.xisf"
    bad.write_bytes(b"not an xisf file at all....")
    with pytest.raises(xisf.XISFError, match="不是 XISF 檔"):
        xisf.read(bad)
    i18n.set_language("en")
    assert mix.label({"preset": "custom"}) == "Custom"
    with pytest.raises(xisf.XISFError, match="is not an XISF file"):
        xisf.read(bad)
    with pytest.raises(ValueError, match="aspect ratio"):
        mix.same_size([np.zeros((10, 20)), np.zeros((10, 10))], ["a", "b"])


# ---------------------------------------------------------------------- 37 右側面板的寬度


def test_inspector_is_never_narrower_than_its_content(app):
    ins, group, wide = Inspector(), PanelGroup("k", "t"), QWidget()
    wide.setMinimumSize(420, 30)
    group.add(wide)
    ins.add(group)
    ins.resize(D.panel_width, 400)
    ins.show()
    pump(app, 0.1)
    assert ins.widget().minimumSizeHint().width() <= ins.viewport().width()      # 右邊沒有被切掉
    assert ins.width() > 420
    group.toggle()                                                              # 收起來：不用那麼寬了
    pump(app, 0.4)
    assert ins.minimumWidth() == D.panel_width
    ins.hide()
    ins.deleteLater()


# ---------------------------------------------------------------------- 38～40 名稱、英文標點、趨勢圖的組名


def test_long_names_end_in_an_ellipsis_with_the_whole_name_in_the_tip(app):
    lb = ElidedLabel("Sharpen & Local Contrast")
    lb.show()
    lb.resize(lb.fontMetrics().horizontalAdvance(lb.full) // 2, 20)
    pump(app, 0.05)
    assert lb.text().endswith("…") and lb.toolTip() == lb.full
    assert lb.fontMetrics().horizontalAdvance(lb.text()) <= lb.width()
    lb.resize(lb.fontMetrics().horizontalAdvance(lb.full) + 20, 20)         # 拖寬了：整個名稱、不用提示
    pump(app, 0.05)
    assert lb.text() == lb.full and lb.toolTip() == ""
    lb.hide()


def test_layer_names_are_never_cut_off(app, window, page, chinese):
    page._preset_action("choose:" + presets.APU)
    window._language_clicked("en")
    pump(app, 0.3)
    for lb in page.steps_panel.list.findChildren(QLabel):
        if lb.isVisible() and lb.text() and not lb.wordWrap():
            assert lb.fontMetrics().horizontalAdvance(lb.text()) <= lb.width() + 1, lb.text()
    source = page.steps_panel.list.itemWidget(page.steps_panel.list.item(0))
    assert not source.badge.isVisible()                                     # 來源沒有種類：位置留給檔名
    rows = [r for r in page.steps_panel.list.findChildren(QWidget) if hasattr(r, "set_state") and r.badge.isVisible()]
    longest = 0.0
    for row in rows:
        for state in ("busy", "wait", None):                                # 進度、等待、圖層種類
            row.set_state(state, 1.0)
            longest = max(longest, row.badge.fontMetrics().horizontalAdvance(row.badge.text()))
    assert len(rows) > 5                                                    # 標籤剛好放得下最長的字，其他寬度留給名稱
    assert all(longest <= r.badge.width() <= longest + 40 for r in rows)


def test_english_interface_has_no_chinese_punctuation(app, window, page, chinese):
    cjk = re.compile("[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")

    def texts():
        for w in window.findChildren(QWidget):
            if isinstance(w, (QLabel, QPushButton)):
                yield w.text()
            elif isinstance(w, ComboBox):
                yield from (w.itemText(i) for i in range(w.count()))
        yield page.image.label_text

    window._language_clicked("en")
    for preset in (presets.APU, presets.STANDARD):
        page._preset_action("choose:" + preset)
        pump(app, 60, lambda: page._job is None and page.image.has_image)
        for stage in range(len(presets.STAGES)) if preset == presets.STANDARD else ():
            page.select_stage(stage)
            pump(app, 0.1)
            assert [t for t in texts() if cjk.search(t)] == []
        for i in range(-1, len(page.chain.steps)):
            page.select(i)
            pump(app, 0.02)
            assert [t for t in texts() if cjk.search(t)] == []
    dlg = studio.ExportDialog(page, export.ExportOptions())
    assert dlg.format.itemText(0) == "PNG (8-bit)"
    assert i18n.listed(["a", "b"]) + i18n.bracket("c") == "a, b (c)"
    i18n.set_language("zh")
    assert i18n.listed(["a", "b"]) + i18n.bracket("c") == "a、b（c）"


def test_group_names_stay_outside_the_chart(app):
    from astro_light_selector.metrics import FrameMetrics
    from astro_light_selector.selector import Decision

    from apu_astro.pages.pick_chart import TrendChart
    rows = []
    for group, n in (("Ha 300 s", 30), ("OIII 300 s gain 100", 2), ("SII 300 s", 30)):
        for i in range(n):
            m = FrameMetrics(file=f"{group}{i:02d}.fits", n_stars=500, fwhm=3 + 0.01 * i, eccentricity=0.4,
                             background=900.0, noise=5.0, snr=60.0, saturated_frac=0.0, exposure=300.0,
                             filter=group[:4], date_obs=None)
            rows.append(Decision(m, True, score=90.0, group=group))
    chart = TrendChart()
    chart.resize(800, 600)
    chart.show()
    chart.set_data(rows, {})
    pump(app, 0.3)
    axis, view = chart.group_axis, chart.plots[0].getViewBox()
    strip = axis.mapRectToScene(QRectF(QPointF(0, 0), axis.size()))         # boundingRect 連格線的範圍都算，不能用
    assert strip.height() > 8 and strip.bottom() <= view.sceneBoundingRect().top() + 1       # 在格子上面，不蓋住點
    placed = axis.placed()
    assert placed[0][1] == "Ha 300 s" and placed[-1][1] == "SII 300 s"
    for (a, _), (b, _) in zip(placed, placed[1:]):
        assert a.right() < b.left()                                         # 很窄的一組也不會疊到下一組
    fm = QFontMetricsF(axis.name_font)
    assert all(fm.horizontalAdvance(t) <= r.width() + 1 for r, t in placed)     # 放不下的用省略號，不會切掉半個字
    x = view.mapViewToScene(QPointF(32, 0)).x() - strip.left()
    assert abs(placed[-1][0].left() - x) < 12                               # 從那一組的第一張開始
    chart.plots[0].setXRange(29, 33, padding=0)                             # 放大：位置跟著走，窄的那一組也放得下全名
    pump(app, 0.1)
    assert "OIII 300 s gain 100" in [t for _, t in axis.placed()]
    chart.set_data([Decision(d.metrics, True, group="") for d in rows], {})
    assert chart.group_axis is None                                         # 沒有分組就不留空位
    chart.hide()


# ---------------------------------------------------------------------- 影像上的說明、量星點


def test_long_note_wraps_inside_the_image(app):
    v = ImageView()
    v.resize(360, 240)
    v.set_image(np.zeros((3, 240, 360), np.float32))
    v.set_note("很長的說明" * 20, 0)
    img = v.grab().toImage()
    ratio = img.devicePixelRatio()
    lit = [img.pixelColor(int(x * ratio), int(y * ratio)).value()
           for x in range(345, 360) for y in range(100, 240, 2)]
    assert max(lit) < 40                                                    # 右邊界沒有字（以前一行畫到外面、被切掉）
    rows = [y for y in range(0, 240) if any(img.pixelColor(int(x * ratio), int(y * ratio)).value() > 90
                                            for x in range(10, 340, 3))]
    assert max(rows) - min(rows) > 30                                       # 不只一行
    v.deleteLater()


def test_star_radii_come_with_the_result():
    img = _star_field(300, 400).mean(axis=0)
    y, x, cov, r = psf.pick_stars(img)
    assert len(y) == len(x) == len(cov) == len(r) > 5 and (r > 0).all()
    found = papi.find_stars(img, 8.0)
    radius = {(round(a), round(b)): c for a, b, c in zip(found.y, found.x, found.radius)}
    assert [radius[a, b] for a, b in zip(y, x)] == list(r)                  # 每一顆自己的半徑
    yy, xx, cc = psf.measure_stars(img)
    assert np.array_equal(y, yy) and np.array_equal(cov, cc)
    assert not hasattr(psf.measure_stars, "last_radius")                    # 記在函式上：兩條執行緒同時量會拿到別人的
