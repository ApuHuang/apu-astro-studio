"""滾輪捲面板時不會改到參數；點數字直接輸入時，單位跟畫面上顯示的一樣。"""

from __future__ import annotations

import pytest
from conftest import pump
from PySide6.QtCore import QPoint, QPointF
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QScrollArea, QSlider, QVBoxLayout, QWidget
from test_studio import _star_field, _write_xisf

from apu_astro.studio import presets
from apu_astro.ui.var import Var
from apu_astro.ui.widgets import ComboBox, ParameterSlider


def wheel(widget: QWidget, ticks: int = -1) -> None:
    """在元件中央滾一格：從視窗系統那一層送，元件不要的才會跟真的一樣往外傳（QApplication.sendEvent 不會傳）。"""
    win = widget.window()
    pos = QPointF(widget.mapTo(win, widget.rect().center()))
    QTest.wheelEvent(win.windowHandle(), pos, QPoint(0, 120 * ticks))
    QApplication.processEvents()


@pytest.fixture
def area(app):
    a = QScrollArea()
    yield a
    a.hide()            # 測試失敗時視窗也要收掉：留著的話下一個測試處理事件時整個 pytest 會當掉
    a.deleteLater()
    pump(app, 0.05)


@pytest.mark.parametrize("focus", [False, True])
def test_wheel_scrolls_the_panel_not_the_value(app, area, focus):
    body = QWidget()
    lay = QVBoxLayout(body)
    var = Var(0.5)
    row = ParameterSlider("強度", var, 0, 1, lambda v: f"{v:.0%}", 0.05)
    combo = ComboBox()
    combo.addItems(["a", "b", "c"])
    combo.setCurrentIndex(1)
    lay.addWidget(row)
    lay.addWidget(combo)
    lay.addSpacing(3000)
    area.setWidget(body)
    area.resize(300, 200)
    area.show()
    area.activateWindow()
    pump(app, 0.1)
    bar = area.verticalScrollBar()
    for w in (row.slider, combo):
        if focus:
            w.setFocus()
        bar.setValue(0)
        wheel(w)
        assert bar.value() > 0, w
        assert var.get() == 0.5 and combo.currentIndex() == 1


def test_every_slider_and_menu_in_the_app_ignores_the_wheel(app, window, tmp_path):
    """三個步驟、後製每一步的面板都掃一遍：新加的元件忘了用共用的滑桿、選單，這裡會抓到。"""
    p = tmp_path / "m.xisf"
    _write_xisf(p, _star_field(160, 200))
    window.step.set("process")
    page = window.page("process")
    page.full_preview.set(False)
    page.open_paths([p])
    pump(app, 30, lambda: page.chain.source is not None and not page.loading)
    page._preset_action("choose:" + presets.APU)
    seen = 0

    def check(root):
        nonlocal seen
        for w in root.findChildren(QSlider) + root.findChildren(QComboBox):
            get = w.value if isinstance(w, QSlider) else w.currentIndex
            before = get()
            wheel(w, 1)
            wheel(w, -1)
            wheel(w, -1)
            assert get() == before, f"{type(w).__name__} 被滾輪改到"
            seen += 1

    for i in range(len(page.chain.steps)):
        page.select(i)
        check(page)
    for key in ("pick", "stack"):
        check(window.page(key))
    assert seen > 60 and not page.unsaved()
    page.close_page()
    page.full_preview.set(True)


@pytest.mark.parametrize("typed, want", [("85", 0.85), ("85%", 0.85), ("13,5", 0.15), ("250", 1.0), ("-5", 0.0),
                                         ("abc", 0.9)])
def test_percent_is_typed_as_shown(app, typed, want):
    """2026-12-28：畫面顯示 90%，點下去編輯框卻是 0.9；輸入 85 變成 100%。"""
    var = Var(0.9)
    row = ParameterSlider("強度", var, 0, 1, lambda v: f"{v:.0%}", 0.05)
    row._start_edit()
    assert row.edit.text() == "90"
    row.edit.setText(typed)
    row._commit_edit()
    assert var.get() == pytest.approx(want) and row.value.text() == f"{want:.0%}"


def test_other_units_are_typed_as_they_are(app):
    pct = Var(150.0)                                      # 值本來就是 0–300 的百分比：不換算
    row = ParameterSlider("強度", pct, 0, 300, lambda v: f"{v:.0f}%", 5)
    row._start_edit()
    assert row.edit.text() == "150"
    row.edit.setText("85")
    row._commit_edit()
    assert pct.get() == 85
    px = Var(3)
    row = ParameterSlider("半徑", px, 1, 9, lambda v: f"{v:.0f} px")
    row._start_edit()
    assert row.edit.text() == "3"
    row.edit.setText("7 px")
    row._commit_edit()
    assert px.get() == 7 and isinstance(px.get(), int)
