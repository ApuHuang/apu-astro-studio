"""設定檔：壞掉改名留著、不直接歸零；讀不到就不寫；型別不對的當沒設定，程式照樣開得起來；啟動失敗留得下紀錄。
（0.6.0 以前設定檔壞了就默默全部歸零，自訂的預設集也沒了；視窗大小那欄壞掉則整個開不起來、沒有任何訊息。）"""

from __future__ import annotations

import json
import sys
import threading

import pytest
from conftest import pump

from apu_astro import app as app_mod
from apu_astro import errorlog, settings
from apu_astro.studio.export import ExportOptions


@pytest.fixture
def file(tmp_path, monkeypatch):
    path = tmp_path / "astro.json"
    monkeypatch.setenv("APU_ASTRO_SETTINGS", str(path))
    monkeypatch.setattr(settings, "broken", [])
    return path


@pytest.mark.parametrize("text", ["{ half", "", "\0" * 200, "[1, 2]", "\"text\""])
def test_broken_file_is_kept_aside(file, text):
    file.write_text(text, encoding="utf-8")
    assert settings.load_settings() == {}
    settings.save_settings(step="stack")
    assert json.loads(file.read_text(encoding="utf-8")) == {"step": "stack"}
    kept = list(file.parent.glob("astro.broken-*.json"))
    assert kept == settings.broken and kept[0].read_text(encoding="utf-8") == text


def test_notepad_bom_is_fine(file):
    file.write_text(json.dumps({"studio_presets": {"我的": {"steps": []}}}), encoding="utf-8-sig")
    assert settings.load_settings()["studio_presets"] == {"我的": {"steps": []}} and not settings.broken


def test_unreadable_file_is_not_overwritten(file, monkeypatch):
    """被別的程式鎖住、一時讀不到：這次不存，不能拿空的去蓋。"""
    settings.save_settings(studio_presets={"a": {"steps": []}})
    before = file.read_bytes()
    real = type(file).read_text
    monkeypatch.setattr(type(file), "read_text", lambda self, *a, **k: (_ for _ in ()).throw(PermissionError())
                        if self == file else real(self, *a, **k))
    assert settings.load_settings() == {}
    settings.save_settings(step="stack")
    monkeypatch.undo()
    assert file.read_bytes() == before


def test_wrong_types_count_as_unset(file):
    good = {"step": "process", "studio_gpu": False, "geometry": [1200, 800], "marker": 5}
    bad = {"panel": None, "language": 3, "maximized": "yes", "studio_presets": 1, "studio_memory_gb": "lots",
           "panel_widths": [], "update": "x", "studio_export": 7, "studio_dir": None}
    file.write_text(json.dumps({**good, **bad}), encoding="utf-8")
    assert settings.load_settings() == good
    for size in ([1200], "big", [0, 800], [1200, "x"], [True, 800], None):
        settings.save_settings(geometry=size)
        assert "geometry" not in settings.load_settings()
    settings.save_settings(step="pick")                    # 對不上的只是不用，不會被洗掉（給比較新的版本留著）
    assert json.loads(file.read_text(encoding="utf-8"))["studio_export"] == 7


def test_window_opens_with_a_damaged_settings_file(app, file):
    from apu_astro.window import MainWindow
    file.write_text(json.dumps({"panel": [], "step": {}, "geometry": "x", "studio_memory_gb": [], "studio_export":
                    {"sharpen": "a", "icc": 1, "position": 3, "long_side": 2048.0}, "studio_presets": "x", "panel_widths": 1,
                    "update": []}), encoding="utf-8")
    win = MainWindow()
    try:
        page = win.page("process")
        assert page.export_opts == ExportOptions(long_side=2048) and page._custom_presets() == {}
    finally:
        for p in win.pages.values():
            p.close_page()
        win.deleteLater()
        pump(app, 0.1)


def test_two_threads_saving_do_not_lose_values(file):
    def work(k):
        for i in range(10):
            settings.save_settings(**{f"k{k}": i})
    threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert settings.load_settings() == {f"k{k}": 9 for k in range(4)}


@pytest.fixture
def hooks():
    old = sys.excepthook, threading.excepthook
    yield
    sys.excepthook, threading.excepthook = old


def test_failing_to_start_is_logged_and_shown(app, file, hooks, monkeypatch):
    from apu_astro import window as window_mod
    from apu_astro.ui import widgets
    shown = []
    monkeypatch.setattr(widgets, "error", lambda _p, text, *a: shown.append(text))
    monkeypatch.setattr(window_mod, "MainWindow", lambda *a: 1 / 0)
    assert app_mod.main([]) == 1
    assert "ZeroDivisionError" in errorlog.log_path().read_text(encoding="utf-8")
    assert len(shown) == 1 and "ZeroDivisionError" in shown[0] and "error.log" in shown[0]


def test_start_tells_about_the_damaged_file(app, file, hooks, monkeypatch):
    from PySide6.QtWidgets import QApplication

    from apu_astro.ui import widgets
    from apu_astro.window import MainWindow
    said = []
    monkeypatch.setattr(widgets, "warn", lambda _p, text, *a: said.append(text))
    monkeypatch.setattr(MainWindow, "check_for_updates", lambda self: None)
    monkeypatch.setattr(QApplication, "exec", lambda *a: (pump(app, 5, lambda: said), 0)[1])
    file.write_text("{ half", encoding="utf-8")
    assert app_mod.main([]) == 0
    assert len(said) == 1 and settings.broken[0].name in said[0]
    for w in QApplication.topLevelWidgets():
        if isinstance(w, MainWindow):
            w.hide()
            w.deleteLater()
    pump(app, 0.1)


def test_maximized_window_keeps_its_normal_size(app, window, monkeypatch):
    window.resize(1300, 850)
    window.showMaximized()
    pump(app, 0.2)
    normal = window.normalGeometry().size()
    window.close()
    st = settings.load_settings()
    assert st["maximized"] is True and st["geometry"] == [normal.width(), normal.height()] != [window.width(), window.height()]
    window.showNormal()
    settings.save_settings(maximized=False)
