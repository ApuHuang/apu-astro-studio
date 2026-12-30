"""疊圖頁：Photons 0.3 的內插限幅／畸變修正、共用設定不互相洗掉、載入紀錄完全重現、清除快取。"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from apu_photons import settings as photons_settings
from apu_photons.engine import Settings
from conftest import pump

from apu_astro.pages import stack as stack_mod


def test_saving_params_keeps_what_standalone_saved(app, window):
    """params 是整包覆寫的：獨立版存的參數（包括這裡不認識的）不能被整合版洗掉。"""
    photons_settings.save_settings(params={"distortion": True, "clamp": False, "from_a_newer_photons": 7})
    try:
        page = window.page("stack")
        assert page.distortion.get() is True and page.clamp.get() is False
        page.weights.set(not page.weights.get())             # 隨便改一個參數 → 存檔
        p = photons_settings.load_settings()["params"]
        assert p["distortion"] is True and p["clamp"] is False and p["from_a_newer_photons"] == 7
        s = page.settings()
        assert s.distortion is True and s.clamp is False
        page.clamp.set(True)
        assert photons_settings.load_settings()["params"]["clamp"] is True and page.settings().clamp is True
    finally:
        photons_settings.save_settings(params={})


def test_recipe_reproduce_carries_clamp_and_distortion(app, window, monkeypatch, tmp_path):
    """0.2 的紀錄完全重現時 Photons 把限幅關掉（那時沒有）：頁面要跟著關，不能又用回預設。"""
    page = window.page("stack")
    assert page.clamp.get() is True and page.distortion.get() is False
    rec = SimpleNamespace(settings=Settings(clamp=False, distortion=True), files=[], warnings=[])
    monkeypatch.setattr(stack_mod, "load_recipe", lambda *a, **k: rec)
    try:
        page.load_recipe_file(tmp_path / "x.recipe.json", reproduce=True)
        s = page.settings()
        assert s.clamp is False and s.distortion is True
    finally:
        photons_settings.save_settings(params={})


def test_cache_size_and_clear(app, window, monkeypatch, tmp_path):
    page = window.page("stack")
    out = tmp_path / "out"
    work = out / ".photons_cache" / "calibrated"
    work.mkdir(parents=True)
    (work / "a.npy").write_bytes(b"\0" * 300_000)
    (out / "master.fits").write_bytes(b"keep")
    page.output_dir.set(str(out))
    page.refresh()
    assert page.cache_btn.isEnabled() and page._cache_bytes == 300_000
    monkeypatch.setattr(stack_mod, "ask_yes_no", lambda *a, **k: False)
    page._clear_cache()
    assert (work / "a.npy").exists()                          # 按「否」不刪
    monkeypatch.setattr(stack_mod, "ask_yes_no", lambda *a, **k: True)
    page._clear_cache()
    assert not (work / "a.npy").exists() and (out / "master.fits").exists()
    assert not page.cache_btn.isEnabled() and page._cache_bytes == 0
    assert Path(out).is_dir()


MINE = {"rejection": "sigma", "low": 5.0, "high": 2.5, "scale": "2", "drizzle": True, "pixfrac": 0.7, "bits": "16"}


@pytest.fixture
def recipe_page(app, window, monkeypatch, tmp_path):
    """使用者有自己的設定（MINE），另外有一份設定不一樣的紀錄。"""
    photons_settings.save_settings(params=MINE, filter_aliases={"H-alpha": "Ha"})
    page = window.page("stack")
    rec = SimpleNamespace(settings=Settings(rejection="median", low=3.0, high=2.0, drizzle=0, output_bits=32, clamp=False,
                                            filter_aliases={"Oxygen": "OIII"}), files=[], warnings=[])
    monkeypatch.setattr(stack_mod, "load_recipe", lambda *a, **k: rec)
    yield page
    photons_settings.save_settings(params={}, filter_aliases={})


def _saved() -> dict:
    return photons_settings.load_settings()["params"]


def test_recipe_settings_do_not_become_the_defaults(app, window, recipe_page, tmp_path):
    """載入別人的（或以前的）紀錄：這一輪照紀錄，下次開程式還是自己的設定（以前一載入就整組存成預設）。"""
    page = recipe_page
    assert page.rejection.get() == "sigma" and page.recipe_note.isHidden()
    page.load_recipe_file(tmp_path / "old.recipe.json", reproduce=False)
    s = page.settings()
    assert (s.rejection, s.low, s.drizzle, s.output_bits, s.clamp) == ("median", 3.0, 0, 32, False)
    assert s.filter_aliases == {"Oxygen": "OIII"}
    assert not page.recipe_note.isHidden() and "old.recipe.json" in page.recipe_text.text()
    page.high.set(4.0)                                      # 看紀錄時再調的也不存
    page.workers.set(3)                                     # 效能設定跟紀錄無關，照存
    assert {k: _saved()[k] for k in MINE} == MINE and _saved()["workers"] == 3
    assert photons_settings.load_settings()["filter_aliases"] == {"H-alpha": "Ha"}
    again = stack_mod.StackPage(window)                     # 重開
    assert again.rejection.get() == "sigma" and again.low.get() == 5.0 and again.scale.get() == "2"
    again.close_page()
    again.deleteLater()


def test_restore_my_settings(app, window, recipe_page, tmp_path):
    page = recipe_page
    page.load_recipe_file(tmp_path / "a.recipe.json", reproduce=False)
    page.load_recipe_file(tmp_path / "b.recipe.json", reproduce=False)   # 連續載入兩份：恢復的還是最早那一組
    page.mine_btn.click()
    s = page.settings()
    assert (s.rejection, s.low, s.high, s.drizzle, s.pixfrac, s.output_bits) == ("sigma", 5.0, 2.5, 2, 0.7, 16)
    assert s.clamp is True and page.scale.get() == "2" and s.filter_aliases == {"H-alpha": "Ha"}
    assert page.recipe_note.isHidden() and {k: _saved()[k] for k in MINE} == MINE
    page.low.set(6.0)                                       # 之後又照常存
    assert _saved()["low"] == 6.0


def test_keep_recipe_settings_as_defaults(app, window, recipe_page, tmp_path):
    page = recipe_page
    page.load_recipe_file(tmp_path / "a.recipe.json", reproduce=False)
    page.keep_btn.click()
    assert page.recipe_note.isHidden() and _saved()["rejection"] == "median" and _saved()["scale"] == "1"
    assert photons_settings.load_settings()["filter_aliases"] == {"H-alpha": "Ha", "Oxygen": "OIII"}


def test_filter_names_edited_under_a_recipe_stay_local(app, window, recipe_page, tmp_path, monkeypatch):
    page = recipe_page
    page.load_recipe_file(tmp_path / "a.recipe.json", reproduce=False)
    page.plan = SimpleNamespace(trains={}, align_groups=[])
    monkeypatch.setattr(stack_mod, "filter_names", lambda _p: {"OIII": ["Oxygen"]})
    monkeypatch.setattr(stack_mod.QDialog, "exec", lambda _d: stack_mod.QDialog.DialogCode.Accepted)
    page._edit_filters()                                    # 開了按「確定」
    assert page.filter_aliases == {"Oxygen": "OIII"}
    assert photons_settings.load_settings()["filter_aliases"] == {"H-alpha": "Ha"}


def test_recipe_is_read_in_the_background(app, window, monkeypatch, tmp_path):
    """核對檔案要把每個檔案讀過一遍：放背景，按「停止」就不等了。"""
    page = window.page("stack")
    gate, started = threading.Event(), threading.Event()
    rec = SimpleNamespace(settings=Settings(rejection="median"), files=[], warnings=[])

    def slow(*_a, **_k):
        started.set()
        assert threading.current_thread() is not threading.main_thread()
        gate.wait(20)
        return rec

    monkeypatch.setattr(stack_mod, "load_recipe", slow)
    monkeypatch.setattr(stack_mod, "ask_three", lambda *a, **k: 0)
    try:
        page.handle_drop([tmp_path / "a.recipe.json"])
        assert started.wait(10) and page._reading_recipe and not page.add_btn.isEnabled()
        assert page.stack_btn.isEnabled() and "a.recipe.json" in page.status_text()
        page._stack_or_stop()                               # 停止
        gate.set()
        pump(app, 0.3)
        assert not page._reading_recipe and page._recipe_name is None and page.add_btn.isEnabled()
        page.handle_drop([tmp_path / "b.recipe.json"])
        pump(app, 10, lambda: page._recipe_name is not None)
        assert page._recipe_name == "b.recipe.json" and page.rejection.get() == "median"
        monkeypatch.setattr(stack_mod, "load_recipe", lambda *a, **k: 1 / 0)
        shown = []
        monkeypatch.setattr(stack_mod, "error", lambda _p, text, **_kw: shown.append(text))
        page.handle_drop([tmp_path / "c.recipe.json"])      # 讀不出來：說一聲，按鈕恢復
        pump(app, 10, lambda: shown)
        assert shown and not page._reading_recipe and page.add_btn.isEnabled()
    finally:
        gate.set()
        photons_settings.save_settings(params={})


def test_dropping_a_recipe_while_stacking_changes_nothing(app, window, monkeypatch, tmp_path):
    page = window.page("stack")
    hints = []
    monkeypatch.setattr(page, "is_busy", lambda: True)
    monkeypatch.setattr(page, "busy_hint", lambda: hints.append(1))
    monkeypatch.setattr(stack_mod, "ask_three", lambda *a, **k: pytest.fail("疊到一半不該問"))
    page.handle_drop([tmp_path / "a.recipe.json"])
    page.handle_drop([tmp_path / "a.fits"])
    assert len(hints) == 2 and page._recipe_name is None and not page.files


def test_dragging_the_dark_tolerance_regroups_once(app, window, monkeypatch, tmp_path):
    page = window.page("stack")
    page.files = [tmp_path / "a.fits"]
    calls = []
    monkeypatch.setattr(stack_mod, "ingest", lambda *a, **k: calls.append(k["temp_tolerance"]))
    try:
        for i in range(20):                                 # 拖過二十格
            page.temp_tol.set(3.0 + i * 0.1)
            pump(app, 0.01)
        assert not calls
        pump(app, 10, lambda: calls)
        pump(app, 0.5)
        assert calls == [pytest.approx(4.9)]
    finally:
        page.files = []
        photons_settings.save_settings(params={})


def test_damaged_photons_settings_still_open(app, window, monkeypatch):
    bad = {"params": {"low": "x", "high": None, "scale": 7, "rejection": [], "workers": "many", "bits": 8},
           "filter_aliases": ["Ha"], "list_mode": 3}
    monkeypatch.setattr(photons_settings, "load_settings", lambda: dict(bad))
    page = stack_mod.StackPage(window)
    s = page.settings()
    assert (s.rejection, s.low, s.high, s.output_bits, s.filter_aliases) == ("winsorized", 4.0, 3.0, 32, {})
    assert s.workers >= 1 and page.list_mode.get() == "groups"
    page.close_page()
    page.deleteLater()
