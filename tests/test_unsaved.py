"""沒存的步驟不會默默不見：開別張、重設、換預設集、關視窗之前先問；連開兩張只留最後開的那張；專案檔存不壞。
（0.6.0 以前這幾件事都不問，先開的那張晚到還會把後開的蓋掉。）"""

from __future__ import annotations

import json
import threading

import numpy as np
import pytest
from apu_processing import api as papi
from astropy.io import fits
from conftest import pump
from test_compose import _field, _noisy
from test_studio import _star_field, _write_xisf

from apu_astro import settings
from apu_astro.pages import studio as studio_mod
from apu_astro.studio import chain as ch
from apu_astro.studio import presets


def _image(path, seed=1, shape=(160, 200)):
    _write_xisf(path, _star_field(*shape, seed=seed))
    return path


def _wait_open(app, page):
    pump(app, 30, lambda: page.chain.source is not None and not page.loading)


@pytest.fixture
def page(app, window, tmp_path):
    window.step.set("process")
    pg = window.page("process")
    pg.full_preview.set(False)
    pg.open_paths([_image(tmp_path / "first.xisf")])
    _wait_open(app, pg)
    yield pg
    pg.close_page()
    pg.full_preview.set(True)


@pytest.fixture
def asked(page, monkeypatch):
    """記下問了幾次；asked.answer 是使用者的回答（0＝存、1＝不存、None＝取消）。"""
    class Asked(list):
        answer = None
    a = Asked()
    monkeypatch.setattr(page, "_ask_unsaved", lambda: (a.append(page.chain.source.title()), a.answer)[1])
    return a


@pytest.fixture
def errors(monkeypatch):
    shown = []
    monkeypatch.setattr(studio_mod, "error", lambda _p, text, **_kw: shown.append(text))
    return shown


def _change(page):
    step = next(s for s in page.chain.steps if s.kind == "gradient")
    step.params["smooth"] = 0.33
    return step


def _name(page):
    return page.chain.source.paths[0].name


# ---------------------------------------------------------------------- 要不要問


def test_fresh_image_never_asks(app, window, page, asked, tmp_path):
    assert not page.unsaved()
    page._preset_action("choose:" + presets.APU)                    # 換預設集、看不同步驟、換檢視都不算改過
    page.select(2)
    page.view_mode.set("compare")
    page.view_mode.set("result")
    next(s for s in page.chain.steps if s.kind == "gradient").params["brush"] = 77     # 筆刷大小只影響介面
    assert not page.unsaved()
    page.ask_reset_steps()
    page.open_paths([_image(tmp_path / "second.xisf", 2)])
    _wait_open(app, page)
    assert _name(page) == "second.xisf" and window.close() and asked == []


@pytest.mark.parametrize("change", ["param", "enabled", "layer", "mask", "label", "add", "delete", "move"])
def test_every_kind_of_edit_counts(page, change):
    steps = page.chain.steps
    step = next(s for s in steps if s.kind == "color_grade")
    if change == "param":
        step.params["brightness"] = 0.2
    elif change == "enabled":
        step.enabled = not step.enabled
    elif change == "layer":
        step.layer = "stars"
    elif change == "mask":
        step.mask = {**step.mask, "mode": "bright"}
    elif change == "label":
        step.label = "我的調色"
    elif change == "add":
        steps.append(ch.new_step("curves"))
    elif change == "delete":
        steps.remove(step)
    else:
        steps[0], steps[1] = steps[1], steps[0]
    assert page.unsaved()


def test_changing_back_is_not_a_change(page):
    step = _change(page)
    assert page.unsaved()
    step.params["smooth"] = ch.new_step("gradient").params["smooth"]
    assert not page.unsaved()


@pytest.mark.parametrize("way", ["open", "drop", "stack", "project", "reset", "preset", "close"])
def test_cancel_keeps_everything(app, window, page, asked, tmp_path, way):
    second = _image(tmp_path / "second.xisf", 2)
    project = tmp_path / "other.apuastro"
    other = ch.Chain()
    other.set_source(ch.open_source([second]))
    other.steps = ch.standard_steps(True)
    ch.save_project(other, project)
    record = tmp_path / "s.recipe.json"
    record.write_text("{}", encoding="utf-8")
    step = _change(page)

    def do():
        if way == "open":
            page.open_paths([second])
        elif way == "drop":
            window.open_paths([second])
        elif way == "stack":
            window.step.set("stack")
            window.send_to_process(record)
        elif way == "project":
            page.open_project(project)
        elif way == "reset":
            page.ask_reset_steps()
        elif way == "preset":
            page._preset_action("choose:" + presets.APU)
        else:
            window.step.set("pick")
            assert window.close() is False

    do()
    pump(app, 0.2)
    assert len(asked) == 1 and not page.loading
    assert _name(page) == "first.xisf" and step in page.chain.steps and step.params["smooth"] == 0.33
    assert page.preset == presets.STANDARD and page.project_path is None
    assert window.step.get() == "process"                 # 問的時候看得到是哪一張


def test_dont_save_goes_on(app, window, page, asked, tmp_path):
    asked.answer = 1
    _change(page)
    page.ask_reset_steps()
    assert not page.unsaved() and len(asked) == 1
    _change(page)
    page.open_paths([_image(tmp_path / "second.xisf", 2)])
    _wait_open(app, page)
    assert _name(page) == "second.xisf" and len(asked) == 2 and not page.unsaved()
    _change(page)
    assert window.close() and len(asked) == 3


def test_save_first_then_go_on(app, page, asked, errors, tmp_path, monkeypatch):
    out = tmp_path / "work.apuastro"
    where = [str(out)]
    monkeypatch.setattr(studio_mod.QFileDialog, "getSaveFileName", lambda *a, **k: (where[0], ""))
    second = _image(tmp_path / "second.xisf", 2)
    asked.answer = 0
    _change(page)
    where[0] = ""                                         # 選了存、存檔視窗又按取消：留在原地
    page.open_paths([second])
    assert not page.loading and page.unsaved() and not out.exists()
    where[0] = str(tmp_path / "沒有這個資料夾" / "x.apuastro")      # 存不進去：說原因、留在原地
    page.open_paths([second])
    assert not page.loading and page.unsaved() and "找不到檔案或資料夾" in errors[-1]
    where[0] = str(out)
    page.open_paths([second])
    _wait_open(app, page)
    assert _name(page) == "second.xisf" and page.project_path is None
    page.open_project(out)                                # 存下來的打開跟剛才一樣，而且不算改過
    _wait_open(app, page)
    step = next(s for s in page.chain.steps if s.kind == "gradient")
    assert _name(page) == "first.xisf" and step.params["smooth"] == 0.33
    assert page.project_path == out and not page.unsaved() and len(asked) == 3
    step.params["smooth"] = 0.4
    assert page.unsaved()
    assert page.ask_save_project() is True and not page.unsaved()


def test_compose_change_counts_and_is_saved(app, window, tmp_path, monkeypatch):
    """多張單色合成：改了強度算改過；還沒重新合成完就存，存的是新的。"""
    truth = _field(6, n=60, size=(160, 200))
    paths = []
    for i, name in enumerate(("Ha", "OIII")):
        paths.append(tmp_path / f"{name}.fits")
        papi.save_fits(paths[-1], _noisy(truth, 1.0 - 0.4 * i, 1.0, 100, i), fits.Header({"FILTER": name}))
    out = tmp_path / "c.apuastro"
    monkeypatch.setattr(studio_mod.QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    window.step.set("process")
    pg = window.page("process")
    pg.open_paths(paths)
    _wait_open(app, pg)
    assert not pg.unsaved()
    pg._compose_file(0, strength=0.5)
    assert pg.unsaved() and pg.ask_save_project() and not pg.unsaved()
    saved = json.loads(out.read_text(encoding="utf-8"))["source"]["compose"]
    assert [c[2] for c in saved["channels"] if c[1] == 0] == [0.5]
    pump(app, 30, lambda: pg._unfinished_compose() is None and pg._job is None)
    assert not pg.unsaved()                               # 換到畫面上之後也還是「存過了」
    pg.open_paths([out])
    pump(app, 0.1)
    _wait_open(app, pg)
    assert [c[2] for c in pg.chain.source.compose["channels"] if c[1] == 0] == [0.5] and not pg.unsaved()
    pg.close_page()


# ---------------------------------------------------------------------- 連開兩張


@pytest.fixture
def slow(monkeypatch):
    """檔名有 slow 的那張先卡住，slow.set() 才開得完（檔名有 bad 的開不起來）。"""
    go = threading.Event()
    real = ch.open_source

    def held(paths, *a, **k):
        if "slow" in paths[0].name:
            go.wait(30)
        if "bad" in paths[0].name:
            raise OSError("測試：檔案讀不出來")
        return real(paths, *a, **k)

    monkeypatch.setattr(ch, "open_source", held)
    yield go
    go.set()


def test_last_opened_image_wins(app, page, slow, errors, tmp_path):
    page.open_paths([_image(tmp_path / "slow.xisf", 2)])
    page.open_paths([_image(tmp_path / "fast.xisf", 3)])
    _wait_open(app, page)
    assert _name(page) == "fast.xisf"
    _change(page)
    slow.set()                                            # 先開的那張現在才好：不理它
    page.wait_idle(30)
    pump(app, 0.3)
    assert _name(page) == "fast.xisf" and page.unsaved() and not page.loading and errors == []


def test_late_failure_of_an_earlier_open_is_ignored(app, page, slow, errors, tmp_path):
    page.open_paths([_image(tmp_path / "slow_bad.xisf", 2)])
    page.open_paths([_image(tmp_path / "fast.xisf", 3)])
    _wait_open(app, page)
    slow.set()
    page.wait_idle(30)
    pump(app, 0.3)
    assert _name(page) == "fast.xisf" and errors == []


def test_failed_open_keeps_the_current_image(app, page, slow, errors, tmp_path):
    _change(page)
    page._ask_unsaved = lambda: 1
    page.open_paths([_image(tmp_path / "bad.xisf", 2)])
    pump(app, 30, lambda: not page.loading)
    assert len(errors) == 1 and "打不開：bad.xisf" in errors[0] and "測試：檔案讀不出來" in errors[0]
    assert "Traceback" not in errors[0]
    assert _name(page) == "first.xisf" and page.unsaved() and page.progress is None


def test_dropping_a_folder_says_why(page, tmp_path):
    page.open_paths([tmp_path])
    assert not page.loading and "不是資料夾" in page.status_text()


# ---------------------------------------------------------------------- 專案檔


def test_project_save_is_atomic(page, tmp_path, monkeypatch):
    path = tmp_path / "p.apuastro"
    ch.save_project(page.chain, path)
    before = path.read_bytes()

    def broken(_src, _target):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(settings.os, "replace", broken)
    with pytest.raises(OSError):
        ch.save_project(page.chain, path)
    assert path.read_bytes() == before and [p.name for p in tmp_path.glob("p.*")] == ["p.apuastro"]


def test_unfinished_compose_is_saved_in_the_right_format(tmp_path):
    """RGB／HOO／SHO 照舊寫舊格式（舊版也打得開），改過強度也是；改了顏色才寫新格式。"""
    truth = _field(6, n=30)
    paths = []
    for i, name in enumerate(("Ha", "OIII")):
        paths.append(tmp_path / f"{name}.fits")
        papi.save_fits(paths[-1], _noisy(truth, 1.0, 1.0, 100, i), fits.Header({"FILTER": name}))
    c = ch.Chain()
    c.set_source(ch.open_source(paths))
    c.steps = ch.standard_steps(True, c.source.narrowband)
    path = tmp_path / "p.apuastro"

    def saved(compose):
        ch.save_project(c, path, None, compose)
        data = json.loads(path.read_text(encoding="utf-8"))
        return data["format"], data["source"]["compose"]["channels"]

    fmt, channels = saved(None)
    assert fmt == ch.PROJECT_FORMAT and [len(x) for x in channels] == [3, 3]
    stronger = {**c.source.compose, "channels": [[*x[:2], 0.5, x[3]] for x in c.source.compose["channels"]]}
    fmt, channels = saved(stronger)
    assert fmt == ch.PROJECT_FORMAT and [x[2] for x in channels] == [0.5, 0.5]
    red = {**stronger, "channels": [[*x[:3], [1.0, 0.0, 0.0]] for x in stronger["channels"]]}
    fmt, channels = saved(red)
    assert fmt == ch.PROJECT_FORMAT_COMPOSE and channels[1][3] == [1.0, 0.0, 0.0]


@pytest.mark.parametrize("text, want", [
    ("{\"format\": \"apu-astro-studio/2\", \"steps\": [", "內容壞了"),
    ("[1, 2]", "內容壞了"),
    ("{\"format\": \"apu-astro-studio/9\"}", "比較新的版本"),
    ("{\"format\": \"apu-astro-studio/2\", \"steps\": [{\"kind\": \"unknown_tool\"}]}", "比較新的版本")])
def test_unreadable_projects_are_explained(page, errors, tmp_path, text, want):
    path = tmp_path / "x.apuastro"
    path.write_text(text, encoding="utf-8")
    page.open_project(path)
    assert len(errors) == 1 and want in errors[0]
    assert page.project_path is None and not page.loading and _name(page) == "first.xisf"


def test_project_menu_before_opening_anything(app, window, monkeypatch):
    window.step.set("process")
    page = window.page("process")
    assert page.chain.source is None and page.project_btn.isEnabled()
    menu = page.project_btn.menu()
    menu.aboutToShow.emit()
    enabled = [a.isEnabled() for a in menu.actions() if not a.isSeparator()]
    assert enabled == [True, False, False]                # 開啟專案可以按，儲存、重設要等有圖


def test_startup_with_a_project_goes_to_process(app, window, page, asked, tmp_path):
    path = tmp_path / "p.apuastro"
    ch.save_project(page.chain, path)
    window.step.set("pick")
    window.open_startup([path])
    _wait_open(app, page)
    assert window.step.get() == "process" and page.project_path == path
    assert np.asarray(page.chain.source.image).shape == (3, 160, 200)
