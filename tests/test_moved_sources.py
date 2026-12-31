"""專案的來源檔搬走了：先自己找（專案檔旁邊），找不到請使用者指定一張，其他的跟著找；不用整個重做。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from conftest import pump
from test_studio import _write_xisf

from apu_astro.pages import studio as studio_mod
from apu_astro.studio import chain as ch


def _touch(*paths: Path) -> None:
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")


def test_find_beside_the_project(tmp_path):
    """整個資料夾搬走、換一台電腦：照原本的資料夾結構在專案檔的資料夾裡找。"""
    new = tmp_path / "E" / "M42"
    project = new / "m42.apuastro"
    _touch(new / "Ha" / "master.fits", new / "OIII" / "master.fits", new / "rgb.xisf")
    old = [r"D:\Astro\M42\Ha\master.fits", r"D:\Astro\M42\OIII\master.fits", r"D:\Astro\M42\rgb.xisf"]
    assert ch.find_sources(old, project) == [new / "Ha" / "master.fits", new / "OIII" / "master.fits", new / "rgb.xisf"]
    old = ["/Users/a/M42/Ha/master.fits", "/Users/a/M42/OIII/master.fits", "/Users/a/M42/rgb.xisf"]        # Mac 存的
    assert None not in ch.find_sources(old, project)
    assert ch.find_sources([r"D:\Astro\M42\lum.xisf"], project) == [None]


def test_original_place_wins(tmp_path):
    here, there = tmp_path / "a" / "m.fits", tmp_path / "b" / "m.fits"
    _touch(here, there)
    assert ch.find_sources([str(here)], tmp_path / "b" / "p.apuastro") == [here]


def test_same_name_is_never_used_twice(tmp_path):
    """兩張都叫 master.fits、專案檔旁邊只有一張：不能兩個通道用同一張。"""
    _touch(tmp_path / "master.fits")
    got = ch.find_sources([r"D:\Ha\master.fits", r"D:\OIII\master.fits"], tmp_path / "p.apuastro")
    assert got == [tmp_path / "master.fits", None]


@pytest.mark.parametrize("ha,oiii,sii", [("M42/Ha/master.fits", "M42/OIII/master.fits", "M42/SII/master.fits"),
                                         ("M42/Ha.fits", "M42/OIII.fits", "M42/SII.fits")])
def test_others_follow_the_one_located(tmp_path, ha, oiii, sii):
    names = [ha, oiii, sii]
    old = [str(tmp_path / "old" / n) for n in names]
    new = [tmp_path / "somewhere" / "else" / n for n in names]
    _touch(*new)
    project = tmp_path / "p.apuastro"
    assert ch.find_sources(old, project) == [None] * 3
    assert ch.find_sources(old, project, {0: new[0]}) == new
    renamed = new[0].with_name("改名了.fits")
    new[0].rename(renamed)
    got = ch.find_sources(old, project, {0: renamed})                              # 改了名字：看同一個資料夾
    assert got == ([renamed, None, None] if "/Ha/" in ha else [renamed, *new[1:]])


# ---------------------------------------------------------------------- 畫面


@pytest.fixture
def page(app, window, tmp_path):
    window.step.set("process")
    pg = window.page("process")
    pg.full_preview.set(False)
    yield pg
    pg.close_page()
    pg.full_preview.set(True)


def _wait(app, page):
    pump(app, 30, lambda: not page.loading)


def _project(app, page, folder: Path, names=("Ha.xisf", "OIII.xisf")) -> Path:
    rng = np.random.default_rng(3)
    folder.mkdir(parents=True)
    paths = []
    for i, n in enumerate(names):
        paths.append(folder / n)
        _write_xisf(paths[-1], (0.05 * (i + 1) + rng.normal(0, 0.002, (1, 120, 160))).astype(np.float32))
    page.open_paths(paths)
    _wait(app, page)
    page.chain.steps[0].params["turns"] = 1
    page.chain.source.coverages = [folder / f"{Path(n).stem}_coverage.fits" for n in names]
    project = folder.parent / "p.apuastro"
    ch.save_project(page.chain, project, {"preset": "standard", "view": "simple"})
    page._saved = page._work_print()
    return project


def test_open_project_after_moving_the_images(app, page, tmp_path, monkeypatch):
    project = _project(app, page, tmp_path / "old" / "M42")
    before = page.chain.source.image.copy()
    new = tmp_path / "new" / "M42"
    new.parent.mkdir()
    shutil.move(str(tmp_path / "old" / "M42"), str(new))
    asked, loads = [], []
    monkeypatch.setattr(page, "_ask_source", lambda missing, _p: (asked.append(missing), None)[1])
    page.open_project(project)                                                     # 按取消：目前開著的不受影響
    assert len(asked) == 1 and len(asked[0]) == 2 and not page.loading
    np.testing.assert_array_equal(page.chain.source.image, before)
    monkeypatch.setattr(page, "_ask_source", lambda missing, _p: (asked.append(missing), new / "Ha.xisf")[1])
    real = ch.open_source
    monkeypatch.setattr(ch, "open_source", lambda *a: (loads.append(a), real(*a))[1])
    (new / "OIII_coverage.fits").write_bytes(b"x")
    page.open_project(project)
    _wait(app, page)
    assert len(asked) == 2                                                         # 只問一張，另一張跟著找到
    assert page.chain.source.paths == [new / "Ha.xisf", new / "OIII.xisf"]
    np.testing.assert_array_equal(page.chain.source.image, before)
    assert page.chain.steps[0].params["turns"] == 1 and page.project_path == project and not page.unsaved()
    assert loads[0][2] == [None, new / "OIII_coverage.fits"]                       # 覆蓋率圖也跟著搬
    pump(app, 30, lambda: bool(page.image.note_text))
    assert str(new) in page.image.note_text
    ch.save_project(page.chain, project)                                           # 存一次就記住
    assert json.loads(project.read_text(encoding="utf-8"))["source"]["paths"] == [str(new / "Ha.xisf"), str(new / "OIII.xisf")]


def test_open_project_moved_together_with_the_images(app, page, tmp_path, monkeypatch):
    """專案檔跟影像一起搬：不用問。"""
    project = _project(app, page, tmp_path / "old" / "M42")
    shutil.move(str(tmp_path / "old"), str(tmp_path / "new"))
    monkeypatch.setattr(page, "_ask_source", lambda *_a: pytest.fail("不用問"))
    page.open_project(tmp_path / "new" / project.name)
    _wait(app, page)
    assert page.chain.source.paths == [tmp_path / "new" / "M42" / n for n in ("Ha.xisf", "OIII.xisf")]


def test_question_and_file_dialog(app, page, tmp_path, monkeypatch):
    said, dialogs = [], []
    monkeypatch.setattr(studio_mod, "ask_three", lambda _w, text, options: (said.append((text, options)), 0)[1])
    monkeypatch.setattr(studio_mod.QFileDialog, "getOpenFileName",
                        lambda _w, title, start, flt: (dialogs.append((title, start, flt)), (str(tmp_path / "x.fits"), ""))[1])
    (tmp_path / "Astro").mkdir()
    missing = [str(tmp_path / "Astro" / "M42" / "Ha.fits"), str(tmp_path / "Astro" / "M42" / "OIII.fits")]
    assert page._ask_source(missing, tmp_path / "p.apuastro") == tmp_path / "x.fits"
    text, options = said[0]
    assert missing[0] in text and "還有 1 個" in text and len(options) == 2
    title, start, flt = dialogs[0]
    assert "Ha.fits" in title and start == str(tmp_path / "Astro") and "*.apuastro" not in flt
    monkeypatch.setattr(studio_mod, "ask_three", lambda *_a: None)
    assert page._ask_source(missing[:1], tmp_path / "p.apuastro") is None and len(dialogs) == 1
