"""挑片：讀 APU Pick 的範例報表，結果與 Pick 相同；保留的片送去疊圖。"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from conftest import pump
from PySide6.QtCore import Qt

# APU Pick 的範例資料：放在 Studio 旁邊的 astro-light-selector（CI 也這樣 checkout）；worktree 裡多兩層，往上找
SAMPLES = next((p / "astro-light-selector" / "samples" for p in Path(__file__).resolve().parents
                if (p / "astro-light-selector" / "samples").is_dir()),
               Path(__file__).resolve().parents[2] / "astro-light-selector" / "samples")


@pytest.fixture
def samples(tmp_path: Path) -> Path:
    if not SAMPLES.is_dir():
        pytest.skip("APU Pick 的範例資料不在旁邊")
    folder = tmp_path / "lights"
    folder.mkdir()
    for f in SAMPLES.glob("*.fits"):
        shutil.copy2(f, folder / f.name)
    shutil.copy2(SAMPLES / "selection_report.csv", folder / "selection_report.csv")
    return folder


def test_open_folder_reads_report(app, window, samples):
    page = window.page("pick")
    page.open_folder(samples)
    pump(app, 0.5)
    sel = page.selection
    assert sel is not None and len(sel.decisions) == 11
    rejected = {Path(d.metrics.file).name for d in sel.decisions if not d.keep}
    assert {"bad_cloud.fits", "bad_seeing.fits", "bad_trailing.fits"} <= rejected
    assert page.table.rowCount() == 11
    assert page.chart.ordered and len(page.chart.ordered) == 11
    assert page.rail_text() == f"{sel.n_keep}/11"


def test_override_from_keyboard(app, window, samples):
    page = window.page("pick")
    page.open_folder(samples)
    pump(app, 0.3)
    page.view.set("list")
    row = next(r for r in range(page.table.rowCount()) if page.table.item(r, 0).text() == "light_000.fits")
    page.table.selectRow(row)
    page._set_override("reject")
    assert page.overrides == {"light_000.fits": "reject"}
    d = next(d for d in page.selection.decisions if Path(d.metrics.file).name == "light_000.fits")
    assert not d.keep and d.override == "reject"
    report = (samples / "selection_report.csv").read_text(encoding="utf-8-sig")
    assert "manual" in report or "reject" in report


def test_stop_keeps_measured_frames_and_measure_new(app, window, samples, monkeypatch):
    """Pick 0.9：按停止時量好的留著；「量測新檔案」只量還沒有結果的。"""
    from apu_astro.pages import pick as pick_mod
    page = window.page("pick")
    page.open_folder(samples)
    pump(app, 0.3)
    done, rest = page.frames[:4], page.frames[4:]
    page.frames = []
    page._handle(("cancelled", done))                       # 停止時引擎交回已量好的 4 張
    assert len(page.frames) == 4 and page.selection is not None and page.new_btn.isEnabled()
    started = []
    monkeypatch.setattr(page, "_run_measure", lambda files, home, kind: started.append((len(files), kind)))
    page._measure_new()
    assert started == [(7, "added")]                        # 只量剩下的 7 張
    page._handle(("added", rest))
    assert len(page.frames) == 11
    shown = []
    monkeypatch.setattr(pick_mod, "info", lambda _p, text: shown.append(text))
    started.clear()
    page._measure_new()
    assert not started and shown                            # 都量過了：只提示，不開工作


def test_threshold_and_grouping_are_remembered(app, window, samples):
    from astro_light_selector import settings as pick_settings

    from apu_astro.pages.pick import PickPage
    page = window.page("pick")
    page.open_folder(samples)
    pump(app, 0.3)
    try:
        page.method.set("keep_best")
        page.keep_best.set(60.0)
        page.grouping["night"].set(True)
        page._apply()
        st = pick_settings.load_settings()
        assert st["threshold"]["method"] == "keep_best" and st["threshold"]["keep_best"] == 60.0
        assert "night" in st["group_keys"]
        again = PickPage(window)                            # 下次開啟：照上次的
        assert again.method.get() == "keep_best" and again.keep_best.get() == 60.0 and again.grouping["night"].get()
        again.deleteLater()
    finally:
        pick_settings.save_settings(threshold=None, group_keys=None)


def _select(app, page, name: str) -> None:
    page.view.set("list")
    row = next(r for r in range(page.table.rowCount()) if page.table.item(r, 0).text() == name)
    page.table.selectRow(row)
    page._load_preview()
    pump(app, 20, lambda: page._preview_key in page._previews)


def test_info_histogram_and_field_panes(app, window, samples):
    """清單右邊的資訊、直方圖、像場（Pick 0.6～0.9）：文字來自 Pick，圖用 Qt 畫。"""
    from astro_light_selector import settings as pick_settings
    page = window.page("pick")
    page.open_folder(samples)
    pump(app, 0.3)
    _select(app, page, "light_000.fits")
    try:
        page.pane.set("info")
        text = page.info_text.toPlainText()
        assert "FWHM" in text and len(text) > 200
        page.pane.set("hist")
        assert page.hist_view.preview is not None and page.hist_view.preview.hist is not None
        assert page.hist_stats.toPlainText().strip()
        for stretch in ("linear", "stretched"):
            page.hist_stretch.set(stretch)
            assert page.hist_view.grab().width() > 0                    # 兩種座標都畫得出來（不丟例外）
        page.pane.set("field")
        key = page._preview_key
        pump(app, 60, lambda: not page._field_running and key in page._field_cache)
        result = page._field_cache[key]
        assert not isinstance(result, str), result
        assert page.field_plot.result is result and page.field_text.toPlainText().strip()
        for view in ("quad", "grid"):
            page.field_view.set(view)
            assert page.field_plot.grab().width() > 0
        page.field_mode.set("average")                                  # 分數最高的幾張保留片一起量
        pump(app, 120, lambda: not page._field_running and page.field_plot.result is not None)
        assert page.field_plot.result.n_frames > 1
        assert pick_settings.load_settings()["preview_pane"] == "field"
    finally:
        pick_settings.save_settings(preview_pane="preview", field_mode="single", field_view="grid",
                                    hist_stretch="stretched")


def test_pick_detail_loads_without_matplotlib(monkeypatch):
    """打包版沒有 matplotlib：Pick 的 detail 靠空殼載入，載完空殼要拿掉（別的套件 import matplotlib 仍然要失敗）。"""
    import builtins
    import sys

    from apu_astro.pages import pick_detail
    saved = {k: sys.modules.pop(k) for k in list(sys.modules)
             if k == "matplotlib" or k.startswith("matplotlib.") or k in ("astro_light_selector.detail",
                                                                          "astro_light_selector.plot")}
    real_import = builtins.__import__

    def no_matplotlib(name, *a, **k):
        if (name == "matplotlib" or name.startswith("matplotlib.")) and name not in sys.modules:
            raise ImportError("No module named 'matplotlib'")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_matplotlib)
    monkeypatch.setattr(pick_detail, "_detail", None)
    try:
        detail = pick_detail.pick_detail()
        assert detail.histogram_stats(None) == [] and callable(detail.info_lines)
        assert "matplotlib" not in sys.modules and "matplotlib.figure" not in sys.modules
    finally:
        monkeypatch.undo()
        for k in ("astro_light_selector.detail", "astro_light_selector.plot"):
            sys.modules.pop(k, None)
        sys.modules.update(saved)
        pick_detail._detail = None


def test_organize_and_undo(app, window, samples, monkeypatch):
    """整理檔案（Pick 0.6）：依曝光搬進子資料夾，量測結果跟著換位置；復原整理搬回原位。"""
    from apu_astro.pages import pick as pick_mod
    page = window.page("pick")
    page.open_folder(samples)
    pump(app, 0.3)
    monkeypatch.setattr(pick_mod, "ask_yes_no", lambda *a, **k: True)
    said = []
    monkeypatch.setattr(pick_mod, "info", lambda _p, text: said.append(text))
    for k, var in page.organize_by.items():
        var.set(k == "exposure")
    before = sorted(p.name for p in samples.glob("*.fits"))
    page._organize()
    assert not said, said
    moved = sorted(p.name for p in samples.rglob("*.fits") if p.parent != samples)
    assert moved == before and not list(samples.glob("*.fits"))          # 全部進了子資料夾
    assert len(page.frames) == 11 and all(Path(f.file).exists() for f in page.frames)
    assert page.recursive.get() and page.selection is not None and len(page.selection.decisions) == 11
    page._undo_organize()
    assert sorted(p.name for p in samples.glob("*.fits")) == before
    assert all(Path(f.file).parent == samples for f in page.frames)


def test_move_and_restore_rejects_in_subfolders(app, window, samples, tmp_path, monkeypatch):
    """包含子資料夾時搬淘汰片（照 APU Pick 0.9）：預設搬到各資料夾裡的 rejected；自訂資料夾照子資料夾結構放、
    每個資料夾記住；還原搬回原位。Studio 0.2 這裡會 ValueError（move_files 沒給 folder）。"""
    from astro_light_selector import settings as pick_settings
    from astro_light_selector.i18n import tr as ptr
    from astro_light_selector.pipeline import frame_key

    from apu_astro.pages import pick as pick_mod
    page = window.page("pick")
    page.open_folder(samples)
    pump(app, 0.3)
    monkeypatch.setattr(pick_mod, "ask_yes_no", lambda *a, **k: True)
    said = []
    monkeypatch.setattr(pick_mod, "info", lambda _p, text: said.append(text))
    monkeypatch.setattr(pick_mod, "error", lambda _p, text, **_kw: said.append(text))
    for k, var in page.organize_by.items():
        var.set(k == "exposure")
    page._organize()                                             # 影像搬進子資料夾，切到包含子資料夾
    assert page.recursive.get() and page._reject_dir() is None
    assert page.reject_label.text() == ptr("gui.reject_each") and page.change_btn.isEnabled()
    rejected = [Path(d.metrics.file) for d in page.selection.decisions if not d.keep]
    assert rejected and all(p.parent != samples for p in rejected)
    key = frame_key(rejected[0], samples)

    page._move()                                                 # 預設：各資料夾裡的 rejected
    assert not said, said
    assert all(not p.exists() and (p.parent / "rejected" / p.name).is_file() for p in rejected)
    assert page._current_path(key).resolve() == (rejected[0].parent / "rejected" / rejected[0].name).resolve()
    page._restore()
    assert not said, said
    assert all(p.is_file() for p in rejected)

    custom = tmp_path / "rejects"                                # 自訂：照子資料夾結構放
    page._set_reject(custom)
    assert page.default_reject_btn.isEnabled() and ptr("gui.reject_mirror") in page.reject_label.text()
    page._move()
    assert not said, said
    assert all(not p.exists() and (custom / p.relative_to(samples)).is_file() for p in rejected)
    page.open_folder(samples)                                    # 重開同一個資料夾：還記得自訂的資料夾、找得到搬走的片
    pump(app, 0.3)
    assert page.recursive.get() and page.reject_dir_override == custom
    assert page._current_path(key).resolve() == (custom / key).resolve()
    assert len(page.frames) == 11
    page._restore()
    assert not said, said
    assert all(p.is_file() for p in rejected)
    page._set_reject(None)
    assert page._reject_dir() is None and not page.default_reject_btn.isEnabled()
    assert str(samples.resolve()) not in (pick_settings.load_settings().get("reject_dirs") or {})


def test_send_kept_frames_to_stack(app, window, samples):
    page = window.page("pick")
    page.open_folder(samples)
    pump(app, 0.3)
    kept = page.kept_paths()
    assert kept and all(p.exists() for p in kept)
    page.send_to_stack()
    pump(app, 0.2)
    assert window.step.get() == "stack"
    stack = window.page("stack")
    assert {p.name for p in stack.files} == {p.name for p in kept}
    pump(app, 20, lambda: not stack._planning)
    assert stack.plan is not None and len(stack.plan.lights) == len(kept)


def _names(page) -> list[str]:
    return [page.table.item(r, 0).text() for r in range(page.table.rowCount())]


def _choose(page, name: str) -> None:
    page.table.selectRow(_names(page).index(name))


def _picked(page) -> list[str]:
    return [Path(k).name for k in page._selected_keys()]


def test_keyboard_picking_never_skips_a_frame(app, window, samples):
    """K／X 之後移到「原本的下一張」：那一列消失、排序變了都一樣（以前只看淘汰片時按 K 會跳過一張）。"""
    page = window.page("pick")
    page.open_folder(samples)
    pump(app, 0.3)
    page.view.set("list")
    page.only_reject.set(True)
    order = _names(page)
    assert len(order) >= 3
    _choose(page, order[0])
    for i, name in enumerate(order[:-1]):                       # 一路按 K：每一張都輪得到
        assert _picked(page) == [name]
        page._set_override("keep")
        assert _names(page) == order[i + 1:]
    assert _picked(page) == [order[-1]]
    page._set_override("keep")                                  # 最後一張也留下：清單空了，不出錯
    assert not _names(page) and len(page.overrides) == len(order)
    page.only_reject.set(False)

    page.table.sortByColumn(2, Qt.SortOrder.AscendingOrder)     # 依結果排序：按 X 之後那一列跑到最上面
    order = _names(page)
    _choose(page, order[4])
    page._set_override("reject")
    assert _names(page) != order and _picked(page) == [order[5]]
    page._set_override(None)
    page.table.sortByColumn(0, Qt.SortOrder.AscendingOrder)
    _choose(page, _names(page)[-1])
    page._set_override("reject")                                # 已經是最後一張：留在原地
    assert _picked(page) == [_names(page)[-1]]


def test_override_updates_only_the_rows_that_changed(app, window, samples):
    page = window.page("pick")
    page.open_folder(samples)
    pump(app, 0.3)
    page.view.set("list")
    names = _names(page)
    items = {n: page.table.item(r, 0) for r, n in enumerate(names)}
    keep = next(d for d in page.selection.decisions if d.keep)
    name = Path(keep.metrics.file).name
    _choose(page, name)
    page._set_override("reject")
    assert _names(page) == names
    assert {n for r, n in enumerate(names) if page.table.item(r, 0) is not items[n]} == {name}
    row = names.index(name)
    assert page.table.item(row, 2).text().startswith("✎") and page.metrics["manual"].value.text() == "1"
    # 一次改很多張：選取留著，按 A 可以整批改回來
    page.table.clearSelection()
    for r in (0, 1, 2):
        page.table.item(r, 0).setSelected(True)
    chosen = _picked(page)
    page._set_override("keep")
    assert _picked(page) == chosen
    page._set_override(None)
    assert not set(page.overrides) & set(chosen)
    # 趨勢圖在看清單時不重畫，切回去才畫
    before = page.chart.ordered
    page.view.set("plot")
    assert page.chart.ordered is not before
    assert sum(d.override is not None for d in page.chart.ordered) == len(page.overrides)


def test_overrides_reach_the_report_before_leaving(app, window, samples, tmp_path):
    """報表晚一點才寫；換資料夾、關視窗之前一定會寫。"""
    page = window.page("pick")
    page.open_folder(samples)
    pump(app, 0.3)
    page.view.set("list")
    report = samples / "selection_report.csv"
    _choose(page, "light_000.fits")
    page._set_override("reject")
    assert page._report_timer.isActive() and "manual" not in _row(report, "light_000.fits")
    other = tmp_path / "other"
    other.mkdir()
    page.open_folder(other)                                     # 還沒寫就換資料夾
    assert "reject" in _row(report, "light_000.fits") and not page._report_timer.isActive()
    page.open_folder(samples)
    assert page.overrides == {"light_000.fits": "reject"}
    page.view.set("list")
    _choose(page, "light_001.fits")
    page._set_override("reject")
    page.close_page()
    assert "reject" in _row(report, "light_001.fits")


def _row(report: Path, name: str) -> str:
    return next(line for line in report.read_text(encoding="utf-8-sig").splitlines() if line.startswith(name))


def test_switching_language_keeps_the_results(app, window, samples):
    """換語言會重建介面：清單、選到的片、門檻細節、趨勢圖要填回去（以前變成空白）。"""
    page = window.page("pick")
    page.open_folder(samples)
    pump(app, 0.3)
    page.view.set("list")
    names = _names(page)
    _choose(page, names[3])
    try:
        window._language_clicked("en")
        assert _names(page) == names and _picked(page) == [names[3]]
        assert "Keep" in page.table.item(3, 2).text() or "Reject" in page.table.item(3, 2).text()
        assert len(page.details_text.toPlainText()) > 50
        page.view.set("plot")
        assert len(page.chart.ordered) == len(names)
    finally:
        window._language_clicked("zh")


def test_damaged_pick_settings_still_open(app, window, monkeypatch):
    """設定檔裡的數值壞掉（被改成文字、型別不對）：照預設值開，不會整頁打不開。"""
    from astro_light_selector import settings as pick_settings
    from astro_light_selector.grouping import EXPOSURE_TOLERANCE

    from apu_astro.pages.pick import PickPage
    bad = {"exposure_tolerance": "很多", "weights": {"fwhm": None, "n_stars": "x"}, "threshold": [1], "group_keys": 3}
    monkeypatch.setattr(pick_settings, "load_settings", lambda: dict(bad))
    page = PickPage(window)
    assert page.exposure_tol.get() == EXPOSURE_TOLERANCE
    assert sum(v.get() for v in page.weights.values()) > 0
    page.deleteLater()
