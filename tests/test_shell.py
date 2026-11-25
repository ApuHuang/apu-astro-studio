"""外殼：翻譯完整、換步驟、換語言（三個套件一起換）、拖放分派。"""

from __future__ import annotations

from apu_astro import i18n
from conftest import pump


def test_catalogs_have_same_keys():
    assert set(i18n._ZH) == set(i18n._EN)


def test_set_language_switches_all_packages():
    from apu_photons import i18n as ph
    from apu_processing.api import i18n as pr
    from astro_light_selector import i18n as pk
    i18n.set_language("en")
    try:
        assert pk.get_language() == ph.get_language() == pr.get_language() == "en"
        assert i18n.tr("step.pick") == "Pick"
    finally:
        i18n.set_language("zh")
    assert pk.get_language() == "zh"


def test_steps_and_lazy_pages(app, window):
    assert set(window.pages) == {window.step.get()}
    for key in ("pick", "stack", "process"):
        window.step.set(key)
        pump(app, 0.3)
        assert window.stack.currentWidget() is window.pages[key]
    assert set(window.pages) == {"pick", "stack", "process"}


def test_language_rebuilds_pages(app, window):
    for key in ("pick", "stack", "process"):
        window.page(key)
    window.lang_var.set("en")
    pump(app, 0.3)
    try:
        assert window.pages["pick"].measure_btn.text() == "Measure"
        assert window.pages["stack"].stack_btn.text() == "Stack"
        assert window.title.text() == "Nothing open"
    finally:
        window.lang_var.set("zh")
        pump(app, 0.2)
    assert window.pages["pick"].measure_btn.text() == "量測"


def test_startup_recipe_goes_to_process(app, window, tmp_path, monkeypatch):
    opened = []
    page = window.page("process")
    monkeypatch.setattr(page, "handle_drop", lambda paths: opened.extend(paths))
    window.step.set("pick")
    recipe = tmp_path / "M42.recipe.json"
    window.open_startup([recipe])
    assert window.step.get() == "process" and opened == [recipe]


def test_studio_buttons_enabled_after_open(app, window, tmp_path):
    # 0.1.3／0.1.4：開好圖後出圖、專案、檢視切換還是停用，要切換語言（整頁重建）才能按
    import numpy as np
    from astropy.io import fits
    img = tmp_path / "x.fits"
    rng = np.random.default_rng(0)
    fits.writeto(img, (0.1 + 0.01 * rng.standard_normal((3, 120, 160))).astype(np.float32))
    window.step.set("process")
    page = window.page("process")
    assert not page.export_btn.isEnabled()
    page.open_paths([img])
    pump(app, 30.0, lambda: page.chain.source is not None and not page.loading)
    assert page.export_btn.isEnabled() and page.project_btn.isEnabled() and page.view_seg.isEnabled()


def test_close_without_work(app, window):
    assert not any(p.is_busy() for p in window.pages.values())
    assert window.close()


def test_adding_dualband_disables_color_cal(app, window, tmp_path):
    """加「雙峰分離（實驗）」時，後面的校色自動關掉（HOO 不適用依星點顏色的白平衡）。"""
    import numpy as np
    from astropy.io import fits
    img = tmp_path / "x.fits"
    rng = np.random.default_rng(0)
    fits.writeto(img, (0.1 + 0.01 * rng.standard_normal((3, 120, 160))).astype(np.float32))
    window.step.set("process")
    page = window.page("process")
    page.open_paths([img])
    pump(app, 30.0, lambda: page.chain.source is not None and not page.loading)
    kinds = [s.kind for s in page.chain.steps]
    assert "color_cal" in kinds and page.chain.steps[kinds.index("color_cal")].enabled
    page.selected = 0                       # 選第 1 步（裁切），加在它後面
    page.add_step("dualband")
    kinds = [s.kind for s in page.chain.steps]
    assert kinds[1] == "dualband"
    assert not page.chain.steps[kinds.index("color_cal")].enabled


def test_filter_guess_shown(app, window, tmp_path):
    """背景猜到濾鏡：步驟清單的副標題寫出來；雙峰而且還沒加雙峰分離時，左下角提示（不改步驟）。"""
    import numpy as np
    from astropy.io import fits
    from apu_astro.studio import locus
    img = tmp_path / "x.fits"
    rng = np.random.default_rng(0)
    fits.writeto(img, (0.1 + 0.01 * rng.standard_normal((3, 120, 160))).astype(np.float32))
    window.step.set("process")
    page = window.page("process")
    page.open_paths([img])
    pump(app, 30.0, lambda: page.chain.source is not None and not page.loading)
    pump(app, 60.0, lambda: page.image.has_image)      # 提示等第一張預覽出來才顯示
    before = [(s.kind, s.enabled) for s in page.chain.steps]
    page._filter_found(page.chain.source, locus.FilterGuess("dualband", 89.0, 0.2, 500))
    assert page.chain.source.filter_guess.kind == "dualband"
    assert page.image.note_text and "雙峰" in page.image.note_text
    assert [(s.kind, s.enabled) for s in page.chain.steps] == before
    page.image.set_note(None)
    page.selected = 0
    page.add_step("dualband")
    page._filter_found(page.chain.source, locus.FilterGuess("dualband", 89.0, 0.2, 500))
    assert not page.image.note_text                 # 已經加了就不再提示
