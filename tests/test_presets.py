"""0.2.0 階段 5：預設集（標準／阿噗流程／自訂）、去星後的分支分組、4 個階段、專案檔 /2、狀態標籤、設定移到頁首。"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from conftest import pump
from test_studio import _chain, _star_field, _write_xisf

from apu_astro.settings import load_settings, save_settings
from apu_astro.studio import chain as ch
from apu_astro.studio import presets


def _kinds(steps, idx):
    return [(steps[i].kind, steps[i].layer) for i in idx]


def test_apu_preset_moves_ai_denoise_after_star_removal(monkeypatch):
    """阿噗流程（2026-11-26）：AI 降噪在去星後、只做無星圖，拿掉無星圖第一次降噪；其他跟標準一樣。標準不動。"""
    from apu_astro.studio.tools import ai as tai
    monkeypatch.setattr(tai, "available", lambda: True)
    std = presets.template(presets.STANDARD, True, None)
    apu = presets.template(presets.APU, True, None)
    assert presets.same_steps(std, ch.standard_steps(True))
    # 標準（0.3.0 簡化）：沒有反摺積、AI、降噪、銳化
    assert [s.kind for s in std] == ["geometry", "gradient", "color_cal", "star_split", "stretch", "stretch",
                                     "color_grade", "star_merge"]
    std = ch.default_steps(True)                      # 阿噗流程是從舊的建議流程改的
    kinds = [(s.kind, s.layer) for s in apu]
    split = kinds.index(("star_split", "auto"))
    assert ("ai_denoise", "auto") not in kinds[:split]
    assert kinds[split + 1] == ("ai_denoise", "starless")
    assert [s.params.get("amount") for s in apu if s.kind == "denoise"] == [0.3]
    rest = [s for s in std if s.kind != "ai_denoise" and not (s.kind == "denoise" and s.params.get("amount") == 0.5)]
    assert presets.same_steps([s for s in apu if s.kind != "ai_denoise"], rest)
    # 沒有 AI 模型：跟舊的建議流程一樣（保留那次降噪）
    monkeypatch.setattr(tai, "available", lambda: False)
    assert presets.same_steps(presets.template(presets.APU, True, None), ch.default_steps(True))
    assert presets.view_of(presets.STANDARD) == "simple" and presets.view_of(presets.APU) == "full"


def test_branch_groups_and_merge_point():
    steps = ch.default_steps(True)
    br = presets.branch_of(steps)
    split = next(i for i, s in enumerate(steps) if s.kind == "star_split")
    assert br[split] == "split" and br[-1] == "merge" and all(b is None for b in br[:split])
    rows = presets.display_order(steps)
    headers = [r[1] for r in rows if r[0] == "header"]
    assert headers == ["starless", "stars"]
    starless = [r[1] for r in rows if r[0] == "step" and r[2] == "starless"]
    stars = [r[1] for r in rows if r[0] == "step" and r[2] == "stars"]
    assert [steps[i].kind for i in stars] == ["stretch"]
    assert [steps[i].kind for i in starless] == ["denoise", "stretch", "color_grade", "sharpen", "denoise"]
    assert sorted(r[1] for r in rows if r[0] == "step") == list(range(len(steps)))    # 每一步都出現一次


def test_display_numbers_follow_screen_order():
    """阿噗流程的編號照畫面順序：無星圖分支 7–11、星點分支 12、合成星點 13；連續、不改步驟鏈本身。"""
    steps = ch.default_steps(True)
    before = presets.steps_to_dicts(steps)
    nums = presets.display_numbers(steps)
    shown = [nums[r[1]] for r in presets.display_order(steps) if r[0] == "step"]
    assert shown == list(range(1, len(steps) + 1))
    by = {i: nums[i] for i in range(len(steps))}
    starless = [by[r[1]] for r in presets.display_order(steps) if r[0] == "step" and r[2] == "starless"]
    stars = [by[r[1]] for r in presets.display_order(steps) if r[0] == "step" and r[2] == "stars"]
    if len(steps) == 13:
        assert starless == [7, 8, 9, 10, 11] and stars == [12] and nums[-1] == 13
    assert presets.steps_to_dicts(steps) == before


def test_move_within_branch_only():
    steps = ch.default_steps(True)
    stars_stretch = next(i for i, s in enumerate(steps) if s.kind == "stretch" and s.layer == "stars")
    assert presets.neighbour_in_branch(steps, stars_stretch, -1) is None       # 星點組只有一步
    assert presets.neighbour_in_branch(steps, stars_stretch, 1) is None
    starless_stretch = next(i for i, s in enumerate(steps) if s.kind == "stretch" and s.layer == "starless")
    grade = next(i for i, s in enumerate(steps) if s.kind == "color_grade")
    assert presets.neighbour_in_branch(steps, starless_stretch, 1) == grade    # 跳過中間的星點組
    assert presets.neighbour_in_branch(steps, 0, -1) is None


def test_stages():
    steps = ch.default_steps(True)
    st = presets.stage_of(steps)
    by = {k: [steps[i].kind for i in range(len(steps)) if st[i] == k] for k in range(4)}
    assert by[0][:3] == ["geometry", "gradient", "color_cal"] and "deconv" in by[0]
    assert by[1] == ["star_split", "denoise", "stretch", "stretch"]
    assert by[2] == ["color_grade", "sharpen", "denoise"] and by[3] == ["star_merge"]
    for s in steps:
        if s.kind in presets.KEY_PARAMS or s.kind == "stretch":
            keys = {c.get("key") for c in __import__("apu_astro.studio.tools", fromlist=["get"]).get(s.kind).controls()}
            assert set(presets.key_params(s)) <= keys


def test_project_v2_roundtrip_and_v1_compat(tmp_path):
    c = _chain()
    path = tmp_path / "p.apuastro"
    ch.save_project(c, path, {"preset": presets.STANDARD, "view": "simple"})
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["format"] == "apu-astro-studio/2" and data["preset"] == "standard"
    src, steps, meta = ch.load_project(path)
    assert presets.same_steps(steps, c.steps) and meta == {"preset": "standard", "view": "simple"}
    # 0.1.x 存的 /1：步驟照讀，沒有預設集，用完整清單
    v1 = {"format": "apu-astro-studio/1", "source": data["source"], "steps": data["steps"]}
    old = tmp_path / "old.apuastro"
    old.write_text(json.dumps(v1), encoding="utf-8")
    src1, steps1, meta1 = ch.load_project(old)
    assert presets.same_steps(steps1, c.steps) and meta1 == {"preset": None, "view": "full"}
    new = tmp_path / "new.apuastro"
    new.write_text(json.dumps({**v1, "format": "apu-astro-studio/9"}), encoding="utf-8")
    with pytest.raises(ch.ProjectFormatError):
        ch.load_project(new)


def test_custom_preset_dicts_roundtrip():
    steps = ch.default_steps(True)
    steps[1].params["smooth"] = 0.9
    steps[3].enabled = False
    back = presets.steps_from_dicts(presets.steps_to_dicts(steps))
    assert presets.same_steps(back, steps) and {s.id for s in back}.isdisjoint({s.id for s in steps})


def test_custom_preset_leaves_out_what_belongs_to_one_picture():
    """裁切框、排除筆刷、手畫遮罩是那張圖的座標：套到別張圖不能跟過去（0.6.0 以前 1000×700 的圖會變成 700×500）。"""
    steps = ch.default_steps(True)
    by = {s.kind: s for s in steps}
    by["geometry"].params.update(box=[100, 100, 800, 600], turns=1, flip_h=True)
    by["gradient"].params.update(exclude=[[300, 300, 80, True]], degree=2, view="model")
    by["sharpen"].mask.update(mode="brush", strokes=[[200, 200, 50, True]], feather=20.0)
    saved = presets.steps_to_dicts(steps)
    assert "300" not in json.dumps(saved) and "800" not in json.dumps(saved)
    assert by["geometry"].params["box"] and by["sharpen"].mask["strokes"]          # 正在用的那一份不能動到
    old = [{**s.to_dict()} for s in steps]                                          # 0.6.0 存的：什麼都帶著
    for items in (saved, old):
        back = {s.kind: s for s in presets.steps_from_dicts(items)}
        assert back["geometry"].params == {**by["geometry"].params, "box": None}
        assert back["gradient"].params == {**by["gradient"].params, "exclude": [], "view": "result"}
        assert back["sharpen"].mask == {**by["sharpen"].mask, "strokes": []}


def test_damaged_presets_are_skipped_not_fatal():
    good = {"steps": presets.steps_to_dicts(ch.standard_steps(True)), "view": "full"}
    for bad in (None, 3, {}, {"steps": 5}, {"steps": []}, {"steps": ["x", None, 7]}, {"steps": [{"kind": "stretch", "params": 5}]},
                {"steps": [{"kind": "from_the_future"}]}):
        assert not presets.usable(bad)
        got = presets.template(presets.CUSTOM + "壞", True, None, {"壞": bad})
        assert presets.same_steps(got, ch.standard_steps(True))                     # 套不上去就用標準
    half = {"steps": [*good["steps"], {"kind": "from_the_future"}, {"kind": "sharpen", "mask": "x"}]}
    assert presets.usable(good) and presets.same_steps(presets.steps_from_dicts(half["steps"]), ch.standard_steps(True))


def test_page_keeps_presets_it_cannot_read(app, window, tmp_path, monkeypatch):
    save_settings(studio_presets={"新版的": {"steps": [{"kind": "from_the_future"}]}, "好的":
                                  {"steps": presets.steps_to_dicts(ch.standard_steps(True)), "view": "full"}})
    page = _open(app, window, tmp_path, presets.STANDARD)
    assert list(page._custom_presets()) == ["好的"]
    page.chain.steps[0].params["box"] = [0, 0, 50, 40]
    monkeypatch.setattr(page, "_ask_name", lambda: "我的")
    page._preset_action("save")
    saved = load_settings()["studio_presets"]
    assert set(saved) == {"新版的", "好的", "我的"}
    assert "box" not in saved["我的"]["steps"][0]["params"]
    assert page.unsaved()                                    # 裁切框沒有存進預設集：關掉前還是要問
    page.chain.steps[0].params["box"] = None
    assert not page.unsaved()
    page._preset_action("delete:我的")
    assert set(load_settings()["studio_presets"]) == {"新版的", "好的"}
    save_settings(studio_presets={})


def test_painted_mask_without_strokes_says_so():
    from apu_astro.studio.tools import NOT_PAINTED
    c = _chain()
    c.steps = [ch.new_step("stretch", method="stf"), ch.new_step("curves")]
    c.steps[1].mask["mode"] = "brush"
    assert c.evaluate(1, "quick").state.warnings == [NOT_PAINTED]
    c.steps[1].mask["strokes"] = [[50, 50, 30, True]]
    assert c.evaluate(1, "quick").state.warnings == []


def _open(app, window, tmp_path, preset):
    """開影像（一律從標準開始），要別的預設集再從選單選。"""
    save_settings(studio_preset=presets.APU)          # 上次選過阿噗流程：開新影像還是標準
    p = tmp_path / "m.xisf"
    _write_xisf(p, _star_field())
    window.step.set("process")
    page = window.page("process")
    page.open_paths([p])
    pump(app, 30, lambda: page.chain.source is not None and not page.loading)
    assert page.preset == presets.STANDARD
    if preset != presets.STANDARD:
        page._preset_action("choose:" + preset)      # 還沒改過步驟：直接換，不會問
    last = len(page.chain.steps) - 1
    pump(app, 60, lambda: page.chain.cached(last, "quick") is not None and page._job is None)
    return page


def test_standard_view_stages_and_key_sliders(app, window, tmp_path):
    page = _open(app, window, tmp_path, presets.STANDARD)
    assert page.view_kind == "simple" and page.steps_panel.view == "simple"
    rows = [page.steps_panel.list.item(r).data(0x0100) for r in range(page.steps_panel.list.count())]
    assert [r for r in rows if r[0] == "stage"] == [("stage", k) for k in range(4)]
    page.steps_panel.select_stage(1)
    pump(app, 0.3)
    assert page.stage == 1 and page.selected == presets.stage_steps(page.chain.steps, 1)[-1]
    # 狀態標籤：階段名稱、到第幾步、解析度
    pump(app, 30, lambda: page.chain.cached(page.selected, "quick") is not None and page._job is None)
    page.refresh_view()
    assert "去星與拉伸" in page.image.label_text and "預覽" in page.image.label_text
    # 展開細步驟：階段下面列出步驟，可以選單一步
    page._expand_stage(1)
    split = next(i for i, s in enumerate(page.chain.steps) if s.kind == "star_split")
    page.steps_panel.select(split)
    pump(app, 0.3)
    assert page.selected == split and page.stage is None
    if page._job:
        page._job.cancelled.set()


def test_expanded_stages_survive_param_change(app, window, tmp_path):
    # 2026-12-08 使用者回報：按箭頭展開全部階段，改一個參數（清單重建）就摺回去
    page = _open(app, window, tmp_path, presets.STANDARD)
    for k in range(4):
        page.steps_panel._toggle_expand(k)
    assert page.expanded == {0, 1, 2, 3}
    page.chain.steps[1].params["smooth"] = 0.9
    page.schedule()
    page._fill_steps()
    assert page.steps_panel.expanded == {0, 1, 2, 3}
    rows = [page.steps_panel.list.item(r).data(0x0100) for r in range(page.steps_panel.list.count())]
    assert sum(1 for r in rows if r[0] == "step") >= 8          # 細步驟還列著
    page.steps_panel._toggle_expand(2)
    page._fill_steps()
    assert page.steps_panel.expanded == {0, 1, 3}
    if page._job:
        page._job.cancelled.set()


def test_preset_switch_save_delete(app, window, tmp_path, monkeypatch):
    page = _open(app, window, tmp_path, presets.STANDARD)
    page.chain.steps[1].params["smooth"] = 0.95          # 改過參數：換預設集要先問
    asked = []
    monkeypatch.setattr(page, "_ask_unsaved", lambda: asked.append(1))              # 取消
    page._preset_action("choose:" + presets.APU)
    assert asked and page.preset == presets.STANDARD and page.chain.steps[1].params["smooth"] == 0.95
    monkeypatch.setattr(page, "_ask_unsaved", lambda: 1)                            # 不存
    page._preset_action("choose:" + presets.APU)
    assert page.preset == presets.APU and page.view_kind == "full"
    assert presets.same_steps(page.chain.steps, ch.apu_steps(True))
    assert load_settings().get("studio_preset") == presets.APU
    # 存成自訂預設集
    page.chain.steps[1].params["smooth"] = 0.7
    monkeypatch.setattr(page, "_ask_name", lambda: "我的流程")
    page._preset_action("save")
    assert page.preset == presets.CUSTOM + "我的流程"
    assert load_settings()["studio_presets"]["我的流程"]["steps"][1]["params"]["smooth"] == 0.7
    page._preset_action("choose:" + presets.STANDARD)
    page._preset_action("choose:" + presets.CUSTOM + "我的流程")
    assert page.chain.steps[1].params["smooth"] == 0.7 and page.view_kind == "full"
    page._preset_action("delete:我的流程")
    assert "我的流程" not in load_settings().get("studio_presets", {}) and page.preset is None
    if page._job:
        page._job.cancelled.set()


def test_full_view_groups_and_settings_in_header(app, window, tmp_path):
    page = _open(app, window, tmp_path, presets.APU)
    rows = [page.steps_panel.list.item(r).data(0x0100) for r in range(page.steps_panel.list.count())]
    assert ("header", "starless") in rows and ("header", "stars") in rows
    # 「預覽與效能」不在步驟面板，在頁首的齒輪
    from PySide6.QtWidgets import QAbstractButton, QLabel
    for i in (-1, 0, len(page.chain.steps) - 1):
        page.select(i)
        pump(app, 0.1)
        texts = [w.text() for w in page.inspector.widget().findChildren(QLabel)] +                 [w.text() for w in page.inspector.widget().findChildren(QAbstractButton)]
        assert texts and not any("預覽與效能" in x or "使用 GPU" in x for x in texts)
    page._fill_settings_menu()
    names = [a.text() for a in page.settings_menu.actions()]
    assert any("完整解析度" in n for n in names) and any("GPU" in n for n in names)
    # 星點分支的拉伸不能往上移到無星圖組
    stars = next(i for i, s in enumerate(page.chain.steps) if s.kind == "stretch" and s.layer == "stars")
    page.steps_panel.select(stars)
    pump(app, 0.2)
    assert not page.steps_panel.up_btn.isEnabled()
    before = [s.id for s in page.chain.steps]
    page.move_step(-1)
    assert [s.id for s in page.chain.steps] == before
    # 無星圖的拉伸往下：跟調色交換（中間的星點組不動）
    sl = next(i for i, s in enumerate(page.chain.steps) if s.kind == "stretch" and s.layer == "starless")
    grade = next(i for i, s in enumerate(page.chain.steps) if s.kind == "color_grade")
    page.steps_panel.select(sl)
    pump(app, 0.2)
    page.move_step(1)
    assert page.chain.steps[grade].kind == "stretch" and page.chain.steps[sl].kind == "color_grade"
    if page._job:
        page._job.cancelled.set()


def test_save_project_writes_preset(app, window, tmp_path, monkeypatch):
    page = _open(app, window, tmp_path, presets.STANDARD)
    out = tmp_path / "x.apuastro"
    monkeypatch.setattr("apu_astro.pages.studio.QFileDialog.getSaveFileName", lambda *a, **k: (str(out), ""))
    page.ask_save_project()
    data = json.loads(Path(out).read_text(encoding="utf-8"))
    assert data["format"] == "apu-astro-studio/2" and data["preset"] == "standard" and data["view"] == "simple"
    if page._job:
        page._job.cancelled.set()


def test_view_shows_final_result_unless_inspecting(app, window, tmp_path):
    """畫面一律顯示成品（2026-11-26）：選哪一步只決定調哪一步；對照前後、看無星圖時才顯示選到的那一步。"""
    page = _open(app, window, tmp_path, presets.APU)
    last = len(page.chain.steps) - 1
    split = next(i for i, s in enumerate(page.chain.steps) if s.kind == "star_split")
    page.select(2)
    pump(app, 0.3)
    assert page._view_index() == last
    page.refresh_view()
    assert page.image.label_text.startswith("成品") and "第 3 步" in page.image.label_text
    # 拖滑桿：先看這一步（只算到這一步），放手後成品算好了換回成品
    page.chain.steps[2].params["strength"] = 0.7
    page.schedule()
    assert page._view_index() == 2
    pump(app, 60, lambda: not page._quick_timer.isActive() and page._job is None
         and page.chain.cached(last, "quick") is not None)
    assert page._view_index() == last
    page.view_mode.set("compare")
    assert page._view_index() == 2
    page.view_mode.set("result")
    page.select(split + 1)                       # 去星後的步驟：可以切到無星圖看它
    pump(app, 0.3)
    assert page.layer_seg.isVisibleTo(page) and page._view_index() == last
    page.layer_view.set("starless")
    assert page._view_index() == split + 1
    page.layer_view.set("combined")
    assert page._view_index() == last
    if page._job:
        page._job.cancelled.set()


def test_one_shot_changes_keep_final_view(app, window, tmp_path):
    """開關圖層、右邊的啟用開關、重設這類一次性的改動：畫面留在成品（0.3.0 試用版選到前面的步驟時，
    會先跳去顯示那一步，成品算好才換回來）。拖滑桿還是先看那一步。"""
    page = _open(app, window, tmp_path, presets.APU)
    steps = page.chain.steps
    last = len(steps) - 1
    grad = next(i for i, s in enumerate(steps) if s.kind == "gradient")
    grade = next(i for i, s in enumerate(steps) if s.kind == "color_grade")
    page.select(grad)                                            # 選前面的步驟
    pump(app, 0.3)
    seen = set()

    def settle():
        end = time.time() + 60
        while time.time() < end:
            pump(app, 0.02)
            seen.add(page._view_index())
            if page._job is None and not page._quick_timer.isActive() and page.chain.cached(last, "quick"):
                return

    page.steps_panel._toggle(grade, False)                       # 關掉後面那一層的眼睛
    settle()
    page._set_enabled(steps[grade], True)                        # 右邊的啟用開關
    settle()
    page._reset_step(steps[grade])
    settle()
    assert seen == {last}, seen
    steps[grad].params["smooth"] = 0.7                           # 拖滑桿：先看這一步
    page.schedule()
    assert page._view_index() == grad
    pump(app, 60, lambda: page._job is None and not page._quick_timer.isActive()
         and page.chain.cached(last, "quick") is not None)
    assert page._view_index() == last


def test_studio_error_goes_to_error_log(app, window, tmp_path, monkeypatch):
    """後製算錯：跳對話框之外也記到 error.log（以前關掉對話框就查不到）。"""
    from apu_astro import errorlog
    from apu_astro.pages import studio as studio_mod
    page = _open(app, window, tmp_path, presets.STANDARD)
    shown = []
    monkeypatch.setattr(studio_mod, "error", lambda _p, text, **_kw: shown.append(text))
    page._handle(("error", -1, ValueError("測試用的後製錯誤"), "Traceback (most recent call last):\nValueError: 測試用的後製錯誤"))
    assert shown and "測試用的後製錯誤" in errorlog.log_path().read_text(encoding="utf-8")


def test_dualband_goes_before_star_removal_and_works_after_it(app, window, tmp_path):
    page = _open(app, window, tmp_path, presets.APU)
    split = next(i for i, s in enumerate(page.chain.steps) if s.kind == "star_split")
    page.select(split + 1)
    page.add_step("dualband")
    assert page.chain.steps[split].kind == "dualband" and page.chain.steps[split + 1].kind == "star_split"
    if page._job:
        page._job.cancelled.set()
    # 有人手動放在去星後面：兩層都做，不會當掉
    c = _chain()
    c.steps = [ch.new_step("star_split"), ch.new_step("dualband"), ch.new_step("star_merge")]
    r = c.evaluate(2, "quick")
    assert r.state.layers["main"].shape[0] == 3
    assert presets.branch_of(c.steps)[1] == "both"


def test_layer_list_eye_kinds_and_progress(app, window, tmp_path):
    """圖層清單（0.3.0）：眼睛停用／啟用、即時／預覽／烘焙標籤、線性底圖分組、重算進度與烘焙就緒數。"""
    page = _open(app, window, tmp_path, presets.APU)
    panel = page.steps_panel
    steps = page.chain.steps
    rows = [panel.list.item(r).data(0x0100) for r in range(panel.list.count())]
    assert ("header", "base") in rows
    kinds = presets.layer_kinds(steps)
    split = next(i for i, s in enumerate(steps) if s.kind == "star_split")
    assert all(k == presets.BAKED for k in kinds[:split + 1])
    stretch = next(i for i, s in enumerate(steps) if s.kind == "stretch")
    assert kinds[stretch] == presets.LIVE and panel.rows[stretch].badge.text() == "即時"
    sharpen = next(i for i, s in enumerate(steps) if s.kind == "sharpen")
    assert kinds[sharpen] == presets.PREVIEW
    assert "就緒" in panel.status.text()
    panel.set_running(split, 0.5)
    assert panel.rows[split].badge.text() == "50%"
    assert panel.rows[len(steps) - 1].badge.text() == "等待" or (len(steps) - 1) in panel.ready
    panel.set_running(None)
    assert panel.rows[split].badge.text() == "烘焙"
    # 眼睛：按一下停用那一步
    panel.rows[stretch].eye.click()
    pump(app, 0.2)
    assert not page.chain.steps[stretch].enabled
    if page._job:
        page._job.cancelled.set()


def test_star_removal_off_says_so_and_offers_the_way_out(app, window, tmp_path):
    """關掉去星：清單、階段面板、步驟面板都說「沒有星點層」；改成作用在整張之後就不再提醒。"""
    from PySide6.QtWidgets import QLabel

    from apu_astro.studio.tools import NO_STARS_LAYER
    from apu_astro.ui.widgets import Segmented
    page = _open(app, window, tmp_path, presets.STANDARD)
    steps = page.chain.steps
    last = len(steps) - 1
    split = next(i for i, s in enumerate(steps) if s.kind == "star_split")
    stars = next(i for i, s in enumerate(steps) if s.kind == "stretch" and s.layer == "stars")

    def settle():
        pump(app, 60, lambda: page._job is None and not page._quick_timer.isActive()
             and page.chain.cached(last, "quick") is not None)

    def warned():
        return any(str(NO_STARS_LAYER) in w.text() for w in page.inspector.widget().findChildren(QLabel))

    page._set_enabled(steps[split], False)
    settle()
    page.steps_panel.select_stage(presets.stage_of(steps)[stars])
    pump(app, 0.2)
    assert warned() and stars in page.steps_panel.warn
    page._expand_stage(page.stage)
    page.steps_panel.select(stars)
    pump(app, 0.2)
    assert page.selected == stars and page.stage is None and warned()
    seg = next(s for s in page.inspector.widget().findChildren(Segmented)
               if [k for k, _t in s.options] == ["starless", "stars"])
    seg.var.set("starless")                              # 按「整張」
    settle()
    pump(app, 0.3)
    assert steps[stars].layer == "starless" and stars not in page.steps_panel.warn and not warned()
    page._set_enabled(steps[split], True)                # 去星打開：回到正常的圖層選擇、沒有提醒
    settle()
    assert not page._step_warnings().get(stars)
