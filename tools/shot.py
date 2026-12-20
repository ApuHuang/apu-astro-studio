"""開發用：不顯示視窗，照一個情境操作後把整個視窗存成 PNG（給 AI 協作者看畫面）。

python tools/shot.py <情境> <輸出.png> [參數...]
情境：empty、pick <資料夾>、stack <檔案或資料夾...>、process <影像或 recipe...>
設定寫到暫存的 APU Astro 設定檔，不動使用者的。
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("APU_ASTRO_SETTINGS", str(Path(tempfile.gettempdir()) / "apu_astro_shot_settings.json"))


def main() -> int:
    import faulthandler
    faulthandler.dump_traceback_later(int(os.environ.get("SHOT_DUMP", 0)) or 10 ** 6, exit=True)
    scenario, out = sys.argv[1], Path(sys.argv[2])
    args = sys.argv[3:]
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv[:1])
    from apu_astro.i18n import set_language
    from apu_astro.theme import apply_theme
    from apu_astro.window import MainWindow

    lang = os.environ.get("SHOT_LANG", "zh")
    set_language(lang)
    apply_theme(app)
    win = MainWindow()
    win.resize(int(os.environ.get("SHOT_W", 1440)), int(os.environ.get("SHOT_H", 920)))
    win.show()

    def pump(seconds: float, until=None) -> None:
        end = time.time() + seconds
        while time.time() < end:
            app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)
            if until is not None and until():
                break
            time.sleep(0.02)

    pump(0.5)
    if scenario == "pick":
        win.step.set("pick")
        page = win.page("pick")
        page.open_folder(Path(args[0]))
        pump(2.0)
        view = os.environ.get("SHOT_VIEW")
        if view:
            page.view.set(view)
            pump(0.5)
            if view == "list" and page.table.rowCount():
                page.table.selectRow(int(os.environ.get("SHOT_ROW", 0)))
                pump(6.0, lambda: page._preview_key in page._previews)
                pump(0.5)
    elif scenario == "stack":
        win.step.set("stack")
        page = win.page("stack")
        page.add_files([Path(a) for a in args])
        pump(30.0, lambda: not page._planning)
        pump(0.5)
        view = os.environ.get("SHOT_VIEW")
        if view:
            page.view.set(view)
            pump(0.5)
    elif scenario == "process":
        from apu_astro.settings import save_settings
        preset = os.environ.get("SHOT_PRESET")     # standard／apu／custom:名稱
        if preset:
            save_settings(studio_preset=preset)
        win.step.set("process")
        page = win.page("process")
        panel = os.environ.get("SHOT_PANEL")       # 兩側面板寬度（px）：左,右
        if panel:
            from PySide6.QtWidgets import QSplitter
            lw, rw = (int(v) for v in panel.split(","))
            sp = page.inspector.parentWidget()
            if isinstance(sp, QSplitter):
                sp.setSizes([lw, max(100, sp.width() - lw - rw), rw])
        page.open_paths([Path(a) for a in args])
        pump(60.0, lambda: page.chain.source is not None and not page.loading)
        if preset and page.preset != preset:         # 開新圖一律是標準（0.3.0 起），要別的從選單換
            pump(120.0, lambda: page.chain.cached(len(page.chain.steps) - 1, "quick") is not None)
            page._preset_action("choose:" + preset)
        want = os.environ.get("SHOT_RES", "quick")
        last = len(page.chain.steps) - 1
        pump(600.0, lambda: page.chain.cached(last, want) is not None and (want == "quick" or page._job is None))
        src = page.chain.source
        if src.color and not src.compose:              # 背景認濾鏡（3～6 秒）
            pump(60.0, lambda: src.filter_guess is not None)
        expand = os.environ.get("SHOT_EXPAND")     # 簡易顯示：展開哪幾個階段（0,1）
        if expand:
            for k in expand.split(","):
                page._expand_stage(int(k))
        stage = os.environ.get("SHOT_STAGE")       # 簡易顯示：選第幾個階段
        if stage is not None:
            page.steps_panel.select_stage(int(stage))
            pump(120.0, lambda: page.chain.cached(page.selected, "quick") is not None and page._job is None)
        add = os.environ.get("SHOT_ADD")           # 加一步：種類@在第幾步後面（例如 dualband@0）
        if add:
            kind, _, after = add.partition("@")
            page.steps_panel.select(int(after or 0))
            page.add_step(kind)
            pump(120.0, lambda: page.chain.cached(page.selected, "quick") is not None and page._job is None)
        compose = os.environ.get("SHOT_COMPOSE")   # 多張單色合成的設定（json，studio/compose.py 的格式）
        if compose:
            import json
            page._recompose(json.loads(compose))
            pump(120.0, lambda: page._pending_compose is None and page._job is None and page.wait_idle(0))
            pump(600.0, lambda: page.chain.cached(last, "quick") is not None and page._job is None)
        if os.environ.get("SHOT_SOURCE"):          # 右邊顯示來源（合成）面板
            page.select(-1)
            pump(60.0, lambda: page._job is None)
        sel = os.environ.get("SHOT_STEP")
        if sel is not None:
            page.steps_panel.select(int(sel))
            pump(60.0, lambda: page.chain.cached(int(sel), "quick") is not None and page._job is None)
        param = os.environ.get("SHOT_PARAM")       # 選到的那一步改參數：k=v（多個用分號隔開；true／false、數字自動轉）
        if param and page.current_step() is not None:
            for item in param.split(";"):
                k, v = item.split("=", 1)
                val: object = v
                if v.lower() in ("true", "false"):
                    val = v.lower() == "true"
                else:
                    try:
                        val = float(v)
                    except ValueError:
                        pass
                page.current_step().params[k] = val
            page._build_inspector()
            page.schedule(structural=True)
            idx = page.selected
            pump(600.0, lambda: page.chain.cached(idx, want) is not None and page._job is None)
        view = os.environ.get("SHOT_VIEW")
        if view:
            page.view_mode.set(view)
        layer = os.environ.get("SHOT_LAYER")
        if layer:
            page.layer_view.set(layer)
        region = os.environ.get("SHOT_REGION")     # 預覽區：畫面座標 x0,y0,x1,y1（完整尺寸）
        if region:
            x0, y0, x1, y1 = (float(v) for v in region.split(","))
            page._toggle_region()
            page.image.set_crop_box((x0, y0, x1, y1))
            idx = page._view_index()
            pump(300.0, lambda: page.chain.region_res() is not None
                 and page.chain.cached(idx, page.chain.region_res()) is not None and page._job is None)
            zoom = os.environ.get("SHOT_ZOOM")
            if zoom:
                page.image.set_zoom(float(zoom))
                page.image.cx, page.image.cy = (x0 + x1) / 2, (y0 + y1) / 2
                page.image.update()
        autozoom = os.environ.get("SHOT_AUTOZOOM")   # 放大到這個倍率（看自動預覽區），畫面中心 cx,cy 用 SHOT_CENTER
        if autozoom:
            center = os.environ.get("SHOT_CENTER")
            page.image.set_zoom(float(autozoom) / page.image.devicePixelRatioF())
            if center:
                page.image.cx, page.image.cy = (float(v) for v in center.split(","))
                page.image._emit_zoom()
            idx = page._view_index()
            pump(300.0, lambda: page.chain.region_res() is not None and page.image.inset is not None
                 and page._job is None)
        pump(1.5)
    elif scenario == "flow":
        # 疊圖 → 送去後製：flow <輸出資料夾> <檔案或資料夾...>；另外存 <輸出>_stack.png
        win.step.set("stack")
        page = win.page("stack")
        page.add_files([Path(a) for a in args[1:]])
        pump(60.0, lambda: not page._planning)
        page.output_dir.set(args[0])
        t0 = time.time()
        page._start(trial=False)
        pump(1800.0, lambda: not page.is_busy() and page.worker is None)
        print(f"stack took {time.time() - t0:.0f} s; outputs:",
              [str(o.output) for o in page.result.outputs] if page.result else page.status_text())
        pump(8.0, lambda: page.image.has_image)
        pump(0.5)
        win.grab().save(str(out.with_name(out.stem + "_stack.png")))
        page.send_to_process()
        proc = win.page("process")
        pump(120.0, lambda: proc.chain.source is not None and not proc.loading)
        last = len(proc.chain.steps) - 1
        pump(300.0, lambda: proc.chain.cached(last, "quick") is not None and proc._job is None)
        pump(1.0)
    elif scenario == "empty":
        win.step.set(args[0] if args else "pick")
        pump(0.5)
    pump(0.5)
    out.parent.mkdir(parents=True, exist_ok=True)
    win.grab().save(str(out))
    print("saved", out)
    for page in win.pages.values():
        page.close_page()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
