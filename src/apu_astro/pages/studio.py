"""後製工作室（整合版的第三步「後製」）：可以回頭修改的步驟鏈。

左邊步驟清單、中間影像（結果／對照前後／遮罩；去星後可以只看無星圖或星點層）、右邊這一步的設定（依工具自動產生）。
改任何設定：拖曳中每 THROTTLE_MS 用互動層（快速層再縮小 2 倍）更新一次（throttle，不是等停手），放手用快速層，
停手 FULL_IDLE_MS 後背景算完整解析度（放大到 AUTO_REGION_ZOOM 以上時只算看得到的那一塊）；只重算改到的那一步之後。
重算時畫面保留上一張，右下角只顯示小小的進度。
"""

from __future__ import annotations

import os
import threading
import time
import traceback
from pathlib import Path

import numpy as np
from apu_processing import api as papi
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout, QInputDialog,
                               QLineEdit, QMenu, QMessageBox, QPushButton, QScrollArea, QStackedWidget, QVBoxLayout,
                               QWidget)

from .. import icons
from ..settings import load_settings, save_settings
from .. import errorlog, perflog
from ..studio import backend, chain as ch, export, masks, ops, presets, tips
from ..studio import compose as mix
from ..studio import tools as tools_mod
from ..studio.tools import T, Cancelled, RegionOutside
from ..theme import D
from ..ui.colorwheel import WheelBox
from ..ui.curves import CurveEditor
from ..ui.histogram import Histogram
from ..ui.imageview import ImageView
from ..ui.var import Var
from ..ui.widgets import (Hero, InfoButton, side_splitter, MetricRow, PanelGroup, ParameterSlider, ParameterToggle, Segmented,
                          button, delayed, error, hline, label, tip_html)
from ..ui.worker import Bridge, run_thread
from .base import Page
from .studio_steps import StepPanel

PROJECT_SUFFIX = ".apuastro"
THROTTLE_MS = 90            # 拖曳中互動層最快多久更新一次
RELEASE_MS = 180            # 停止操作多久算「放手」（改用快速層）
FULL_IDLE_MS = 2000         # 停手多久才在背景算完整解析度（算的時候跟介面搶 CPU／顯示卡；以前 650 ms）
AUTO_REGION_ZOOM = 0.5      # 放大到這個倍率以上（裝置像素／完整尺寸像素），看得到的範圍自動當成預覽區
AUTO_REGION_MOVE = 0.1      # 自動預覽區：框移動超過邊長的這個比例才換（平移一點點、量到的框差幾 px 不重算）
AUTO_REGION_PART = 0.6      # 而且只看得到整張的一部分（小影像整張都看得到時算完整解析度就好）
RES_LABEL = {"inter": T("互動", "Live"), "quick": T("預覽", "Preview"), "full": T("完整", "Full"),
             "region": T("預覽區", "Area")}
OPEN_FILTER = "影像 Images (*.xisf *.fit *.fits *.fts *.tif *.tiff *.png *.recipe.json *.apuastro);;* (*)"
MASK_MODES = [("all", T("整張", "Whole image")), ("bright", T("亮部", "Bright areas")), ("dark", T("暗部", "Dark areas")),
              ("range", T("亮度範圍", "Brightness range")), ("stars", T("星點", "Stars")),
              ("nostars", T("星點以外", "Everything but stars")), ("color", T("顏色範圍", "Colour range")),
              ("brush", T("手畫", "Painted"))]


class _Job:
    def __init__(self, gen: int, index: int, res: str):
        self.gen, self.index, self.res = gen, index, res
        self.cancelled = threading.Event()


class StudioPage(Page):
    key = "process"

    def __init__(self, shell):
        super().__init__(shell)
        st = load_settings()
        self.chain = ch.Chain(int(st.get("studio_memory_gb", 8)) * 2 ** 30)
        self.selected = -1
        self.view_mode = Var("result")
        self.layer_view = Var("combined")
        self.full_preview = Var(bool(st.get("studio_full_preview", True)))
        self.gpu_on = Var(bool(st.get("studio_gpu", True)))
        backend.enabled = bool(self.gpu_on.get())
        self.export_opts = export.ExportOptions(**{k: v for k, v in (st.get("studio_export") or {}).items()
                                                   if k in export.ExportOptions.__dataclass_fields__})
        self.project_path: Path | None = None
        self.preset: str | None = presets.STANDARD     # 目前的預設集（None＝舊專案／自訂）；開新影像一律從標準開始
        self.view_kind = presets.view_of(self.preset)                           # 清單：simple（4 階段）／full
        self.stage: int | None = None                                          # 簡易顯示選到的階段
        self.expanded: set[int] = set()
        self.loading = False
        self._job: _Job | None = None
        self._threads: list[threading.Thread] = []   # 還在跑的背景工作（關頁面時要等它們結束）
        self._gen = 0
        self._busy_since = 0.0
        self._changed_at = 0.0           # 最後一次改參數的時間（速度紀錄用）
        self._live_step = False          # 最後一次改的是拖的參數（不是開關、加刪移動這種一次性的改動）：先看選到的那一步
        self._display_ms = 0.0
        self._last: dict[str, ch.Result] = {}
        self._hover_text = ""
        self._tool_mode: str | None = None       # brush_exclude／brush_mask／pick_sel／pick_mask／crop／region
        self.bridge = Bridge(self._handle, self)
        self._quick_timer = delayed(self, RELEASE_MS, lambda: self._request("quick"))
        self._inter_timer = delayed(self, THROTTLE_MS, self._start_inter)
        self._inter_pending = False
        self._inter_started = 0.0
        self._view_timer = delayed(self, 300, self._auto_region)
        self._region_auto = False                # 預覽區是放大時自動設的（不是使用者框的）
        self._full_timer = delayed(self, FULL_IDLE_MS, lambda: self._request(self.chain.region_res() or "full"))
        self._region_timer = delayed(self, 250, lambda: self._request(self.chain.region_res() or "full"))
        self._inset: tuple | None = None         # 最後一次顯示的預覽區 (步驟, 圖層, 影像, 位置)
        self.view_mode.subscribe(lambda _v: self.refresh_view())
        self.layer_view.subscribe(lambda _v: self.refresh_view())
        self.full_preview.subscribe(lambda v: save_settings(studio_full_preview=bool(v)))
        self.gpu_on.subscribe(self._gpu_changed)
        self._status_fn = lambda: str(T("開一張疊好的影像開始後製", "Open a stacked image to start"))

    # ------------------------------------------------------------------ 介面

    def build_ui(self) -> QWidget:
        self.layer_seg = Segmented([("combined", str(T("合成", "Combined"))), ("starless", str(T("無星圖", "Starless"))),
                                    ("stars", str(T("星點層", "Stars")))], self.layer_view)
        self.view_seg = Segmented([("result", str(T("結果", "Result"))), ("compare", str(T("對照前後", "Before/after"))),
                                   ("mask", str(T("遮罩", "Mask")))], self.view_mode,
                                  tooltips={"compare": str(T("左邊是這一步之前、右邊是之後，拖曳中線比較",
                                                             "Left is before this step, right is after; drag the line")),
                                            "mask": str(T("紅色是這一步作用的範圍", "Red shows where this step applies"))})
        self.open_btn = button(str(T("開啟", "Open")), tooltip=str(T("開啟疊好的影像（XISF、FITS、TIFF）、多張單色 master "
                                                                   "或疊圖紀錄（Ctrl+O）", "Open a stacked image, several "
                                                                   "mono masters or a stack record (Ctrl+O)")),
                               on_click=self.ask_open)
        self.project_btn = QPushButton(str(T("專案", "Project")))
        menu = QMenu(self.project_btn)
        menu.addAction(str(T("開啟專案…", "Open Project…")), self.ask_open_project)
        menu.addAction(str(T("儲存專案…", "Save Project…")), self.ask_save_project)
        menu.addSeparator()
        menu.addAction(str(T("重設為建議流程", "Reset to Recommended Steps")), self.reset_steps)
        self.project_btn.setMenu(menu)
        self.region_btn = button(str(T("預覽區", "Preview area")),
                                 tooltip=str(T("在影像上框一塊，只算那一塊的完整解析度（調反摺積、降噪、銳化等細節時很快）；"
                                               "再按一次回到整張", "Drag a box on the image to render just that area at "
                                               "full resolution (fast for tuning detail); click again to go back")),
                                 on_click=self._toggle_region)
        self.region_btn.setCheckable(True)
        self.settings_btn = QPushButton()
        self.settings_btn.setIcon(icons.icon("gear", D.label, 16))
        self.settings_btn.setToolTip(str(T("預覽與效能", "Preview & performance")))
        self.settings_menu = QMenu(self.settings_btn)
        self.settings_menu.aboutToShow.connect(self._fill_settings_menu)
        self.settings_btn.setMenu(self.settings_menu)
        self.export_btn = button(str(T("出圖", "Export")), "prominent",
                                 str(T("算完整解析度並存成 PNG／JPEG／TIFF／FITS（Ctrl+S）", "Render at full resolution and "
                                       "save as PNG/JPEG/TIFF/FITS (Ctrl+S)")), self.ask_export)
        self.steps_panel = StepPanel()
        self.steps_panel.build_add_menu(self.add_step)
        self.steps_panel.selected.connect(self.select)
        self.steps_panel.stage_selected.connect(self.select_stage)
        self.steps_panel.preset_action.connect(self._preset_action)
        self.steps_panel.structure_changed.connect(self._structure_changed)
        # 按箭頭展開／收合只改到清單自己那份；頁面重建清單（改參數、算完）時傳的是這份，要同步（2026-12-08：展開後一改參數就摺回去）
        self.steps_panel.expanded_changed.connect(lambda s: setattr(self, "expanded", set(s)))
        self.steps_panel.dup_btn.clicked.connect(self.duplicate_step)
        self.steps_panel.up_btn.clicked.connect(lambda: self.move_step(-1))
        self.steps_panel.down_btn.clicked.connect(lambda: self.move_step(1))
        self.steps_panel.del_btn.clicked.connect(self.delete_step)

        center = QStackedWidget()
        self.hero = Hero(str(T("後製", "Process")), str(T("開一張疊好的影像（XISF、FITS、TIFF），或疊圖紀錄合成多個濾鏡",
                                                        "Open a stacked image (XISF, FITS, TIFF) or a stack record to "
                                                        "combine filters")),
                         str(T("Ctrl+O 開啟，也可以把檔案拖進視窗", "Ctrl+O to open, or drop files onto the window")))
        center.addWidget(self.hero)
        self.image = ImageView()
        self.image.hovered.connect(self._hovered)
        self.image.zoom_changed.connect(lambda _z: self._refresh_summary())
        self.image.view_changed.connect(lambda: self._view_timer.start())
        self.image.stroke.connect(self._stroke)
        self.image.stroke_done.connect(self._stroke_done)
        self.image.picked.connect(self._picked)
        self.image.crop_changed.connect(self._crop_changed)
        center.addWidget(self.image)
        self.center = center

        self.inspector = QScrollArea()
        self.inspector.setWidgetResizable(True)
        self.inspector.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.inspector.setStyleSheet(f"QScrollArea {{ background: {D.chrome}; border: none; "
                                     f"border-left: 1px solid {D.separator}; }}")
        body = QWidget()
        h = QHBoxLayout(body)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        # 左邊步驟清單、右側面板都可以拖曳調整寬度（英文版字比較長會切字）
        h.addWidget(side_splitter(center, self.inspector, "process", D.panel_width + 16, self.steps_panel, 250), 1)
        ui = self.layout([self.layer_seg, self.view_seg],
                         [self.region_btn, self.settings_btn, self.open_btn, self.project_btn, self.export_btn],
                         body, None)
        self._fill_steps()
        self._build_inspector()
        return ui

    # ------------------------------------------------------------------ 外殼

    def doc_title(self) -> str:
        return self.chain.source.title() if self.chain.source else ""

    def rail_text(self) -> str:
        if self.progress is not None:
            return f"{round(self.progress * 100)}%"
        src = self.chain.source
        if src is None:
            return ""
        return mix.label(src.compose) if src.compose else src.paths[0].stem

    def is_busy(self) -> bool:
        return self._job is not None or self.loading

    def close_page(self) -> None:
        if self._job is not None:
            self._job.cancelled.set()
        # 等背景工作結束：取消只在每塊之間生效，AI 推論可能還在跑；
        # 不等的話視窗／程式關掉時推論還在用 DirectML，會當掉
        self.wait_idle(30.0)

    def _spawn(self, fn, name: str) -> None:
        self._threads = [t for t in self._threads if t.is_alive()]
        self._threads.append(run_thread(fn, name))

    def wait_idle(self, timeout: float = 30.0) -> bool:
        """等所有背景工作結束（最多 timeout 秒）；都結束了回傳 True。結果的事件還在佇列裡，要再處理事件才會收到。"""
        end = time.time() + timeout
        for t in list(self._threads):
            t.join(max(0.0, end - time.time()))
        self._threads = [t for t in self._threads if t.is_alive()]
        return not self._threads

    def ask_open(self) -> None:
        start = str(self.chain.source.paths[0].parent) if self.chain.source else load_settings().get("studio_dir", "")
        paths, _ = QFileDialog.getOpenFileNames(self, str(T("開啟", "Open")), start, OPEN_FILTER)
        if paths:
            self.open_paths([Path(p) for p in paths])

    def handle_drop(self, paths: list[Path]) -> None:
        self.open_paths(paths)

    def shortcut(self, name: str) -> None:
        if name == "save":
            self.ask_export()
        elif name == "fit":
            self.image.fit()
        elif name == "actual":
            self.image.actual_size()

    # ------------------------------------------------------------------ 開檔

    def open_paths(self, paths: list[Path]) -> None:
        paths = [Path(p) for p in paths]
        projects = [p for p in paths if p.suffix.lower() == PROJECT_SUFFIX]
        if projects:
            self.open_project(projects[0])
            return
        self._load([p for p in paths if p.is_file()], None, None, None)

    def _load(self, paths: list[Path], compose: dict | None, coverages: list | None, steps: list | None,
              meta: dict | None = None) -> None:
        if not paths:
            return
        self.loading = True
        names = ", ".join(p.name for p in paths[:3])
        self.set_status(lambda: str(T(f"開啟 {names}…", f"Opening {names}…")), 0.0)
        save_settings(studio_dir=str(paths[0].parent))
        post = self.bridge.post

        def work() -> None:
            try:
                src = ch.open_source(paths, compose, coverages)
                post(("loaded", src, steps, meta))
            except Exception as exc:  # noqa: BLE001
                post(("error", -1, f"{exc}\n\n{traceback.format_exc()[-1200:]}"))

        self._spawn(work, "studio-open")

    def _loaded(self, src: ch.Source, steps: list | None, meta: dict | None = None) -> None:
        self.loading = False
        self.chain.set_source(src)
        self.chain.set_region(None)
        self._region_auto = False
        self._inset = None
        self._sync_region_btn()
        if steps is not None:
            # 專案檔：照它存的預設集與顯示方式（/1 的舊專案沒有預設集，用完整清單）
            meta = meta or {}
            self.preset = meta.get("preset")
            self.view_kind = meta.get("view") or presets.view_of(self.preset)
            self.chain.steps = steps
        else:
            # 開新影像一律用標準（0.3.0 起不記住上次選的預設集；阿噗流程等要的時候從選單選）
            self.preset = presets.STANDARD
            self.view_kind = self._preset_view(self.preset)
            self.chain.steps = presets.template(self.preset or presets.STANDARD, src.color, src.narrowband,
                                                self._custom_presets())
        self._last.clear()
        self.stage = None
        self.expanded = set()
        self.selected = len(self.chain.steps) - 1
        self._fill_steps()
        self._build_inspector()
        # 整頁狀態跟著「有圖了」更新（出圖、專案、檢視切換）：以前只切畫面，那幾顆按鍵停在還沒開圖時的停用狀態，
        # 要切換語言（整頁重建）才能按（0.1.3、0.1.4）
        self.refresh()
        self.image.set_image(None)
        self.title_changed.emit()
        shape = src.image.shape
        kind = str(T("彩色", "colour")) if src.color else str(T("單色", "mono"))
        self.set_status(lambda: str(T(f"已開啟：{shape[-1]} × {shape[-2]}（{kind}），先用縮小的影像處理…",
                                      f"Opened {shape[-1]} × {shape[-2]} ({kind}); processing a preview…")), 0.0)
        # 去星要的繞射芒方向在原圖上量（約 4 秒）：先在背景量，跟前面幾步同時算（開檔第一次預覽少等幾秒）
        self.chain.prefetch_spike_angle()
        self._request("quick")
        self._detect_filter(src)

    # ------------------------------------------------------------------ 認濾鏡（只提示，不改步驟）

    FILTER_LABEL = {"broadband": T("寬頻", "broadband"), "triband": T("三峰濾鏡", "tri-band"),
                    "dualband": T("雙峰濾鏡", "dual-band")}

    def _detect_filter(self, src: ch.Source) -> None:
        """彩色相機的單張 master：背景量色軌方向猜濾鏡（縮小 2 倍，3～6 秒）。多張單色合成的本來就知道是什麼。"""
        if not src.color or src.compose or src.filter_guess is not None:
            return
        post = self.bridge.post

        def work() -> None:
            from ..studio import locus
            try:
                guess = locus.detect_filter(src.image)
            except Exception:  # noqa: BLE001  猜不到就算了，不影響其他功能
                return
            post(("filter", src, guess))

        self._spawn(work, "studio-filter")

    def _filter_found(self, src: ch.Source, guess) -> None:
        src.filter_guess = guess
        if src is not self.chain.source:
            return
        self._fill_steps()
        self._filter_hint(src)

    def _filter_hint(self, src: ch.Source, tries: int = 0) -> None:
        """雙峰、而且還沒加雙峰分離：左下角提示一次（不改步驟）。等第一張預覽出來才顯示，不然還沒看到就消失了。"""
        if src is not self.chain.source or src.filter_guess is None or src.filter_guess.kind != "dualband":
            return
        if any(s.kind == "dualband" for s in self.chain.steps):
            return
        if not self.image.has_image and tries < 240:
            QTimer.singleShot(500, lambda: self._filter_hint(src, tries + 1))
            return
        self.image.set_note(str(T("看起來是雙峰濾鏡拍的：可以在「拉伸前」加「雙峰分離（實驗）」（校色會自動關掉）",
                                  "Looks like a dual-band filter: try “Dual-band split (experimental)” under "
                                  "“Before stretch”")), 20000)

    def reset_steps(self) -> None:
        src = self.chain.source
        if src is None:
            return
        self.chain.steps = presets.template(self.preset or presets.STANDARD, src.color, src.narrowband,
                                            self._custom_presets())
        self.selected = len(self.chain.steps) - 1
        self.stage = None
        self._structure_changed()

    # ------------------------------------------------------------------ 預設集

    @staticmethod
    def _custom_presets() -> dict:
        return dict(load_settings().get("studio_presets") or {})

    def _preset_view(self, preset: str | None) -> str:
        if preset and preset.startswith(presets.CUSTOM):
            data = self._custom_presets().get(preset[len(presets.CUSTOM):]) or {}
            return data.get("view", presets.VIEW_FULL)
        return presets.view_of(preset)

    def _confirm(self, text: str) -> bool:
        """問使用者（測試時換掉）。"""
        return QMessageBox.question(self, str(T("預設集", "Preset")), text) == QMessageBox.StandardButton.Yes

    def _ask_name(self) -> str | None:
        name, ok = QInputDialog.getText(self, str(T("存成預設集", "Save as preset")),
                                        str(T("預設集名稱：", "Preset name:")))
        return name.strip() if ok and name.strip() else None

    def _preset_action(self, action: str) -> None:
        src = self.chain.source
        if action.startswith("choose:"):
            preset = action[len("choose:"):]
            if src is not None:
                current = presets.template(self.preset or presets.STANDARD, src.color, src.narrowband,
                                           self._custom_presets())
                if not presets.same_steps(self.chain.steps, current) and not self._confirm(str(T(
                        "換預設集會換掉目前的步驟與參數，要繼續嗎？", "Switching presets replaces the current steps and "
                        "settings. Continue?"))):
                    self._fill_steps()
                    return
            self.preset = preset
            self.view_kind = self._preset_view(preset)
            if src is not None:
                self.reset_steps()
            else:
                self._fill_steps()
        elif action == "save":
            name = self._ask_name()
            if not name or not self.chain.steps:
                return
            custom = self._custom_presets()
            custom[name] = {"steps": presets.steps_to_dicts(self.chain.steps), "view": self.view_kind}
            save_settings(studio_presets=custom)
            self.preset = presets.CUSTOM + name
            self._fill_steps()
            self.set_status(lambda: str(T(f"已存成預設集「{name}」", f"Saved preset “{name}”")))
        elif action.startswith("delete:"):
            name = action[len("delete:"):]
            custom = self._custom_presets()
            custom.pop(name, None)
            save_settings(studio_presets=custom)
            if self.preset == presets.CUSTOM + name:
                self.preset = None
            self._fill_steps()

    # ------------------------------------------------------------------ 專案

    def ask_open_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, str(T("開啟專案", "Open Project")),
                                              load_settings().get("studio_dir", ""), f"APU Astro (*{PROJECT_SUFFIX})")
        if path:
            self.open_project(Path(path))

    def open_project(self, path: Path) -> None:
        try:
            source, steps, meta = ch.load_project(path)
        except ch.ProjectFormatError as exc:
            error(self, str(T(f"這個專案檔是比較新的版本建立的（{exc}），請更新 APU Astro。",
                              f"This project was made by a newer version ({exc}); please update APU Astro.")))
            return
        except Exception as exc:  # noqa: BLE001
            error(self, str(exc))
            return
        self.project_path = path
        paths = [Path(p) for p in source.get("paths", [])]
        missing = [p for p in paths if not p.is_file()]
        if missing:
            error(self, str(T("找不到專案的來源檔：\n", "Source files not found:\n")) + "\n".join(map(str, missing[:5])))
            return
        self._load(paths, source.get("compose"), source.get("coverages"), steps, meta)

    def ask_save_project(self) -> None:
        if self.chain.source is None:
            return
        start = str(self.project_path or self.chain.source.paths[0].with_suffix(PROJECT_SUFFIX))
        path, _ = QFileDialog.getSaveFileName(self, str(T("儲存專案", "Save Project")), start,
                                              f"APU Astro (*{PROJECT_SUFFIX})")
        if path:
            p = Path(path)
            if p.suffix.lower() != PROJECT_SUFFIX:
                p = p.with_suffix(PROJECT_SUFFIX)
            ch.save_project(self.chain, p, {"preset": self.preset, "view": self.view_kind})
            self.project_path = p
            self.set_status(lambda: str(T(f"專案已存：{p.name}", f"Project saved: {p.name}")))

    # ------------------------------------------------------------------ 步驟清單

    def _fill_steps(self) -> None:
        if not hasattr(self, "steps_panel"):
            return
        src = self.chain.source
        sub = ""
        if src is not None:
            h, w = src.image.shape[-2:]
            sub = f"{w}×{h} · " + (str(T("彩色", "Colour")) if src.color else str(T("單色", "Mono")))
            guess = src.filter_guess
            if guess is not None and guess.kind in self.FILTER_LABEL:
                sub += " · " + str(self.FILTER_LABEL[guess.kind])
        warn = {i for i, r in self._step_warnings().items() if r}
        self.steps_panel.set_presets(self.preset, sorted(self._custom_presets()))
        self.steps_panel.set_steps(self.chain.steps, src.title() if src else "", sub, self.selected, warn,
                                   self.view_kind, self.stage, self.expanded)
        if getattr(self, "_job", None) is None:
            self._update_layer_state()

    def _step_warnings(self) -> dict[int, list]:
        out = {}
        for i in range(len(self.chain.steps)):
            r = self.chain.cached(i, "quick")
            if r is not None and r.state.warnings:
                out[i] = r.state.warnings
        return out

    def add_step(self, kind: str) -> None:
        if self.chain.source is None:
            return
        step = ch.new_step(kind)
        sep_before = self._separated_before(self.selected + 1)
        if sep_before and kind in ("denoise", "color_grade", "curves", "sharpen", "stretch"):
            step.layer = "starless"
        at = self.selected + 1
        if kind == "dualband":
            # 雙峰分離在拉伸前、去星前做：選到的步驟在去星之後的話，放到去星前面
            split = next((i for i, s in enumerate(self.chain.steps) if s.kind == "star_split" and s.enabled), None)
            if split is not None and at > split:
                at = split
        self.chain.steps.insert(at, step)
        if kind == "dualband":
            # 雙峰分離後是 HOO，後面的校色（依星點顏色白平衡）不適用：關掉（還在清單裡，要的話自己打開）
            for s in self.chain.steps[at + 1:]:
                if s.kind == "color_cal":
                    s.enabled = False
        self.selected = at
        self._structure_changed()

    def duplicate_step(self) -> None:
        i = self.selected
        if 0 <= i < len(self.chain.steps):
            import copy
            s = copy.deepcopy(self.chain.steps[i])
            s.id = ch.Step(s.kind, {}).id
            self.chain.steps.insert(i + 1, s)
            self.selected = i + 1
            self._structure_changed()

    def move_step(self, d: int) -> None:
        """上下移：去星後的分支分組裡，跟同一組的上一個／下一個交換（不同分支互不影響，不跨組移）。"""
        i = self.selected
        j = presets.neighbour_in_branch(self.chain.steps, i, d) if 0 <= i < len(self.chain.steps) else None
        if j is not None:
            s = self.chain.steps
            s[i], s[j] = s[j], s[i]
            self.selected = j
            self._structure_changed()

    def delete_step(self) -> None:
        i = self.selected
        if 0 <= i < len(self.chain.steps):
            del self.chain.steps[i]
            self.selected = min(i, len(self.chain.steps) - 1)
            self._structure_changed()

    def _structure_changed(self) -> None:
        self._fill_steps()
        self._build_inspector()
        self.schedule(structural=True)

    def _separated_before(self, index: int) -> bool:
        sep = False
        for s in self.chain.steps[:max(0, index)]:
            if not s.enabled:
                continue
            if s.kind == "star_split":
                sep = True
            elif s.kind == "star_merge":
                sep = False
        return sep

    def select(self, index: int) -> None:
        if index == self.selected and self.stage is None and getattr(self, "_built_for", None) == (index, None):
            return
        self.selected = index
        self.stage = None
        self._set_tool(None)
        self._build_inspector()
        self.refresh_view()
        cached = self.chain.cached(index, "quick") if self.chain.source else None
        if self.chain.source is not None and cached is None:
            self._request("quick")
        else:
            self._detail_timer()

    def select_stage(self, stage: int) -> None:
        """簡易顯示：選一個階段 → 畫面顯示這個階段最後一步的結果，右邊是這個階段的關鍵滑桿。"""
        members = presets.stage_steps(self.chain.steps, stage)
        if not members:
            return
        self.stage = stage
        self.selected = members[-1]
        self._set_tool(None)
        self._build_inspector()
        self.refresh_view()
        if self.chain.source is not None and self.chain.cached(self.selected, "quick") is None:
            self._request("quick")
        else:
            self._detail_timer()

    def current_step(self) -> ch.Step | None:
        return self.chain.steps[self.selected] if 0 <= self.selected < len(self.chain.steps) else None

    # ------------------------------------------------------------------ 右側面板

    def _build_inspector(self) -> None:
        if not hasattr(self, "inspector"):
            return
        self._built_for = (self.selected, self.stage)
        inner = QWidget()
        inner.setStyleSheet(f"background: {D.chrome};")
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)
        self.histogram = Histogram()
        lay.addWidget(self.histogram)
        self._visibility: list[tuple[QWidget, object, dict]] = []
        step = self.current_step()
        if self.chain.source is None:
            lay.addWidget(label(str(T("還沒有開啟影像", "Nothing open yet")), D.secondary))
        elif self.stage is not None:
            self._build_stage(lay, self.stage)
        elif step is None:
            self._build_source(lay)
        else:
            self._build_step(lay, step)
        lay.addStretch(1)
        old = self.inspector.takeWidget()
        if old is not None:
            old.deleteLater()
        self.inspector.setWidget(inner)
        self._update_visibility()

    def _card(self, title: str, info: str | None = None, key: str | None = None) -> PanelGroup:
        return PanelGroup(f"studio.{key or title}", title, info, self.shell.panel_state, self.shell.save_panel)

    def _build_source(self, lay: QVBoxLayout) -> None:
        src = self.chain.source
        g = self._card(str(T("來源影像", "Source")), key="source")
        h, w = src.image.shape[-2:]
        g.add(MetricRow(str(T("尺寸", "Size")))).set(f"{w} × {h}")
        g.add(MetricRow(str(T("色彩", "Colour")))).set(str(T("彩色", "Colour")) if src.color else str(T("單色", "Mono")))
        header = src.header
        if header is not None:
            for key_, title in (("OBJECT", T("目標", "Object")), ("FILTER", T("濾鏡", "Filter")),
                                ("INSTRUME", T("相機", "Camera")), ("FOCALLEN", T("焦距", "Focal length"))):
                v = header.get(key_) if hasattr(header, "get") else None
                if v not in (None, ""):
                    g.add(MetricRow(str(title))).set(str(v))
        g.add(MetricRow(str(T("覆蓋率圖", "Coverage map")))).set(
            str(T("有（去光梯度只在覆蓋足夠處取樣）", "Yes (gradient sampling uses it)")) if src.coverage_mask is not None
            else "—")
        for p in src.paths:
            g.add(label(p.name, D.secondary, 8, wrap=True))
        lay.addWidget(g)
        if src.composer is not None and src.compose:
            lay.addWidget(self._build_compose())

    ROLE_NAMES = {"R": T("紅（R）", "Red (R)"), "G": T("綠（G）", "Green (G)"), "B": T("藍（B）", "Blue (B)"),
                  "L": T("亮度（L）", "Luminance (L)"), "Ha": "Hα", "OIII": "OIII", "SII": "SII",
                  "other": T("其他", "Other")}

    def _build_compose(self) -> PanelGroup:
        src = self.chain.source
        g = self._card(str(T("合成", "Channel combination")), str(T(
            "幾張單色 master 組成彩色。每張選一個角色和顏色；每個通道先扣自己的天空、對齊噪聲再依顏色混進紅綠藍。"
            "HOO、SHO、RGB、LRGB 是常用的組合，改了角色或顏色就變成「自訂」。"
            "亮度（L）不混色：RGB 合成好之後，亮度換成 L 與 RGB 亮度依噪聲加權的合成亮度，顏色由 RGB 決定"
            "（色彩模糊 1 px）；「比重」100% 是噪聲最小的組合，越大越偏向 L。RGB 用 bin2 拍、尺寸只有一半時會自動放大。",
            "Builds colour from mono masters. Give each file a role and colour; every channel is sky-subtracted and "
            "noise-matched, then mixed into red, green and blue by its colour. HOO, SHO, RGB and LRGB are shortcuts; "
            "changing a role or colour makes it Custom. Luminance (L) is not mixed as a colour: after the RGB mix, "
            "the brightness is replaced by a noise-weighted blend of L and the RGB luminance, colour comes from RGB "
            "(chroma blurred 1 px). Weight 100% gives the least noise; higher leans on L. Binned (half-size) RGB is "
            "upsampled automatically.")), key="compose")
        current = mix.normalize(src.compose)
        self._compose_shown = _compose_shape(src.compose)
        options = [(p, p) for p in mix.PRESETS]
        if current["preset"] == mix.CUSTOM:
            options.append((mix.CUSTOM, str(T("自訂", "Custom"))))
        preset = Var(current["preset"])
        g.add(Segmented(options, preset, stretch=True))
        preset.subscribe(lambda v: v != mix.CUSTOM and self._recompose(mix.for_preset(v, src.filters)), g)
        by_source = {c[1]: c for c in current["channels"] if c[1] >= 0}
        roles = list(mix.ROLES)
        for i, (path, filt) in enumerate(zip(src.paths, src.filters)):
            chan = by_source.get(i)
            g.add(label(filt or path.stem, D.label, 9, bold=True), 6)
            g.add(label(path.name, D.secondary, 8, wrap=True))
            row = QWidget()
            rl = QHBoxLayout(row)
            rl.setContentsMargins(0, 0, 0, 0)
            combo = QComboBox()
            combo.addItems([str(self.ROLE_NAMES[r]) for r in roles] + [str(T("不使用", "Not used"))])
            combo.setCurrentIndex(roles.index(chan[0]) if chan and chan[0] in roles else len(roles))
            combo.activated.connect(lambda idx, k=i: self._compose_file(k, role=roles[idx] if idx < len(roles)
                                                                        else None))
            rl.addWidget(combo, 1)
            if chan and chan[0] != mix.LUMINANCE:
                swatch = QPushButton()
                swatch.setFixedSize(44, 24)
                swatch.setToolTip(str(T("顏色", "Colour")))
                r_, g_, b_ = (int(round(v * 255)) for v in chan[3])
                swatch.setStyleSheet(f"background: rgb({r_},{g_},{b_}); border: 1px solid {D.separator}; "
                                     "border-radius: 4px;")
                swatch.clicked.connect(lambda _=False, k=i, c=tuple(chan[3]): self._pick_compose_colour(k, c))
                rl.addWidget(swatch)
            g.add(row)
            if chan:
                var = Var(float(chan[2]) * 100)
                title = T("比重", "Weight") if chan[0] == mix.LUMINANCE else T("強度", "Strength")
                g.add(ParameterSlider(str(title), var, 0, 300, lambda v: f"{v:.0f}%", 5))
                var.subscribe(lambda v, k=i: self._compose_file(k, strength=float(v) / 100), g)
        shifts = getattr(src.composer, "shifts", None) or {}
        moved = {k: v for k, v in shifts.items() if v >= 0.1}
        if moved:
            g.add(label(str(T("合成前對齊：", "Aligned before mixing: ")) + "、".join(
                f"{src.filters[k] or src.paths[k].stem} {v:.1f} px" for k, v in moved.items()), D.secondary, 8,
                wrap=True), 6)
        return g

    def _compose_file(self, index: int, role: str | None | bool = False, strength: float | None = None,
                      colour: tuple | None = None) -> None:
        """改第 index 張檔案的角色（None＝不使用）、強度或顏色；組合名稱依結果重新判斷。"""
        src = self.chain.source
        # 接著上一次要求的改（還在等、還在算的那次），不然連續改兩項時前一項會被蓋掉
        target = getattr(self, "_compose_target", None)
        cur = mix.normalize(target[1] if target and target[0] is src else src.compose)
        by_source = {c[1]: list(c) for c in cur["channels"] if c[1] >= 0}
        chan = by_source.get(index)
        if role is not False:
            if role is None:
                by_source.pop(index, None)
            else:
                colour_ = list(mix.ROLE_COLOURS[role])
                by_source[index] = [role, index, chan[2] if chan else 1.0, colour_]
        elif chan is not None:
            if strength is not None:
                chan[2] = strength
            if colour is not None:
                chan[3] = list(colour)
            by_source[index] = chan
        channels = [by_source[k] for k in sorted(by_source)]
        name = mix.classify({"channels": channels})
        if name in mix.PRESETS:
            # 照組合的角色順序排（HOO／SHO／RGB 才會走 Processing 的算法，跟以前逐位元相同）
            order = [r for r, _ in mix.PRESET_COLOURS[name]]
            channels.sort(key=lambda c: order.index(c[0]))
        self._recompose({"preset": name, "channels": channels})

    def _pick_compose_colour(self, index: int, colour: tuple) -> None:
        from PySide6.QtGui import QColor
        from PySide6.QtWidgets import QColorDialog
        init = QColor.fromRgbF(*[float(v) for v in colour])
        picked = QColorDialog.getColor(init, self, str(T("通道顏色", "Channel colour")))
        if picked.isValid():
            self._compose_file(index, colour=(picked.redF(), picked.greenF(), picked.blueF()))

    def _recompose(self, compose: dict) -> None:
        src = self.chain.source
        if src is None or src.composer is None:
            return
        self._pending_compose = mix.normalize(compose)
        self._compose_target = (src, self._pending_compose)
        if not hasattr(self, "_compose_timer"):
            self._compose_timer = QTimer(self)
            self._compose_timer.setSingleShot(True)
            self._compose_timer.timeout.connect(self._run_recompose)
        self._compose_timer.start(200)      # 拖滑桿時合併成一次（完整解析度重新合成要一兩秒）

    def _run_recompose(self) -> None:
        src = self.chain.source
        compose = getattr(self, "_pending_compose", None)
        if src is None or src.composer is None or compose is None:
            return
        self._pending_compose = None
        post = self.bridge.post
        self.set_status(lambda: str(T("重新合成…", "Recombining…")), 0.0)

        lock = self.__dict__.setdefault("_compose_lock", threading.Lock())

        def work() -> None:
            try:
                # 一次只合成一個；排在後面、已經不是最新要求的就跳過（不然先後順序亂掉，留下的是舊的設定）
                with lock:
                    target = getattr(self, "_compose_target", None)
                    if target is not None and target[1] is not compose:
                        return
                    ch.recompose(src, compose)
                post(("recomposed", compose.get("preset")))
            except Exception as exc:  # noqa: BLE001
                post(("error", -1, str(exc)))

        self._spawn(work, "studio-compose")

    def _build_step(self, lay: QVBoxLayout, step: ch.Step) -> None:
        tool = tools_mod.get(step.kind)
        head = QWidget()
        hl = QHBoxLayout(head)
        hl.setContentsMargins(4, 0, 4, 0)
        ic = label("")
        ic.setPixmap(icons.pixmap(tool.icon, D.label, 20))
        hl.addWidget(ic)
        hl.addWidget(label(str(tool.title), D.label, 11, bold=True), 1)
        hl.addWidget(InfoButton(str(tool.help)))
        lay.addWidget(head)
        r = self.chain.cached(self.selected, "quick")
        for w in (r.state.warnings if r else []):
            lay.addWidget(label("⚠ " + str(w), D.beta, 8.5, wrap=True))
        g = self._card(str(T("設定", "Settings")), key=f"tool.{step.kind}")
        if tool.maskable and self._separated_before(self.selected) and step.kind not in ("star_merge",):
            lv = Var(step.layer)
            g.add(label(str(T("作用在", "Apply to")), D.secondary, 8.5))
            g.add(Segmented([(k, str(t)) for k, t in tools_mod.LAYER_CHOICES], lv, stretch=True))
            lv.subscribe(lambda v: self._set_layer(step, v), g)
        elif step.kind == "stretch" and self._separated_before(self.selected):
            lv = Var(step.layer)
            g.add(label(str(T("作用在", "Apply to")), D.secondary, 8.5))
            g.add(Segmented([(k, str(t)) for k, t in tools_mod.LAYER_CHOICES[2:]], lv, stretch=True))
            lv.subscribe(lambda v: self._set_layer(step, v), g)
        for spec in tool.controls():
            w = self._control(spec, step)
            if w is not None:
                g.add(w)
                if spec.get("show"):
                    self._visibility.append((w, spec["show"], step.params))
        g.add(button(str(T("重設這一步", "Reset this step")), on_click=lambda: self._reset_step(step)), 8)
        lay.addWidget(g)
        if tool.maskable:
            lay.addWidget(self._build_mask(step))

    def _build_stage(self, lay: QVBoxLayout, stage: int) -> None:
        """簡易顯示：一個階段裡每一步的開關與關鍵滑桿（其他參數展開細步驟才看得到）。"""
        head = QWidget()
        hl = QHBoxLayout(head)
        hl.setContentsMargins(4, 0, 4, 0)
        hl.addWidget(label(str(presets.STAGES[stage]), D.label, 11, bold=True), 1)
        lay.addWidget(head)
        br = presets.branch_of(self.chain.steps)
        for i in presets.stage_steps(self.chain.steps, stage):
            step = self.chain.steps[i]
            tool = tools_mod.get(step.kind)
            title = step.label or str(tool.title)
            if br[i] in ("starless", "stars"):
                title += "（" + str(T("無星圖", "starless") if br[i] == "starless" else T("星點", "stars")) + "）"
            g = self._card(f"{presets.display_numbers(self.chain.steps)[i]}. {title}", str(tool.help),
                           key=f"stage.{step.kind}")
            on = Var(step.enabled)
            g.add(ParameterToggle(str(T("使用這一步", "Use this step")), on))
            on.subscribe(lambda v, s=step: self._set_enabled(s, v), g)
            specs = {c.get("key"): c for c in tool.controls()}
            for key in presets.key_params(step):
                spec = specs.get(key)
                if spec is not None:
                    w = self._control(spec, step)
                    if w is not None:
                        g.add(w)
            lay.addWidget(g)
        more = button(str(T("展開細步驟（全部參數）", "Show the detailed steps (all settings)")),
                      on_click=lambda: self._expand_stage(stage))
        lay.addWidget(more)

    def _set_enabled(self, step: ch.Step, on: bool) -> None:
        step.enabled = bool(on)
        self._fill_steps()
        self.schedule(structural=True)

    def _expand_stage(self, stage: int) -> None:
        self.expanded.add(stage)
        self._fill_steps()

    def _fill_settings_menu(self) -> None:
        """頁首齒輪：預覽與效能（全域設定，不屬於任何一步）。"""
        m = self.settings_menu
        m.clear()
        full = m.addAction(str(T("停手後算完整解析度", "Render full resolution when idle")))
        full.setCheckable(True)
        full.setChecked(bool(self.full_preview.get()))
        full.toggled.connect(lambda v: self.full_preview.set(bool(v)))
        gpu = m.addAction(str(T("使用 GPU", "Use GPU")))
        gpu.setCheckable(True)
        gpu.setChecked(bool(self.gpu_on.get()))
        gpu.toggled.connect(lambda v: self.gpu_on.set(bool(v)))
        name = backend.device_name() if self.gpu_on.get() else None
        info = m.addAction(name or str(T("（沒有可用的 NVIDIA GPU，用 CPU）", "(no NVIDIA GPU; using CPU)")))
        info.setEnabled(False)

    def _set_layer(self, step: ch.Step, layer: str) -> None:
        step.layer = layer
        self._fill_steps()
        self.schedule(structural=True)

    def _reset_step(self, step: ch.Step) -> None:
        step.params = tools_mod.get(step.kind).defaults()
        step.mask = masks.default_mask()
        self._build_inspector()
        self._fill_steps()
        self.schedule(structural=True)

    def _bind(self, step_params: dict, key: str, on_change=None) -> Var:
        var = Var(step_params.get(key))

        def changed(v) -> None:
            step_params[key] = v
            self._update_visibility()
            if on_change is not None:
                on_change(v)
            if key in ch.UI_ONLY:
                self.refresh_view()
                if key == "brush":
                    self.image.set_tool(self.image.tool, float(v))
            else:
                self.schedule()
                if key == "method":
                    self._fill_steps()

        var.subscribe(changed)
        return var

    def _tip(self, spec: dict, step: ch.Step) -> str | None:
        """滑鼠停留說明：效果與反效果（studio/tips.py），沒有的話用控制項自己的 help。"""
        return self._tip_html(tips.get(step.kind, spec.get("key") or spec["type"]) or spec.get("help"))

    _tip_html = staticmethod(tip_html)

    def _control(self, spec: dict, step: ch.Step) -> QWidget | None:
        w = self._control_widget(spec, step)
        tip = self._tip(spec, step)
        if w is not None and tip and not w.toolTip():
            w.setToolTip(tip)           # 色輪、曲線、筆刷這些特殊控制項：整塊都顯示說明
        return w

    def _control_widget(self, spec: dict, step: ch.Step) -> QWidget | None:
        t = spec["type"]
        params = step.params
        tip = self._tip(spec, step)
        if t == "slider":
            var = self._bind(params, spec["key"])
            fmt = spec["fmt"]
            return ParameterSlider(str(spec["label"]), var, spec["lo"], spec["hi"],
                                   lambda v, f=fmt: f.format(v), spec["step"], tooltip=tip)
        if t == "toggle":
            return ParameterToggle(str(spec["label"]), self._bind(params, spec["key"]), tooltip=tip)
        if t == "choice":
            var = self._bind(params, spec["key"])
            box = QWidget()
            v = QVBoxLayout(box)
            v.setContentsMargins(0, 4, 0, 2)
            v.setSpacing(3)
            v.addWidget(label(str(spec["label"]), D.secondary, 8.5))
            opts = [(k, str(lbl)) for k, lbl in spec["options"]]
            if len(opts) <= 3 and sum(len(o[1]) for o in opts) <= 16:
                v.addWidget(Segmented(opts, var, stretch=True))
            else:
                combo = QComboBox()
                for k, lbl in opts:
                    combo.addItem(lbl, k)
                combo.setCurrentIndex(max(0, [k for k, _ in opts].index(var.get()) if var.get() in
                                          [k for k, _ in opts] else 0))
                combo.activated.connect(lambda i, c=combo: var.set(c.itemData(i)))
                v.addWidget(combo)
            if tip:
                box.setToolTip(tip)
            return box
        if t == "section":
            box = QWidget()
            v = QVBoxLayout(box)
            v.setContentsMargins(0, 8, 0, 0)
            v.setSpacing(4)
            v.addWidget(hline())
            v.addWidget(label(str(spec["label"]), D.label, 9, bold=True))
            return box
        if t == "view":
            var = self._bind(params, spec["key"])
            seg = Segmented([("result", str(T("結果", "Result"))), ("samples", str(T("取樣", "Samples"))),
                             ("model", str(T("背景模型", "Model"))), ("removed", str(T("扣掉的", "Removed")))],
                            var, stretch=True,
                            tooltips={"samples": str(T("紅色是判斷為星雲、沒拿來取樣的地方", "Red: treated as nebula, "
                                                                                  "not sampled")),
                                      "removed": str(T("被當成光害扣掉的部分：看到星雲的形狀就表示扣到星雲了",
                                                       "What was removed as light pollution; nebula shapes here mean "
                                                       "nebula was removed"))})
            return seg
        if t == "brush":
            box = QWidget()
            v = QVBoxLayout(box)
            v.setContentsMargins(0, 2, 0, 2)
            v.addWidget(label(str(spec["label"]), D.secondary, 8.5, wrap=True))
            row = QHBoxLayout()
            paint = button(str(T("塗抹", "Paint")), on_click=lambda: self._toggle_tool("brush_exclude"))
            paint.setIcon(icons.icon("brush", D.label, 15))
            paint.setCheckable(True)
            paint.setChecked(self._tool_mode == "brush_exclude")
            self._paint_btn = paint
            clear = button(str(T("清除", "Clear")), on_click=lambda: self._clear_strokes(params, spec["key"]))
            row.addWidget(paint)
            row.addWidget(clear)
            row.addStretch(1)
            v.addLayout(row)
            return box
        if t == "eyedropper":
            b = button(str(spec["label"]), on_click=lambda: self._toggle_tool("pick_sel"))
            b.setIcon(icons.icon("dropper", D.label, 15))
            b.setCheckable(True)
            b.setChecked(self._tool_mode == "pick_sel")
            self._pick_btn = b
            self._pick_var = None
            return b
        if t == "wheels":
            return self._wheels(step)
        if t == "curves":
            ed = CurveEditor(lambda curves: self._curves_changed(step, curves))
            c = params.get("curves") or {}
            ed.set_curves(papi.ToneCurves(**{k: [list(map(float, q)) for q in v] for k, v in c.items()}))
            self._curve_editor = ed
            box = QWidget()
            v = QVBoxLayout(box)
            v.setContentsMargins(0, 0, 0, 0)
            v.addWidget(ed)
            v.addWidget(button(str(T("重設這條曲線", "Reset this curve")), on_click=ed.reset_channel))
            return box
        if t == "crop":
            box = QWidget()
            v = QVBoxLayout(box)
            v.setContentsMargins(0, 2, 0, 2)
            v.addWidget(label(str(spec["label"]), D.secondary, 8.5, wrap=True))
            row = QHBoxLayout()
            draw = button(str(T("畫裁切框", "Draw crop")), on_click=lambda: self._toggle_tool("crop"))
            draw.setCheckable(True)
            draw.setChecked(self._tool_mode == "crop")
            row.addWidget(draw)
            row.addWidget(button(str(T("清除", "Clear")), on_click=lambda: self._set_box(step, None)))
            row.addStretch(1)
            v.addLayout(row)
            src = self.chain.source
            if src is not None and src.coverage_mask is not None and self.selected == 0:
                v.addWidget(button(str(T("依疊圖覆蓋率建議", "Suggest from coverage")),
                                   on_click=lambda: self._suggest_crop(step)))
            return box
        return None

    def _wheels(self, step: ch.Step) -> QWidget:
        box = QWidget()
        grid = QGridLayout(box)
        grid.setContentsMargins(0, 2, 0, 6)
        grid.setHorizontalSpacing(4)
        names = (("sh", T("暗部", "Shadows")), ("mid", T("中間調", "Midtones")), ("hi", T("亮部", "Highlights")))
        p = step.params
        for col, (z, title) in enumerate(names):
            wb = WheelBox(str(title), float(p.get(f"{z}_h", 0)), float(p.get(f"{z}_a", 0)))

            def moved(h: float, a: float, z: str = z) -> None:
                p[f"{z}_h"], p[f"{z}_a"] = h, a
                self.schedule()

            wb.wheel.changed.connect(moved)
            grid.addWidget(wb, 0, col)
            var = self._bind(p, f"{z}_l")
            grid.addWidget(ParameterSlider("", var, -1, 1, lambda v: f"{v:+.2f}", 0.05, editable=False), 1, col)
        return box

    def _curves_changed(self, step: ch.Step, curves) -> None:
        step.params["curves"] = {k: [list(map(float, q)) for q in getattr(curves, k)]
                                 for k in ("master", "red", "green", "blue")}
        self.schedule()

    def _build_mask(self, step: ch.Step) -> PanelGroup:
        g = self._card(str(T("作用範圍（遮罩）", "Where it applies (mask)")), str(T(
            "只讓這一步作用在一部分畫面：亮部、暗部、星點、某個顏色，或自己畫。羽化讓邊緣平順。"
            "上方切到「遮罩」可以看到範圍（紅色）。",
            "Limit this step to part of the image: bright or dark areas, stars, a colour, or a painted area. "
            "Switch the view to Mask to see it in red.")), key="mask")
        m = step.mask
        mode = self._bind(m, "mode", lambda _v: self._fill_steps())
        combo = QComboBox()
        for k, lbl in MASK_MODES:
            combo.addItem(str(lbl), k)
        keys = [k for k, _ in MASK_MODES]
        combo.setCurrentIndex(keys.index(m.get("mode", "all")) if m.get("mode", "all") in keys else 0)
        combo.activated.connect(lambda i: mode.set(combo.itemData(i)))
        g.add(combo)
        tip = lambda key: self._tip_html(tips.get("mask", key))  # noqa: E731
        combo.setToolTip(tip("mode"))
        rng = lambda p: p.get("mode") in ("bright", "dark", "range")  # noqa: E731
        for key, title, show in (("lo", T("亮度下限", "From"), rng),
                                 ("hi", T("亮度上限", "To"), lambda p: p.get("mode") == "range")):
            w = g.add(ParameterSlider(str(title), self._bind(m, key), 0, 1, lambda v: f"{v:.2f}", 0.01,
                                      tooltip=tip(key)))
            self._visibility.append((w, show, m))
        col = lambda p: p.get("mode") == "color"  # noqa: E731
        pick = button(str(T("滴管：在畫面上點顏色", "Eyedropper: click a colour")),
                      on_click=lambda: self._toggle_tool("pick_mask"))
        pick.setIcon(icons.icon("dropper", D.label, 15))
        pick.setToolTip(tip("pick"))
        g.add(pick)
        self._visibility.append((pick, col, m))
        self._mask_hue_var = self._bind(m, "hue")
        for key, title, lo, hi, fmt, var in (("hue", T("色相", "Hue"), 0, 360, "{:.0f}°", self._mask_hue_var),
                                             ("width", T("範圍", "Range"), 10, 180, "{:.0f}°", None)):
            w = g.add(ParameterSlider(str(title), var or self._bind(m, key), lo, hi, lambda v, f=fmt: f.format(v), 1,
                                      tooltip=tip(key)))
            self._visibility.append((w, col, m))
        brush = button(str(T("在畫面上畫範圍（右鍵擦）", "Paint the area (right-drag erases)")),
                       on_click=lambda: self._toggle_tool("brush_mask"))
        brush.setIcon(icons.icon("brush", D.label, 15))
        brush.setToolTip(tip("brush"))
        g.add(brush)
        self._visibility.append((brush, lambda p: p.get("mode") == "brush", m))
        g.add(ParameterSlider(str(T("羽化", "Feather")), self._bind(m, "feather"), 0, 100, lambda v: f"{v:.0f} px", 1,
                              tooltip=tip("feather")))
        g.add(ParameterToggle(str(T("反轉", "Invert")), self._bind(m, "invert"), tooltip=tip("invert")))
        return g

    def _update_visibility(self) -> None:
        for w, show, params in getattr(self, "_visibility", []):
            try:
                w.setVisible(bool(show(params)))
            except RuntimeError:
                pass

    def _gpu_changed(self, on) -> None:
        backend.enabled = bool(on)
        save_settings(studio_gpu=bool(on))

    # ------------------------------------------------------------------ 工具（筆刷、滴管、裁切）

    def _toggle_tool(self, mode: str) -> None:
        self._set_tool(None if self._tool_mode == mode else mode)

    def _set_tool(self, mode: str | None) -> None:
        self._tool_mode = mode
        step = self.current_step()
        if mode in ("brush_exclude", "brush_mask"):
            r = float(step.params.get("brush", 150)) if step is not None else 150.0
            self.image.set_tool("brush", r)
        elif mode in ("pick_sel", "pick_mask"):
            self.image.set_tool("pick")
        else:
            self.image.set_tool(None)
        self.image.set_crop_mode(mode in ("crop", "region"))
        if mode == "crop" and step is not None and step.params.get("box"):
            self.image.crop_box = tuple(step.params["box"])
        self._sync_region_btn()
        for attr, m in (("_paint_btn", "brush_exclude"), ("_pick_btn", "pick_sel")):
            b = getattr(self, attr, None)
            try:
                if b is not None:
                    b.setChecked(mode == m)
            except RuntimeError:
                pass
        self.refresh_view()

    def _stroke(self, x: float, y: float, r: float, add: bool) -> None:
        step = self.current_step()
        if step is None:
            return
        target = step.params.setdefault("exclude", []) if self._tool_mode == "brush_exclude" else \
            step.mask.setdefault("strokes", [])
        target.append([round(x, 1), round(y, 1), round(r, 1), bool(add)])
        self._show_overlay()

    def _stroke_done(self) -> None:
        self.schedule()

    def _clear_strokes(self, params: dict, key: str) -> None:
        params[key] = []
        self._show_overlay()
        self.schedule()

    def _picked(self, fx: float, fy: float) -> None:
        r = self.chain.cached(self.selected - 1, "quick") if self.selected >= 0 else None
        if r is None:
            return
        disp = ch.display_of(r.state, "starless" if r.state.separated else "combined")
        if disp.shape[0] < 3:
            return
        s = self.chain.scale("quick")
        x, y = int(fx / s), int(fy / s)
        h, w = disp.shape[1:]
        patch = disp[:, max(0, y - 1):min(h, y + 2), max(0, x - 1):min(w, x + 2)].reshape(3, -1).mean(axis=1)
        hue, _c = ops.oklab_hue(tuple(float(v) for v in patch))
        step = self.current_step()
        if self._tool_mode == "pick_mask":
            step.mask["hue"] = round(hue)
            if getattr(self, "_mask_hue_var", None) is not None:
                self._mask_hue_var.set(round(hue))
        else:
            step.params["sel_hue"] = round(hue)
            step.params["sel_on"] = True
            self._build_inspector()
        self._set_tool(None)
        self.schedule()

    def _crop_changed(self) -> None:
        if self._tool_mode == "region":
            self._region_drawn()
            return
        step = self.current_step()
        if step is None or self._tool_mode != "crop" or self.image.crop_box is None:
            return
        self._set_box(step, [round(v, 1) for v in self.image.crop_box], keep_tool=True)

    def _set_box(self, step: ch.Step, box, keep_tool: bool = False) -> None:
        step.params["box"] = box
        if not keep_tool:
            self._set_tool(None)
        self.schedule()

    def _suggest_crop(self, step: ch.Step) -> None:
        src = self.chain.source
        if src is None or src.coverage_mask is None:
            return
        box = papi.suggest_crop(src.coverage_mask.astype(np.float32))
        if box:
            self._set_box(step, [float(v) for v in box])

    # ------------------------------------------------------------------ 預覽區

    def _toggle_region(self) -> None:
        if self.chain.source is None:
            self._sync_region_btn()
            return
        if (self.chain.region is not None and not self._region_auto) or self._tool_mode == "region":
            self.chain.set_region(None)
            self._region_auto = False
            self._inset = None
            self._set_tool(None)
            self.refresh_view()
            self._auto_region()
            self._detail_timer()
            return
        self._set_tool("region")
        self.set_status(lambda: str(T("在影像上拖曳框出要看完整解析度的範圍", "Drag a box over the area to see at full "
                                      "resolution")), None)

    def _sync_region_btn(self) -> None:
        if hasattr(self, "region_btn"):
            self.region_btn.setChecked((self.chain.region is not None and not self._region_auto)
                                       or self._tool_mode == "region")

    def _region_drawn(self) -> None:
        box = self.image.crop_box
        if box is None:
            return
        x0, y0, x1, y1 = box
        src_box = self.chain.map_to_source((y0, x0, y1, x1), self._view_index())
        if src_box is None:
            return
        self.chain.set_region(src_box)
        self._region_auto = False
        self._inset = None
        self._set_tool(None)
        self._full_timer.stop()
        self._region_timer.start()

    def _auto_region(self) -> None:
        """放大到 AUTO_REGION_ZOOM 以上：看得到的範圍（四周多留 15%）自動當成預覽區，只算那一塊的完整解析度；
        縮小回來就拿掉（使用者自己框的預覽區不動）。"""
        if self.chain.source is None or not hasattr(self, "image") or self._tool_mode in ("crop", "region"):
            return
        if self.chain.region is not None and not self._region_auto:
            return
        box = self.image.visible_box()
        zoom = self.image.current_zoom() * self.image.devicePixelRatioF()
        fw, fh = self.image.full_size()
        part = box is not None and (box[2] - box[0]) * (box[3] - box[1]) < AUTO_REGION_PART * fw * fh
        if box is None or zoom < AUTO_REGION_ZOOM or not part:
            if self._region_auto:
                self.chain.set_region(None)
                self._region_auto = False
                self._inset = None
                self.refresh_view()
                self._detail_timer()
            return
        x0, y0, x1, y1 = box
        if self._region_auto and self._inset is not None:
            # 還在目前預覽區裡面就不換（平移一點點不重算）
            ix, iy = self._inset[3]
            ih, iw = self._inset[2].shape[1:]
            if x0 >= ix and y0 >= iy and x1 <= ix + iw and y1 <= iy + ih:
                return
        px, py = (x1 - x0) * 0.15, (y1 - y0) * 0.15
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        hw, hh = min((x1 - x0) / 2 + px, ch.REGION_MAX / 2), min((y1 - y0) / 2 + py, ch.REGION_MAX / 2)
        src_box = self.chain.map_to_source((cy - hh, cx - hw, cy + hh, cx + hw), self._view_index())
        if src_box is None:
            return
        cur, new = self.chain.region, self.chain.clamp_region(src_box)
        if cur is not None and self._region_auto:
            # 移動不到預覽區邊長的 AUTO_REGION_MOVE 就不換（四周多留了 15%，還蓋得住看得到的範圍）。
            # 2026-12-08：看得到的範圍比 REGION_MAX 大時上面「還在預覽區裡」永遠不成立，每次畫面更新量到的框
            # 差 1 px 就清掉快取整塊重算（大塊 15 秒），停下來後左下角一直「算預覽區…」
            tol = AUTO_REGION_MOVE * min(cur[2] - cur[0], cur[3] - cur[1])
            if all(abs(a - b) <= tol for a, b in zip(new, cur)):
                return
        elif new == cur:
            return
        self.chain.set_region(src_box)
        self._region_auto = True
        self._inset = None
        self._full_timer.stop()
        self.refresh_view()
        self._region_timer.start()

    def _detail_timer(self) -> None:
        """快速預覽之後：有預覽區就算那一塊，沒有的話（設定開著時）算完整解析度。"""
        if self.chain.source is None or self._view_index() < 0:
            return
        if self.chain.region is not None:
            if self.chain.cached(self._view_index(), self.chain.region_res()) is None:
                self._region_timer.start()
        elif self.full_preview.get() and self.chain.cached(self._view_index(), "full") is None:
            self._full_timer.start()

    # ------------------------------------------------------------------ 計算

    def schedule(self, structural: bool = False) -> None:
        """參數改了：拖曳中用互動層節流更新（每 THROTTLE_MS 最多一次，算完才排下一次）；
        停止操作 RELEASE_MS 後改算快速層，再來是完整解析度或預覽區。
        structural：開關圖層、加刪移動步驟、換預設集、重設這類一次性的改動（不是拖）：畫面留在成品
        （新的成品算好前保留上一張），不先看選到的那一步、也不用互動層算到那一步。"""
        if self.chain.source is None:
            return
        self._changed_at = time.time()
        self._live_step = not structural
        self._full_timer.stop()
        self._region_timer.stop()
        self._quick_timer.start()
        if not structural:
            self._throttle_inter()

    def _live_res(self) -> str:
        """拖曳中用哪一層：互動層；圖小（快速層本來就快）的話直接用快速層。"""
        return "inter" if self.chain.inter_ok() else "quick"

    def _throttle_inter(self) -> None:
        if self._job is not None and self._job.res == self._live_res() and self._quick_timer.isActive():
            self._inter_pending = True          # 上一張互動層還在算：算完再排
            return
        wait = THROTTLE_MS / 1000 - (time.time() - self._inter_started)
        if wait > 0:
            self._inter_pending = True
            if not self._inter_timer.isActive():
                self._inter_timer.start(max(1, int(wait * 1000)))
            return
        self._start_inter()

    def _start_inter(self) -> None:
        self._inter_pending = False
        if not self._quick_timer.isActive():    # 已經放手（快速層接手了）
            return
        index = self.selected                  # 拖曳中只算到這一步（畫面先看這一步，放手後才算成品）
        if index < 0 or self.chain.cached(index, "quick") is not None:
            return
        self._inter_started = time.time()
        self._request(self._live_res())

    def _view_index(self) -> int:
        """畫面要顯示第幾步的結果。平常一律顯示成品（最後一步；2026-11-26 使用者定的「畫面保持最終呈現效果」），
        選哪一步只決定右邊調哪一步。要看這一步本身時才顯示選到的那一步（_inspecting）；裁切時顯示裁切前。"""
        if self._tool_mode == "crop":
            return self.selected - 1
        if self._inspecting() or self._showing_live_step():
            return self.selected
        return len(self.chain.steps) - 1

    def _showing_live_step(self) -> bool:
        """拖滑桿時先看這一步（每格只算到這一步，比算到成品快很多）；放手後成品算好了才換回成品。"""
        last = len(self.chain.steps) - 1
        if not self._live_step or self.selected < 0 or self.selected >= last or self.chain.source is None:
            return False                       # 開關、加刪移動這類一次性的改動：畫面留在成品（schedule structural）
        if self._quick_timer.isActive():
            return True
        return self._result_for(last) is None and self._result_for(self.selected) is not None

    def _inspecting(self) -> bool:
        """要看選到那一步本身：選來源、對照前後、遮罩、去光梯度的子檢視（取樣、背景模型、扣掉的）、看無星圖／星點層。"""
        step = self.current_step()
        if step is None:
            return True
        if self.view_mode.get() in ("compare", "mask"):
            return True
        if step.kind == "gradient" and step.params.get("view", "result") != "result":
            return True
        return self.layer_view.get() != "combined" and self._separated_before(self.selected + 1)

    def _request(self, res: str) -> None:
        if self.chain.source is None:
            return
        # 拖曳中（互動層，或小圖拖曳中的快速層）只算到選到的那一步；其他一律算到成品
        live = res == "inter" or (res == "quick" and self._quick_timer.isActive())
        index = max(self._view_index(), self.selected) if live else len(self.chain.steps) - 1
        if index < 0:
            self.refresh_view()
            return
        if self.chain.cached(index, res) is not None:
            self.refresh_view()
            if res == "quick":
                self._detail_timer()
            return
        if self._job is not None:
            self._job.cancelled.set()
        self._gen += 1
        job = _Job(self._gen, index, res)
        self._job = job
        steps = self.chain.snapshot()
        post = self.bridge.post
        self._busy_since = time.time()

        sel = self.selected
        cheap = 0 <= sel < len(steps) and tools_mod.get(steps[sel].kind).cost == "cheap"

        def work() -> None:
            try:
                r = self.chain.evaluate(index, res, steps, job.cancelled.is_set,
                                        lambda f, s: post(("progress", job.gen, f, s, res)))
                post(("result", job.gen, r))
                try:
                    if res == "full":
                        # 完整解析度算完：快速層改用它的統計與去星結果重算（之後的預覽、拖曳跟出圖一致）
                        self.chain.evaluate(index, "quick", steps, job.cancelled.is_set)
                    if res in ("quick", "full") and cheap and self.chain.inter_ok():
                        # cheap 步驟：先把互動層的輸入與分析快取備好（幾十毫秒），下次拖曳第一格就不用等。
                        # 拖曳時只算到選到的那一步（_start_inter），預熱也只算到那裡（以前算到成品，後面的白算）
                        self.chain.evaluate(sel, "inter", steps, job.cancelled.is_set)
                except Exception:  # noqa: BLE001  （只是預熱，失敗不影響）
                    pass
            except Cancelled:
                post(("cancelled", job.gen))
            except RegionOutside:
                post(("region_outside", job.gen))
            except Exception:  # noqa: BLE001
                post(("error", job.gen, traceback.format_exc()))

        self._spawn(work, f"studio-{res}")
        self._set_busy(res, 0.0)
        if res == "inter":
            return
        text = (T("預覽中…", "Previewing…") if res == "quick" else T("算完整解析度…", "Rendering full resolution…")
                if res == "full" else T("算預覽區…", "Rendering preview area…"))
        self.set_status(lambda: str(text), 0.0)

    def _set_busy(self, res: str | None, frac: float | None = None) -> None:
        if not hasattr(self, "image"):
            return
        if res is None:
            self.image.set_busy(None)
            self._update_layer_state()
            return
        name = str(RES_LABEL["region" if res.startswith("region:") else res])
        self.image.set_busy(name if frac is None or frac <= 0 else f"{name} {round(frac * 100)}%")

    def _handle(self, ev: tuple) -> None:
        kind = ev[0]
        if kind == "loaded":
            self._loaded(ev[1], ev[2], ev[3] if len(ev) > 3 else None)
        elif kind == "filter":
            self._filter_found(ev[1], ev[2])
        elif kind == "recomposed":
            # 角色、顏色、組合改了才重建面板（拖強度時不重建，不然滑桿拖到一半不見）
            src = self.chain.source
            if (src is not None and self.stage is None and self.current_step() is None
                    and getattr(self, "_compose_shown", None) != _compose_shape(src.compose)):
                self._build_inspector()
            self._fill_steps()                      # 圖層清單最上面的來源標題（組合名稱）
            self.chain.source_changed()
            self.chain.prefetch_spike_angle()
            self.title_changed.emit()
            self.rail_changed.emit()
            self.schedule(structural=True)
        elif kind == "progress":
            if self._job is not None and ev[1] == self._job.gen:
                self._set_busy(ev[4], float(ev[2]))
                if ev[4] == "inter":
                    return
                if ev[4] == "quick":
                    # 圖層清單：正在算的那一層顯示進度（evaluate 回報的是整串的進度：(第幾步＋這一步的進度)／步數）
                    pos = float(ev[2]) * (self._job.index + 1)
                    i = min(int(pos), self._job.index)
                    if ev[3]:
                        self.steps_panel.set_running(i, pos - i)
                self.progress = float(ev[2])
                self.status_changed.emit()
                self.rail_changed.emit()
        elif kind == "result":
            r: ch.Result = ev[2]
            if self._job is not None and ev[1] == self._job.gen:
                self._job = None
                self._set_busy(None)
            self._last[r.res] = r
            if r.res == "inter":
                self.has_result = True
                self.refresh_view()
                self._log_perf(r)
                if self._inter_pending:
                    self._throttle_inter()
                return
            if r.res == "quick" and self._inter_pending:     # 小圖：拖曳中直接用快速層節流
                self._throttle_inter()
            took = time.time() - self._busy_since
            res = r.res
            text = (T(f"預覽完成（{took:.1f} 秒）", f"Preview ready ({took:.1f} s)") if res == "quick"
                    else T(f"完整解析度完成（{took:.1f} 秒）", f"Full resolution ready ({took:.1f} s)") if res == "full"
                    else T(f"預覽區完成（{took:.1f} 秒）", f"Preview area ready ({took:.1f} s)"))
            slow = perflog.slowest(r.timings)
            if slow is not None and len(r.timings) > 1:
                name = tools_mod.get(slow[0]).title
                text = T(f"{text.zh}・最慢：{name.zh} {slow[1]:.1f} 秒", f"{text.en} · slowest: {name.en} {slow[1]:.1f} s")
            self.set_status(lambda: str(text), None)
            self.has_result = True
            self.refresh_view()
            self._log_perf(r, took)
            self._fill_steps_soft()
            if res == "quick" or (self.chain.region is not None and res != self.chain.region_res()):
                self._detail_timer()
            self.rail_changed.emit()
        elif kind == "cancelled":
            if self._job is not None and ev[1] == self._job.gen:
                self._job = None
                self._set_busy(None)
                if self._inter_pending:
                    self._throttle_inter()
        elif kind == "region_outside":
            if self._job is not None and ev[1] == self._job.gen:
                self._job = None
            self.chain.set_region(None)
            self._region_auto = False
            self._inset = None
            self._sync_region_btn()
            self.refresh_view()
            self.set_status(lambda: str(T("預覽區被裁切掉了，回到整張", "The preview area was cropped away; showing the "
                                          "whole image")), None)
        elif kind == "error":
            if ev[1] == -1:
                self.loading = False
            if self._job is not None and ev[1] == self._job.gen:
                self._job = None
                self._set_busy(None)
            self.set_status(lambda: str(T("發生錯誤", "Something went wrong")), None)
            errorlog.write(f"後製：\n{ev[2]}")       # 以前只跳對話框，關掉就查不到
            error(self, str(ev[2])[-2000:])

    def _log_perf(self, r: ch.Result, wall: float | None = None) -> None:
        """速度紀錄（perflog）：這張從改參數到出來多久、重算了哪幾步、轉成顯示用多久。"""
        src = self.chain.source
        shape = list(src.image.shape[-2:]) if src is not None and src.image is not None else None
        perflog.record({"res": r.res, "index": r.index, "shape": shape,
                        "since_change": round(time.time() - self._changed_at, 3) if self._changed_at else None,
                        "wall": round(wall, 3) if wall is not None else None,
                        "steps": [[k, round(sec, 3)] for _i, k, sec in r.timings],
                        "display_ms": round(self._display_ms, 1)})

    def _update_layer_state(self) -> None:
        """圖層清單：沒在算了，更新哪幾層用目前的參數算好了。"""
        if not hasattr(self, "steps_panel"):
            return
        self.steps_panel.set_running(None)
        if self.chain.source is not None:
            self.steps_panel.set_ready({i for i in range(len(self.chain.steps))
                                        if self.chain.cached(i, "quick") is not None})

    def _fill_steps_soft(self) -> None:
        """有新的警告時才更新清單（重建清單會閃一下）。"""
        warn = {i for i, r in self._step_warnings().items() if r}
        if warn != self.steps_panel.warn:
            self._fill_steps()
            self._build_inspector()

    # ------------------------------------------------------------------ 顯示

    def _result_for(self, index: int) -> ch.Result | None:
        """目前參數算好的結果裡最清楚的一層：完整 > 快速 > 互動。"""
        if self.chain.source is None:
            return None
        return self.chain.cached(index, "full") or self.chain.cached(index, "quick") or self.chain.cached(index, "inter")

    def refresh_view(self) -> None:
        if not hasattr(self, "image") or self.chain.source is None:
            return
        index = self._view_index()
        r = self._result_for(index)
        if r is None:
            return
        step = self.current_step()
        scale = self.chain.scale(r.res)
        # 圖層切換：顯示的結果是分層的，或選到的步驟在去星後（切到無星圖／星點層就改看那一步）
        self.layer_seg.setVisible(r.state.separated or self._separated_before(self.selected + 1))
        t0 = time.perf_counter()
        disp = self.chain.display(r, self.layer_view.get())
        self._display_ms = (time.perf_counter() - t0) * 1000
        self._note_stats(index, r)
        self.image.set_label(self._status_label(index, r))
        if step is not None and step.kind == "gradient" and self._tool_mode != "crop":
            view = step.params.get("view", "result")
            if view in ("model", "removed") and r.views.get("model" if view == "model" else "removed") is not None:
                arr = r.views["model" if view == "model" else "removed"]
                if view == "model":
                    disp = ops.auto_display(ops.planes(arr))
                else:
                    a = ops.planes(arr)
                    lo, hi = float(a.min()), float(a.max())
                    disp = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)
        mode = self.view_mode.get()
        self.image.set_compare(None)
        self.image.set_overlay(None)
        if mode == "compare" and index >= 0:
            prev = self._result_for(index - 1)
            if prev is not None and prev.state.layers and \
                    next(iter(prev.state.layers.values())).shape[-2:] == next(iter(r.state.layers.values())).shape[-2:]:
                self.image.set_compare(self.chain.display(prev, self.layer_view.get()),
                                       (str(T("之前", "Before")), str(T("之後", "After"))),
                                       pixel_scale=self.chain.scale(prev.res))
        self.image.set_image(disp, keep_view=True, pixel_scale=scale)
        self._show_inset(index, mode, special_view=disp is not None and step is not None and step.kind == "gradient"
                         and step.params.get("view", "result") != "result" and self._tool_mode != "crop")
        if mode == "mask":
            self._show_mask_overlay()
        self._show_overlay()
        if step is not None and step.kind == "gradient" and step.params.get("view") == "samples" and                 r.views.get("sky_cells") is not None and self._tool_mode is None:
            cells, cell = r.views["sky_cells"]
            grid = (~cells).astype(np.float32)
            # 取樣格是在快速層量的（完整解析度、互動層沿用）：疊色用快速層的像素大小
            self.image.set_overlay(np.kron(grid, np.ones((cell, cell), np.float32)), "#ff5050",
                                   r.views.get("sky_cells_scale", scale), 0.35)
        if r.res != "inter":       # 拖曳中（互動層）不更新直方圖（約 10 ms），放手後快速層再更新
            self.histogram.set_image(self.image.preview)
            if getattr(self, "_curve_editor", None) is not None:
                try:
                    self._curve_editor.set_histogram(self.image.preview)
                except RuntimeError:
                    self._curve_editor = None
        self._refresh_summary()

    def _status_label(self, index: int, r: ch.Result) -> str:
        """左上角：現在看的是什麼（哪一步／階段、對照或遮罩、哪一層、步驟內的子檢視、解析度、預覽區）。"""
        parts = []
        step = self.chain.steps[index] if 0 <= index < len(self.chain.steps) else None
        if step is None:
            parts.append(str(T("來源", "Source")))
        elif self.stage is not None and self._tool_mode != "crop" and index != self.selected:
            parts.append(str(T("成品", "Final")) + "（" + str(T("調", "editing ")) + str(presets.STAGES[self.stage]) + "）")
        elif self.stage is not None and self._tool_mode != "crop":
            no = presets.display_numbers(self.chain.steps)[index]
            parts.append(f"{presets.STAGES[self.stage]}（" + str(T(f"到第 {no} 步", f"through step {no}"))
                         + "）")
        elif index != self.selected and self._tool_mode != "crop" and 0 <= self.selected < len(self.chain.steps):
            # 成品（選到的步驟不是最後一步）：註明現在在調哪一步
            cur = self.chain.steps[self.selected]
            no = presets.display_numbers(self.chain.steps)[self.selected]
            parts.append(str(T("成品", "Final")) + "（" + str(T(f"調第 {no} 步 ", f"editing step {no} "))
                         + (cur.label or str(tools_mod.get(cur.kind).title)) + "）")
        else:
            no = presets.display_numbers(self.chain.steps)[index]
            parts.append(str(T(f"第 {no} 步", f"Step {no}")) + " " +
                         (step.label or str(tools_mod.get(step.kind).title)))
            if index == self.selected and not self._inspecting() and self._showing_live_step():
                parts.append(str(T("成品算好後換回成品", "switches to the final result when ready")))
        mode = self.view_mode.get()
        if mode == "compare":
            parts.append(str(T("對照前後", "Before/after")))
        elif mode == "mask":
            parts.append(str(T("遮罩", "Mask")))
        if r.state.separated:
            parts.append(str({"combined": T("合成", "Combined"), "starless": T("無星圖", "Starless"),
                              "stars": T("星點層", "Stars")}[self.layer_view.get()]))
        cur = self.current_step()
        if cur is not None and cur.kind == "gradient" and self._tool_mode != "crop":
            sv = cur.params.get("view", "result")
            if sv != "result":
                parts.append(str({"samples": T("取樣", "Samples"), "model": T("背景模型", "Model"),
                                  "removed": T("扣掉的", "Removed")}.get(sv, T("", ""))))
        parts.append(str({"inter": T("互動預覽", "Live preview"), "quick": T("快速預覽", "Preview"),
                          "full": T("完整解析度", "Full resolution")}.get(r.res, T("預覽區", "Preview area"))))
        if self.image.inset is not None or (self.chain.region is not None and mode != "mask"):
            parts.append(str(T("放大處完整解析度", "zoomed area at full res") if self._region_auto
                             else T("預覽區完整解析度", "preview area at full res")))
        return " · ".join(p for p in parts if p)

    def _note_stats(self, index: int, r: ch.Result) -> None:
        """預覽先用快速層的統計；完整解析度算完後改用它的（畫面會跳一下）：那一次在角落註明。"""
        key = self.chain.base_key(index)
        full = r.res == "full" or self.chain.full_ready(index)
        if not full:
            self._preview_key = key           # 這個參數組合顯示過用快速層統計的預覽
        elif getattr(self, "_preview_key", None) == key:
            self._preview_key = None
            self.image.set_note(str(T("預覽已改用完整解析度的統計，跟出圖一致",
                                      "The preview now uses full-resolution statistics, matching the export")), 4000)

    def _show_inset(self, index: int, mode: str, special_view: bool) -> None:
        """預覽區：完整解析度的那一塊疊在快速預覽上。參數改了正在重算時先顯示上一次的（外框變黃色虛線）。"""
        res = self.chain.region_res()
        if res is None or special_view or mode == "mask" or self._tool_mode in ("crop", "region"):
            self.image.set_inset(None)
            return
        layer = self.layer_view.get()
        r = self.chain.cached(index, res)
        if r is not None:
            got = self.chain.region_display(r, layer)
            if got is None:
                self.image.set_inset(None)
                return
            before = None
            if mode == "compare":
                pr = self.chain.cached(index - 1, res) if index >= 0 else None
                pg = self.chain.region_display(pr, layer) if pr is not None else None
                if pg is not None and pg[1] == got[1] and pg[0].shape == got[0].shape:
                    before = pg[0]
            self._inset = (index, layer, got[0], got[1], before)
            self.image.set_inset(got[0], got[1], before, stale=False)
        else:
            # 參數改了、預覽區還沒算好：不蓋舊的那一塊（會擋住拖曳中的互動層／快速層），等新的算好再疊上去
            self.image.set_inset(None)

    def _show_overlay(self) -> None:
        """筆刷畫的排除區域（去光梯度）或遮罩範圍，畫成紅色疊在影像上。"""
        step = self.current_step()
        if step is None or self.chain.source is None:
            return
        strokes = None
        if step.kind == "gradient" and (self._tool_mode == "brush_exclude" or step.params.get("exclude")):
            strokes = step.params.get("exclude", [])
        elif self._tool_mode == "brush_mask":
            strokes = step.mask.get("strokes", [])
        if strokes is None:
            if self.view_mode.get() != "mask":
                self.image.set_overlay(None)
            return
        r = self._result_for(self._view_index())
        if r is None:
            return
        layer = next(iter(r.state.layers.values()))
        s = self.chain.scale("quick")
        h, w = int(round(layer.shape[-2] * self.chain.scale(r.res) / s)), int(round(layer.shape[-1] *
                                                                                   self.chain.scale(r.res) / s))
        self.image.set_overlay(masks.rasterize(strokes, (h, w), s), "#ff5050", s, 0.38)

    def _show_mask_overlay(self) -> None:
        step = self.current_step()
        if step is None:
            return
        prev = self.chain.cached(self.selected - 1, "quick")
        if prev is None:
            return
        tool = tools_mod.get(step.kind)
        names = tool.target_layers(prev.state, step.layer)
        img = ops.planes(prev.state.layers[names[0]])
        linear = prev.state.phase.get(names[0]) == "linear"
        s = self.chain.scale("quick")
        m = masks.build(step.mask, img, linear, s, {})
        if m is None:
            m = np.ones(img.shape[-2:], np.float32)
        self.image.set_overlay(m, "#ff4040", s, 0.5)

    def _hovered(self, fx: float, fy: float) -> None:
        text = ""
        if fx >= 0 and self.image.full is not None:
            p = self.image.full
            s = self.image.pixel_scale
            x, y = int(fx / s), int(fy / s)
            inset = self.image.inset_value(fx, fy)
            if inset is not None:
                text = f"x {int(fx)}, y {int(fy)}  ·  " + " ".join(f"{float(v):.3f}" for v in inset)
            elif 0 <= y < p.shape[1] and 0 <= x < p.shape[2]:
                vals = " ".join(f"{float(p[c, y, x]):.3f}" for c in range(p.shape[0]))
                text = f"x {int(fx)}, y {int(fy)}  ·  {vals}"
        self._hover_text = text
        self._refresh_summary()

    def _refresh_summary(self) -> None:
        if self._hover_text:
            self.set_summary(self._hover_text)
        elif self.image.has_image:
            z = round(self.image.current_zoom() * self.image.devicePixelRatioF() * 100)
            res = self._result_for(self._view_index())
            tag = "" if res is None else (str(T(" · 預覽", " · preview")) if res.res == "quick" else
                                          str(T(" · 互動預覽", " · live preview")) if res.res == "inter" else
                                          str(T(" · 完整解析度", " · full resolution")))
            if self.image.inset is not None:
                tag += (str(T(" · 放大處是完整解析度", " · zoomed area at full resolution")) if self._region_auto
                        else str(T(" · 預覽區是完整解析度", " · preview area at full resolution")))
            if res is not None and res.res != "full":
                tag += (str(T(" · 統計：完整解析度", " · stats: full resolution"))
                        if self.chain.full_ready(self._view_index())
                        else str(T(" · 統計：預覽（出圖可能略有不同）", " · stats: preview (export may differ slightly)")))
            self.set_summary(f"{z}%{tag}")
        else:
            self.set_summary("")

    def refresh(self) -> None:
        has = self.chain.source is not None
        self.center.setCurrentIndex(1 if has else 0)
        self.export_btn.setEnabled(has)
        self.project_btn.setEnabled(has)
        self.view_seg.setEnabled(has)
        self.refresh_view()

    # ------------------------------------------------------------------ 出圖

    def ask_export(self) -> None:
        if self.chain.source is None or not self.chain.steps:
            return
        dlg = ExportDialog(self, self.export_opts)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self.export_opts = dlg.options()
        save_settings(studio_export=self.export_opts.__dict__)
        src = self.chain.source
        default = src.paths[0].with_name(f"{src.paths[0].stem}_APU.{dlg.fmt()}")
        filt = {"png": "PNG (*.png)", "jpg": "JPEG (*.jpg)", "tif": "TIFF 16-bit (*.tif)",
                "fits": "FITS 32-bit (*.fits)"}[dlg.fmt()]
        path, _ = QFileDialog.getSaveFileName(self, str(T("出圖", "Export")), str(default), filt)
        if not path:
            return
        self._export(Path(path))

    def _export(self, path: Path) -> None:
        if self._job is not None:
            self._job.cancelled.set()
        self._gen += 1
        job = _Job(self._gen, len(self.chain.steps) - 1, "full")
        self._job = job
        steps = self.chain.snapshot()
        opts, header, post = self.export_opts, self.chain.source.header, self.bridge.post
        self._busy_since = time.time()

        def work() -> None:
            try:
                r = self.chain.evaluate(len(steps) - 1, "full", steps, job.cancelled.is_set,
                                        lambda f, s: post(("progress", job.gen, f * 0.95, s, "full")))
                disp = ch.display_of(r.state)
                lin = ops.planes(r.state.layers.get("main", disp))
                export.save(disp, path, opts, header, lin, export.wb_cards(r.state.notes))
                post(("result", job.gen, r))
                post(("exported", path.name))
            except Cancelled:
                post(("cancelled", job.gen))
            except Exception:  # noqa: BLE001
                post(("error", job.gen, traceback.format_exc()))

        self._spawn(work, "studio-export")
        self.set_status(lambda: str(T(f"出圖中：{path.name}…", f"Exporting {path.name}…")), 0.0)
        self.bridge.event.connect(self._exported_once)

    def _exported_once(self, ev: tuple) -> None:
        if ev[0] == "exported":
            name = ev[1]
            self.set_status(lambda: str(T(f"已出圖：{name}", f"Exported {name}")), None)
            try:
                self.bridge.event.disconnect(self._exported_once)
            except (RuntimeError, TypeError):
                pass

    def rebuild(self) -> None:
        super().rebuild()
        self.refresh_view()


class ExportDialog(QDialog):
    def __init__(self, parent: QWidget, opts: export.ExportOptions):
        super().__init__(parent)
        self.setWindowTitle(str(T("出圖", "Export")))
        self.setMinimumWidth(420)
        form = QFormLayout(self)
        form.setContentsMargins(18, 16, 18, 14)
        form.setVerticalSpacing(10)
        self.format = QComboBox()
        for key, text in (("png", "PNG（8-bit）"), ("jpg", "JPEG"), ("tif", "TIFF（16-bit）"),
                          ("fits", "FITS（32-bit）")):
            self.format.addItem(text, key)
        form.addRow(str(T("格式", "Format")), self.format)
        self.size = QComboBox()
        for v, text in ((0, str(T("原尺寸", "Original size"))), (4096, "4096 px"), (2048, str(T("2048 px（社群）",
                                                                                                "2048 px (social)"))),
                        (1600, "1600 px"), (1080, "1080 px")):
            self.size.addItem(text, v)
        self.size.setCurrentIndex(max(0, [0, 4096, 2048, 1600, 1080].index(opts.long_side)
                                      if opts.long_side in (0, 4096, 2048, 1600, 1080) else 0))
        form.addRow(str(T("長邊", "Long side")), self.size)
        self.sharpen = Var(float(opts.sharpen))
        form.addRow(str(T("縮圖銳化", "Output sharpening")),
                    ParameterSlider("", self.sharpen, 0, 1, lambda v: f"{v:.0%}", 0.05))
        self.icc = Var(bool(opts.icc))
        form.addRow("", ParameterToggle(str(T("嵌入 sRGB 色彩描述檔", "Embed sRGB profile")), self.icc))
        self.text = QLineEdit(opts.watermark)
        self.text.setPlaceholderText(str(T("例如：© 你的名字", "e.g. © Your Name")))
        form.addRow(str(T("浮水印", "Watermark")), self.text)
        self.position = QComboBox()
        for k, t in (("br", T("右下", "Bottom right")), ("bl", T("左下", "Bottom left")), ("tr", T("右上", "Top right")),
                     ("tl", T("左上", "Top left"))):
            self.position.addItem(str(t), k)
        self.position.setCurrentIndex(["br", "bl", "tr", "tl"].index(opts.position) if opts.position in
                                      ("br", "bl", "tr", "tl") else 0)
        form.addRow(str(T("位置", "Position")), self.position)
        self.opacity = Var(float(opts.opacity))
        form.addRow(str(T("不透明度", "Opacity")), ParameterSlider("", self.opacity, 0.1, 1, lambda v: f"{v:.0%}", 0.05))
        row = QHBoxLayout()
        row.addStretch(1)
        ok = button(str(T("出圖", "Export")), "prominent", on_click=self.accept)
        row.addWidget(ok)
        row.addWidget(button(str(T("取消", "Cancel")), on_click=self.reject))
        form.addRow(row)

    def fmt(self) -> str:
        return self.format.currentData()

    def options(self) -> export.ExportOptions:
        return export.ExportOptions(long_side=int(self.size.currentData()), sharpen=float(self.sharpen.get()),
                                    icc=bool(self.icc.get()), watermark=self.text.text(),
                                    position=self.position.currentData(), opacity=float(self.opacity.get()))


__all__ = ["StudioPage", "os"]


def _compose_shape(compose: dict | None) -> tuple:
    """合成面板的樣子（組合、每張的角色與顏色）：強度以外的變了就要重建面板。"""
    c = mix.normalize(compose)
    return c["preset"], tuple((ch_[0], ch_[1], tuple(ch_[3])) for ch_ in c["channels"])
