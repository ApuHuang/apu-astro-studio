"""挑片（APU Pick 的核心）：開資料夾 → 量測 → 調門檻（即時更新）→ 搬移淘汰片／全部還原 → 送去疊圖。

流程、判斷、報表與 APU Pick 完全相同（直接呼叫 astro_light_selector，目前對接 0.10），介面換成 Qt：
滑桿數字可以直接輸入、清單用鍵盤快速挑片（K 保留、X 淘汰、A 改回自動）、保留片的總曝光、趨勢圖點一下跳到那一張、
整理檔案（0.6）、清單右邊的資訊與直方圖（0.7）、像場（0.8／0.9，圖在 pick_detail.py）、停止後保留已量的、只量新檔案（0.9）。
"""

from __future__ import annotations

import os
import threading
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import numpy as np
from astro_light_selector import settings as pick_settings
from astro_light_selector.field import analyze_frame, combine
from astro_light_selector.grouping import EXPOSURE_TOLERANCE
from astro_light_selector.i18n import tr as ptr
from astro_light_selector.i18n import tr_metric
from astro_light_selector.metrics import FrameMetrics, is_image
from astro_light_selector.mover import read_move_log
from astro_light_selector.organize import (DEFAULT_ORGANIZE_KEYS, ORGANIZE_KEYS, organize, pending_undo, plan_organize,
                                           undo_organize)
from astro_light_selector.pipeline import (REJECT_DIR_NAME, REPORT_NAME, Cancelled, Selection, collect_files, decide,
                                           frame_key, measure_files, move_files, reject_dir_for, restore_files,
                                           should_recurse)
from astro_light_selector.preview import Preview, closeup, make_preview, thumbnail
from astro_light_selector.report import (match_frames, read_csv, read_overrides, report_subfolders,
                                         score_summary_lines, write_csv)
from astro_light_selector.scoring import DEFAULT_WEIGHTS, METRICS, ScoreConfig
from astro_light_selector.selector import Decision
from PIL import Image
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QImage, QKeyEvent, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QMenu,
                               QPlainTextEdit, QStackedWidget, QTableWidget, QTableWidgetItem, QTextEdit, QVBoxLayout,
                               QWidget)

from .. import errorlog
from ..i18n import T, tr
from ..settings import choice, number
from ..theme import D, fonts
from ..ui.var import Var
from ..ui.widgets import (Hero, Inspector, MetricRow, ParameterSlider, ParameterToggle, Segmented, ask_yes_no, button,
                          delayed, error, info, label, short_path, warn)
from ..ui.worker import Bridge, run_thread
from .base import Page, Views

# 清單欄位：(key, 標題的翻譯代號, 寬度 px, 對齊)
COLUMNS = [
    ("file", "gui.col.file", 300, Qt.AlignmentFlag.AlignLeft),
    ("folder", "gui.col.folder", 150, Qt.AlignmentFlag.AlignLeft),
    ("result", "gui.col.result", 64, Qt.AlignmentFlag.AlignCenter),
    ("score", "gui.col.score", 58, Qt.AlignmentFlag.AlignRight),
    ("fwhm", "gui.col.fwhm", 58, Qt.AlignmentFlag.AlignRight),
    ("ecc", "gui.col.ecc", 70, Qt.AlignmentFlag.AlignRight),
    ("stars", "gui.col.stars", 62, Qt.AlignmentFlag.AlignRight),
    ("bkg", "gui.col.bkg", 74, Qt.AlignmentFlag.AlignRight),
    ("snr", "gui.col.snr", 58, Qt.AlignmentFlag.AlignRight),
    ("alt", "gui.col.alt", 58, Qt.AlignmentFlag.AlignRight),
    ("moon", "gui.col.moon", 70, Qt.AlignmentFlag.AlignRight),
    ("group", "gui.col.group", 170, Qt.AlignmentFlag.AlignLeft),
    ("reason", "gui.col.reason", 360, Qt.AlignmentFlag.AlignLeft),
]
WATCH_INTERVAL_MS = 10_000
REPORT_DELAY_MS = 1000                         # 按 K／X／A 之後停手多久才寫報表（600 張一次 0.1 秒）
PANES = ("preview", "info", "hist", "field")   # 清單右邊的四頁
FIELD_AVERAGE_FRAMES = 5                        # 像場「平均」用分數最高的幾張保留片（同 Pick）


def default_workers() -> int:
    return max(1, min(8, (os.cpu_count() or 2) - 1))


def _fmt(v: float | None, spec: str) -> str:
    return "-" if v is None or v != v else format(v, spec)


def _hours(seconds: float) -> str:
    m = int(round(seconds / 60))
    return f"{m // 60}h {m % 60:02d}m"


def pil_to_pixmap(img: Image.Image) -> QPixmap:
    if img.mode != "RGB":
        img = img.convert("RGB")
    data = img.tobytes("raw", "RGB")
    q = QImage(data, img.width, img.height, img.width * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(q.copy())


class _Item(QTableWidgetItem):
    """數字欄照數值排序。"""

    def __init__(self, text: str, key: object):
        super().__init__(text)
        self.key = key

    def __lt__(self, other: QTableWidgetItem) -> bool:
        a, b = self.key, getattr(other, "key", None)
        try:
            return (a is None, a) < (b is None, b)
        except TypeError:
            return str(a) < str(b)


class FrameTable(QTableWidget):
    """清單：鍵盤快速挑片（K 強制保留、X 強制淘汰、A 改回自動）。"""

    def __init__(self, on_key) -> None:
        super().__init__()
        self.on_key = on_key

    def keyPressEvent(self, e: QKeyEvent) -> None:  # noqa: N802
        key = {Qt.Key.Key_K: "keep", Qt.Key.Key_X: "reject", Qt.Key.Key_A: None}
        if e.key() in key and not e.modifiers():
            self.on_key(key[e.key()])
            return
        super().keyPressEvent(e)


class ClickLabel(QLabel):
    def __init__(self, on_click) -> None:
        super().__init__()
        self.on_click = on_click

    def mousePressEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton:
            self.on_click(e.position())


class PickPage(Page):
    key = "pick"

    def __init__(self, shell):
        super().__init__(shell)
        st = pick_settings.load_settings()
        self.frames: list[FrameMetrics] = []
        self.selection: Selection | None = None
        self.folder: Path | None = None
        self.reject_dir_override: Path | None = None
        self.overrides: dict[str, str] = {}
        self.worker: threading.Thread | None = None
        self.cancel = threading.Event()
        self._started = 0.0
        self._previews: OrderedDict[str, Preview] = OrderedDict()
        self._preview_key: str | None = None
        self._preview_center = (0.5, 0.5)
        self._watch_sizes: dict[str, int] = {}
        self._keys: dict[str, str] = {}               # 檔案 → 片的代號（_key）
        self._chart_stale = False
        self._shares: dict[str, float] = {}           # 判定時用的權重（合計 1）
        self.bridge = Bridge(self._handle, self)

        self.view = Var("plot")
        # 門檻方式與數值、分組開關：記住上次用的（跟 Pick 0.9 獨立版共用設定檔的 threshold、group_keys）
        th = st.get("threshold")
        self.method = Var(choice(th, "method", ("auto", "min_score", "keep_best"), "auto"))
        self.pass_line = Var(number(th, "pass", 80.0, 50, 100))
        self.min_score = Var(number(th, "min_score", 85.0, 0, 100))
        self.keep_best = Var(number(th, "keep_best", 70.0, 10, 100))
        keys = st.get("group_keys")
        keys = keys if isinstance(keys, list) else ["filter", "exposure", "gain"]
        self.grouping = {k: Var(k in keys) for k in ("filter", "exposure", "gain", "night", "folder")}
        self.recursive = Var(False)
        self.exposure_tol = Var(number(st, "exposure_tolerance", EXPOSURE_TOLERANCE, 0, 1e6))
        self.workers = Var(default_workers())
        self.watch = Var(False)
        self.only_reject = Var(False)
        # 清單右邊看哪一頁、直方圖與像場的選項、整理檔案依哪些參數：跟 Pick 獨立版共用設定
        self.pane = Var(choice(st, "preview_pane", PANES, "preview"))
        self.hist_stretch = Var(choice(st, "hist_stretch", ("stretched", "linear"), "stretched"))
        self.hist_channels = Var(choice(st, "hist_channels", ("rgb", "lum"), "rgb"))
        self.field_mode = Var(choice(st, "field_mode", ("single", "average"), "single"))
        self.field_view = Var(choice(st, "field_view", ("grid", "quad"), "grid"))
        organize_keys = st.get("organize_keys") if isinstance(st.get("organize_keys"), list) else DEFAULT_ORGANIZE_KEYS
        self.organize_by = {k: Var(k in organize_keys) for k in ORGANIZE_KEYS}
        self._field_cache: dict[str, object] = {}     # 像場量測結果（FieldResult）或失敗訊息（str）
        self._field_running: set[str] = set()
        self.weights = {m: Var(number(st.get("weights"), m, DEFAULT_WEIGHTS[m] * 100, 0, 1e6)) for m in METRICS}

        self._apply_timer = delayed(self, 300, self._apply)  # 跟 APU Astro 一樣，停止操作約 0.3 秒後才更新結果
        self._report_timer = delayed(self, REPORT_DELAY_MS, self._save_report)
        self._preview_timer = delayed(self, 120, self._load_preview)
        self._watch_timer = QTimer(self)
        self._watch_timer.setInterval(WATCH_INTERVAL_MS)
        self._watch_timer.timeout.connect(self._watch_tick)
        for var in (self.method, self.pass_line, self.min_score, self.keep_best, self.exposure_tol,
                    *self.grouping.values(), *self.weights.values()):
            var.subscribe(lambda _v: self._schedule_apply())
        self.recursive.subscribe(lambda _v: self._recursive_changed())
        self.only_reject.subscribe(lambda _v: self._fill_table())
        self.watch.subscribe(lambda _v: self._toggle_watch())
        self.view.subscribe(lambda v: self._show_view(v) if hasattr(self, "views") else None)
        self.pane.subscribe(lambda v: (pick_settings.save_settings(preview_pane=v), self._show_pane()))
        for var in (self.hist_stretch, self.hist_channels):
            var.subscribe(lambda _v: (pick_settings.save_settings(hist_stretch=self.hist_stretch.get(),
                                                                  hist_channels=self.hist_channels.get()),
                                      self._refresh_detail()))
        for var in (self.field_mode, self.field_view):
            var.subscribe(lambda _v: (pick_settings.save_settings(field_mode=self.field_mode.get(),
                                                                  field_view=self.field_view.get()),
                                      self._refresh_detail()))
        for var in self.organize_by.values():
            var.subscribe(lambda _v: pick_settings.save_settings(organize_keys=list(self._organize_keys())))
        self._status_fn = lambda: ptr("gui.status.start")
        self._setting_folder = False

    # ------------------------------------------------------------------ 介面

    def rebuild(self) -> None:
        """換語言時介面整個重建：結果、選到的片填回新的清單與趨勢圖（0.6.0 以前會變成空白，要重開資料夾）。"""
        picked = set(self._selected_keys()) if self._ui is not None else set()
        super().rebuild()
        if self.selection is not None:
            self._chart_stale = True
            self._refresh_chart()
            self._fill_details()
            self._fill_table(picked)

    def build_ui(self) -> QWidget:
        self.views_seg = Segmented([("plot", ptr("gui.tab.plot")), ("list", ptr("gui.tab.list")),
                                    ("details", ptr("gui.tab.details"))], self.view)
        self.open_btn = button(ptr("gui.btn.open"), tooltip=ptr("gui.btn.open.help", shortcut="Ctrl+O"),
                               on_click=self.ask_open)
        self.measure_btn = button(ptr("gui.btn.measure"), tooltip=ptr("gui.btn.measure.help"),
                                  on_click=self._measure_or_stop)
        self.move_btn = button(ptr("gui.btn.move"), tooltip=ptr("gui.btn.move.help"), on_click=self._move)
        self.send_btn = button(tr("btn.send_stack"), "prominent", tr("btn.send_stack.help"), self.send_to_stack)

        content = QStackedWidget()
        self.hero = Hero(tr("pick.welcome.title"), tr("pick.welcome.sub"))
        content.addWidget(self.hero)
        self.chart = None
        self.views = Views({"plot": self._build_plot(), "list": self._build_list(), "details": self._build_details()})
        self.views.show_key(self.view.get())
        content.addWidget(self.views)
        self.content = content
        return self.layout([self.views_seg], [self.open_btn, self.measure_btn, self.move_btn, self.send_btn],
                           content, self._build_inspector())

    def _build_plot(self) -> QWidget:
        from .pick_chart import TrendChart
        self.chart = TrendChart()
        self.chart.clicked.connect(self._chart_clicked)
        return self.chart

    def _build_list(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        bar = QWidget()
        bar.setStyleSheet(f"background: {D.base};")
        h = QHBoxLayout(bar)
        h.setContentsMargins(12, 6, 12, 6)
        h.addWidget(ParameterToggle(ptr("gui.only_reject"), self.only_reject))
        h.addStretch(1)
        h.addWidget(label(tr("pick.keys.hint"), D.tertiary, 8.5))
        for key, choice in (("gui.btn.force_keep", "keep"), ("gui.btn.force_reject", "reject"),
                            ("gui.btn.clear_override", None)):
            h.addWidget(button(ptr(key), tooltip=ptr("gui.override.help", shortcut="Ctrl"),
                               on_click=lambda c=choice: self._set_override(c)))
        v.addWidget(bar)
        split = QHBoxLayout()
        split.setContentsMargins(0, 0, 0, 0)
        split.setSpacing(0)
        self.table = FrameTable(self._set_override)
        self.table.setColumnCount(len(COLUMNS))
        self.table.setHorizontalHeaderLabels([ptr(c[1]) for c in COLUMNS])
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setSortingEnabled(True)
        self.table.setWordWrap(False)
        hh = self.table.horizontalHeader()
        hh.setHighlightSections(False)
        hh.setStretchLastSection(True)
        for i, (_, _, width, _) in enumerate(COLUMNS):
            self.table.setColumnWidth(i, width)
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.itemSelectionChanged.connect(self._preview_timer.start)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._row_menu)
        split.addWidget(self.table, 1)
        split.addWidget(self._build_preview_pane())
        v.addLayout(split, 1)
        return w

    def _build_preview_pane(self) -> QWidget:
        """清單右邊：預覽／資訊／直方圖／像場四頁（Pick 0.6～0.9），看選到的那一張。"""
        outer = QWidget()
        outer.setFixedWidth(430)
        outer.setStyleSheet(f"background: {D.list_bg}; border-left: 1px solid {D.separator};")
        ov = QVBoxLayout(outer)
        ov.setContentsMargins(0, 8, 0, 0)
        ov.setSpacing(6)
        head = QHBoxLayout()
        head.setContentsMargins(12, 0, 12, 0)
        head.addWidget(Segmented([(k, ptr(f"gui.pane.{k}")) for k in PANES], self.pane, stretch=True))
        ov.addLayout(head)
        self.panes = QStackedWidget()
        self.panes.setStyleSheet("border: none;")
        ov.addWidget(self.panes, 1)
        self.panes.addWidget(self._build_preview_page())
        self.panes.addWidget(self._build_info_page())
        self.panes.addWidget(self._build_hist_page())
        self.panes.addWidget(self._build_field_page())
        self._show_pane()
        return outer

    @staticmethod
    def _text_box(height: int | None = None) -> QTextEdit:
        box = QTextEdit()
        box.setReadOnly(True)
        box.setFont(fonts().ui(9))
        box.setStyleSheet(f"background: {D.list_bg}; border: none; padding: 2px 12px;")
        if height:
            box.setFixedHeight(height)
        return box

    def _build_info_page(self) -> QWidget:
        self.info_text = self._text_box()
        return self.info_text

    def _build_hist_page(self) -> QWidget:
        from .pick_detail import HistogramView
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 6)
        row = QHBoxLayout()
        row.setContentsMargins(12, 0, 12, 0)
        row.addWidget(Segmented([("stretched", ptr("gui.hist.stretched")), ("linear", ptr("gui.hist.linear"))],
                                self.hist_stretch))
        row.addStretch(1)
        row.addWidget(Segmented([("rgb", ptr("gui.hist.rgb")), ("lum", ptr("gui.hist.lum"))], self.hist_channels))
        v.addLayout(row)
        self.hist_view = HistogramView()
        v.addWidget(self.hist_view, 1)
        self.hist_stats = self._text_box(140)
        v.addWidget(self.hist_stats)
        return w

    def _build_field_page(self) -> QWidget:
        from .pick_detail import FieldView
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 6)
        row = QHBoxLayout()
        row.setContentsMargins(12, 0, 12, 0)
        row.addWidget(Segmented([("single", ptr("field.single")),
                                 ("average", ptr("field.average", n=FIELD_AVERAGE_FRAMES))], self.field_mode))
        row.addStretch(1)
        row.addWidget(Segmented([("grid", ptr("field.view.grid")), ("quad", ptr("field.view.quad"))],
                                self.field_view))
        v.addLayout(row)
        self.field_plot = FieldView()
        v.addWidget(self.field_plot, 1)
        self.field_text = self._text_box(250)
        v.addWidget(self.field_text)
        return w

    def _build_preview_page(self) -> QWidget:
        pane = QWidget()
        v = QVBoxLayout(pane)
        v.setContentsMargins(12, 2, 12, 10)
        v.setSpacing(4)
        self.preview_title = label("", D.label, 9, bold=True)
        self.preview_sky = label("", D.secondary, 8.5, wrap=True)
        self.preview_thumb = ClickLabel(self._move_closeup)
        self.preview_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_thumb.setMinimumHeight(260)
        self.preview_thumb.setCursor(Qt.CursorShape.CrossCursor)
        self.preview_thumb.setStyleSheet(f"color: {D.secondary}; border: none;")
        self.preview_caption = label("", D.secondary, 8.5)
        self.preview_closeup = QLabel()
        self.preview_closeup.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_closeup.setStyleSheet("border: none;")
        for w in (self.preview_title, self.preview_sky, self.preview_thumb, self.preview_caption,
                  self.preview_closeup):
            w.setStyleSheet(w.styleSheet() + "border: none;")
            v.addWidget(w)
        v.addStretch(1)
        self._clear_preview(ptr("gui.preview.hint"))
        return pane

    def _build_details(self) -> QWidget:
        self.details_text = QPlainTextEdit()
        self.details_text.setReadOnly(True)
        self.details_text.setFont(fonts().ui(9.5))
        return self.details_text

    def _build_inspector(self) -> Inspector:
        ins = Inspector()
        g = ins.add(self.group("result", ptr("gui.group.result"), ptr("gui.group.result.info")))
        self.metrics = {key: g.add(MetricRow(ptr(f"gui.metric.{key}")))
                        for key in ("frames", "kept", "rejected", "manual", "threshold", "ref_fwhm")}
        self.metrics["exposure"] = g.add(MetricRow(tr("pick.total_exposure")))
        self.exposure_detail = g.add(label("", D.secondary, 8.5, wrap=True))

        g = ins.add(self.group("threshold", ptr("gui.group.threshold"), ptr("gui.group.threshold.info")))
        g.add(Segmented([("auto", ptr("gui.method.auto")), ("min_score", ptr("gui.method.min_score")),
                         ("keep_best", ptr("gui.method.keep_best"))], self.method, stretch=True))
        points = lambda v: ptr("gui.value.points", v=v)  # noqa: E731
        self.sliders = {
            "auto": g.add(ParameterSlider(ptr("gui.slider.pass_line"), self.pass_line, 50, 100, points), 6),
            "min_score": g.add(ParameterSlider(ptr("gui.slider.min_score"), self.min_score, 0, 100, points)),
            "keep_best": g.add(ParameterSlider(ptr("gui.slider.keep_best"), self.keep_best, 10, 100,
                                               lambda v: f"{v:.0f}%")),
        }

        g = ins.add(self.group("weights", ptr("gui.group.weights"), ptr("gui.group.weights.info")))
        self.weight_badge = label("", D.accent, 8.5)
        self.reset_weights_btn = button(ptr("gui.btn.reset_weights"), on_click=self._reset_weights)
        g.add_row(self.weight_badge, QWidget(), self.reset_weights_btn, stretch_last=False)
        self.weight_sliders = {}
        for m, key in (("fwhm", "gui.col.fwhm"), ("eccentricity", "gui.col.ecc"), ("n_stars", "gui.col.stars"),
                       ("background", "gui.col.bkg"), ("snr", "gui.col.snr")):
            self.weight_sliders[m] = g.add(ParameterSlider(ptr(key), self.weights[m], 0, 100,
                                                           lambda _v, m=m: self._weight_share_text(m)))
        for var in self.weights.values():
            var.subscribe(lambda _v: self._update_weight_view(), g)

        g = ins.add(self.group("grouping", ptr("gui.group.grouping"), ptr("gui.group.grouping.info")))
        for key in ("filter", "exposure", "gain", "night", "folder"):
            g.add(ParameterToggle(ptr(f"gui.toggle.{key}"), self.grouping[key]))
        g.add(ParameterSlider(ptr("gui.slider.exposure_tolerance"), self.exposure_tol, 0, 30,
                              lambda v: ptr("gui.value.seconds", v=v)), 6)

        g = ins.add(self.group("measure", ptr("gui.group.measure"), ptr("gui.group.measure.info")))
        g.add(ParameterSlider(ptr("gui.slider.workers"), self.workers, 1, max(2, os.cpu_count() or 2),
                              lambda v: f"{v:.0f}"))
        g.add(ParameterToggle(ptr("gui.toggle.recursive"), self.recursive), 4)
        g.add(ParameterToggle(ptr("gui.toggle.watch"), self.watch))
        self.load_btn = button(ptr("gui.btn.load"), on_click=self._load_report)
        self.new_btn = button(ptr("gui.btn.measure_new"), tooltip=ptr("gui.btn.measure_new.help"),
                              on_click=self._measure_new)
        g.add_row(self.new_btn, self.load_btn)

        # 整理檔案（Pick 0.6）：混了多台相機、濾鏡、曝光的資料夾，依勾選的參數搬進子資料夾
        g = ins.add(self.group("organize", ptr("gui.group.organize"), ptr("gui.group.organize.info")))
        for k in ORGANIZE_KEYS:
            g.add(ParameterToggle(ptr(f"gui.organize.{k}"), self.organize_by[k]))
        self.organize_btn = button(ptr("gui.btn.organize"), on_click=self._organize)
        self.undo_organize_btn = button(ptr("gui.btn.undo_organize"), on_click=self._undo_organize)
        g.add_row(self.organize_btn, self.undo_organize_btn)

        g = ins.add(self.group("rejects", ptr("gui.group.rejects"), ptr("gui.group.rejects.info")))
        g.add(label(ptr("gui.reject_folder"), D.secondary, 8.5))
        self.reject_label = g.add(label("", D.label, 8.5, wrap=True))
        self.change_btn = button(ptr("gui.btn.change"), on_click=self._browse_reject)
        self.default_reject_btn = button(ptr("gui.btn.default_reject"), on_click=lambda: self._set_reject(None))
        self.restore_btn = button(ptr("gui.btn.restore"), on_click=self._restore)
        g.add_row(self.change_btn, self.default_reject_btn)
        g.add_row(self.restore_btn)
        return ins

    # ------------------------------------------------------------------ 外殼

    def doc_title(self) -> str:
        return self.folder.name if self.folder else ""

    def rail_text(self) -> str:
        if self.is_busy() and self.progress is not None:
            return tr("rail.busy", p=round(self.progress * 100))
        if self.selection is not None:
            return f"{self.selection.n_keep}/{len(self.selection.decisions)}"
        return ""

    def is_busy(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    def close_page(self) -> None:
        self.cancel.set()
        self._watch_timer.stop()
        self._flush_report()

    def ask_open(self) -> None:
        if self.is_busy():
            return
        start = str(self.folder) if self.folder and self.folder.is_dir() else ""
        path = QFileDialog.getExistingDirectory(self, ptr("gui.pick_folder"), start)
        if path:
            self.open_folder(Path(path))

    def handle_drop(self, paths: list[Path]) -> None:
        if self.is_busy():
            self.busy_hint()
        elif paths:
            self.open_folder(paths[0])

    # ------------------------------------------------------------------ 狀態

    def _reject_dir(self) -> Path | None:
        """自訂的淘汰片資料夾；沒自訂時，只開一層是 <資料夾>/rejected，包含子資料夾時是 None（各資料夾裡的 rejected）。
        照 APU Pick 0.9（Studio 0.2 包含子資料夾時也給 <資料夾>/rejected：跟 Pick 對不上，搬檔還會 ValueError）。"""
        if self.reject_dir_override is not None:
            return self.reject_dir_override
        if self.recursive.get():
            return None
        return self.folder / REJECT_DIR_NAME if self.folder else None

    def refresh(self) -> None:
        busy = self.is_busy()
        has_folder = self.folder is not None and self.folder.is_dir()
        self.open_btn.setEnabled(not busy)
        if busy:
            self.measure_btn.setText(ptr("gui.btn.stop"))
            self.measure_btn.setEnabled(True)
        else:
            self.measure_btn.setText(ptr("gui.btn.remeasure") if self.frames else ptr("gui.btn.measure"))
            self.measure_btn.setEnabled(has_folder)
        self.new_btn.setEnabled(not busy and has_folder and bool(self.frames))
        self.organize_btn.setEnabled(not busy and has_folder and bool(self.frames))
        self.undo_organize_btn.setEnabled(not busy and has_folder)
        self.move_btn.setEnabled(not busy and self.selection is not None)
        n_keep = self.selection.n_keep if self.selection is not None else 0
        self.send_btn.setEnabled(not busy and n_keep > 0)
        self.send_btn.setText(tr("btn.send_stack.n", n=n_keep) if n_keep else tr("btn.send_stack"))
        self.load_btn.setEnabled(not busy and has_folder and (self.folder / REPORT_NAME).is_file())
        self.restore_btn.setEnabled(not busy and has_folder)
        self.change_btn.setEnabled(not busy and has_folder)
        self.default_reject_btn.setEnabled(not busy and has_folder and self.reject_dir_override is not None)
        reject_dir, custom = self._reject_dir(), self.reject_dir_override
        if self.recursive.get():        # 照 Pick 0.9：自訂的照子資料夾結構放進去；沒自訂是各資料夾裡的 rejected
            self.reject_label.setText(f"{short_path(str(custom))}\n{ptr('gui.reject_mirror')}" if custom
                                      else ptr("gui.reject_each"))
        else:
            self.reject_label.setText(short_path(str(reject_dir)) if reject_dir else "—")
        # 講的是 Studio 的版面（按鈕在右上角），用自己的文字：Pick 的歡迎畫面會改版，0.10.0 就拿掉了其中一句
        hint = tr("pick.welcome.measuring") if busy else (tr("pick.welcome.ready") if has_folder
                                                          else tr("pick.welcome.hint"))
        self.hero.set_hint(hint + ("" if has_folder else "\n" + tr("drop.hint")))
        has = self.selection is not None
        self.content.setCurrentIndex(1 if has else 0)
        self.views_seg.setVisible(has)
        for key, slider in self.sliders.items():
            slider.setVisible(key == self.method.get())
        self._update_weight_view()
        self.has_result = has
        self.status_changed.emit()
        self.rail_changed.emit()
        if has:
            self._fill_metrics()
        else:
            for row in self.metrics.values():
                row.set("—")
            self.exposure_detail.setText("")

    def _weights_now(self) -> dict[str, float] | None:
        weights = {m: max(0.0, float(var.get())) for m, var in self.weights.items()}
        return weights if sum(weights.values()) > 0 else None

    def _weight_share_text(self, metric: str) -> str:
        weights = self._weights_now()
        return f"{weights[metric] / sum(weights.values()) * 100:.0f}%" if weights else "—"

    def _update_weight_view(self) -> None:
        if not hasattr(self, "weight_sliders"):
            return
        try:
            for slider in self.weight_sliders.values():
                slider.refresh()
            weights = self._weights_now()
            total = sum(weights.values()) if weights else 0
            recommended = weights is not None and all(abs(weights[m] / total - DEFAULT_WEIGHTS[m]) < 0.005
                                                      for m in METRICS)
            self.weight_badge.setText(ptr("gui.weights.recommended") if recommended else ptr("gui.weights.custom"))
            self.weight_badge.setStyleSheet(f"color: {D.accent if recommended else D.beta}; background: transparent;")
            self.reset_weights_btn.setEnabled(not recommended)
        except RuntimeError:
            pass

    def _reset_weights(self) -> None:
        for m, var in self.weights.items():
            var.set(DEFAULT_WEIGHTS[m] * 100)

    # ------------------------------------------------------------------ 資料夾

    def open_folder(self, folder: Path, recursive: bool | None = None) -> None:
        """開啟放 light frames 的資料夾（拖一張影像進來也行）。recursive=None 時自動判斷要不要包含子資料夾。"""
        if folder.is_file() and is_image(folder):
            folder = folder.parent
        if recursive is None:
            report = folder / REPORT_NAME
            recursive = folder.is_dir() and (report_subfolders(report, folder) or should_recurse(folder))
        self._flush_report()   # 上一個資料夾剛改的覆寫
        self._setting_folder = True
        try:
            self.recursive.set(bool(recursive))
        finally:
            self._setting_folder = False
        self.watch.set(False)  # 換資料夾就停止監看
        self.folder = folder
        self._keys.clear()
        # 自訂的淘汰片資料夾每個資料夾分開記住（照 Pick 0.9；存在 Pick 的設定，跟單獨的 APU Pick 共用）
        saved = ((pick_settings.load_settings().get("reject_dirs") or {}).get(str(folder.resolve()))
                 if folder.is_dir() else None)
        self.reject_dir_override = Path(saved) if saved else None
        self.frames, self.selection = [], None
        self.overrides = read_overrides(folder / REPORT_NAME) if folder.is_dir() else {}
        self._previews.clear()
        self._field_cache.clear()
        self._preview_key = None
        self._clear_preview(ptr("gui.preview.hint"))
        self._fill_table()
        self.details_text.setPlainText("")
        self.progress = None
        if not folder.is_dir():
            self.set_status(lambda: ptr("gui.status.no_folder", folder=folder))
        elif (folder / REPORT_NAME).is_file():
            self._load_report()
        else:
            files, home_of = collect_files(folder, self._reject_dir(), bool(recursive))
            n = len(files)
            k = len({Path(home_of.get(str(p), p)).resolve().parent for p in files})
            if recursive and n:
                self.set_status(lambda: ptr("gui.status.found_dirs", n=n, k=k))
            else:
                self.set_status(lambda: ptr("gui.status.found", n=n) if n else ptr("gui.status.no_fits"))
        self.refresh()
        self.title_changed.emit()

    def _recursive_changed(self) -> None:
        if self._setting_folder or self.folder is None:
            return
        if self.is_busy():
            self._setting_folder = True
            try:
                self.recursive.set(not self.recursive.get())
            finally:
                self._setting_folder = False
            return
        self.open_folder(self.folder, bool(self.recursive.get()))

    def _browse_reject(self) -> None:
        path = QFileDialog.getExistingDirectory(self, ptr("gui.pick_reject"), str(self.folder or ""))
        if path:
            self._set_reject(Path(path))

    def _set_reject(self, path: Path | None) -> None:
        """自訂淘汰片資料夾（None＝改回預設）。照 APU Pick 0.9 每個資料夾分開記住（Pick 設定的 reject_dirs，
        跟單獨的 APU Pick 共用），下次開同一個資料夾才找得到搬過去的片。"""
        self.reject_dir_override = path
        if self.folder is not None:
            saved = dict(pick_settings.load_settings().get("reject_dirs") or {})
            if path:
                saved[str(self.folder.resolve())] = str(path)
            else:
                saved.pop(str(self.folder.resolve()), None)
            pick_settings.save_settings(reject_dirs=saved)
        self.refresh()

    def _load_report(self) -> None:
        folder, reject_dir = self.folder, self._reject_dir()
        if folder is None:
            return
        try:
            frames = read_csv(folder / REPORT_NAME, folder)
            files, home_of = collect_files(folder, reject_dir, bool(self.recursive.get()))
        except Exception as exc:  # noqa: BLE001
            error(self, ptr("gui.err.load", error=exc))
            return
        # 照 Pick 0.7：路徑對不上的（檔案被搬動過）用檔名認回，手動覆寫也換到新位置
        kept, renamed = match_frames(frames, files, home_of, folder)
        n_new, n_renamed = len(files) - len(kept), len(renamed)
        if renamed:
            self.overrides = {renamed.get(k, k): v for k, v in self.overrides.items()}
        self.frames = kept
        self._apply()
        if renamed:
            self._save_report()
        self.set_status(lambda: ptr("gui.status.loaded", n=len(kept))
                        + (ptr("gui.status.loaded_renamed", n=n_renamed) if n_renamed else "")
                        + (ptr("gui.status.loaded_new", n=n_new) if n_new else ""))
        self.refresh()

    # ------------------------------------------------------------------ 量測

    def _measure_or_stop(self) -> None:
        if self.is_busy():
            self.cancel.set()
            self.watch.set(False)
            self.set_status(lambda: ptr("gui.status.stopping"))
        else:
            self._start_measure()

    def _start_measure(self) -> None:
        folder, reject_dir = self.folder, self._reject_dir()
        if folder is None or not folder.is_dir():
            warn(self, ptr("gui.warn.pick_folder"))
            return
        files, home_of = collect_files(folder, reject_dir, bool(self.recursive.get()))
        if not files:
            warn(self, ptr("gui.status.no_fits"))
            return
        n, k = len(files), len(home_of)
        self.set_status(lambda: ptr("gui.status.measuring", n=n,
                                    extra=ptr("gui.status.includes_rejected", n=k) if k else ""), 0.0)
        self._run_measure(files, home_of, "measured")

    def _measure_new(self) -> None:
        """只量還沒有結果的檔案（新拍的、上次按停止沒量完的），量完加進現有的結果、整批重算門檻（Pick 0.9）。"""
        folder, reject_dir = self.folder, self._reject_dir()
        if folder is None or not folder.is_dir() or self.is_busy():
            return
        files, home_of = collect_files(folder, reject_dir, bool(self.recursive.get()))
        known = {frame_key(f.file, folder) for f in self.frames}
        new = [p for p in files if frame_key(home_of.get(str(p), p), folder) not in known]
        if not new:
            info(self, ptr("gui.measure_new.nothing"))
            return
        n = len(new)
        self.set_status(lambda: ptr("gui.status.measuring", n=n, extra=""), 0.0)
        self._run_measure(new, home_of, "added")

    def _merge_frames(self, new: list[FrameMetrics]) -> None:
        """新量的加進現有的結果（同一張重量過就換掉）、重算門檻、存報表。"""
        keys = {frame_key(m.file, self.folder) for m in new}
        self.frames = [f for f in self.frames if frame_key(f.file, self.folder) not in keys] + list(new)
        self._apply()
        self._save_report()

    def _run_measure(self, files: list[Path], home_of: dict[str, str], kind: str) -> None:
        self.cancel.clear()
        self._started = time.monotonic()
        workers = max(1, int(self.workers.get()))
        post, cancel = self.bridge.post, self.cancel
        self._single_note = False

        def on_single(exc: OSError) -> None:
            # Pick 0.9.2：開不出子行程（防毒擋下…）改成一張一張量；記進 error.log，量完狀態列補一句
            errorlog.write("".join(traceback.format_exception(exc)))
            self._single_note = True

        def work() -> None:
            try:
                frames = measure_files(files, workers, cancel=cancel, home_of=home_of,
                                       progress=lambda i, n, m: post(("progress", i, n, m)), on_single=on_single)
                post((kind, frames))
            except Cancelled as stopped:
                # Pick 0.9：中止前量好的交回來（舊版沒有 partial）；重新量測整批時停止，量好的也留著
                post(("cancelled", list(getattr(stopped, "partial", None) or [])))
            except Exception:  # noqa: BLE001
                post(("error", traceback.format_exc()))

        self.progress = 0.0
        self.worker = run_thread(work, "pick-measure")
        self.refresh()

    def _toggle_watch(self) -> None:
        self._watch_sizes = {}
        if self.watch.get():
            n = len(self.frames)
            self.set_status(lambda: ptr("gui.status.watching", n=n))
            self._watch_timer.start()
            self._watch_tick()
        else:
            self._watch_timer.stop()
            if not self.is_busy():
                self.set_status(lambda: ptr("gui.status.watch_off"))

    def _watch_tick(self) -> None:
        """檢查一次資料夾。新檔案的大小要連續兩次一樣（相機軟體寫完了）才量測。"""
        folder, reject_dir = self.folder, self._reject_dir()
        if not self.watch.get() or self.is_busy() or folder is None or not folder.is_dir():
            return
        files, home_of = collect_files(folder, reject_dir, bool(self.recursive.get()))
        known = {frame_key(f.file, folder) for f in self.frames}
        sizes, ready = {}, []
        for p in files:
            if frame_key(home_of.get(str(p), p), folder) in known:
                continue
            try:
                size = p.stat().st_size
            except OSError:
                continue
            sizes[str(p)] = size
            if size > 0 and self._watch_sizes.get(str(p)) == size:
                ready.append(p)
        self._watch_sizes = sizes
        if ready:
            n = len(ready)
            self.set_status(lambda: ptr("gui.status.watch_measuring", n=n))
            self._run_measure(ready, home_of, "watched")

    @staticmethod
    def _progress_text(i: int, n: int, eta: float, name: str) -> str:
        if eta >= 90:
            left = ptr("gui.status.left_min", m=eta / 60)
        elif i < n:
            left = ptr("gui.status.left_sec", s=eta)
        else:
            left = ""
        return ptr("gui.status.progress", i=i, n=n, left=left, name=name)

    def _handle(self, event: tuple) -> None:
        kind = event[0]
        if kind == "preview":
            _, key, preview = event
            self._previews[key] = preview
            while len(self._previews) > 8:
                self._previews.popitem(last=False)
            if key == self._preview_key:
                self._show_preview()
            return
        if kind == "preview_error":
            if event[1] == self._preview_key:
                self._clear_preview(ptr("gui.preview.failed", error=event[2]))
            return
        if kind == "field":
            _, cache_key, result = event
            self._field_running.discard(cache_key)
            self._field_cache[cache_key] = result
            self._refresh_detail()
            return
        if kind == "progress":
            _, i, n, m = event
            eta = (time.monotonic() - self._started) / max(1, i) * (n - i)
            name = Path(m.file).name
            self.set_status(lambda: self._progress_text(i, n, eta, name), i / max(1, n))
            self.rail_changed.emit()
            return
        self.worker = None
        self.progress = None
        single = getattr(self, "_single_note", False)
        self._single_note = False
        note = (lambda: ptr("gui.status.single_process")) if single else (lambda: "")
        if kind == "watched":
            new = event[1]
            self._merge_frames(new)
            latest = max(new, key=lambda m: (m.date_obs or "", m.file))
            n, name, total = len(new), Path(latest.file).name, len(self.frames)
            self.set_status(lambda: ptr("gui.status.watch_added", n=n, name=name, total=total) + note())
        elif kind == "measured":
            self.frames = event[1]
            self._apply()
            self._save_report()
            took = (time.monotonic() - self._started) / 60
            n, errors = len(self.frames), sum(1 for f in self.frames if f.error)
            self.set_status(lambda: ptr("gui.status.done", n=n, m=took)
                            + (ptr("gui.status.done_errors", n=errors) if errors else "")
                            + ptr("gui.status.done_saved", report=REPORT_NAME) + note())
        elif kind == "added":
            self._merge_frames(event[1])
            n, total = len(event[1]), len(self.frames)
            self.set_status(lambda: ptr("gui.status.added", n=n, total=total) + note())
        elif kind == "cancelled":
            partial = event[1] if len(event) > 1 else []
            if partial:  # 已經量好的留著，之後按「量測新檔案」補完剩下的就好
                self._merge_frames(partial)
                n = len(partial)
                self.set_status(lambda: ptr("gui.status.cancelled_kept", n=n))
            else:
                self.set_status(lambda: ptr("gui.status.cancelled"))
        elif kind == "error":
            errorlog.write(f"挑片量測：\n{event[1]}")
            self.set_status(lambda: ptr("gui.status.failed"))
            error(self, ptr("gui.err.measure", error=event[1].strip().splitlines()[-1]), details=event[1])
        self.refresh()

    def _key(self, file: str) -> str:
        """這張片的代號（Pick 的 frame_key，要拆路徑，600 張每次 40 ms → 記起來）。"""
        got = self._keys.get(file)
        if got is None:
            got = self._keys[file] = frame_key(file, self.folder)
        return got

    def _flush_report(self) -> None:
        """剛按的 K／X／A 還沒寫進報表的話現在寫（換資料夾、關視窗、搬檔案之前）。"""
        if self._report_timer.isActive():
            self._save_report()

    def _save_report(self) -> None:
        self._report_timer.stop()
        if self.folder is not None and self.selection is not None:
            try:
                write_csv(self.selection.decisions, self.folder / REPORT_NAME, root=self.folder)
            except OSError as exc:
                warn(self, ptr("gui.warn.report_save", error=exc))

    # ------------------------------------------------------------------ 挑片

    def _schedule_apply(self) -> None:
        if hasattr(self, "sliders"):
            for key, slider in self.sliders.items():
                slider.setVisible(key == self.method.get())
        self._apply_timer.start()

    def _config(self) -> ScoreConfig | None:
        method = self.method.get()
        cfg = ScoreConfig(pass_pct=float(self.pass_line.get()) / 100)
        if method == "min_score":
            cfg.min_score = float(self.min_score.get())
        elif method == "keep_best":
            cfg.keep_best = float(self.keep_best.get()) / 100
        return cfg

    def _group_keys(self) -> tuple[str, ...]:
        return tuple(k for k in ("filter", "exposure", "gain", "night", "folder") if self.grouping[k].get())

    def _apply(self, overrides_only: bool = False) -> None:
        """重新判定、更新畫面。overrides_only：只有手動覆寫變了（K／X／A），清單只改有變的那幾列。"""
        if not self.frames:
            return
        weights = self._weights_now()
        if weights is None:
            self.set_status(lambda: ptr("gui.status.no_weights"))
            return
        cfg = self._config()
        total = sum(weights.values())
        cfg.weights = self._shares = {m: w / total for m, w in weights.items()}
        tolerance = max(0.0, float(self.exposure_tol.get()))
        if not overrides_only:
            pick_settings.save_settings(
                weights=weights, exposure_tolerance=tolerance, group_keys=list(self._group_keys()),
                threshold={"method": self.method.get(), "pass": float(self.pass_line.get()),
                           "min_score": float(self.min_score.get()), "keep_best": float(self.keep_best.get())})
        before = self.selection
        self.selection = sel = decide(self.frames, self._group_keys(), "score", cfg, exposure_tolerance=tolerance,
                                      overrides=self.overrides, root=self.folder)
        n, kept = len(sel.decisions), sel.n_keep
        th = sel.thresholds
        if len(th) == 1:
            extra = ptr("gui.summary.one_threshold", t=next(iter(th.values())))
        else:
            extra = ptr("gui.summary.groups", g=len(th)) if th else ""
        self.set_summary(lambda: ptr("gui.summary", n=n, keep=kept, reject=n - kept, extra=extra))
        self._fill_details()
        self._chart_stale = True
        self._refresh_chart()
        if not (overrides_only and self._update_rows(before)):
            self._fill_table()
        self.refresh()

    def _show_view(self, key: str) -> None:
        self.views.show_key(key)
        self._refresh_chart()

    def _fill_details(self) -> None:
        """「門檻細節」那一頁。"""
        sel = self.selection
        parts = [f"{tr_metric(m)} {self._shares[m] * 100:.0f}%" for m in METRICS]
        lines: list[str] = [ptr("summary.weights", parts=ptr("summary.part_sep").join(parts)), ""]
        for lab, size in sel.group_sizes.items():
            lines.append(ptr("summary.group_header", label=lab or ptr("group.all"), n=size))
            result = sel.results.get(lab)
            lines += score_summary_lines(result) if result else [ptr("summary.no_measurable")]
            lines.append("")
        self.details_text.setPlainText("\n".join(lines))

    def _refresh_chart(self) -> None:
        """趨勢圖看得到時才重畫（600 張 0.12 秒；在清單上連按 K／X 時不用畫）。"""
        if self._chart_stale and self.selection is not None and self.view.get() == "plot":
            self._chart_stale = False
            self.chart.set_data(self.selection.decisions, self.selection.thresholds)

    def _fill_metrics(self) -> None:
        sel = self.selection
        n, kept = len(sel.decisions), sel.n_keep
        self.metrics["frames"].set(str(n))
        self.metrics["kept"].set(str(kept))
        self.metrics["rejected"].set(str(n - kept), D.reject if n - kept else D.label)
        self.metrics["manual"].set(str(sum(1 for d in sel.decisions if d.override)))
        results = [r for r in sel.results.values() if r is not None]
        if len(results) == 1:
            self.metrics["threshold"].set(f"{results[0].threshold:.1f}")
            ref = results[0].reference.get("fwhm")
            self.metrics["ref_fwhm"].set(f"{ref:.2f} px" if ref is not None else "—")
        else:
            self.metrics["threshold"].set(ptr("gui.metric.per_group") if results else "—")
            self.metrics["ref_fwhm"].set(ptr("gui.metric.per_group") if results else "—")
        # 保留片的總曝光（0.6 規劃第 5 項）：每組一行
        per: dict[str, float] = {}
        for d in sel.decisions:
            if d.keep and d.metrics.exposure:
                per[d.group] = per.get(d.group, 0.0) + float(d.metrics.exposure)
        total = sum(per.values())
        self.metrics["exposure"].set(_hours(total) if total else "—")
        colon = str(T("：", ": "))
        self.exposure_detail.setText("\n".join(f"{g or ptr('group.all')}{colon}{_hours(s)}" for g, s in per.items())
                                     if len(per) > 1 else "")
        self.exposure_detail.setVisible(len(per) > 1)

    def _fill_table(self, selected: set[str] | None = None) -> None:
        """整個重填；選到的片（selected；沒給就是現在選到的）填完還是選著。"""
        if not hasattr(self, "table"):
            return
        if selected is None:
            selected = {it.data(Qt.ItemDataRole.UserRole) for it in self.table.selectedItems()}
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        self.table.setColumnHidden(1, not self.recursive.get())
        if self.selection is None:
            self.table.setSortingEnabled(True)
            return
        rows = sorted(self.selection.decisions, key=lambda d: (d.metrics.date_obs or "", d.metrics.file))
        if self.only_reject.get():
            rows = [d for d in rows if not d.keep]
        self.table.setRowCount(len(rows))
        for r, d in enumerate(rows):
            self._set_row(r, d)
        self.table.setSortingEnabled(True)
        if selected:
            for r in range(self.table.rowCount()):
                if self.table.item(r, 0).data(Qt.ItemDataRole.UserRole) in selected:
                    self.table.selectRow(r) if len(selected) == 1 else self.table.item(r, 0).setSelected(True)

    def _set_row(self, r: int, d: Decision) -> None:
        m = d.metrics
        key = self._key(m.file)
        sub = key.rpartition("/")[0]
        result = ptr("term.keep") if d.keep else ptr("term.reject")
        if d.override:
            result = f"✎ {result}"
        values = [
            (Path(m.file).name, Path(m.file).name.casefold()), (sub, sub), (result, (d.keep, result)),
            (_fmt(d.score, ".1f"), d.score), (_fmt(m.fwhm, ".2f"), m.fwhm), (_fmt(m.eccentricity, ".2f"),
                                                                               m.eccentricity),
            (str(m.n_stars), m.n_stars), (_fmt(m.background, ".0f"), m.background), (_fmt(m.snr, ".1f"), m.snr),
            (_fmt(m.altitude, ".0f"), m.altitude), (_fmt(m.moon_alt, ".0f"), m.moon_alt), (d.group, d.group),
            ("; ".join(str(x) for x in d.reasons), ""),
        ]
        color = None if d.keep else QColor(D.reject)
        for c, (text, sort_key) in enumerate(values):
            if isinstance(sort_key, float) and sort_key != sort_key:
                sort_key = None
            it = _Item(text, sort_key)
            it.setData(Qt.ItemDataRole.UserRole, key)
            it.setTextAlignment(COLUMNS[c][3] | Qt.AlignmentFlag.AlignVCenter)
            if color is not None:
                it.setForeground(color)
            self.table.setItem(r, c, it)

    def _update_rows(self, before: Selection | None) -> bool:
        """同一批片、只是判定變了：只換有變的那幾列（整個重填 600 張要 0.12 秒，連按會頓）。做不到時回傳 False。"""
        now = self.selection
        if before is None or [id(d.metrics) for d in before.decisions] != [id(d.metrics) for d in now.decisions]:
            return False
        changed = {self._key(b.metrics.file): b for a, b in zip(before.decisions, now.decisions) if a != b}
        rows = {self.table.item(r, 0).data(Qt.ItemDataRole.UserRole): r for r in range(self.table.rowCount())}
        only = self.only_reject.get()
        if any(k not in rows and not (only and d.keep) for k, d in changed.items()):
            return False                             # 有要加進清單的列
        picked = set(self._selected_keys())
        self.table.setSortingEnabled(False)          # 改到一半不要重排
        for k, d in changed.items():
            if k in rows:
                self._set_row(rows[k], d)
        for r in sorted((rows[k] for k, d in changed.items() if only and d.keep and k in rows), reverse=True):
            self.table.removeRow(r)
        self.table.setSortingEnabled(True)
        if len(picked) > 1:                          # 換掉的格子不會記得自己被選到：一次改很多張時選取留著
            for r in range(self.table.rowCount()):
                if self.table.item(r, 0).data(Qt.ItemDataRole.UserRole) in picked:
                    self.table.item(r, 0).setSelected(True)
        return True

    def _select_key(self, key: str | None) -> bool:
        for r in range(self.table.rowCount()):
            if self.table.item(r, 0).data(Qt.ItemDataRole.UserRole) == key:
                self.table.selectRow(r)
                return True
        return False

    def _selected_keys(self) -> list[str]:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self.table.item(r, 0).data(Qt.ItemDataRole.UserRole) for r in rows]

    def _row_menu(self, pos: QPoint) -> None:
        if not self._selected_keys():
            return
        menu = QMenu(self)
        for key, choice in (("gui.btn.force_keep", "keep"), ("gui.btn.force_reject", "reject"),
                            ("gui.btn.clear_override", None)):
            act = QAction(ptr(key), menu)
            act.triggered.connect(lambda _c=False, c=choice: self._set_override(c))
            menu.addAction(act)
        menu.exec(self.table.viewport().mapToGlobal(pos))

    def _set_override(self, choice: str | None) -> None:
        """把清單上選取的片強制保留／強制淘汰（choice=None 改回自動）；停手一下就存進報表。"""
        keys = self._selected_keys()
        if not keys or self.selection is None:
            return
        # 處理完要移到的下一張：先記住是誰。只看淘汰片時強制保留的那一列會消失、依結果排序時位置會變，
        # 更新後才數「下一列」會跳過一張（0.6.0 以前）
        row = max(i.row() for i in self.table.selectedIndexes())
        beside = [self.table.item(r, 0).data(Qt.ItemDataRole.UserRole) for r in (row + 1, row - 1)
                  if 0 <= r < self.table.rowCount()]
        for key in keys:
            if choice is None:
                self.overrides.pop(key, None)
            else:
                self.overrides[key] = choice
        last = row == self.table.rowCount() - 1
        self._apply(overrides_only=True)
        self._report_timer.start()
        if len(keys) > 1:
            self._refresh_detail()
        elif last:                                   # 已經是最後一張：留在原地，消失了才選前一張
            if not self._select_key(keys[0]) and beside:
                self._select_key(beside[0])
            self._refresh_detail()
        else:
            self._select_key(beside[0])

    def _chart_clicked(self, index: int) -> None:
        """趨勢圖點一下：跳到清單上的那一張（0.6 規劃第 6 項）。"""
        if self.chart is None or not (0 <= index < len(self.chart.ordered)):
            return
        key = self._key(self.chart.ordered[index].metrics.file)
        if self.only_reject.get() and self.chart.ordered[index].keep:
            self.only_reject.set(False)
        self.view.set("list")
        if self._select_key(key):
            self.table.scrollToItem(self.table.item(self.table.currentRow(), 0),
                                    QAbstractItemView.ScrollHint.PositionAtCenter)
            self.table.setFocus()

    # ------------------------------------------------------------------ 預覽

    def _current_path(self, key: str) -> Path | None:
        """這張片現在在哪：還在 light 資料夾，或已經被搬到淘汰片資料夾。"""
        if self.folder is None:
            return None
        home = self.folder / key
        if home.exists():
            return home
        moved = read_move_log(reject_dir_for(home.parent, self.folder, self._reject_dir(), bool(self.recursive.get())))
        target = moved.get(home.resolve())
        return target if target is not None and target.exists() else None

    def _load_preview(self) -> None:
        keys = self._selected_keys()
        if not keys:
            return
        key = keys[0]
        self._preview_key = key
        self.preview_title.setText(Path(key).name)
        self.preview_sky.setText(self._sky_text(key))
        self._refresh_detail()
        if key in self._previews:
            self._previews.move_to_end(key)
            self._show_preview()
            return
        path = self._current_path(key)
        if path is None:
            self._clear_preview(ptr("gui.preview.missing"))
            return
        self._clear_preview(ptr("gui.preview.loading"))
        post = self.bridge.post

        def work() -> None:
            try:
                post(("preview", key, make_preview(path)))
            except Exception as exc:  # noqa: BLE001
                post(("preview_error", key, str(exc)))

        run_thread(work, "pick-preview")

    def _sky_text(self, key: str) -> str:
        d = self._decision(key)
        m = d.metrics if d is not None else None
        if m is None or m.altitude is None:
            return ""
        illum = (m.moon_illum or 0) * 100
        if m.moon_alt is not None and m.moon_alt > 0:
            return ptr("gui.preview.sky_moon_up", alt=m.altitude, moon=m.moon_alt, illum=illum, sep=m.moon_sep or 0)
        return ptr("gui.preview.sky_moon_down", alt=m.altitude, illum=illum)

    def _clear_preview(self, text: str) -> None:
        self.preview_thumb.setPixmap(QPixmap())
        self.preview_thumb.setText(text)
        self.preview_closeup.setPixmap(QPixmap())
        self.preview_caption.setText("")

    def _show_preview(self) -> None:
        preview = self._previews.get(self._preview_key or "")
        if preview is None:
            return
        self._refresh_detail()          # 資訊、直方圖要用預覽讀到的檔頭與統計
        dpr = self.devicePixelRatioF()
        width = 400
        thumb = thumbnail(preview, int(width * dpr), int(280 * dpr))
        pm = pil_to_pixmap(thumb)
        pm.setDevicePixelRatio(dpr)
        self.preview_thumb.setText("")
        self.preview_thumb.setPixmap(pm)
        self._thumb_size = (thumb.width / dpr, thumb.height / dpr)
        cells = int(width / 2)
        cu = pil_to_pixmap(closeup(preview, *self._preview_center, cells, 2))
        self.preview_closeup.setPixmap(cu)
        self.preview_caption.setText(tr("pick.closeup"))    # Pick 0.10 的縮圖可以拖，這裡只能點

    # ------------------------------------------------------------------ 資訊、直方圖、像場

    def _show_pane(self) -> None:
        if hasattr(self, "panes"):
            self.panes.setCurrentIndex(PANES.index(self.pane.get()) if self.pane.get() in PANES else 0)
            self._refresh_detail()

    def _decision(self, key: str | None):
        if self.selection is None or not key:
            return None
        return next((d for d in self.selection.decisions if self._key(d.metrics.file) == key), None)

    def _refresh_detail(self) -> None:
        """更新看得到的那一頁（資訊、直方圖或像場）；預覽頁不用。"""
        if not hasattr(self, "panes"):
            return
        pane, key = self.pane.get(), self._preview_key
        if pane == "field":
            self._show_field(key)
            return
        if pane not in ("info", "hist"):
            return
        from .pick_detail import lines_html, pick_detail
        detail = pick_detail()
        preview = self._previews.get(key) if key else None
        if pane == "hist":
            self.hist_view.set_data(preview, self.hist_stretch.get() != "linear", self.hist_channels.get() == "lum")
            self.hist_stats.setHtml(lines_html(detail.histogram_stats(preview), mono=True))
            return
        d, sel = self._decision(key), self.selection
        if d is None or sel is None:
            self.info_text.setHtml(lines_html([(ptr("gui.preview.hint"), "dim")]))
            return
        weights = self._weights_now() or {}
        total = sum(weights.values()) or 1.0
        lines = detail.info_lines(d, sel.results.get(d.group), {m: w / total for m, w in weights.items()},
                                  [x for x in sel.decisions if x.group == d.group], preview, self._sky_text(key),
                                  sel.thresholds.get(d.group))
        self.info_text.setHtml(lines_html(lines))

    def _field_targets(self, key: str | None) -> tuple[str, list[str]] | None:
        """像場要量哪幾張：(快取代號, [片的代號…])。單張是選到的那張；平均是分數最高的幾張保留片。"""
        if self.field_mode.get() != "average":
            return (key, [key]) if key else None
        if self.selection is None:
            return None
        kept = sorted((d for d in self.selection.decisions if d.keep and d.score is not None),
                      key=lambda d: -d.score)[:FIELD_AVERAGE_FRAMES]
        keys = [self._key(d.metrics.file) for d in kept]
        return ("avg:" + "|".join(keys), keys) if keys else None

    def _show_field(self, key: str | None) -> None:
        """「像場」頁：量過就畫出來，還沒量就在背景量（單張幾秒，平均要多等一下）。"""
        from .pick_detail import lines_html, pick_detail
        targets = self._field_targets(key)
        result, message = None, ptr("gui.preview.hint")
        if targets is None and self.field_mode.get() == "average":
            message = ptr("field.no_frames")
        elif targets is not None:
            cache_key, keys = targets
            result = self._field_cache.get(cache_key)
            if isinstance(result, str):                    # 量測失敗的訊息
                result, message = None, result
            elif result is None:
                message = ptr("field.measuring")
                if cache_key not in self._field_running:
                    self._start_field(cache_key, keys)
        view = self.field_view.get()
        self.field_plot.set_data(result, message, view)
        self.field_text.setHtml(lines_html(pick_detail().field_lines(result, view)))

    def _start_field(self, cache_key: str, keys: list[str]) -> None:
        paths = [p for p in (self._current_path(k) for k in keys) if p is not None]
        if not paths:
            self._field_cache[cache_key] = ptr("gui.preview.missing")
            return
        self._field_running.add(cache_key)
        post, average = self.bridge.post, cache_key.startswith("avg:")

        def work() -> None:
            try:
                results = [analyze_frame(p) for p in paths]
                post(("field", cache_key, combine(results) if average or len(results) > 1 else results[0]))
            except Exception as exc:  # noqa: BLE001
                post(("field", cache_key, ptr("field.failed", error=exc)))

        run_thread(work, "pick-field")

    # ------------------------------------------------------------------ 整理檔案

    def _organize_keys(self) -> tuple[str, ...]:
        return tuple(k for k in ORGANIZE_KEYS if self.organize_by[k].get())

    def _moved_to_rejects(self, folder: Path) -> bool:
        """有淘汰片還在淘汰片資料夾裡：整理前後要先全部還原，不然搬移紀錄的原位置會對不上。"""
        return bool(collect_files(folder, self._reject_dir(), bool(self.recursive.get()))[1])

    def _organize(self) -> None:
        """依勾選的參數把影像搬進子資料夾（例如 ASI2600MC/Ha/300s/），報表、手動覆寫跟著換位置。"""
        folder = self.folder
        if folder is None or not self.frames or self.is_busy():
            return
        keys = self._organize_keys()
        if not keys:
            info(self, ptr("gui.organize.no_keys"))
            return
        if self._moved_to_rejects(folder):
            info(self, ptr("gui.organize.restore_first"))
            return
        plan = plan_organize(self.frames, folder, keys, max(0.0, float(self.exposure_tol.get())))
        if not plan:
            info(self, ptr("gui.organize.nothing"))
            return
        counts: dict[str, int] = {}
        for _, target in plan:
            sub = frame_key(target.parent, folder)
            counts[sub] = counts.get(sub, 0) + 1
        shown = sorted(counts.items())[:12]
        dirs = "\n".join([ptr("gui.move.dir_line", dir=sub, n=n) for sub, n in shown]
                         + ([ptr("gui.move.more_dirs", n=len(counts) - len(shown))] if len(counts) > len(shown) else []))
        if not ask_yes_no(self, ptr("gui.organize.confirm", n=len(plan), dirs=dirs)):
            return
        self.watch.set(False)
        try:
            done = organize(plan, folder)
        except Exception as exc:  # noqa: BLE001
            error(self, ptr("gui.organize.error", error=exc))
            self.open_folder(folder)            # 搬到一半：重開資料夾，報表用檔名認回已經搬走的
            return
        self._relocate_frames(dict(done))
        n, k = len(done), len(counts)
        self.set_status(lambda: ptr("gui.organize.done", n=n, k=k))

    def _undo_organize(self) -> None:
        folder = self.folder
        if folder is None or self.is_busy():
            return
        n = pending_undo(folder)
        if n == 0:
            info(self, ptr("gui.organize.undo_nothing"))
            return
        if self._moved_to_rejects(folder):
            info(self, ptr("gui.organize.restore_first"))
            return
        if not ask_yes_no(self, ptr("gui.organize.undo_confirm", n=n)):
            return
        self.watch.set(False)
        try:
            done = undo_organize(folder)
        except Exception as exc:  # noqa: BLE001
            error(self, ptr("gui.organize.error", error=exc))
            self.open_folder(folder)
            return
        self._relocate_frames(dict(done))
        restored = len(done)
        self.set_status(lambda: ptr("gui.organize.undo_done", n=restored))

    def _relocate_frames(self, moved: dict[Path, Path]) -> None:
        """檔案搬了位置（{原本的絕對路徑: 新位置}）：量測結果、手動覆寫換到新位置，存回報表；
        有影像在子資料夾裡就改成包含子資料夾。"""
        folder = self.folder
        if folder is None:
            return
        new_keys: dict[str, str] = {}
        for f in self.frames:
            new = moved.get(Path(f.file).resolve())
            if new is not None:
                old = frame_key(f.file, folder)
                f.file = str(new)
                new_keys[old] = frame_key(new, folder)
        self.overrides = {new_keys.get(k, k): v for k, v in self.overrides.items()}
        self._previews.clear()
        self._field_cache.clear()
        self._preview_key = None
        self._clear_preview(ptr("gui.preview.hint"))
        files, home_of = collect_files(folder, None, True)
        recursive = any("/" in frame_key(home_of.get(str(p), p), folder) for p in files)
        self._setting_folder = True
        try:
            self.recursive.set(recursive)
        finally:
            self._setting_folder = False
        if self.frames:
            self._apply()
            self._save_report()
        self.refresh()

    def _move_closeup(self, pos) -> None:
        if self._preview_key not in self._previews or not hasattr(self, "_thumb_size"):
            return
        w, h = self._thumb_size
        x = (pos.x() - (self.preview_thumb.width() - w) / 2) / w
        y = (pos.y() - (self.preview_thumb.height() - h) / 2) / h
        self._preview_center = (min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0))
        self._show_preview()

    # ------------------------------------------------------------------ 搬檔

    def _move(self) -> None:
        sel, reject_dir, folder = self.selection, self._reject_dir(), self.folder
        if sel is None or folder is None:
            return
        recursive = bool(self.recursive.get())
        out, back = move_files(sel.decisions, reject_dir, recursive, dry_run=True, folder=folder)
        if not out and not back:
            info(self, ptr("gui.move.nothing"))
            return
        lines = []
        if out and recursive:
            counts: dict[str, int] = {}
            for target in out:
                # 自訂資料夾：照子資料夾結構放，相對於它；預設：各資料夾裡的 rejected，往上一層（照 Pick 0.9）
                sub = frame_key(target.parent, reject_dir) if reject_dir else frame_key(target.parent.parent, folder)
                counts[sub] = counts.get(sub, 0) + 1
            shown = sorted(counts.items())[:12]
            head = (ptr("gui.move.out_mirror", n=len(out), dir=reject_dir) if reject_dir
                    else ptr("gui.move.out_each", n=len(out)))
            lines.append("\n".join([head]
                                   + [ptr("gui.move.dir_line", dir=s if s != "." else ptr("group.top_folder"), n=n)
                                      for s, n in shown]
                                   + ([ptr("gui.move.more_dirs", n=len(counts) - len(shown))]
                                      if len(counts) > len(shown) else [])))
        elif out:
            lines.append(ptr("gui.move.out", n=len(out), dir=reject_dir))
        if back:
            lines.append(ptr("gui.move.back", n=len(back)))
        if not ask_yes_no(self, "\n\n".join(lines) + "\n\n" + ptr("gui.move.confirm")):
            return
        try:
            out, back = move_files(sel.decisions, reject_dir, recursive, folder=folder)
            write_csv(sel.decisions, folder / REPORT_NAME, root=folder)
        except Exception as exc:  # noqa: BLE001
            error(self, ptr("gui.move.error", error=exc))
            return
        n_out, n_back = len(out), len(back)

        def text() -> str:
            parts = []
            if n_out:
                parts.append(ptr("gui.move.done_out", n=n_out))
            if n_back:
                parts.append(ptr("gui.move.done_back", n=n_back))
            where = ptr("gui.move.where_each") if reject_dir is None else ptr("gui.move.where", dir=reject_dir)
            return ptr("gui.move.sep").join(parts) + where

        self.set_status(text)

    def _restore(self) -> None:
        reject_dir, folder = self._reject_dir(), self.folder
        if folder is None:
            return
        recursive = bool(self.recursive.get())
        n = len(restore_files(folder, reject_dir, recursive, dry_run=True))
        if n == 0:
            info(self, ptr("gui.restore.nothing"))
            return
        question = (ptr("gui.restore.confirm_each", n=n) if reject_dir is None
                    else ptr("gui.restore.confirm", dir=reject_dir, n=n))
        if not ask_yes_no(self, question):
            return
        try:
            restored = len(restore_files(folder, reject_dir, recursive))
        except Exception as exc:  # noqa: BLE001
            error(self, ptr("gui.restore.error", error=exc))
            return
        self.set_status(lambda: ptr("gui.restore.done", n=restored))

    # ------------------------------------------------------------------ 交棒

    def kept_paths(self) -> list[Path]:
        """保留的片現在的位置（不用先搬檔；已經被搬走的會找到現在的位置）。"""
        if self.selection is None:
            return []
        out = []
        for d in self.selection.decisions:
            if not d.keep:
                continue
            path = self._current_path(self._key(d.metrics.file)) if self.folder else Path(d.metrics.file)
            if path is not None:
                out.append(path)
        return out

    def send_to_stack(self) -> None:
        paths = self.kept_paths()
        if not paths:
            info(self, tr("send.nothing"))
            return
        self.shell.send_to_stack(paths)


__all__ = ["PickPage", "np"]
