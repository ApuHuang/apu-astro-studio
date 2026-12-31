"""後製工作室左邊的圖層清單：來源在最上面，下面是一步一步的處理；可以新增、複製、上下移、停用、刪除。

0.3.0 改成圖層的樣子（設計稿 2026-11-25，清單維持由上往下：「雖然是圖層，其實是步驟」）：
- 每一列左邊是眼睛（停用＝隱藏這個圖層），右邊標這一層是「即時」「預覽」「烘焙」（presets.layer_kinds）；
  重算時正在算的那一列換成進度（「50%」）、後面的顯示「等待」
- 分組：線性底圖（去星以前）、無星圖、星點、兩者；組名一列有分支顏色的條
- 最下面一行：烘焙圖層幾個就緒、正在算哪一層

兩種顯示（0.2.0）：
- 完整（阿噗流程、自訂）：去星之後到合成星點之前的步驟依分支分組（無星圖／星點／兩者），組內縮排、左邊一條分支顏色的線；
  合成星點標成匯合點。不再靠小字標「無星」「星點」
- 簡易（標準）：摺疊成 4 個階段（線性處理／去星與拉伸／調色與細節／合成）；點階段看它的關鍵滑桿，按右邊的箭頭展開細步驟
清單頂端的按鈕選預設集（標準、阿噗流程、自訂）。
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QAction, QColor, QPainter
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMenu,
                               QPushButton, QVBoxLayout, QWidget)

from .. import icons
from ..i18n import bracket, listed
from ..studio import presets
from ..studio import tools as tools_mod
from ..studio.chain import Step
from ..studio.tools import T
from ..theme import D, fonts
from ..ui.var import Var
from ..ui.widgets import ElidedLabel, Switch, label

BRANCH_TEXT = {"starless": T("無星圖", "Starless"), "stars": T("星點", "Stars"),
               "both": T("無星圖＋星點", "Starless + stars"), "base": T("線性底圖", "Linear base")}
BRANCH_SUB = {"base": T("去星以前（拉伸前）", "Before star removal (linear)"),
              "starless": T("去星後的無星圖", "Starless image after star removal"),
              "stars": T("去星後的星點層", "Stars layer after star removal"),
              "both": T("兩層都作用", "Applies to both layers")}
BRANCH_COLOR = {"starless": "#5aa9ff", "stars": "#ffb347", "both": "#b58cff", "base": "#8a8a8a"}
# 圖層種類的標籤顏色（設計稿）：(底色, 字色)
KIND_STYLE = {presets.LIVE: ("#12352a", "#5fd3a0"), presets.PREVIEW: ("#3a2e12", "#f0c060"),
              presets.BAKED: ("#2c2c2c", "#b5b5b5")}
BUSY_STYLE = ("#1d3354", "#8fbaf5")
WAIT_STYLE = ("#242424", "#8a8a8a")
WAIT_TEXT = T("等待", "Waiting")


def _pill(text: str, style: tuple[str, str]) -> str:
    return (f"QLabel {{ background: {style[0]}; color: {style[1]}; border-radius: 9px; padding: 1px 8px; }}"
            if text else "QLabel { background: transparent; }")
GROUPS = [
    (T("拉伸前", "Linear"), ["geometry", "dualband", "gradient", "color_cal", "deconv", "star_split", "ai_denoise", "denoise",
                            "stretch"]),
    (T("拉伸後", "Stretched"), ["color_grade", "curves", "sharpen", "denoise", "star_merge"]),
]


class StepRow(QWidget):
    """一個圖層（一步）：眼睛（顯示／隱藏＝啟用／停用）、圖示、名稱與說明、右邊的種類標籤（重算時換成進度）。"""
    toggled = Signal(bool)

    def __init__(self, number: str, icon: str, title: str, sub: str, enabled: bool | None, warn: bool = False,
                 branch: str | None = None, indent: int = 0, kind: str | None = None):
        super().__init__()
        self.branch = branch
        self.kind = kind
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8 + indent, 4, 8, 4)
        lay.setSpacing(6)
        on = enabled is not False
        self.eye = None
        if enabled is not None:
            self.var = Var(bool(enabled))
            eye = QPushButton()
            eye.setFlat(True)
            eye.setFixedSize(24, 24)
            eye.setIconSize(QSize(16, 16))
            eye.setCursor(Qt.CursorShape.PointingHandCursor)
            eye.setStyleSheet("QPushButton { background: transparent; border: none; }")
            eye.clicked.connect(lambda: self.var.set(not self.var.get()))
            self.eye = eye
            self._eye_changed(bool(enabled), emit=False)
            self.var.subscribe(self._eye_changed, self)
            lay.addWidget(eye)
        else:
            sp = QLabel()
            sp.setFixedWidth(24)
            lay.addWidget(sp)
        n = label(number, D.tertiary, 7.5, mono=True)
        n.setFixedWidth(14)
        lay.addWidget(n)
        ic = QLabel()
        ic.setPixmap(icons.pixmap(icon, D.label if on else D.disabled, 18))
        ic.setStyleSheet("background: transparent;")
        lay.addWidget(ic)
        box = QVBoxLayout()
        box.setSpacing(0)
        box.addWidget(ElidedLabel(title, D.label if on else D.disabled, 9))
        if sub:
            box.addWidget(ElidedLabel(sub, D.beta if warn else D.secondary, 7.5))
        lay.addLayout(box, 1)
        self.badge = label("", D.secondary, 7.5)
        self.badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.badge.setFixedHeight(18)
        # 寬度固定成放得下最長的字，換字時不用重新排版，各列的標籤也對齊；其他的寬度都留給名稱
        fm = self.badge.fontMetrics()
        texts = [str(t) for t in presets.LAYER_KIND_TEXT.values()] + [str(WAIT_TEXT), "100%"]
        self.badge.setFixedWidth(max(fm.horizontalAdvance(t) for t in texts) + 18)
        self.badge.setVisible(kind is not None)            # 來源沒有種類，也不會重算
        lay.addWidget(self.badge)
        self.set_state(None)

    def _eye_changed(self, on: bool, emit: bool = True) -> None:
        self.eye.setIcon(icons.icon("eye" if on else "eye-off", D.label if on else D.tertiary, 16))
        self.eye.setToolTip(str(T("隱藏這個圖層（停用這一步）", "Hide this layer (disable the step)") if on
                                else T("顯示這個圖層（啟用這一步）", "Show this layer (enable the step)")))
        if emit:
            self.toggled.emit(on)

    def set_state(self, state: str | None, frac: float = 0.0) -> None:
        """右邊的標籤：None＝圖層種類；"busy"＝正在重算（進度）；"wait"＝等上面的算完。"""
        tip = ""
        if state == "busy":
            text, style, tip = f"{int(frac * 100)}%", BUSY_STYLE, str(T("重算中", "Updating"))
        elif state == "wait":
            text, style, tip = str(WAIT_TEXT), WAIT_STYLE, str(T("等上面的步驟算完", "Waiting for the steps above"))
        elif self.kind in KIND_STYLE:
            text, style = str(presets.LAYER_KIND_TEXT[self.kind]), KIND_STYLE[self.kind]
            tip = str(presets.LAYER_KIND_HELP[self.kind])
        else:
            text, style = "", WAIT_STYLE
        self.badge.setText(text)
        self.badge.setToolTip(tip)
        self.badge.setStyleSheet(_pill(text, style))

    def paintEvent(self, e) -> None:  # noqa: N802
        super().paintEvent(e)
        if self.branch in BRANCH_COLOR:   # 分支：左邊一條顏色的線
            p = QPainter(self)
            p.fillRect(4, 2, 3, self.height() - 4, QColor(BRANCH_COLOR[self.branch]))


class HeaderRow(QWidget):
    """群組的組名（不能選）：分支顏色的條、名稱、說明。"""

    def __init__(self, branch: str):
        super().__init__()
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setObjectName("LayerGroup")
        self.setStyleSheet("QWidget#LayerGroup { background: #262626; border-radius: 8px; }")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 2, 10, 2)
        lay.setSpacing(8)
        bar = QLabel()
        bar.setFixedSize(4, 18)
        bar.setStyleSheet(f"background: {BRANCH_COLOR[branch]}; border-radius: 2px;")
        lay.addWidget(bar)
        lay.addWidget(label(str(BRANCH_TEXT[branch]), D.label, 8.5, bold=True))
        sub = ElidedLabel(str(BRANCH_SUB[branch]), D.secondary, 7.5)
        sub.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(sub, 1)


class StageRow(QWidget):
    """簡易顯示的一個階段：名稱、裡面的步驟、展開箭頭。"""
    expand = Signal()

    def __init__(self, number: int, title: str, sub: str, expanded: bool, enabled: bool):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 6, 6, 6)
        lay.setSpacing(8)
        n = label(str(number), D.tertiary, 9, mono=True)
        n.setFixedWidth(16)
        lay.addWidget(n)
        box = QVBoxLayout()
        box.setSpacing(1)
        box.addWidget(label(title, D.label if enabled else D.disabled, 10, bold=True))
        if sub:
            s = label(sub, D.secondary, 7.5)
            s.setWordWrap(True)
            box.addWidget(s)
        lay.addLayout(box, 1)
        b = QPushButton()
        b.setIcon(icons.icon("down" if not expanded else "up", D.secondary, 14))
        b.setFixedSize(24, 24)
        b.setFlat(True)
        b.setToolTip(str(T("展開細步驟", "Show the detailed steps") if not expanded else T("收合", "Collapse")))
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.clicked.connect(self.expand.emit)
        self.expand_btn = b
        lay.addWidget(b)


class StepPanel(QFrame):
    selected = Signal(int)            # -1＝來源
    stage_selected = Signal(int)      # 簡易顯示：點了第幾個階段
    structure_changed = Signal()      # 新增、刪除、移動、停用
    expanded_changed = Signal(object)  # 簡易顯示展開的階段（set[int]）：頁面那份要跟著改，不然下次重建清單又摺回去
    preset_action = Signal(str)       # "choose:<預設集>"、"save"、"delete:<名稱>"

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("StepPanel")
        self.setMinimumWidth(250)           # 寬度由 side_splitter 管（可以拖曳）
        self.setStyleSheet(f"QFrame#StepPanel {{ background: {D.chrome}; border-right: 1px solid {D.separator}; }}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 10, 8, 8)
        lay.setSpacing(6)
        head = QHBoxLayout()
        head.addWidget(label(str(T("圖層", "Layers")), D.label, 9.5, bold=True), 1)
        self.preset_btn = QPushButton(str(presets.title_of(presets.STANDARD)))
        self.preset_btn.setToolTip(str(T("預設集：標準（簡單快速，4 個階段、關鍵滑桿；開新影像都從這裡開始）、"
                                         "阿噗流程（完整：反摺積、AI 降噪、降噪、銳化，比較慢），或自己存的",
                                         "Preset: Standard (quick and simple, 4 stages, key sliders; every new image "
                                         "starts here), APU workflow (full: deconvolution, AI and regular noise "
                                         "reduction, sharpening; slower), or your own")))
        self.preset_menu = QMenu(self.preset_btn)
        self.preset_btn.setMenu(self.preset_menu)
        head.addWidget(self.preset_btn)
        lay.addLayout(head)
        legend = QHBoxLayout()
        legend.setContentsMargins(2, 0, 2, 0)
        legend.setSpacing(10)
        for kind in (presets.LIVE, presets.PREVIEW, presets.BAKED):
            dot = QLabel()
            dot.setFixedSize(8, 8)
            radius = 2 if kind == presets.BAKED else 4
            dot.setStyleSheet(f"background: {KIND_STYLE[kind][1]}; border-radius: {radius}px;")
            item = QHBoxLayout()
            item.setSpacing(4)
            item.addWidget(dot)
            text = label(str(presets.LAYER_KIND_TEXT[kind]), D.secondary, 7.5)
            text.setToolTip(str(presets.LAYER_KIND_HELP[kind]))
            item.addWidget(text)
            legend.addLayout(item)
        legend.addStretch(1)
        lay.addLayout(legend)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list.setStyleSheet(
            f"QListWidget {{ background: transparent; border: none; outline: none; }}"
            f"QListWidget::item {{ border-radius: 8px; margin: 1px 0; }}"
            f"QListWidget::item:selected {{ background: {D.selected_step}; }}"
            f"QListWidget::item:hover:!selected {{ background: #1c1c1e; }}")
        self.list.currentRowChanged.connect(self._row_changed)
        lay.addWidget(self.list, 1)
        bar = QHBoxLayout()
        bar.setSpacing(4)
        self.add_btn = self._tool_button("plus", T("新增步驟", "Add step"))
        self.add_menu = QMenu(self.add_btn)
        self.add_btn.clicked.connect(lambda: self.add_menu.exec(self.add_btn.mapToGlobal(self.add_btn.rect().bottomLeft())))
        self.dup_btn = self._tool_button("copy", T("複製這一步", "Duplicate step"))
        self.up_btn = self._tool_button("up", T("往上移", "Move up"))
        self.down_btn = self._tool_button("down", T("往下移", "Move down"))
        self.del_btn = self._tool_button("trash", T("刪除這一步", "Delete step"))
        for b in (self.add_btn, self.dup_btn, self.up_btn, self.down_btn, self.del_btn):
            bar.addWidget(b)
        bar.addStretch(1)
        lay.addLayout(bar)
        self.status = label("", D.secondary, 7.5)
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.rows: dict[int, StepRow] = {}
        self.ready: set[int] = set()
        self.running: tuple[int, float] | None = None
        self._kinds: list[str] = []
        self.steps: list[Step] = []
        self.source_title = ""
        self.source_sub = ""
        self.warn: set[int] = set()
        self.view = presets.VIEW_FULL
        self.expanded: set[int] = set()
        self.stage: int | None = None

    def _tool_button(self, icon: str, tip: T) -> QPushButton:
        b = QPushButton()
        b.setIcon(icons.icon(icon, D.label, 16))
        b.setIconSize(QSize(16, 16))
        b.setFixedSize(34, 28)
        b.setToolTip(str(tip))
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        return b

    def build_add_menu(self, on_add) -> None:
        self.add_menu.clear()
        for title, kinds in GROUPS:
            sec = self.add_menu.addSection(str(title))
            sec.setEnabled(False)
            for kind in kinds:
                tool = tools_mod.get(kind)
                act = QAction(icons.icon(tool.icon, D.label, 16), str(tool.title), self.add_menu)
                act.triggered.connect(lambda _c=False, k=kind: on_add(k))
                self.add_menu.addAction(act)

    def set_presets(self, current: str | None, custom: list[str]) -> None:
        """預設集選單：內建的、自訂的、存目前的流程、刪除自訂的。"""
        self.preset_btn.setText(presets.title_of(current) if current else str(T("自訂", "Custom")))
        m = self.preset_menu
        m.clear()
        for key, title in presets.BUILTIN.items():
            act = m.addAction(str(title))
            act.setCheckable(True)
            act.setChecked(current == key)
            act.triggered.connect(lambda _c=False, k=key: self.preset_action.emit("choose:" + k))
        if custom:
            m.addSeparator()
            for name in custom:
                act = m.addAction(name)
                act.setCheckable(True)
                act.setChecked(current == presets.CUSTOM + name)
                act.triggered.connect(lambda _c=False, k=name: self.preset_action.emit("choose:" + presets.CUSTOM + k))
        m.addSeparator()
        m.addAction(str(T("把目前的流程存成預設集…", "Save current steps as a preset…")),
                    lambda: self.preset_action.emit("save"))
        if custom:
            sub = m.addMenu(str(T("刪除自訂預設集", "Delete a custom preset")))
            for name in custom:
                sub.addAction(name, lambda k=name: self.preset_action.emit("delete:" + k))

    # ------------------------------------------------------------------ 列

    def set_steps(self, steps: list[Step], source_title: str, source_sub: str, select: int,
                  warn: set[int] | None = None, view: str | None = None, stage: int | None = None,
                  expanded: set[int] | None = None) -> None:
        self.steps = steps
        self.source_title, self.source_sub = source_title, source_sub
        self.warn = warn or set()
        if view is not None:
            self.view = view
        if expanded is not None:
            self.expanded = set(expanded)
        self.stage = stage
        self.list.blockSignals(True)
        self.list.clear()
        self.rows = {}
        self._kinds = presets.layer_kinds(steps)
        self._add_row(StepRow("", "source", source_title or str(T("尚未開啟影像", "No image")), source_sub, None),
                      ("source", -1))
        if self.view == presets.VIEW_SIMPLE:
            self._fill_simple()
        else:
            self._fill_full()
        self.list.setCurrentRow(self._row_of(("stage", stage) if stage is not None else ("step", select)))
        self.list.blockSignals(False)
        self._update_buttons()
        self._show_progress()

    # ------------------------------------------------------------------ 重算狀態

    def set_ready(self, ready: set[int]) -> None:
        """哪幾步用目前的參數算好了（快速預覽）。"""
        self.ready = set(ready)
        self._show_progress()

    def set_running(self, index: int | None, frac: float = 0.0) -> None:
        """正在重算第 index 步（frac＝這一步的進度）；None＝沒在算。"""
        self.running = None if index is None else (index, frac)
        self._show_progress()

    def _show_progress(self) -> None:
        run = self.running
        for i, row in self.rows.items():
            if run is not None and i == run[0]:
                row.set_state("busy", run[1])
            elif run is not None and i > run[0] and self.steps[i].enabled and i not in self.ready:
                row.set_state("wait")
            else:
                row.set_state(None)
        if not self.steps:
            self.status.setText("")
            return
        baked = [i for i, k in enumerate(self._kinds) if k == presets.BAKED and self.steps[i].enabled]
        n = sum(i in self.ready for i in baked)
        text = str(T(f"烘焙圖層 {n}／{len(baked)} 就緒", f"Baked layers {n}/{len(baked)} ready"))
        if run is not None and 0 <= run[0] < len(self.steps):
            s = self.steps[run[0]]
            text += " · " + str(T("重算中：", "Updating: ")) + (s.label or str(tools_mod.get(s.kind).title))
        self.status.setText(text)

    def _step_row(self, i: int, branch: str | None, indent: int, merge: bool = False) -> StepRow:
        s = self.steps[i]
        tool = tools_mod.get(s.kind)
        title = s.label or str(tool.title)
        parts = []
        if merge:
            parts.append(str(T("匯合點：無星圖＋星點", "Merge point: starless + stars")))
        if branch is None and s.layer == "stars":            # 去星關著：這一步沒有作用（清單上也標成提醒），只說這件事
            parts.append(str(T("沒有星點層", "Inactive")))
        elif s.kind == "stretch":
            parts.append(str({"auto": T("自動", "Auto"), "ghs": T("GHS", "GHS"), "arcsinh": T("保色", "Colour-preserving"),
                              "stf": T("STF", "STF")}.get(s.params.get("method", "auto"))))
        if s.mask.get("mode", "all") != "all":
            parts.append(str(T("有遮罩", "Masked")))
        number = presets.display_numbers(self.steps)[i]      # 照畫面順序編號（分支分組後也連續）
        kinds = self._kinds if len(self._kinds) == len(self.steps) else presets.layer_kinds(self.steps)
        row = StepRow(str(number), tool.icon, title, " · ".join(parts), s.enabled, i in self.warn, branch, indent,
                      kinds[i])
        row.toggled.connect(lambda on, k=i: self._toggle(k, on))
        self.rows[i] = row
        return row

    def _fill_full(self) -> None:
        br = presets.branch_of(self.steps)
        end = presets.base_end(self.steps)
        if end > 0:
            self._add_row(HeaderRow("base"), ("header", "base"), 32, selectable=False)
        for row in presets.display_order(self.steps):
            if row[0] == "header":
                self._add_row(HeaderRow(row[1]), ("header", row[1]), 32, selectable=False)
            else:
                i, branch = row[1], row[2]
                base = branch is None and i < end
                self._add_row(self._step_row(i, "base" if base else branch, 10 if branch or base else 0,
                                             br[i] == "merge"), ("step", i))

    def _fill_simple(self) -> None:
        stages = presets.stage_of(self.steps)
        for k, title in enumerate(presets.STAGES):
            members = [i for i, s in enumerate(stages) if s == k]
            if not members:
                continue
            br = presets.branch_of(self.steps)
            short = {"starless": T("無星圖", "starless"), "stars": T("星點", "stars")}
            names = listed((self.steps[i].label or str(tools_mod.get(self.steps[i].kind).title)) +
                           (bracket(str(short[br[i]])) if br[i] in short else "")
                           for i in members if self.steps[i].enabled)
            on = any(self.steps[i].enabled for i in members)
            row = StageRow(k + 1, str(title), names or str(T("（都關著）", "(all off)")), k in self.expanded, on)
            row.expand.connect(lambda k=k: self._toggle_expand(k))
            self._add_row(row, ("stage", k), 72)
            if k in self.expanded:
                br = presets.branch_of(self.steps)
                for i in members:
                    b = br[i] if br[i] in BRANCH_COLOR else None
                    self._add_row(self._step_row(i, b, 18, br[i] == "merge"), ("step", i))

    def _add_row(self, row: QWidget, data: tuple, height: int = 44, selectable: bool = True) -> None:
        it = QListWidgetItem()
        it.setSizeHint(QSize(220, height))
        it.setData(Qt.ItemDataRole.UserRole, data)
        if not selectable:
            it.setFlags(Qt.ItemFlag.NoItemFlags)
        self.list.addItem(it)
        self.list.setItemWidget(it, row)

    def _row_of(self, data: tuple) -> int:
        for r in range(self.list.count()):
            if self.list.item(r).data(Qt.ItemDataRole.UserRole) == data:
                return r
        if data[0] == "step" and self.view == presets.VIEW_SIMPLE and 0 <= data[1] < len(self.steps):
            return self._row_of(("stage", presets.stage_of(self.steps)[data[1]]))
        return 0

    def _row_changed(self, r: int) -> None:
        if r < 0:
            return
        kind, value = self.list.item(r).data(Qt.ItemDataRole.UserRole)
        if kind == "stage":
            self.stage = value
            self.stage_selected.emit(value)
        elif kind in ("step", "source"):
            self.stage = None
            self.selected.emit(value)
        self._update_buttons()

    def _toggle_expand(self, k: int) -> None:
        self.expanded ^= {k}
        self.expanded_changed.emit(set(self.expanded))
        sel = self.current()
        self.set_steps(self.steps, self.source_title, self.source_sub, sel, self.warn, stage=self.stage)

    def current(self) -> int:
        it = self.list.currentItem()
        if it is None:
            return -1
        kind, value = it.data(Qt.ItemDataRole.UserRole)
        return value if kind in ("step", "source") else -1

    def _toggle(self, index: int, on: bool) -> None:
        if 0 <= index < len(self.steps):
            self.steps[index].enabled = on
            self.structure_changed.emit()

    def _update_buttons(self) -> None:
        i = self.current()
        has = 0 <= i < len(self.steps)
        self.dup_btn.setEnabled(has)
        self.del_btn.setEnabled(has)
        self.up_btn.setEnabled(has and presets.neighbour_in_branch(self.steps, i, -1) is not None)
        self.down_btn.setEnabled(has and presets.neighbour_in_branch(self.steps, i, 1) is not None)

    def select(self, index: int) -> None:
        self.list.setCurrentRow(self._row_of(("step", index)))
        self._update_buttons()

    def select_stage(self, stage: int) -> None:
        self.list.setCurrentRow(self._row_of(("stage", stage)))
        self._update_buttons()


__all__ = ["StepPanel", "QColor", "fonts"]
