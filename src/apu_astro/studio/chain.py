"""步驟鏈：來源 → 一串步驟（可以停用、調順序、回頭改任何一步）。

- 每一步記住輸入、參數與結果。改了第 k 步，只重算 k 之後；前面的結果沿用
- 解析度：inter（互動層：快速層再縮小 INTER_FACTOR 倍，拖滑桿時）、quick（縮小，放手時）、full（完整，停手後背景算）、
  region（預覽區：只算框起來的那一塊，完整解析度）
- 整張統計（背景模型、白平衡、天空、拉伸參數、遮罩與顯示的自動拉伸）：依「這一步、這個輸入」量一次就固定
  （_stats 的 "full"／"quick"，freeze_stats）。預覽先用快速層量的（互動層、預覽區從快速層同一步的輸入量，ctx.ref）；
  完整解析度（出圖）先讀已經量好的（完整的、再來預覽的），沒有才自己量，量到的回灌給預覽 → 出圖跟預覽一致，
  完整解析度算完畫面不會跳色（2026-11-26 起；以前完整解析度一律自己量、跟 0.1.x 逐位元相同）。拖滑桿時統計不用重量
- 自動裁邊：輸入是來源時在完整解析度上量，各解析度裁到同一個範圍（以前縮小的圖上量會差幾個像素、多含一條疊圖邊緣，
  NGC1499 預覽跟出圖差 17.6 階）
- 去星：完整解析度算過後，結果縮小存起來（_split_full），去星和上游的參數都沒變（輸入鍵一樣）時快速層、互動層直接沿用；
  沿用時快速層、互動層的快取鍵加上記號，下游自動重算
- 快速去星（_split_ref）：快速層、互動層真的去星過一次後，記下那次的輸入、兩層與洞；之後只改上游（去星本身、裁切旋轉
  都沒變）時，用上次的洞把輸入的變化分到兩層（stars.transfer_split，0.1 秒，成品差 0.03 階以內），不用重新去星（5 秒）。
  完整解析度一律真的去星，算完後預覽換成它的結果（_split_full），也拿它當下一次快速去星的基準
- 去星把一層分成 starless／stars 兩層，後面的步驟各自選要作用在哪一層，合成星點再合回一層
- 分支各算各的：去星之後只作用在一層的步驟，鍵只看那一層的歷史（_key_info）；結果另外存一份單層快取（_layer_cache），
  改了星點分支，無星圖的步驟直接拿上次的那一層（反過來也一樣），不用重算。停用的步驟不算進鍵
- 完整解析度的結果很大（2000 萬像素彩色一層約 240 MB），超過記憶體上限就丟掉最久沒用的，要用時從最近的結果重算

引擎不 import Qt；介面在背景執行緒呼叫 evaluate()。
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

import numpy as np
from apu_processing import api as papi

from ..settings import write_atomic
from . import backend, io, masks, ops, wcs
from . import compose as mix
from .tools import Cancelled, Ctx, State, get
from .tools import geometry as tgeometry

QUICK_LONG_SIDE = 1800
INTER_FACTOR = 2          # 互動層＝快速層再縮小幾倍（整數，面積平均）
INTER_MIN_QUICK = 800     # 快速層長邊不到這麼大就不用互動層（小圖快速層本來就快；縮太小降噪等工具會出錯）
REGION_PAD = 128          # 預覽區四周多算的寬度（反摺積、降噪、補星點在邊緣要有鄰近的像素）
REGION_MAX = 2600         # 預覽區最大邊長
MAX_STATS = 256           # 整張統計最多留幾份（步驟 × 輸入 × 解析度），用得最久以前的先丟
SMALL = ("quick", "inter")   # 縮小的解析度：佔得少、拖滑桿一直要用，記憶體不夠也不丟
UI_ONLY = {"view", "brush"}


@dataclass
class Step:
    kind: str
    params: dict
    enabled: bool = True
    layer: str = "auto"
    mask: dict = field(default_factory=masks.default_mask)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    label: str = ""                 # 使用者自訂的名稱（例如「第二次降噪」）

    def to_dict(self) -> dict:
        return {"kind": self.kind, "params": self.params, "enabled": self.enabled, "layer": self.layer,
                "mask": self.mask, "id": self.id, "label": self.label}

    @classmethod
    def from_dict(cls, d: dict) -> Step:
        tool = get(d["kind"])
        params = {**tool.defaults(), **(d.get("params") or {})}
        return cls(d["kind"], params, bool(d.get("enabled", True)), d.get("layer", "auto"),
                   {**masks.default_mask(), **(d.get("mask") or {})}, d.get("id") or uuid.uuid4().hex[:8],
                   d.get("label", ""))

    def key_part(self) -> str:
        # 只影響介面的參數（檢視切換、筆刷大小）不算：改了不用重算
        params = {k: v for k, v in self.params.items() if k not in UI_ONLY}
        mask = self.mask if self.mask.get("mode", "all") != "all" or self.mask.get("invert") else {}
        return json.dumps([self.kind, params, self.enabled, self.layer, mask], sort_keys=True, default=str)


def new_step(kind: str, layer: str = "auto", **params) -> Step:
    tool = get(kind)
    return Step(kind, {**tool.defaults(), **params}, layer=layer)


def default_steps(color: bool, narrowband: str | None = None) -> list[Step]:
    """使用者的流程：去光梯度 → 校色 → 反摺積 →（AI 降噪）→ 去星 → 降噪 → 分開拉伸 → 調色 → 銳化 → 再降噪 → 合成星點。
    2026-10-19 使用者試過幾種之後，覺得 10/18 最早放 AI 的這版效果最好，改回來（中間試過：不拔星、合併拉伸、拉伸後的
    步驟先關著、AI 去斑與色彩降噪；那些工具／選項都還在，只是預設不用）。
    AI 降噪在有模型時才放：反摺積之後（反摺積要原本的噪聲判斷哪裡該做）、去星之前（去星在乾淨的影像上找星比較準）。
    放了 AI 之後拉伸深淺、去星的範圍都不變（降噪的影響會被抵銷，見 tools/__init__.py 的 DENOISE_SIGMA_FACTOR）。"""
    from .tools import ai as tai
    steps = [new_step("geometry", auto_edges=True), new_step("gradient")]
    if color:
        cal = new_step("color_cal")
        cal.enabled = narrowband is None
        steps.append(cal)
    steps.append(new_step("deconv"))
    if tai.available():
        steps.append(new_step("ai_denoise"))
    steps += [
        new_step("star_split"),
        new_step("denoise", "starless", amount=0.5),
        new_step("stretch", "starless", method="auto"),
        new_step("stretch", "stars", method="arcsinh"),
    ]
    if color:
        palette = {"SHO": "sho_gold", "HOO": "hoo"}.get(narrowband or "", "none")
        steps.append(new_step("color_grade", "starless", palette=palette, vibrance=0.2))
    steps += [
        new_step("sharpen", "starless"),
        new_step("denoise", "starless", amount=0.3, luminance=0.8, chroma=1.2),
        new_step("star_merge", saturation=0.8 if narrowband else 1.2, demagenta=0.8 if narrowband else 0.0),
    ]
    return steps



def standard_steps(color: bool, narrowband: str | None = None) -> list[Step]:
    """標準（0.3.0 起，2026-11-28 使用者選的）：裁切 → 去光梯度 → 校色 → 去星 → 分開拉伸 → 調色 → 合成星點。
    不做反摺積、AI 降噪、降噪、銳化（要的話用阿噗流程或自己加）。NGC1499 快速預覽：開檔第一次 15.9 秒（阿噗流程 21 秒），
    之後改去光梯度 2.8、校色 1.6、拉伸 0.8 秒（阿噗流程 9.0、7.8、2.8 秒）。"""
    steps = [new_step("geometry", auto_edges=True), new_step("gradient")]
    if color:
        cal = new_step("color_cal")
        cal.enabled = narrowband is None
        steps.append(cal)
    steps += [
        new_step("star_split"),
        new_step("stretch", "starless", method="auto"),
        new_step("stretch", "stars", method="arcsinh"),
    ]
    if color:
        palette = {"SHO": "sho_gold", "HOO": "hoo"}.get(narrowband or "", "none")
        steps.append(new_step("color_grade", "starless", palette=palette, vibrance=0.2))
    steps.append(new_step("star_merge", saturation=0.8 if narrowband else 1.2, demagenta=0.8 if narrowband else 0.0))
    return steps


def apu_steps(color: bool, narrowband: str | None = None) -> list[Step]:
    """阿噗流程（2026-11-26 使用者定的）：AI 降噪移到去星之後、只做無星圖，拿掉無星圖的第一次降噪（0.5）。
    星點層不經過 AI，去星在原本的影像上找星。沒有 AI 模型時跟標準一樣（保留那次降噪）。
    其他步驟、參數與標準（default_steps）相同。"""
    from .tools import ai as tai
    steps = default_steps(color, narrowband)
    if not tai.available():
        return steps
    steps = [s for s in steps if s.kind != "ai_denoise"]
    split = next(i for i, s in enumerate(steps) if s.kind == "star_split")
    first = steps[split + 1]
    if first.kind == "denoise" and first.layer == "starless":
        del steps[split + 1]
    steps.insert(split + 1, new_step("ai_denoise", "starless"))
    return steps


# ---------------------------------------------------------------------- 來源


@dataclass
class Source:
    paths: list[Path]
    coverages: list[Path | None] = field(default_factory=list)
    compose: dict | None = None          # 多張單色：{"preset": "SHO", "channels": [[角色, 第幾張, 強度, [r, g, b]], …]}（studio/compose.py）
    image: np.ndarray | None = None      # (C, H, W) 完整尺寸、線性
    header: object = None
    filters: list[str] = field(default_factory=list)
    composer: object = None
    coverage_mask: np.ndarray | None = None
    channel_shift: dict = field(default_factory=dict)   # 三色對齊：各色版最大位移（px）
    psf_stars: tuple | None = None       # 開檔時挑好的星 (y, x, 半徑)：反摺積量星點形狀時直接用
    filter_guess: object = None          # locus.FilterGuess：開檔後在背景從色軌方向猜的濾鏡（只用來提示）
    averaged: list[int] = field(default_factory=list)   # 多張一起開時，第幾張是彩色的（已經平均成單色再合成）

    @property
    def color(self) -> bool:
        return self.image is not None and self.image.shape[0] >= 3

    @property
    def narrowband(self) -> str | None:
        return mix.narrowband(self.compose)

    def title(self) -> str:
        if self.compose:
            return f"{mix.label(self.compose)} · " + " + ".join(p.stem for p in self.paths)
        return self.paths[0].name if self.paths else ""

    def to_dict(self, compose: dict | None = None) -> dict:
        """compose：剛改好、還沒重新合成完的那個（沒給就用現在的）。"""
        compose = compose or self.compose
        return {"paths": [str(p) for p in self.paths], "coverages": [str(c) if c else None for c in self.coverages],
                "compose": (mix.to_legacy(compose) if mix.is_legacy(compose) else compose) if compose else None}


def open_source(paths: list[Path], compose: dict | None = None, coverages: list | None = None) -> Source:
    """開檔：一張就直接用；好幾張單色就合成（HOO／SHO／RGB／LRGB／自訂，studio/compose.py）；疊圖紀錄開它主要對齊組的 master。"""
    paths = [Path(p) for p in paths]
    records = [p for p in paths if papi.is_recipe(p)]
    if records:
        project = papi.load_recipe(records[0])
        _group, outputs = project.main_group()
        paths = [o.path for o in outputs]
        coverages = [o.coverage for o in outputs]
    coverages = list(coverages or [None] * len(paths))
    if len(paths) == 1:
        image, header = io.load_image(paths[0])
        if header is not None:
            header = wcs.from_file(header, paths[0], image.shape[-2:], image.shape[-2:])
        src = Source(paths, coverages, None, ops.planes(image), header,
                     [str(header.get("FILTER", "")).strip()] if header is not None else [])
    else:
        planes, headers, averaged = [], [], []
        for i, p in enumerate(paths):
            img, h = io.load_image(p)
            if img.ndim != 2:
                averaged += [i] if img.shape[0] > 1 else []
                img = img.mean(axis=0)
            planes.append(img)
            headers.append(h)
        names = [p.name for p in paths]
        first = planes[0].shape
        planes = mix.same_size(planes, names)          # bin2 的 RGB 放大到 L 的尺寸
        headers[0] = wcs.from_file(headers[0], paths[0], first, planes[0].shape)       # 各張都對齊第一張：座標用它的
        composer = mix.Mixer(planes, names)
        filters = [str(h.get("FILTER", "")).strip() for h in headers]
        settings = mix.normalize(compose) if compose else mix.recommended(filters)
        rgb = composer.compose(settings)
        src = Source(paths, coverages, settings, np.ascontiguousarray(rgb, np.float32),
                     headers[0], filters, composer, averaged=averaged)
    shape = src.image.shape[-2:]
    fractions = []
    for p, c in zip(paths, coverages):
        found = Path(c) if c and os.path.isfile(c) else papi.find_coverage(p)
        try:
            f = papi.load_coverage_fraction(found) if found else None
        except (OSError, ValueError):
            f = None
        if f is not None and f.shape != shape and abs(shape[0] / f.shape[0] / (shape[1] / f.shape[1]) - 1) < 0.01:
            f = mix.resize(f, shape)
        fractions.append(f)
    cov = papi.combine_coverage(fractions, shape)
    if cov is not None:
        good = papi.coverage_good_mask(cov)
        src.coverage_mask = None if good.all() else good
    _align(src)
    return src


def _align(src: Source) -> None:
    """彩色：各色版對齊綠色（第二個）色版。橫向色差、大氣色散、多張單色之間的對齊誤差會讓亮星一邊紅一邊青，
    拉伸、加飽和度後很明顯（NGC2244 紅色版角落偏 0.9 px）。讀檔時就做，之後每一步、每種解析度都一致。"""
    if src.image is None or src.image.ndim != 3 or src.image.shape[0] < 3:
        return
    from . import psf
    src.image, info = psf.align_channels(src.image)
    src.psf_stars = info.pop("stars", None)
    src.channel_shift = info


def recompose(src: Source, compose: dict) -> None:
    if src.composer is None:
        return
    compose = mix.normalize(compose)
    src.compose = compose
    src.image = np.ascontiguousarray(src.composer.compose(compose), np.float32)
    _align(src)


# ---------------------------------------------------------------------- 計算


def _downsample(p: np.ndarray, f: int) -> np.ndarray:
    if f <= 1:
        return p
    C, h, w = p.shape
    h2, w2 = h // f * f, w // f * f
    return p[:, :h2, :w2].reshape(C, h2 // f, f, w2 // f, f).mean(axis=(2, 4)).astype(np.float32)


def default_budget() -> int:
    """步驟的結果最多佔多少記憶體：電腦記憶體的四成，2～8 GB（以前固定 8 GB，記憶體小的電腦會被用光）。"""
    gb = 2 ** 30
    total = backend.physical_memory()
    return 8 * gb if total is None else int(min(8 * gb, max(2 * gb, 0.4 * total)))


def _arrays(obj, depth: int = 0):
    """obj（陣列、dict、清單、物件）裡的 numpy 陣列，view 算它的本體；算記憶體用。"""
    if isinstance(obj, np.ndarray):
        while isinstance(obj.base, np.ndarray):
            obj = obj.base
        yield obj
    elif depth > 5 or obj is None or isinstance(obj, (str, int, float, bool, np.generic, type)):
        return
    elif isinstance(obj, dict):
        for v in list(obj.values()):          # 先複製一份：別的執行緒可能正在往裡面加
            yield from _arrays(v, depth + 1)
    elif isinstance(obj, (list, tuple)):
        if len(obj) <= 64:                    # 很長的清單是星點之類的小東西，不逐個看
            for v in obj:
                yield from _arrays(v, depth + 1)
    elif hasattr(obj, "__dict__") and not callable(obj):
        yield from _arrays(vars(obj), depth + 1)


@dataclass
class Result:
    state: State
    views: dict
    index: int                # 算到第幾步（-1 是來源）
    res: str
    # 這次真的算了哪幾步、各花多少秒：[(第幾步, 工具 kind, 秒)]；快取命中、沿用的不列
    timings: list = field(default_factory=list)


class Chain:
    def __init__(self, memory_budget: int | None = None):
        self.source: Source | None = None
        self.steps: list[Step] = []
        self.memory_budget = default_budget() if memory_budget is None else memory_budget
        self._lock = threading.RLock()
        self._cache: OrderedDict[tuple[str, int], tuple[str, State, dict]] = OrderedDict()
        # True：完整解析度（出圖）先讀預覽已經量好的統計，沒有才自己量（統計固定，出圖跟預覽一致）。
        # NGC1499（裁邊改成完整解析度量之後）：完整解析度算完之前預覽跟出圖差 2.29 階、紅 −2.9 → 1.37 階、色偏 ±0.2
        self.freeze_stats = True
        # (解析度, 步驟 id) → (單層鍵, 那一層, phase, notes, warnings, views)：只動一層的步驟，另一個分支改了也能沿用
        self._layer_cache: dict[tuple[str, str], tuple] = {}
        self._analysis: dict[tuple[str, str], tuple[str, dict]] = {}
        self._source_states: dict[str, State] = {}
        # (步驟 id, 輸入鍵, "full"／"quick") → 那個解析度量的整張統計
        self._stats: OrderedDict[tuple[str, str, str], dict] = OrderedDict()
        # (第幾步的輸入鍵, 顯示的層) → ("full"／"quick", 顯示用自動拉伸的參數)
        self._disp_memo: OrderedDict[tuple, tuple] = OrderedDict()
        self._split_full: dict[str, tuple[str, State]] = {}       # 去星步驟 id → (輸入鍵, 完整解析度結果縮到快速層)
        # (解析度, 去星步驟 id) → 快速去星的基準：{"part", "geo", "phase", "input", "starless", "stars", "holes", "views"}
        self._split_ref: dict[tuple[str, str], dict] = {}
        self._full_keys: OrderedDict[str, None] = OrderedDict()    # 完整解析度算過的步驟鍵
        self.source_revision = 0
        self._fork_rev = -1                                        # fork() 出來的：分出來時的 source_revision
        self.region: tuple[int, int, int, int] | None = None    # 預覽區（來源影像的座標 y0, x0, y1, x1）
        self._source_psf = None                                    # 原圖的星點形狀（反摺積用，量一次）
        self._spike_angle: object = "unset"                        # 原圖的繞射芒方向（去星用，量一次）
        self._spike_rev = -1                                       # _spike_angle 是哪一版來源量的
        # 量繞射芒方向（完整解析度約 4 秒）用自己的鎖：不占住 _lock，別的執行緒（介面查快取）不會被卡住；
        # 開檔後先在背景量（prefetch_spike_angle），第一次去星時多半已經量好
        self._spike_lock = threading.Lock()
        self._psf_lock = threading.Lock()                          # 量星點形狀也是（單色大圖約 4 秒，以前介面跟著停）

    # ---------- 設定

    def set_source(self, src: Source) -> None:
        with self._lock:
            self.source = src
            self.source_revision += 1
            self._source_psf = None
            self._spike_angle = "unset"
            self._cache.clear()
            self._layer_cache.clear()
            self._analysis.clear()
            self._source_states.clear()
            self._stats.clear()
            self._disp_memo.clear()
            self._split_full.clear()
            self._split_ref.clear()
            self._full_keys.clear()

    def source_changed(self) -> None:
        """來源影像換了（例如合成的強度）：全部重算。"""
        self.set_source(self.source)

    def quick_factor(self) -> int:
        if self.source is None or self.source.image is None:
            return 1
        longest = max(self.source.image.shape[-2:])
        return max(1, int(np.ceil(longest / QUICK_LONG_SIDE)))

    def inter_ok(self) -> bool:
        """這張圖要不要用互動層（快速層夠大才用）。"""
        if self.source is None or self.source.image is None:
            return False
        longest = max(self.source.image.shape[-2:]) // self.quick_factor()
        return longest >= INTER_MIN_QUICK

    def scale(self, res: str) -> float:
        if res == "quick":
            return float(self.quick_factor())
        if res == "inter":
            return float(self.quick_factor() * INTER_FACTOR)
        return 1.0

    # ---------- 預覽區

    def clamp_region(self, box: tuple) -> tuple[int, int, int, int]:
        """預覽區的框取整、夾在影像內、最大 REGION_MAX（set_region 存的就是這個）。"""
        if self.source is None:
            return tuple(int(round(v)) for v in box)
        H, W = self.source.image.shape[-2:]
        y0, x0, y1, x1 = (int(round(v)) for v in box)
        y0, x0 = max(0, min(H - 16, y0)), max(0, min(W - 16, x0))
        y1, x1 = max(y0 + 16, min(H, y1, y0 + REGION_MAX)), max(x0 + 16, min(W, x1, x0 + REGION_MAX))
        return (y0, x0, y1, x1)

    def set_region(self, box: tuple[int, int, int, int] | None) -> None:
        if box is not None and self.source is not None:
            box = self.clamp_region(box)
        with self._lock:
            self.region = box
            # 上一塊的結果全部丟掉（0.6.0 以前只丟一部分，移動預覽區記憶體一直增加）
            for d, res_at in ((self._source_states, None), (self._cache, 0), (self._layer_cache, 0),
                              (self._analysis, 1)):
                for key in [k for k in d if (k if res_at is None else k[res_at]).startswith("region:")]:
                    del d[key]

    def region_res(self) -> str | None:
        return None if self.region is None else "region:" + ",".join(str(v) for v in self.region)

    def map_to_source(self, box: tuple[float, float, float, float], index: int,
                      steps: list[Step] | None = None) -> tuple[int, int, int, int] | None:
        """第 index 步結果上的框 (y0, x0, y1, x1)（完整尺寸）→ 來源影像上的框（反推前面的裁切與旋轉）。
        自動裁邊要用量到的邊；還沒算過就回傳 None。"""
        done = self._geometry_ops(index, steps)
        if done is None:
            return None
        b = tuple(float(v) for v in box)
        for op, cin in reversed(done):
            b = tgeometry.box_inverse(op, b, cin)
        y0, x0, y1, x1 = b
        return (int(min(y0, y1)), int(min(x0, x1)), int(max(y0, y1)), int(max(x0, x1)))

    def map_from_source(self, box: tuple, index: int, steps: list[Step] | None = None) -> tuple | None:
        """來源影像上的框 → 第 index 步結果（快速預覽的座標）上的框。"""
        done = self._geometry_ops(index, steps)
        if done is None:
            return None
        b = tuple(float(v) for v in box)
        for op, cin in done:
            b = tgeometry.box_forward(op, b, cin)
        return b

    def _geometry_ops(self, index: int, steps: list[Step] | None = None,
                      prefer: tuple[str, str] = ("quick", "full")) -> list[tuple[tuple, tuple]] | None:
        """第 0～index 步的裁切與旋轉拆成的基本動作（各自的輸入大小）；自動裁邊用量到的邊（prefer：先用哪一層量的）。"""
        if self.source is None:
            return None
        steps = steps if steps is not None else self.steps
        canvas = tuple(self.source.image.shape[-2:])
        done: list[tuple[tuple, tuple]] = []
        in_base: list[str] = []
        for i in range(0, min(index, len(steps) - 1) + 1):
            s = steps[i]
            if not s.enabled or s.kind != "geometry":
                continue
            edges = None
            if s.params.get("auto_edges"):
                # 量到的邊存在整張統計裡（鍵是這一步的輸入）。以前直接拿快速層上一次的結果、沒有檢查是不是目前的參數
                in_base = in_base or self._key_info(steps)["in_base"]
                for source in prefer:
                    edges = (self._stats_get(s.id, in_base[i], source) or {}).get(("edges_full",))
                    if edges is not None:
                        break
                else:
                    return None
            for op in tgeometry.plan(s.params, canvas, edges):
                done.append((op, canvas))
                canvas = tgeometry.canvas_after(op, canvas)
        return done

    def snapshot(self) -> list[Step]:
        """背景計算用的步驟副本（介面同時在改參數也不會互相干擾）。"""
        return copy.deepcopy(self.steps)

    # ---------- 出圖用的另一份

    def fork(self) -> Chain:
        """出圖用的另一份：同一張影像、目前的步驟，算好的結果與統計先帶過去（陣列共用，不多佔記憶體），之後各算各的。
        出圖要幾十秒：這段時間改參數、放大、換預覽區、改合成、開別張圖，都不會動到它（0.6.0 以前跟預覽共用一份，
        動一下畫面出圖就被取消、沒有存檔也沒有說）。算完用 adopt() 收回來。在主執行緒呼叫。"""
        steps = self.snapshot()
        out = Chain(self.memory_budget)
        out.steps, out.freeze_stats = steps, self.freeze_stats
        with self._lock:
            info = self._key_info(steps)
            # 完整解析度跟目前參數對不上的（改參數之前算的）兩邊都不留：不然原本的加上出圖新算的，記憶體最多兩倍
            for key in [k for k, v in self._cache.items()
                        if k[0] == "full" and (k[1] >= len(steps) or v[0] != info["state"][k[1]])]:
                del self._cache[key]
            for key in [k for k, v in self._layer_cache.items() if k[0] == "full" and v[0] not in info["own"]]:
                del self._layer_cache[key]
            out.source = copy.copy(self.source)          # 重新合成會換掉 source.image：各拿各的
            out.source_revision = out._fork_rev = self.source_revision
            keep = ("quick", "full")
            out._cache.update((k, v) for k, v in self._cache.items() if k[0] in keep)
            out._layer_cache.update((k, v) for k, v in self._layer_cache.items() if k[0] in keep)
            out._analysis.update((k, (v[0], dict(v[1]))) for k, v in self._analysis.items() if k[1] in keep)
            out._stats.update((k, dict(v)) for k, v in self._stats.items())
            out._source_states.update((k, v) for k, v in self._source_states.items() if k in keep)
            out._split_full.update(self._split_full)
            out._split_ref.update((k, v) for k, v in self._split_ref.items() if k[0] in keep)
            out._full_keys.update(self._full_keys)
            out._source_psf = self._source_psf
            out._spike_angle, out._spike_rev = self._spike_angle, self._spike_rev
        return out

    def evaluate_export(self, cancel=lambda: False, progress=lambda f, s: None) -> Result:
        """出圖：目前的步驟全部算到完整解析度。預覽還沒算好就按出圖的話先補算快速層：完整解析度會沿用預覽量的統計
        （freeze_stats），什麼時候按、中間做了什麼，存出來的都一樣。"""
        last = len(self.steps) - 1
        lead = 0.0
        if self.cached(last, "full") is None and self.cached(last, "quick") is None:
            lead = 0.1
            self.evaluate(last, "quick", self.steps, cancel, lambda f, s: progress(f * lead, s))
        return self.evaluate(last, "full", self.steps, cancel, lambda f, s: progress(lead + f * (1 - lead), s))

    def export_header(self):
        """出圖用的標頭：天球座標跟著裁切、翻轉、旋轉走（studio/wcs.py）。evaluate_export() 之後呼叫。"""
        h = self.source.header if self.source is not None else None
        if h is None:
            return None
        return wcs.follow(h, self._geometry_ops(len(self.steps) - 1, prefer=("full", "quick")))

    def adopt(self, other: Chain) -> bool:
        """把 fork() 那一份算好的收回來，預覽不用再算一次。結果只收跟目前的步驟對得上的（出圖時改過參數，後面幾步就
        不收）；統計都收（鍵含參數，改回去還用得到）。來源換過（開了別張圖、重新合成）就什麼都不收。
        回傳：最後一步也收了，畫面可以直接顯示出圖的結果。在主執行緒呼叫。"""
        steps = self.steps
        with self._lock:
            if self.source is None or not steps or not other.source_revision == other._fork_rev == self.source_revision:
                return False
            for key, d in other._stats.items():
                if key[2] == "full" and key in self._stats:
                    self._stats[key].update(d)
                else:
                    self._stats.setdefault(key, d)
            for key in other._full_keys:
                self._mark_full(key)
            if self._source_psf is None:
                self._source_psf = other._source_psf
            if other._spike_rev == self.source_revision:
                self._spike_angle, self._spike_rev = other._spike_angle, other._spike_rev
            info = self._key_info(steps)
            for i, step in enumerate(steps):
                hit = other._split_full.get(step.id)
                if hit is not None and hit[0] == info["base"][i]:
                    self._split_full[step.id] = hit
                    ref = other._split_ref.get(("quick", step.id))
                    if ref is not None:
                        self._split_ref[("quick", step.id)] = ref
                        self._split_ref.pop(("inter", step.id), None)
                hit = other._layer_cache.get(("full", step.id))
                if hit is not None and hit[0] == info["own"][i]:
                    self._layer_cache[("full", step.id)] = hit
                hit = other._analysis.get((step.id, "full"))
                if hit is not None and hit[0] == info["in_key"][i]:
                    self._analysis[(step.id, "full")] = hit
                hit = other._cache.get(("full", i))
                if hit is not None and hit[0] == info["state"][i]:
                    self._cache[("full", i)] = hit
                    self._cache.move_to_end(("full", i))
            self._touch_stats(steps, info["in_base"])
            self._trim_stats()
            self._evict()
            hit = self._cache.get(("full", len(steps) - 1))
            return hit is not None and hit[0] == info["state"][-1]

    # ---------- 快取

    def _plan(self, steps: list[Step]) -> list[tuple[str, ...] | None]:
        """每一步作用在哪一層：("starless",)／("stars",)＝只動那一層（去星之後）；None＝整個狀態；()＝停用。"""
        layers: tuple[str, ...] = ("main",)
        plan: list[tuple[str, ...] | None] = []
        for s in steps:
            if not s.enabled:
                plan.append(())
                continue
            if s.kind == "star_split":
                plan.append(None)
                layers = ("starless", "stars")
                continue
            if s.kind == "star_merge":
                plan.append(None)
                layers = ("main",)
                continue
            target = None
            if len(layers) > 1:
                fake = State({n: None for n in layers}, {})
                t = tuple(get(s.kind).target_layers(fake, s.layer))
                if len(t) == 1 and t[0] in layers:
                    target = t
            plan.append(target)
        return plan

    def _key_pass(self, steps: list[Step], plan: list, marks: list[bool] | None = None) -> tuple[list, list, list]:
        """一趟鍵：(每一步的輸入鍵, 這一步自己的輸出鍵, 這一步之後整個狀態的鍵)。只動一層的步驟，輸入鍵是那一層的歷史。"""
        def h(a: str, b: str) -> str:
            return hashlib.sha1(f"{a}|{b}".encode()).hexdigest()

        def comb(hist: dict) -> str:
            vals = set(hist.values())
            return next(iter(vals)) if len(vals) == 1 else h("+".join(f"{k}={hist[k]}" for k in sorted(hist)), "")

        hist = {"main": f"src{self.source_revision}"}
        ins, own, after = [], [], []
        for i, (s, t) in enumerate(zip(steps, plan)):
            part = s.key_part() + ("|full-split" if marks and marks[i] else "")
            if t == ():                         # 停用：直接傳過去
                k = comb(hist)
                ins.append(k)
                own.append(k)
            elif t is None:
                k_in = comb(hist)
                k = h(k_in, part)
                ins.append(k_in)
                own.append(k)
                names = ("starless", "stars") if s.kind == "star_split" else ("main",) if s.kind == "star_merge" \
                    else tuple(hist)
                hist = {n: k for n in names}
            else:
                name = t[0]
                k_in = hist[name]
                k = h(k_in, part)
                ins.append(k_in)
                own.append(k)
                hist = {**hist, name: k}
            after.append(comb(hist))
        return ins, own, after

    def _key_info(self, steps: list[Step], res: str = "full") -> dict:
        """快取用的各種鍵。base＝每一步之後整個狀態的鍵（跟解析度無關）；state＝這個解析度的狀態快取鍵
        （快速層、互動層在去星沿用完整解析度的結果時，從那一步起加記號，下游跟自己算的分開快取）；
        in_base／in_key＝這一步的輸入鍵（統計、分析快取用；只動一層的步驟是那一層的歷史）；own＝單層快取的鍵。"""
        plan = self._plan(steps)
        in_base, own_base, base = self._key_pass(steps, plan)
        info = {"plan": plan, "base": base, "in_base": in_base, "state": base, "in_key": in_base, "own": own_base}
        if res in ("quick", "inter") and self._split_full:
            marks = [self._split_reuse(s, base[i]) is not None for i, s in enumerate(steps)]
            if any(marks):
                in_key, own, state = self._key_pass(steps, plan, marks)
                info.update(state=state, in_key=in_key, own=own)
        return info

    def _base_keys(self, steps: list[Step]) -> list[str]:
        """每一步之後整個狀態的鍵（這一步與上游參數的 hash，跟解析度無關）。"""
        return self._key_info(steps)["base"]

    def _keys(self, steps: list[Step], res: str = "full") -> list[str]:
        """這個解析度的狀態快取鍵。"""
        return self._key_info(steps, res)["state"]

    def _split_reuse(self, step: Step, key: str) -> State | None:
        """這一步是去星、而且完整解析度算過同樣參數（含上游）的：回傳縮到快速層的結果。"""
        if not step.enabled or step.kind != "star_split":
            return None
        hit = self._split_full.get(step.id)
        return hit[1] if hit is not None and hit[0] == key else None

    def full_ready(self, index: int, steps: list[Step] | None = None) -> bool:
        """第 index 步（含上游）用目前的參數算過完整解析度：預覽用的是完整解析度的統計。"""
        steps = steps if steps is not None else self.steps
        if self.source is None or index < 0 or index >= len(steps):
            return False
        with self._lock:
            return self._base_keys(steps)[index] in self._full_keys

    def base_key(self, index: int, steps: list[Step] | None = None) -> str:
        steps = steps if steps is not None else self.steps
        return self._base_keys(steps)[index] if 0 <= index < len(steps) else f"src{self.source_revision}"

    def _source_state(self, res: str) -> State:
        st = self._source_states.get(res)
        if st is None:
            if res.startswith("region:"):
                y0, x0, y1, x1 = (int(v) for v in res.split(":")[1].split(","))
                H, W = self.source.image.shape[-2:]
                b = (max(0, y0 - REGION_PAD), max(0, x0 - REGION_PAD), min(H, y1 + REGION_PAD),
                     min(W, x1 + REGION_PAD))
                p = np.ascontiguousarray(ops.planes(self.source.image)[:, b[0]:b[2], b[1]:b[3]])
                st = State({"main": p}, {"main": "linear"}, region={"box": b, "inner": (y0, x0, y1, x1),
                                                                    "canvas": (H, W)})
            elif res == "inter":
                st = State({"main": _downsample(self._source_state("quick").layers["main"], INTER_FACTOR)},
                           {"main": "linear"})
            else:
                p = _downsample(self.source.image, self.quick_factor()) if res == "quick" else self.source.image
                st = State({"main": p}, {"main": "linear"})
            self._source_states[res] = st
        return st

    def _evict(self) -> None:
        """超過記憶體上限就丟：單層快取 → 分析的暫存 → 最久沒用的結果（都只丟完整解析度、預覽區的，最新的一份一定留）。
        各處共用的陣列只算一次；給畫面看的東西、分析的暫存也算（以前沒算，2000 萬像素少算了 0.8 GB）。"""
        entries: list[tuple[dict, tuple, object]] = [(self._layer_cache, k, v) for k, v in self._layer_cache.items()]
        entries += [(self._analysis, k, v) for k, v in self._analysis.items()]
        entries += [(self._cache, k, v) for k, v in self._cache.items()]
        source = {id(a) for a in _arrays([self.source.image if self.source else None, self._source_states])}
        uses: dict[int, int] = {}
        held = []
        total = 0
        for _d, _k, v in entries:
            arrs = {id(a): a.nbytes for a in _arrays(v) if id(a) not in source}
            held.append(arrs)
            for i, n in arrs.items():
                uses[i] = uses.get(i, 0) + 1
                total += n if uses[i] == 1 else 0
        for kept in (self._split_full, self._split_ref):
            for a in _arrays(kept):
                if id(a) not in uses and id(a) not in source:
                    uses[id(a)] = 1
                    total += a.nbytes
        newest = next(reversed(self._cache), None)
        for (d, key, _v), arrs in zip(entries, held):
            if total <= self.memory_budget:
                return
            res = key[1] if d is self._analysis else key[0]
            if res in SMALL or (d is self._cache and key == newest):
                continue
            del d[key]
            for i, n in arrs.items():
                uses[i] -= 1
                total -= n if uses[i] == 0 else 0

    def cached(self, index: int, res: str, steps: list[Step] | None = None) -> Result | None:
        """不用算就有的結果（介面切換步驟時立刻顯示）。"""
        steps = steps if steps is not None else self.steps
        with self._lock:
            if self.source is None:
                return None
            if index < 0:
                return Result(self._source_state(res), {}, -1, res)
            keys = self._keys(steps, res)
            hit = self._cache.get((res, index))
            if hit is not None and hit[0] == keys[index]:
                self._cache.move_to_end((res, index))
                return Result(hit[1], hit[2], index, res)
        return None

    def evaluate(self, upto: int, res: str, steps: list[Step] | None = None, cancel=lambda: False,
                 progress=lambda f, s: None) -> Result:
        """算到第 upto 步（含），回傳那一步的結果。"""
        steps = steps if steps is not None else self.snapshot()
        upto = min(upto, len(steps) - 1)
        with self._lock:
            info = self._key_info(steps, res)
            keys, base, plan = info["state"], info["base"], info["plan"]
            self._touch_stats(steps[:upto + 1], info["in_base"])
            qkeys = keys if res in ("quick", "inter") else self._keys(steps, "quick")
            start, state, views = -1, self._source_state(res), {}
            for i in range(upto, -1, -1):
                hit = self._cache.get((res, i))
                if hit is not None and hit[0] == keys[i]:
                    start, state, views = i, hit[1], hit[2]
                    self._cache.move_to_end((res, i))
                    break
                if res == "inter":
                    # 互動層：快速層已經算到這一步的話直接縮小 INTER_FACTOR 倍（拖第 k 步時只要算第 k 步）
                    q = self._cache.get(("quick", i))
                    if q is not None and q[0] == keys[i]:
                        start, state, views = i, _downsample_state(q[1], INTER_FACTOR), {}
                        self._cache[(res, i)] = (keys[i], state, views)
                        break
        scale = self.scale(res)
        meta = {"coverage_mask": self.source.coverage_mask if self.source else None,
                "header": self.source.header if self.source else None,
                "source_psf": self.source_psf, "spike_angle": self.source_spike_angle}
        region = res.startswith("region:")
        if region and start < upto:
            # 預覽區：每一步的輸入在快速預覽的樣子（還沒有完整解析度的統計時從這裡量）；通常已經算好在快取裡
            self.evaluate(upto, "quick", steps, cancel)
        timings: list[tuple[int, str, float]] = []
        for i in range(start + 1, upto + 1):
            if cancel():
                raise Cancelled()
            step = steps[i]
            views = {}
            t_step = time.perf_counter()
            reuse = self._split_reuse(step, base[i]) if res in ("quick", "inter") else None
            if reuse is not None:
                # 去星：完整解析度算過同樣參數的，直接縮小沿用（快速層抓不到 1～2 px 的暗星）
                state = reuse if res == "quick" else _downsample_state(reuse, INTER_FACTOR)
            elif step.enabled and (lhit := self._layer_hit(res, step, plan[i], info["own"][i], state)) is not None:
                state, views = lhit           # 只動一層、那一層的輸入和參數都沒變（另一個分支改了）：直接沿用
            elif res in ("quick", "inter") and (fast := self._split_fast(res, steps, i, state)) is not None:
                state, views = fast           # 快速去星：上游改了、去星本身沒改，沿用上次的洞
                timings.append((i, step.kind, time.perf_counter() - t_step))
            elif step.enabled:
                tool = get(step.kind)
                in_key = info["in_key"][i]
                in_base = info["in_base"][i]
                akey = (step.id, res)
                with self._lock:
                    prev = self._analysis.get(akey)
                    acache = prev[1] if prev is not None and prev[0] == in_key else {}
                ctx = Ctx(scale, cancel, lambda f, s, i=i: progress((i + f) / (upto + 1), s), acache, meta, views)
                if step.kind in ("gradient", "deconv", "star_split"):
                    ctx.frame_ops = self._geometry_ops(i - 1, steps) if i > 0 else []
                if res == "full":
                    # 完整解析度：自己量（跟 0.1.x 一樣），量到的存起來回灌給預覽；freeze_stats 時先讀預覽量的
                    ctx.stats = self._stats_for(step.id, in_base, "full")
                    quick_stats = self._stats_get(step.id, in_base, "quick") if self.freeze_stats else None
                    if quick_stats:
                        ctx.stats_read = (ctx.stats, quick_stats)
                else:
                    ref = None if res == "quick" else self._quick_input(i, qkeys)
                    if ref is None and region:
                        # 後面幾步的快速結果還在、這一步的輸入卻被換掉了（把前面的滑桿拖走又拖回來）：補算
                        # （以前直接出錯「quick result missing」）
                        ref = self.evaluate(i - 1, "quick", steps, cancel).state
                    if ref is not None:
                        ctx.ref = ref
                        ctx.ref_scale = float(self.quick_factor())
                    ctx.stats = self._stats_for(step.id, in_base, "quick") if res == "quick" or ref is not None else {}
                    full_stats = self._stats_get(step.id, in_base, "full")
                    ctx.stats_read = (full_stats,) if full_stats else ()
                ctx.interactive = res == "inter"
                ctx.keep_mask = res in SMALL
                if region:
                    ctx.region = state.region
                if not any(st.enabled for st in steps[:i]):
                    # 輸入就是來源：給完整解析度的原圖（自動裁邊在它上面量，各解析度裁到同一個範圍）
                    ctx.full_input = self.source.image
                progress(i / (upto + 1), step.kind)
                t0 = time.perf_counter()
                inp = state
                try:
                    state = tool.run(state, step.params, step.layer, step.mask, ctx)
                except papi.Cancelled as exc:
                    raise Cancelled() from exc
                except Exception as exc:
                    exc.step_kind = step.kind           # 給介面說是哪一步出錯
                    raise
                timings.append((i, step.kind, time.perf_counter() - t0))
                with self._lock:
                    self._analysis[akey] = (in_key, acache)
                    if step.kind == "star_split" and res in ("quick", "inter"):
                        self._keep_split_ref(res, steps, i, inp, state, views)
                    if plan[i] and len(plan[i]) == 1 and plan[i][0] in state.layers:
                        name = plan[i][0]
                        self._layer_cache[(res, step.id)] = (info["own"][i], state.layers[name], state.phase.get(name),
                                                             dict(state.notes.get(name, {})), list(state.warnings),
                                                             dict(views))
            with self._lock:
                self._cache[(res, i)] = (keys[i], state, views)
                self._cache.move_to_end((res, i))
                self._evict()
                if res == "full":
                    self._mark_full(base[i])
                    if step.enabled and step.kind == "star_split" and self.source is not None:
                        small = _downsample_state(state, self.quick_factor())
                        self._split_full[step.id] = (base[i], small)
                        q_in = self._quick_input(i, qkeys)
                        holes = views.get("holes")
                        if q_in is not None and holes is not None:
                            holes = _downsample(np.asarray(holes, np.float32)[None], self.quick_factor())[0] > 0
                            self._keep_split_ref("quick", steps, i, q_in, small, {**views, "holes": holes})
        if res == "full":
            with self._lock:
                for i in range(0, start + 1):
                    self._mark_full(base[i])
        progress(1.0, "")
        return Result(state, views, upto, res, timings)

    @staticmethod
    def _geo_part(steps: list[Step], index: int) -> tuple:
        """第 index 步之前的裁切、旋轉（變了的話星點的位置跟著變，快速去星不能用）。"""
        return tuple(s.key_part() for s in steps[:index] if s.enabled and s.kind == "geometry")

    def _keep_split_ref(self, res: str, steps: list[Step], i: int, inp: State, out: State, views: dict) -> None:
        """記下這次真的去星（或完整解析度縮小）的結果，當之後快速去星的基準。"""
        holes = views.get("holes")
        if inp.separated or "main" not in inp.layers or not out.separated or holes is None:
            return
        img = ops.planes(inp.layers["main"])
        holes = np.asarray(holes, bool)
        if any(a.shape[-2:] != img.shape[-2:] for a in (out.layers["starless"], out.layers["stars"], holes)):
            return
        step = steps[i]
        self._split_ref[(res, step.id)] = {
            "part": step.key_part(), "geo": self._geo_part(steps, i), "phase": inp.phase.get("main", "linear"),
            "input": img, "starless": ops.planes(out.layers["starless"]), "stars": ops.planes(out.layers["stars"]),
            "holes": holes, "views": {k: v for k, v in views.items() if k != "holes"}}
        if res == "quick":
            self._split_ref.pop(("inter", step.id), None)     # 互動層的從新的快速層基準重新縮

    def _split_fast(self, res: str, steps: list[Step], i: int, state: State) -> tuple[State, dict] | None:
        """快速去星：這一步是去星、參數和上游的裁切旋轉都跟基準一樣，只是輸入變了 → (結果, views)；不能用時 None。"""
        step = steps[i]
        if not step.enabled or step.kind != "star_split" or state.separated or "main" not in state.layers:
            return None
        with self._lock:
            ref = self._split_ref.get((res, step.id))
            if ref is None and res == "inter" and (q := self._split_ref.get(("quick", step.id))) is not None:
                f = INTER_FACTOR
                ref = {**q, "input": _downsample(q["input"], f), "starless": _downsample(q["starless"], f),
                       "stars": _downsample(q["stars"], f),
                       "holes": _downsample(q["holes"].astype(np.float32)[None], f)[0] > 0}
                self._split_ref[("inter", step.id)] = ref
        if ref is None or ref["part"] != step.key_part() or ref["geo"] != self._geo_part(steps, i):
            return None
        img = ops.planes(state.layers["main"])
        if img.shape != ref["input"].shape or state.phase.get("main", "linear") != ref["phase"]:
            return None
        from .tools import stars as tstars
        starless, stars = tstars.transfer_split(ref["input"], ref["starless"], ref["stars"], ref["holes"], img)
        out = state.copy()
        out.layers = {"starless": starless, "stars": stars}
        out.phase = {"starless": ref["phase"], "stars": ref["phase"]}
        notes = state.notes.get("main", {})
        out.notes = {"starless": dict(notes), "stars": dict(notes)}
        return out, {**ref["views"], "holes": ref["holes"], "fast_split": True}

    def _layer_hit(self, res: str, step: Step, target, own_key: str, state: State) -> tuple[State, dict] | None:
        """單層快取：這一步只動一層、那一層的鍵跟上次一樣 → 輸入狀態換上那一層的結果。"""
        if not target or len(target) != 1 or target[0] not in state.layers:
            return None
        with self._lock:
            hit = self._layer_cache.get((res, step.id))
        if hit is None or hit[0] != own_key:
            return None
        _k, arr, phase, notes, warnings, views = hit
        name = target[0]
        out = state.copy()
        out.layers[name] = arr
        if phase is not None:
            out.phase[name] = phase
        out.notes[name] = dict(notes)
        out.warnings = list(warnings)
        return out, dict(views)

    def _mark_full(self, key: str) -> None:
        self._full_keys[key] = None
        self._full_keys.move_to_end(key)
        while len(self._full_keys) > 512:
            self._full_keys.popitem(last=False)

    def source_psf(self):
        """原圖（完整解析度）的星點形狀 3×3 區（psf.PSFGrid），第一次用到時量。"""
        with self._psf_lock:
            with self._lock:
                src, rev, grid = self.source, self.source_revision, self._source_psf
            if grid is not None or src is None:
                return grid
            from . import psf
            grid = psf.measure_grid(ops.planes(src.image).mean(axis=0), 3, src.psf_stars)
            with self._lock:
                if self.source_revision == rev:     # 量的時候換了來源：這個結果不要
                    self._source_psf = grid
            return grid

    def source_spike_angle(self):
        """原圖（完整解析度）的繞射芒方向（度）或 None，第一次用到時量（背景正在量的話等它）。"""
        with self._spike_lock:
            with self._lock:
                src, rev = self.source, self.source_revision
                if self._spike_rev == rev:
                    return self._spike_angle
            if src is None:
                return None
            from apu_processing import api as papi
            from .tools import stars as tstars
            L = ops.planes(src.image).mean(axis=0)
            found = papi.find_stars(L, 5.0)
            bg = tstars._background(L)              # star_like、estimate_spike_angle 共用（以前各算一次）
            found = tstars.keep_stars(found, tstars.star_like(L, found, 1.0, L - bg))
            angle = tstars.estimate_spike_angle(L, found, 1.0, (L - bg).astype(np.float32))
            with self._lock:
                if self.source_revision == rev:     # 量的時候換了來源：這個結果不要
                    self._spike_angle, self._spike_rev = angle, rev
            return angle

    def prefetch_spike_angle(self) -> threading.Thread | None:
        """開檔後在背景先量繞射芒方向（有啟用的去星步驟才量）。回傳執行緒（測試、關頁面時可以等它）。"""
        if self.source is None or not any(s.kind == "star_split" and s.enabled and s.params.get("spikes", True)
                                          and not s.params.get("ai", False) for s in self.steps):
            return None
        t = threading.Thread(target=self._prefetch_spike, name="studio-spike-angle", daemon=True)
        t.start()
        return t

    def _prefetch_spike(self) -> None:
        try:
            self.source_spike_angle()
        except Exception:  # noqa: BLE001  背景先量失敗沒關係：去星時會再量一次（那時的錯誤照常回報）
            pass

    def _quick_input(self, index: int, keys: list[str]) -> State | None:
        """第 index 步在快速預覽的輸入（前一步的結果）；還沒算好時 None。"""
        if index == 0:
            return self._source_state("quick")
        with self._lock:
            hit = self._cache.get(("quick", index - 1))
        return hit[1] if hit is not None and hit[0] == keys[index - 1] else None

    def _stats_get(self, step_id: str, in_key: str, source: str) -> dict | None:
        with self._lock:
            return self._stats.get((step_id, in_key, source))

    def _stats_for(self, step_id: str, in_key: str, source: str) -> dict:
        """這一步、這個輸入在某個解析度（"full"／"quick"）量的整張統計；輸入變了就換一份。"""
        with self._lock:
            key = (step_id, in_key, source)
            d = self._stats.get(key)
            if d is None:
                d = self._stats[key] = {}
                self._trim_stats()
            self._stats.move_to_end(key)
            return d

    def _touch_stats(self, steps: list[Step], in_base: list[str]) -> None:
        """目前這條鏈用到的統計移到最後面（最晚丟）：拖後面步驟的滑桿會累積很多份，前面幾步的結果有快取、不會再量，
        以前就從它們開始丟，出圖時完整解析度只好自己量，跟預覽差一點。"""
        for step, key in zip(steps, in_base):
            for source in ("quick", "full"):
                if (step.id, key, source) in self._stats:
                    self._stats.move_to_end((step.id, key, source))

    def _trim_stats(self) -> None:
        while len(self._stats) > MAX_STATS:
            self._stats.popitem(last=False)

    def quick_state(self, index: int, steps: list[Step] | None = None) -> State | None:
        """第 index 步在快速層的結果（顯示的自動拉伸參數從這裡量）；還沒算好時 None。"""
        steps = steps if steps is not None else self.steps
        with self._lock:
            if self.source is None:
                return None
            if index < 0:
                return self._source_state("quick")
            hit = self._cache.get(("quick", index))
            if hit is None or hit[0] != self._keys(steps, "quick")[index]:
                return None
            return hit[1]

    def full_stretch(self, base: str, layer: str = "combined") -> bool:
        """這一步（base_key）線性的層，顯示用的自動拉伸參數是不是完整解析度量的了（量到之後快速預覽也改用它，要重轉）。"""
        with self._lock:
            return bool(self._disp_memo.get((base, layer, "full")))

    def display(self, result: Result, layer: str = "combined", base: str | None = None) -> np.ndarray:
        """結果的顯示影像。線性的層的自動拉伸參數：完整解析度量自己的（跟 0.1.x 一樣）並記住；
        快速層、互動層、預覽區用記住的完整解析度參數，還沒有的話用快速層量的。
        base：這個結果的 base_key。在背景轉的時候要給（這段時間使用者可能又改了步驟，現在的就不是它的了）。"""
        key = (base or self.base_key(result.index), layer)
        with self._lock:
            full = self._disp_memo.get(key + ("full",))
            if result.res == "full" and full is None:
                full = self._disp_memo[key + ("full",)] = {}
            quick = self._disp_memo.get(key + ("quick",))
            if result.res != "full" and quick is None:
                quick = self._disp_memo[key + ("quick",)] = {}
            while len(self._disp_memo) > 128:
                self._disp_memo.popitem(last=False)
        if result.res == "full":
            return display_of(result.state, layer, None, full)
        ref = None if result.res == "quick" else self.quick_state(result.index)
        return display_of(result.state, layer, ref, quick, full)

    def region_display(self, result: Result, layer: str = "combined",
                       disp: np.ndarray | None = None) -> tuple[np.ndarray, tuple[int, int]] | None:
        """預覽區結果的顯示影像（只有使用者框的範圍）與左上角在這一步座標的位置 (x, y)。
        線性的層用整張的自動拉伸參數，顏色亮度才會跟周圍一樣。disp：display() 已經轉好的話直接用。"""
        reg = result.state.region
        if reg is None:
            return None
        disp = self.display(result, layer) if disp is None else disp
        by0, bx0 = reg["box"][0], reg["box"][1]
        iy0, ix0, iy1, ix1 = reg["inner"]
        crop = disp[:, iy0 - by0:iy1 - by0, ix0 - bx0:ix1 - bx0]
        # 位置用快速預覽的座標（自動裁邊在縮圖上量的邊可能差幾個像素），疊在快速預覽上才對得齊
        pos = (ix0, iy0)
        if result.res.startswith("region:"):
            src_inner = tuple(int(v) for v in result.res.split(":")[1].split(","))
            fb = self.map_from_source(src_inner, result.index)
            if fb is not None:
                pos = (int(round(min(fb[1], fb[3]))), int(round(min(fb[0], fb[2]))))
        return crop, pos

    # ---------- 專案檔

    def to_dict(self, meta: dict | None = None, compose: dict | None = None) -> dict:
        """專案檔內容（PROJECT_FORMAT）。meta：介面的設定（預設集、清單的顯示方式）。
        compose：剛改好、還沒重新合成完的那個（沒給就用來源現在的）。"""
        src = self.source
        compose = compose or (src.compose if src else None)
        return {"format": PROJECT_FORMAT_COMPOSE if compose and not mix.is_legacy(compose) else PROJECT_FORMAT,
                "source": src.to_dict(compose) if src else None,
                "steps": [s.to_dict() for s in self.steps], **(meta or {})}


def display_of(state: State, layer: str = "combined", ref: State | None = None,
               memo: dict | None = None, memo_read: dict | None = None) -> np.ndarray:
    """給畫面看的 0–1 影像：線性的層自動拉伸；分離星點時可以看無星圖、星點層或合起來的樣子。
    ref：自動拉伸的參數從這個狀態量（預覽區、互動層用快速層）。memo：記住量過的拉伸參數（同一個 ref）；
    memo_read：優先用的參數（完整解析度量的），沒有才自己量、記在 memo。"""
    def auto(img: np.ndarray, w: np.ndarray | None, name: str) -> np.ndarray:
        if memo_read and name in memo_read:
            return ops.apply_stf(img, memo_read[name], linked=False)
        if memo is None:
            return ops.auto_display(img, w)
        if name not in memo:
            memo[name] = ops.stf_params(img if w is None else w)
        return ops.apply_stf(img, memo[name], linked=False)

    def whole(name: str) -> np.ndarray | None:
        return ops.planes(ref.layers[name]) if ref is not None and name in ref.layers else None

    def disp(name: str) -> np.ndarray:
        img = ops.planes(state.layers[name])
        if state.phase.get(name) != "linear":
            return np.clip(img, 0, 1)
        if name == "stars":
            # 星點層大部分是 0，自動拉伸會失控；用跟「合成星點」預設一樣的保色拉伸
            return ops.arcsinh_stretch(img, 3000.0, [0.0] * len(img))
        return auto(img, whole(name), name)

    if not state.separated:
        return disp("main")
    if layer == "starless":
        return disp("starless")
    if layer == "stars":
        return disp("stars")
    if state.phase.get("starless") == "linear" and state.phase.get("stars") == "linear":
        w = None
        if ref is not None and ref.separated:
            w = ops.planes(ref.layers["starless"]) + ops.planes(ref.layers["stars"])
        return auto(ops.planes(state.layers["starless"]) + ops.planes(state.layers["stars"]), w, "combined")
    a, b = disp("starless"), disp("stars")
    return (1 - (1 - a) * (1 - b)).astype(np.float32)


def _downsample_state(st: State, f: int) -> State:
    """整個狀態（各層）面積平均縮小 f 倍（互動層從快速層的結果做）。"""
    out = st.copy()
    out.warnings = list(st.warnings)
    out.layers = {k: _downsample(ops.planes(v), f) for k, v in st.layers.items()}
    return out


# 專案檔格式：/1（0.1.x）＝來源＋步驟；/2（0.2.0）多了 preset（預設集）、view（清單顯示 simple／full）。
# 讀得懂 /1 與 /2；/1 沒有預設集，用完整清單顯示（跟 0.1.x 看到的一樣）。
# /3（0.6.0）：多張單色合成的通道有顏色（自訂、LRGB）。只有舊格式表達不出來的合成才寫 /3，舊版看到 /3 會說看不懂，
# 不會讀到一半當掉；其他專案照樣寫 /2，舊版還能開
PROJECT_FORMAT = "apu-astro-studio/2"
PROJECT_FORMAT_COMPOSE = "apu-astro-studio/3"
READABLE_FORMATS = ("apu-astro-studio/1", "apu-astro-studio/2", "apu-astro-studio/3")


class ProjectFormatError(ValueError):
    pass


def save_project(chain: Chain, path: Path, meta: dict | None = None, compose: dict | None = None) -> None:
    """先寫暫存檔再換名：寫到一半當機、磁碟滿了，原本的專案檔還在。"""
    write_atomic(path, json.dumps(chain.to_dict(meta, compose), ensure_ascii=False, indent=1))


def load_project(path: Path) -> tuple[dict, list[Step], dict]:
    """回傳 (來源, 步驟, 介面設定 {"preset", "view"})。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    fmt = data.get("format", "apu-astro-studio/1")
    if fmt not in READABLE_FORMATS:
        raise ProjectFormatError(f"{fmt}")
    steps = [Step.from_dict(d) for d in data.get("steps", [])]
    if fmt == "apu-astro-studio/1":
        meta = {"preset": None, "view": "full"}
    else:
        meta = {"preset": data.get("preset"), "view": data.get("view", "full")}
    return data.get("source") or {}, steps, meta


def _parts(path) -> list[str]:
    """一段一段的資料夾與檔名（不含磁碟機、根目錄）。Windows 存的專案在 Mac 上也看得懂，反過來也是。"""
    p = PureWindowsPath(str(path))
    return list(p.parts[1:] if p.anchor else p.parts)


def follow_move(old, moved_from, moved_to: Path) -> Path | None:
    """moved_from 搬到了 moved_to：old 應該跟著搬到哪裡（資料夾結構照舊；沒有的話看同一個資料夾）。"""
    a, b, o = _parts(moved_from), list(moved_to.parts), _parts(old)
    same = 0
    while same < min(len(a), len(b) - 1) and a[-1 - same].lower() == b[-1 - same].lower():
        same += 1
    root = len(a) - same                    # 前面這幾段資料夾換成新的
    guesses = [Path(*b[:len(b) - same]).joinpath(*o[root:])] if same and o[:root] == a[:root] else []
    return next((g for g in (*guesses, moved_to.parent / o[-1]) if g != moved_to and g.is_file()), None)


def find_sources(old: list[str], project: Path, picked: dict[int, Path] | None = None) -> list[Path | None]:
    """專案的來源檔現在在哪裡，找不到的是 None。依序看：原本的位置、使用者指定的（picked：第幾張 → 新位置）、
    跟著指定的那一張搬、專案檔所在的資料夾（整個資料夾一起搬走、換一台電腦）。"""
    picked = picked or {}
    out = [picked.get(i) or (Path(p) if os.path.isfile(p) else None) for i, p in enumerate(old)]
    for i, p in enumerate(old):
        if out[i] is not None:
            continue
        parts = _parts(p)
        guesses = [follow_move(p, old[j], new) for j, new in picked.items()]
        guesses += [project.parent.joinpath(*parts[-n:]) for n in range(len(parts), 0, -1)]
        out[i] = next((g for g in guesses if g is not None and g not in out and os.path.isfile(g)), None)
    return out
