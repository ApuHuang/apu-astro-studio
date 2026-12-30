"""多張單色合成：使用者自己指定每張的角色、顏色、強度，以及 LRGB（亮度 L 線性合成）。

設定（存在 `Source.compose`、專案檔）：
    {"preset": "HOO" | "SHO" | "RGB" | "LRGB" | "custom",
     "channels": [[角色, 第幾張（-1＝不用）, 強度, [r, g, b]], …]}
舊的（0.5.x 以前）每個通道只有三個欄位、沒有顏色：顏色照組合的預設（`PRESET_COLOURS`）。

- HOO／SHO／RGB 而且顏色沒改（`is_legacy`）：照舊交給 Processing 的 Composer，出圖跟以前逐位元相同。
- 其他（自訂顏色、角色、LRGB）：這裡自己算。做法跟 Composer 一樣（每個通道扣自己的天空、除以自己的 σ₈ 乘強度，
  依顏色比例放進 R、G、B，再換回最小 σ₈ 的單位、加上共同的天空），只是比例由使用者指定，
  而且整張除以同一個數（Composer 是每個色版各自取加權平均，會改變自訂的顏色，見 mix）；另外合成前先把各張對齊同一張（多張單色之間的小位移，混進同一個色版後就分不開了）。
- L（亮度）不放進色版：RGB 合成好之後，亮度換成「L 與 RGB 亮度依噪聲加權」的合成亮度（`apply_luminance`）。
- 尺寸不同（RGB 用 bin2 拍）：長寬比一樣就放大到最大的那張（雙線性）；長寬比不同就拒絕。
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from apu_processing import api as papi

from ..i18n import T

# 角色（使用者看得到的清單順序）與換成這個角色時的預設顏色
ROLES = ("R", "G", "B", "L", "Ha", "OIII", "SII", "other")
ROLE_COLOURS: dict[str, tuple[float, float, float]] = {
    "R": (1.0, 0.0, 0.0), "G": (0.0, 1.0, 0.0), "B": (0.0, 0.0, 1.0), "L": (1.0, 1.0, 1.0),
    "Ha": (1.0, 0.0, 0.0), "OIII": (0.0, 1.0, 1.0), "SII": (1.0, 0.35, 0.0), "other": (1.0, 1.0, 1.0),
}
NARROW_ROLES = frozenset({"Ha", "OIII", "SII"})
LUMINANCE = "L"
# 舊組合（Processing 的）＋ LRGB
PRESET_COLOURS: dict[str, tuple[tuple[str, tuple[float, float, float]], ...]] = {
    **{k: tuple((r, tuple(map(float, c))) for r, c in v) for k, v in papi.COMPOSE_PRESETS.items()},
    "LRGB": (("L", (1.0, 1.0, 1.0)), ("R", (1.0, 0.0, 0.0)), ("G", (0.0, 1.0, 0.0)), ("B", (0.0, 0.0, 1.0))),
}
PRESETS = ("HOO", "SHO", "RGB", "LRGB")
CUSTOM = "custom"
LEGACY = frozenset(papi.COMPOSE_PRESETS)

CHROMA_BLUR = 1.0         # LRGB：RGB 的色彩（各色版減亮度）模糊幾 px。亮度細節由 L 給，色彩細節眼睛本來就看不太出來
SCALE_BLUR = 3.0          # 量 L 對 RGB 亮度的比例時先模糊（L 與 RGB 的星點大小不同、噪聲也小一點）
SCALE_SNR = 5.0           # 量比例只用兩邊都超過幾倍（模糊後）噪聲的像素
SCALE_MIN_PIXELS = 400
SIZE_TOLERANCE = 0.01     # 長寬比差多少以內當成同一個視野（bin2）


# 濾鏡名稱的常見寫法（跟 Processing compose.ROLE_ALIASES 一樣，再加 L；Processing 的那份不在 api 裡）
ROLE_ALIASES: dict[str, frozenset[str]] = {
    "Ha": frozenset({"ha", "h", "halpha", "h-alpha", "h_alpha", "h alpha", "hα", "h-α"}),
    "OIII": frozenset({"oiii", "o3", "o", "o-iii", "o_iii", "o iii"}),
    "SII": frozenset({"sii", "s2", "s", "s-ii", "s_ii", "s ii"}),
    "R": frozenset({"r", "red"}),
    "G": frozenset({"g", "green"}),
    "B": frozenset({"b", "blue"}),
    "L": frozenset({"l", "lum", "luminance", "clear", "c"}),
}


def role_of(name: object) -> str | None:
    """濾鏡名稱 → 角色；認不得是 None。"""
    key = str(name).strip().casefold() if name is not None else ""
    return next((role for role, aliases in ROLE_ALIASES.items() if key in aliases), None)


# ---------------------------------------------------------------------- 設定


def _colour(v) -> tuple[float, float, float]:
    c = tuple(float(min(1.0, max(0.0, x))) for x in list(v)[:3])
    return c if len(c) == 3 else (1.0, 1.0, 1.0)


def normalize(compose: dict | None) -> dict:
    """補齊成新格式（每個通道四個欄位，有顏色）。"""
    compose = compose or {}
    preset = compose.get("preset") or "HOO"
    defaults = dict(PRESET_COLOURS.get(preset, ()))
    channels = []
    for ch in compose.get("channels", []):
        role, source, strength = ch[0], int(ch[1]), float(ch[2])
        colour = _colour(ch[3]) if len(ch) > 3 else defaults.get(role, ROLE_COLOURS.get(role, (1.0, 1.0, 1.0)))
        channels.append([role, source, strength, list(colour)])
    return {"preset": preset, "channels": channels}


def for_preset(preset: str, filters: list[str]) -> dict:
    """這個組合的設定：每個角色找濾鏡對得上、還沒用掉的檔案，找不到就照順序補。"""
    if preset in LEGACY:
        s = papi.ComposeSettings.for_preset(preset, filters)
        return normalize({"preset": preset, "channels": [[c.role, c.source, c.strength] for c in s.channels]})
    roles = [r for r, _ in PRESET_COLOURS[preset]]
    found = [role_of(f) for f in filters]
    used: set[int] = set()
    sources = []
    for role in roles:
        m = next((i for i, r in enumerate(found) if r == role and i not in used), -1)
        if m >= 0:
            used.add(m)
        sources.append(m)
    unused = [i for i in range(len(found)) if i not in used]
    free = [i for i in unused if found[i] is None] + [i for i in unused if found[i] is not None]
    sources = [s if s >= 0 else (free.pop(0) if free else -1) for s in sources]
    return {"preset": preset, "channels": [[r, s, 1.0, list(c)] for (r, c), s in zip(PRESET_COLOURS[preset], sources)]}


def recommended(filters: list[str]) -> dict:
    """依 FILTER 建議：L＋R、G、B 都有就 LRGB，其他照 Processing（SHO → HOO → RGB）。"""
    found = {role_of(f) for f in filters}
    if {"L", "R", "G", "B"} <= found:
        return for_preset("LRGB", filters)
    s = papi.ComposeSettings.recommended(filters)
    return for_preset(s.preset, filters)


def classify(compose: dict) -> str:
    """通道的角色與顏色剛好是某個組合（每個角色一次、顏色是預設的）就叫那個名字，不然是 custom。"""
    used = [(r, tuple(c)) for r, s, _k, c in compose["channels"] if s >= 0]
    for name in PRESETS:
        want = PRESET_COLOURS[name]
        roles = [r for r, _ in want]
        if sorted(r for r, _ in used) == sorted(roles) and all(
                np.allclose(c, dict(want)[r], atol=1e-6) for r, c in used):
            return name
    return CUSTOM


def is_legacy(compose: dict) -> bool:
    """舊格式表達得出來（HOO／SHO／RGB、顏色是預設的、通道照組合的順序）：交給 Processing 算，專案檔也寫舊格式。"""
    preset = compose.get("preset")
    if preset not in LEGACY:
        return False
    want = PRESET_COLOURS[preset]
    chans = compose["channels"]
    return len(chans) == len(want) and all(
        c[0] == r and np.allclose(c[3], col, atol=1e-6) for c, (r, col) in zip(chans, want))


def to_legacy(compose: dict) -> dict:
    return {"preset": compose["preset"], "channels": [[c[0], c[1], c[2]] for c in compose["channels"]]}


def narrowband(compose: dict | None) -> str | None:
    """HOO／SHO 照舊；自訂的：用到的顏色通道全是窄帶（Ha、OIII、SII）＝ "NB"（不校色、調色不套色盤）；其他 None。"""
    if not compose:
        return None
    preset = compose.get("preset")
    if preset in ("HOO", "SHO"):
        return preset
    roles = {c[0] for c in compose.get("channels", []) if c[1] >= 0 and c[0] != LUMINANCE}
    if roles and roles <= NARROW_ROLES:
        return "NB"
    return None


def label(compose: dict | None) -> str:
    if not compose:
        return ""
    p = compose.get("preset", "")
    return p if p != CUSTOM else str(T("自訂", "Custom"))


def unused_luminance(compose: dict | None) -> list[int]:
    """設成亮度（L）但沒有用到的是第幾張：只用第一張 L（mix）。"""
    lum = [c[1] for c in (compose or {}).get("channels", []) if c[0] == LUMINANCE and c[1] >= 0 and c[2] > 0]
    return lum[1:]


# ---------------------------------------------------------------------- 尺寸


def same_size(planes: list[np.ndarray], names: list[str]) -> list[np.ndarray]:
    """尺寸不同但長寬比一樣（bin2）就放大到最大的那張；長寬比不同就拒絕（不做對齊以外的幾何變換）。"""
    shape = max((p.shape for p in planes), key=lambda s: s[0] * s[1])
    out = []
    for p, name in zip(planes, names):
        if p.shape == shape:
            out.append(p)
            continue
        ry, rx = shape[0] / p.shape[0], shape[1] / p.shape[1]
        if abs(ry / rx - 1) > SIZE_TOLERANCE:
            raise ValueError(str(T(f"{name} 是 {p.shape[1]}×{p.shape[0]}，跟其他張（{shape[1]}×{shape[0]}）的長寬比不同，"
                                   "不能合在一起",
                                   f"{name} is {p.shape[1]}×{p.shape[0]}; its aspect ratio differs from the others "
                                   f"({shape[1]}×{shape[0]}), so they can't be combined")))
        out.append(resize(p, shape))
    return out


def resize(plane: np.ndarray, shape: tuple[int, int], order: int = 1) -> np.ndarray:
    """雙線性縮放到 shape（像素中心對齊，邊緣延伸）。"""
    h, w = plane.shape
    H, W = shape
    yy = ((np.arange(H, dtype=np.float32) + 0.5) * (h / H) - 0.5)
    xx = ((np.arange(W, dtype=np.float32) + 0.5) * (w / W) - 0.5)
    coords = np.stack(np.meshgrid(yy, xx, indexing="ij"))
    return ndimage.map_coordinates(plane.astype(np.float32), coords, order=order, mode="nearest").astype(np.float32)


# ---------------------------------------------------------------------- 合成


class Mixer:
    """一組單色影像（同尺寸）：量好每張的天空與 σ₈（跟 Processing 的 Composer 同一個量法），compose() 換設定重算。
    第一次用到自訂合成時才對齊（對齊要找星，幾秒）。"""

    def __init__(self, planes: list[np.ndarray], names: list[str]):
        self.planes = [np.asarray(p, np.float32) for p in planes]
        self.names = list(names)
        self.stats = []
        for p in self.planes:
            n = papi.measure_stretch_noise(p)
            self.stats.append((float(n.sky[0]), max(float(n.sigma), 1e-12)))
        self._aligned: list[np.ndarray] | None = None
        self.shifts: dict[int, float] = {}
        self._legacy = None

    @property
    def shape(self) -> tuple[int, int]:
        return self.planes[0].shape

    def legacy(self):
        if self._legacy is None:
            self._legacy = papi.Composer(self.planes, self.names)
        return self._legacy

    def aligned(self) -> list[np.ndarray]:
        """各張對齊第一張（次像素、仿射）。只有一張、或位移都很小就不動。"""
        if self._aligned is None:
            if len(self.planes) < 2:
                self._aligned = self.planes
            else:
                from . import psf
                norm = np.stack([(p - s) / g for p, (s, g) in zip(self.planes, self.stats)])
                if norm.shape[0] < 3:          # align_channels 要三張以上：補一張平均
                    norm = np.concatenate([norm, norm.mean(axis=0, keepdims=True)])
                out, info = psf.align_channels(norm, ref=0)
                self.shifts = {k: v for k, v in info.items() if isinstance(k, int) and k < len(self.planes)}
                self._aligned = [o * g + s for o, (s, g) in zip(out[:len(self.planes)], self.stats)]
                self._aligned = [np.asarray(a, np.float32) for a in self._aligned]
        return self._aligned

    def compose(self, compose: dict) -> np.ndarray:
        compose = normalize(compose)
        if is_legacy(compose):
            s = papi.ComposeSettings.for_preset(compose["preset"], [])
            for i, (_r, source, strength, _c) in enumerate(compose["channels"]):
                s = s.with_source(i, int(source)).with_strength(i, float(strength))
            return np.ascontiguousarray(self.legacy().compose(s), np.float32)
        return mix(self.aligned(), self.stats, compose)


def mix(planes: list[np.ndarray], stats: list[tuple[float, float]], compose: dict) -> np.ndarray:
    """(3, H, W)：顏色通道依比例混色；有 L 就換亮度。"""
    h, w = planes[0].shape
    chans = [c for c in compose["channels"] if 0 <= c[1] < len(planes) and c[2] > 0]
    colour = [c for c in chans if c[0] != LUMINANCE and sum(c[3]) > 0]
    lum = [c for c in chans if c[0] == LUMINANCE]
    if not colour and not lum:
        return np.zeros((3, h, w), np.float32)
    if not colour:                       # 只有 L：灰階
        role, src, strength, _c = lum[0]
        sky, sig = stats[src]
        g = np.float32(strength)
        plane = (planes[src] - np.float32(sky)) * g + np.float32(sky)
        return np.ascontiguousarray(np.repeat(plane[None], 3, axis=0), np.float32)
    unit = min(stats[c[1]][1] for c in colour)
    pedestal = float(np.median([stats[c[1]][0] for c in colour]))
    out = np.zeros((3, h, w), np.float32)
    total = np.zeros(3, np.float64)
    for role, src, strength, col in colour:
        sky, sig = stats[src]
        gain = np.float32(strength * unit / sig)
        normalized = (planes[src] - np.float32(sky)) * gain
        for k, share in enumerate(col):
            if share:
                out[k] += np.float32(share) * normalized
                total[k] += share
    # 整張除以同一個數（色版裡比例加起來最大的那個）：每個通道的顏色就是使用者選的。
    # Processing 是每個色版各自除（加權平均），HOO／SHO／RGB 看不出差別，但只有一個來源的色版會被拉滿：
    # Ha 選橘色 (1, 0.5, 0)、G 只有 Ha 的話，G 會被除以 0.5，變成黃色
    top = float(total.max())
    if top > 0:
        out /= np.float32(top)
    if lum:
        role, src, strength, _c = lum[0]
        sky, sig = stats[src]
        out = apply_luminance(out, planes[src] - np.float32(sky), sig, float(strength))
    out += np.float32(pedestal)
    return np.ascontiguousarray(out, np.float32)


def luminance_scale(L: np.ndarray, Y: np.ndarray, sig_l: float, sig_y: float) -> float:
    """L 的訊號是 RGB 亮度的幾倍：兩邊模糊後、都夠亮的像素比例取中位數；夠亮的太少就用亮處分位數的比。"""
    step = max(1, int(np.sqrt(L.size / 4e6)))     # 大圖抽樣，量比例不需要全部像素
    Lb = ndimage.gaussian_filter(L[::step, ::step], SCALE_BLUR / step)
    Yb = ndimage.gaussian_filter(Y[::step, ::step], SCALE_BLUR / step)
    # 模糊後噪聲大約小 2√π·σ 倍；門檻保守用原本 σ₈（8 px 尺度，跟模糊 3 px 後差不多）
    ok = (Lb > SCALE_SNR * sig_l) & (Yb > SCALE_SNR * sig_y)
    if ok.sum() >= SCALE_MIN_PIXELS:
        return float(np.median(Lb[ok] / Yb[ok]))
    ql, qy = np.percentile(Lb, 99.5), np.percentile(Yb, 99.5)
    return float(ql / qy) if qy > 0 and ql > 0 else sig_l / sig_y


def apply_luminance(rgb: np.ndarray, L: np.ndarray, sig_l: float, strength: float = 1.0,
                    chroma_blur: float = CHROMA_BLUR) -> np.ndarray:
    """rgb：扣過天空的 (3, H, W)；L：扣過天空的亮度。
    合成亮度 Ls＝L（換成 RGB 亮度的單位）與 RGB 亮度 Y 依噪聲加權（反變異數；strength 乘在 L 的權重上，
    0＝不用 L、1＝噪聲最小的組合、越大越偏向 L）。每個色版＝Ls＋模糊過的色彩（色版減 Y）：
    用加的、不用除的，暗處 Y 接近 0 也不會把色彩噪聲放大，期望值上顏色不變。"""
    if strength <= 0:
        return rgb
    Y = rgb.mean(axis=0)
    sig_y = max(float(papi.measure_stretch_noise(Y).sigma), 1e-12)
    k = luminance_scale(L, Y, sig_l, sig_y)
    if not np.isfinite(k) or k <= 0:
        return rgb
    Ly = L / np.float32(k)
    w_l = strength * (k / sig_l) ** 2
    w_y = 1.0 / sig_y ** 2
    a = np.float32(w_l / (w_l + w_y))
    Ls = (a * Ly + (1 - a) * Y).astype(np.float32)
    out = np.empty_like(rgb)
    for c in range(3):
        d = rgb[c] - Y
        if chroma_blur > 0:
            d = ndimage.gaussian_filter(d, chroma_blur)
        out[c] = Ls + d
    return out
