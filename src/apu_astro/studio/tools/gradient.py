"""去光梯度：在天空取樣、擬合平滑的背景面、扣掉（或除掉）。

比 Processing 多的：
- 背景面可以選「多項式」（穩、適合單純的光害）或「彈性曲面」（薄板樣條，貼得住不規則、多方向的光害）
- 筆刷塗掉不要取樣的地方（星雲、銀河）；軟體也會自動排除比背景亮的格子
- 可以看「背景模型」與「被扣掉的部分」，確認星雲沒有被當成光害
- 相減（光害）或相除（殘留的暗角）
"""

from __future__ import annotations

import json

import numpy as np
from numpy.polynomial import legendre
from scipy import ndimage
from scipy.interpolate import RBFInterpolator, RectBivariateSpline

from .. import masks, ops
from . import T, Ctx, Tool, choice, register, section, slider, special
from .geometry import frame_apply


def _cells(plane: np.ndarray, cell: int) -> np.ndarray:
    h, w = plane.shape
    rows, cols = max(1, h // cell), max(1, w // cell)
    x = plane[:rows * cell, :cols * cell]
    sub = max(1, cell // 8)
    if sub > 1:
        x = x.reshape(rows * cell // sub, sub, cols * cell // sub, sub).mean(axis=(1, 3))
    k = cell // sub
    blocks = x.reshape(rows, k, cols, k).transpose(0, 2, 1, 3).reshape(rows, cols, k * k)
    return np.median(blocks, axis=2).astype(np.float64)


def _centers(n: int, step: int = 1) -> np.ndarray:
    """每 step 個像素取一點（那一格的中心）；step＝1 就是每個像素的中心。"""
    return np.arange(max(1, n // step)) * step + step / 2


def _coords(n: int) -> np.ndarray:
    return (np.arange(n) + 0.5) / n * 2 - 1


def _poly_fit(values: np.ndarray, mask: np.ndarray, degree: int) -> np.ndarray:
    rows, cols = values.shape
    yy, xx = np.meshgrid(_coords(rows), _coords(cols), indexing="ij")
    V = legendre.legvander2d(yy[mask], xx[mask], [degree, degree])
    keep = np.array([i + j <= degree for i in range(degree + 1) for j in range(degree + 1)])
    coef = np.zeros((degree + 1) * (degree + 1))
    sol, *_ = np.linalg.lstsq(V[:, keep], values[mask], rcond=None)
    coef[keep] = sol
    return coef.reshape(degree + 1, degree + 1)


def _poly_grid(coef: np.ndarray, rows: int, cols: int) -> np.ndarray:
    yy, xx = np.meshgrid(_coords(rows), _coords(cols), indexing="ij")
    return legendre.legval2d(yy, xx, coef)


def _poly_full(coef: np.ndarray, h: int, w: int, cell: int, step: int = 1) -> np.ndarray:
    ys = _centers(h, step) / (h // cell * cell) * 2 - 1
    xs = _centers(w, step) / (w // cell * cell) * 2 - 1
    return (legendre.legvander(ys, coef.shape[0] - 1) @ coef @ legendre.legvander(xs, coef.shape[1] - 1).T
            ).astype(np.float32)


# 彈性曲面最多用幾個取樣點，超過就把相鄰的格子合併。解方程式的時間跟點數的三次方、記憶體跟平方成正比：
# 2000 萬像素取樣格 40 px 要算 1 分鐘、24 px 超過 5 分鐘（6100 萬像素的相機預設的 64 px 也要 1 分鐘），中間還不能取消。
# 2600 萬像素以下用預設的 64 px 不會超過，算法跟以前完全一樣
MAX_POINTS = 6000


def _merge(mask: np.ndarray, pts: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """相鄰的 n×n 格合成一個取樣點（位置、亮度取平均），直到不超過 MAX_POINTS。回傳 (點, 值, 各合併了幾格)。"""
    iy, ix = np.nonzero(mask)
    n = 1
    while True:
        n += 1
        _, group, count = np.unique(iy // n * mask.shape[1] + ix // n, return_inverse=True, return_counts=True)
        if len(count) <= MAX_POINTS:
            break
    y, x, d = (np.bincount(group, a) / count for a in (pts[:, 0], pts[:, 1], v))
    return np.column_stack([y, x]), d, count


def _rbf(values: np.ndarray, mask: np.ndarray, smooth: float) -> np.ndarray:
    """薄板樣條：smooth 0（貼緊取樣點）～1（很平滑）。回傳格子上的值。"""
    rows, cols = values.shape
    yy, xx = np.meshgrid(_coords(rows) * rows / max(rows, cols), _coords(cols) * cols / max(rows, cols),
                         indexing="ij")
    pts = np.column_stack([yy[mask], xx[mask]])
    v = values[mask]
    scale = float(np.std(v)) or 1.0
    # 平滑量跟取樣點數成正比，滑桿用對數感受
    s = (10 ** (6 * smooth - 4)) * len(v)
    d = (v - v.mean()) / scale
    if len(v) > MAX_POINTS:
        pts, d, count = _merge(mask, pts, d)
        s = s / count                   # 合併了幾格就有幾格的份量：曲面跟不合併時幾乎一樣
    f = RBFInterpolator(pts, d, kernel="thin_plate_spline", smoothing=s, degree=1)
    grid = np.column_stack([yy.ravel(), xx.ravel()])
    return f(grid).reshape(rows, cols) * scale + v.mean()


def _upsample(grid: np.ndarray, h: int, w: int, cell: int, step: int = 1) -> np.ndarray:
    """格子中心的值 → 每個像素（三次樣條插值，格子外延伸）。"""
    rows, cols = grid.shape
    yy = np.clip(_centers(h, step) / cell - 0.5, 0, rows - 1)
    xx = np.clip(_centers(w, step) / cell - 0.5, 0, cols - 1)
    k = min(3, rows - 1, cols - 1)
    if k < 1:
        return np.full((len(yy), len(xx)), float(grid.mean()), np.float32)
    # 張量積樣條：可分離，整張 2000 萬像素也只要一下
    spline = RectBivariateSpline(np.arange(rows), np.arange(cols), grid, kx=k, ky=k)
    return spline(yy, xx).astype(np.float32)


class Background:
    """擬合好的背景面。只記係數（多項式）或格子上的值（彈性曲面），要用的時候才展開成影像：
    展開的一張彩色背景面，完整解析度 240 MB、快速層 27 MB。以前每改一次參數就留一張（拖 30 格多 0.7 GB，換影像才清），
    每一步的結果又另外帶著兩張給畫面看。"""

    def __init__(self, rbf: bool, fits: list[np.ndarray], shape: tuple[int, int], cell: int, scale: float,
                 mask: np.ndarray):
        self.rbf, self.fits, self.shape, self.cell = rbf, fits, shape, cell
        self.scale = float(scale)          # 擬合時一個像素＝完整尺寸幾個像素
        self.mask = mask                   # 哪幾格當成天空（給介面看）
        self._level: np.ndarray | None = None

    def planes(self, step: int = 1) -> np.ndarray:
        """展開成 (C, h, w)；step：每幾個像素取一點（給畫面看時用，背景面很平滑）。"""
        full = _upsample if self.rbf else _poly_full
        return np.stack([full(f, *self.shape, self.cell, step) for f in self.fits])

    def level(self, planes: np.ndarray | None = None) -> np.ndarray:
        """各色版背景面的中位數 (C, 1, 1)：扣掉背景之後，天空留在這個亮度。planes 是剛展開的整張（省得再展開）。"""
        if self._level is None:
            planes = self.planes() if planes is None else planes
            self._level = np.median(planes.reshape(len(planes), -1), axis=1)[:, None, None]
        return self._level

    def shown(self, view: str, scale: float) -> tuple[np.ndarray, float]:
        """給畫面看的「背景模型」（model）或「被扣掉的部分」（removed）→ (影像, 一個像素＝完整尺寸幾個像素)。
        scale：畫面要的解析度；在完整解析度上擬合的也不展開整張。"""
        step = max(1, int(round(scale / self.scale)))
        out = self.planes(step)
        return (out - self.level() if view == "removed" else out), self.scale * step


TOO_FEW = T("可以取樣的天空太少，這一步沒有作用：少塗一點排除區域、把「星雲保護」調大，或把「取樣格大小」調小",
            "Too little sky to sample, so this step does nothing: exclude less, raise Nebula protection, or lower Sample "
            "size")


class Gradient(Tool):
    kind = "gradient"
    title = T("去光梯度", "Gradient Removal")
    help = T("在天空取樣、擬合平滑的背景面再扣掉。用筆刷塗掉星雲與銀河不要取樣；看「被扣掉的部分」確認沒有扣到星雲。",
             "Samples the sky, fits a smooth background and removes it. Paint over nebulae so they aren't sampled; "
             "check “Removed” to make sure no nebula was taken out.")
    phase = "linear"
    icon = "gradient"
    maskable = False
    auto_layer = "main"

    def defaults(self) -> dict:
        return {"method": "poly", "degree": 4, "smooth": 0.5, "cell": 64, "protect": 2.0, "mode": "subtract",
                "exclude": [], "brush": 150, "view": "result"}

    def controls(self) -> list[dict]:
        rbf = lambda p: p.get("method") == "rbf"  # noqa: E731
        return [
            special("view", "view", T("顯示", "Show")),
            choice("method", T("背景面", "Model"), [("poly", T("多項式", "Polynomial")),
                                                   ("rbf", T("彈性曲面", "Flexible"))],
                   help=T("多項式：單純的光害（一個方向變亮）最穩。彈性曲面：不規則、多方向的光害（Bortle 5 以上常見）。",
                          "Polynomial: steady for simple gradients. Flexible (thin-plate spline): follows irregular, "
                          "multi-directional light pollution.")),
            slider("degree", T("階數", "Degree"), 1, 6, 1, "{:.0f}", show=lambda p: not rbf(p)),
            slider("smooth", T("平滑度", "Smoothness"), 0, 1, 0.05, "{:.2f}", show=rbf),
            slider("protect", T("星雲保護", "Nebula protection"), 0.8, 4.0, 0.1, "{:.1f}",
                   help=T("比背景面亮多少就不當成天空。數字小＝排除得多（保護暗淡星雲），太小會取不到樣。",
                          "How much brighter than the model a cell may be and still count as sky. Lower protects faint "
                          "nebulosity more.")),
            slider("cell", T("取樣格大小", "Sample size"), 24, 160, 8, "{:.0f} px"),
            choice("mode", T("方式", "Correction"), [("subtract", T("相減（光害）", "Subtract (light pollution)")),
                                                    ("divide", T("相除（暗角）", "Divide (vignetting)"))]),
            section(T("排除區域", "Exclusion")),
            special("brush", "exclude", T("用筆刷塗掉不要取樣的地方（右鍵擦掉）", "Paint areas not to sample (right-drag erases)")),
            slider("brush", T("筆刷大小", "Brush size"), 20, 600, 10, "{:.0f} px"),
        ]

    def apply(self, img: np.ndarray, params: dict, ctx: Ctx, linear: bool) -> np.ndarray:
        C, h, w = img.shape
        fit_key = ("fit", ctx.layer, json.dumps({k: v for k, v in params.items() if k not in ("view", "brush", "mode")},
                                                sort_keys=True, default=str))
        bg = ctx.peek(fit_key, "none")
        if bg == "none":
            if ctx.ref is None:
                # 完整解析度、快速層（還沒有完整解析度的）：在自己身上擬合，存起來給其他解析度用
                bg = self._fit(img, params, ctx.scale, ctx)
                ctx.put(fit_key, bg)
            else:
                bg = ctx.stat(fit_key, lambda: self._fit(ctx.whole(img), params, ctx.whole_scale, ctx))
        if bg is None:
            ctx.warnings.append(TOO_FEW)
            return img
        surfaces = bg.planes()
        med = bg.level(surfaces)
        # 用存起來的（完整解析度的，沒有的話快速層的）：取這一塊、這個解析度的樣子；自己剛擬合的就是原樣
        surfaces = _resample(surfaces, bg.scale, ctx.scale, ctx.origin, (h, w))
        if ctx.region is None:
            ctx.view["background"] = bg
        if params.get("mode") == "divide":
            return (img / np.maximum(surfaces / np.maximum(med, 1e-9), 1e-3)).astype(np.float32)
        surfaces -= med                    # 被扣掉的部分（surfaces 是這次展開的，可以直接改）
        return np.subtract(img, surfaces, dtype=np.float32)

    def _fit(self, img: np.ndarray, params: dict, scale: float, ctx: Ctx) -> Background | None:
        """取樣、擬合背景面；取不到樣時 None。"""
        _C, h, w = img.shape
        cell = int(max(6, round(float(params.get("cell", 64)) / scale)))
        cell = int(max(6, min(cell, min(h, w) // 12)))   # 小影像也至少切成 12×12 格
        cell -= cell % max(1, cell // 8)                  # 要是 _cells 內部小格的整數倍（例如 21 → 20）
        cells = np.stack([_cells(c, cell) for c in img])
        L = cells.mean(axis=0)
        rows, cols = L.shape
        valid = np.ones((rows, cols), bool)
        my, mx = max(1, rows // 50), max(1, cols // 50)
        valid[:my] = valid[-my:] = False
        valid[:, :mx] = valid[:, -mx:] = False
        valid &= np.all(cells != 0, axis=0)
        excl = masks.rasterize(params.get("exclude", []), (h, w), scale)
        if excl.any():
            frac = excl[:rows * cell, :cols * cell].reshape(rows, cell, cols, cell).mean(axis=(1, 3))
            valid &= frac < 0.2
        cov = ctx.meta.get("coverage_mask")
        if cov is not None:
            if ctx.frame_ops:       # 前面裁切、旋轉、翻轉過：覆蓋範圍跟著變（以前直接拉成這張的大小，對不起來）
                cov = frame_apply(ctx.frame_ops, cov)
            cm = cov if cov.shape == (h, w) else ndimage.zoom(cov.astype(np.float32),
                                                               (h / cov.shape[0], w / cov.shape[1]), order=0) > 0.5
            frac = cm[:rows * cell, :cols * cell].reshape(rows, cell, cols, cell).mean(axis=(1, 3))
            if (valid & (frac > 0.99)).sum() >= 24:
                valid &= frac > 0.99
        if valid.sum() < 12:
            return None
        degree = int(params.get("degree", 4))
        protect = float(params.get("protect", 2.0))
        mask = valid & (L <= np.quantile(L[valid], 0.5))
        rbf = params.get("method") == "rbf"
        for _ in range(8):
            ctx.check()
            surf = _rbf(L, mask, float(params.get("smooth", 0.5))) if rbf else _poly_grid(_poly_fit(L, mask, degree),
                                                                                          rows, cols)
            resid = L - surf
            r = resid[mask]
            s = float(1.4826 * np.median(np.abs(r - np.median(r)))) or 1e-12
            new = valid & (resid < protect * s) & (resid > -4 * s)
            if new.sum() < 12 or np.array_equal(new, mask):
                break
            mask = new
        fits = []
        for c in cells:
            ctx.check()
            fits.append(_rbf(c, mask, float(params.get("smooth", 0.5))) if rbf else _poly_fit(c, mask, degree))
        return Background(rbf, fits, (h, w), cell, scale, mask)


def _resample(surfaces: np.ndarray, f: float, scale: float, origin: tuple[float, float],
              shape: tuple[int, int]) -> np.ndarray:
    """背景面（一個像素＝完整尺寸 f 個像素）→ 這個解析度（scale）、從 origin 開始、shape 大小的樣子。
    背景面很平滑：整數倍縮小用面積平均、一樣大小直接裁，其他用雙線性內插。"""
    h, w = shape
    ox, oy = origin
    C = surfaces.shape[0]
    if abs(scale - f) < 1e-9 and float(ox / f).is_integer() and float(oy / f).is_integer():
        y0, x0 = int(round(oy / f)), int(round(ox / f))
        out = surfaces[:, y0:y0 + h, x0:x0 + w]
        if out.shape[1:] == (h, w):
            return np.ascontiguousarray(out, np.float32)
    k = scale / f
    if ox == 0 and oy == 0 and k > 1 and abs(k - round(k)) < 1e-9:
        k = int(round(k))
        hh, ww = surfaces.shape[1] // k * k, surfaces.shape[2] // k * k
        small = surfaces[:, :hh, :ww].reshape(C, hh // k, k, ww // k, k).mean(axis=(2, 4))
        if small.shape[1] >= h and small.shape[2] >= w:
            return np.ascontiguousarray(small[:, :h, :w], np.float32)
    ys = np.clip((oy + (np.arange(h) + 0.5) * scale) / f - 0.5, 0, surfaces.shape[1] - 1)
    xs = np.clip((ox + (np.arange(w) + 0.5) * scale) / f - 0.5, 0, surfaces.shape[2] - 1)
    return np.stack([RectBivariateSpline(np.arange(sw.shape[0]), np.arange(sw.shape[1]), sw, kx=1, ky=1)(ys, xs)
                     for sw in surfaces]).astype(np.float32)


register(Gradient())

__all__ = ["Gradient", "ops"]
