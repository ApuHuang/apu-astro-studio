"""雙峰（Ha＋OIII）濾鏡的彩色 master → Ha、OIII 兩張單色：線性分離。

彩色相機加雙峰濾鏡時，每個色版收到的是兩條線的混合：
    p_c ＝ M[c, Ha]·F_Ha ＋ M[c, OIII]·F_OIII（＋天空、噪聲）
Photons 現在的做法是 Ha＝R、OIII＝G、B 依像素數平均，沒有扣串擾：拜耳的 G、B 在 656 nm 還有一點響應
（Ha 漏進 OIII），R 在 500 nm 也有（OIII 漏進 Ha）。這裡用 3×2 的響應矩陣做加權最小平方，把兩條線分開。

響應矩陣拆成 M ＝ Q · diag(t)：
- Q：感光元件 R／G／B 在各譜線波長的 QE。決定串擾（每一欄裡三色的比例）。濾鏡、光學、覆蓋玻璃對同一條線的
  三個色版是同一個倍數，不影響 Q 的欄內比例
- t：每條線的整體通量（濾鏡穿透率 × 光學）。只影響 Ha:OIII 的比例。快焦比（例如 f/3.3）時通帶會藍移、
  而且隨視野位置變，flat（連續光源）校不掉，所以 t 不可靠 → 預設不用（全部 1），當選配
Photons 的 flat 每個 CFA 顏色各自除以自己的中位數、幀間正規化三色乘同一個倍率，master 的三色比例就是感光元件
原本的比例，Q 可以直接套。

單位是光子：Q 是「每個光子產生多少電子」，解出來的 F 是光子數（乘上未知的 t）。
OIII 只用 500.7 nm（495.9 的 QE 比幾乎一樣）；Hα 跟 [NII] 654.8／658.4 分不開（單色 Ha 濾鏡也一樣）。
三峰濾鏡（例如 L-eNhance 有 Hβ）：Hβ 486 跟 OIII 500.7 太近，三個色版分不開 → 把 Hβ 綁在 Hα 上，
光子比 Hβ/Hα＝1/3.86（case B 能量比 2.86，再乘 486.1/656.3 換成光子）。

殘差：3 個方程式、2 個未知數，剩一個自由度。理想的窄通帶下連續光（星點）也落在兩欄張成的平面內，
不會出現在殘差裡；殘差裡的星點來自解馬賽克的假色、各色 PSF 不同、通帶內的 QE 斜率。
殘差看不到平面內的矩陣誤差——而串擾誤差正好在平面內，所以另外用 crosstalk_metrics 檢查。

這個模組只用 numpy 與 JSON（驗證通過後要搬到 Photons，取代 _write_dual_band 的簡單擷取）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LINES = {"Ha": 656.28, "OIII": 500.68, "Hb": 486.13}
HB_HA_PHOTON = 1 / 3.86          # Hβ/Hα 光子比（case B 能量比 2.86 × 486.1/656.3）
SENSORS_FILE = Path(__file__).resolve().parent.parent / "assets" / "dualband_sensors.json"


# ---------------------------------------------------------------------- 響應矩陣


@dataclass
class Response:
    """3×2 響應矩陣（欄：Ha、OIII）。source：哪裡來的（曲線、實測、自我校準…）。"""
    matrix: np.ndarray
    source: str = ""
    lines: tuple[str, str] = ("Ha", "OIII")
    notes: list[str] = field(default_factory=list)

    def directions(self) -> np.ndarray:
        """各欄的欄內比例（每欄加總為 1）。串擾只看這個。"""
        m = np.asarray(self.matrix, float)
        return m / m.sum(axis=0, keepdims=True)


def load_sensors(path: Path | str | None = None) -> dict:
    """感光元件 QE 表：{"sensors": {名稱: {"qe": {"Ha": [R, G, B], "OIII": [...], "Hb": [...]}, "source": ...}}}。"""
    p = Path(path) if path else SENSORS_FILE
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8")).get("sensors", {})


def response(qe: dict, t: dict | None = None, tri_band: bool = False, source: str = "") -> Response:
    """M＝Q·diag(t)。qe：{"Ha": [R,G,B], "OIII": [R,G,B]（, "Hb": [R,G,B]）}，各譜線波長的 QE。
    t：{"Ha": 通量, "OIII": 通量（, "Hb": ...）}；None＝全部 1（只做串擾，不管 Ha:OIII 比例）。
    tri_band：Hβ 綁在 Hα 上（光子比 HB_HA_PHOTON）。"""
    t = t or {}
    ha = np.asarray(qe["Ha"], float) * float(t.get("Ha", 1.0))
    o3 = np.asarray(qe["OIII"], float) * float(t.get("OIII", 1.0))
    notes = []
    if tri_band:
        if "Hb" not in qe:
            raise ValueError("三峰濾鏡需要 Hb（486.1 nm）的 QE")
        hb = np.asarray(qe["Hb"], float) * float(t.get("Hb", t.get("Ha", 1.0)))
        ha = ha + HB_HA_PHOTON * hb
        notes.append("Hβ 以光子比 1/3.86 併入 Ha 欄")
    if not t:
        notes.append("t 未給：Ha:OIII 比例未校準（只扣串擾）")
    return Response(np.column_stack([ha, o3]), source, notes=notes)


def from_directions(ha_dir, oiii_dir, scale_like: Response | None = None, source: str = "") -> Response:
    """用欄內比例組矩陣（實測、自我校準的結果只有方向）。scale_like：沿用它每欄的總和（Ha:OIII 比例）。"""
    a = np.asarray(ha_dir, float)
    b = np.asarray(oiii_dir, float)
    a, b = a / a.sum(), b / b.sum()
    if scale_like is not None:
        s = np.asarray(scale_like.matrix, float).sum(axis=0)
        a, b = a * s[0], b * s[1]
    return Response(np.column_stack([a, b]), source)


def naive_response(counts: tuple[float, float, float] = (1, 2, 1)) -> np.ndarray:
    """Photons 現在的簡單擷取當成 2×3 的「解」：Ha＝R、OIII＝(nG·G＋nB·B)/(nG＋nB)。counts：每個週期 R、G、B 的像素數
    （Bayer 1:2:1、X-Trans 8:20:8）。"""
    _r, g, b = (float(x) for x in counts)
    return np.array([[1.0, 0.0, 0.0], [0.0, g / (g + b), b / (g + b)]])


# ---------------------------------------------------------------------- 公式（不需要知道整個矩陣）

# NGC7635（ASI183MC＋ALP-T）實測 Ha 欄約 0.71／0.19／0.10（受連續光影響，範圍 R 0.68～0.74），
# 換算成「每單位 R 的 Ha 在 (2G＋B)/3 裡留下多少」約 0.23。之後用平場量到精確值就換掉
DEFAULT_LEAK = 0.23


def leak_from_response(resp: Response | np.ndarray, counts=(1, 2, 1)) -> float:
    """矩陣 → 公式的係數 k：簡單擷取的 OIII 裡，每單位 R 的 Ha 留下多少。"""
    m = resp.matrix if isinstance(resp, Response) else np.asarray(resp, float)
    a = naive_response(counts)
    return float((a[1] @ m[:, 0]) / m[0, 0])


def formula_split(planes: np.ndarray, leak: float = DEFAULT_LEAK, sky_r: float = 0.0,
                  counts=(1, 2, 1)) -> tuple[np.ndarray, np.ndarray]:
    """公式版的分離（PixInsight PixelMath 常見的寫法）：Ha ＝ R；OIII ＝ (nG·G＋nB·B)/(nG＋nB) − k·(R − 天空)。
    扣的是 R 裡天空以上的部分，背景高度不變。OIII 漏進 R 的那一點（約 4～9%）不扣：Ha 通常比 OIII 強好幾倍，影響小。
    k 用 leak_from_response 從矩陣算，或用眼睛調到「只有 Ha 的細絲在 OIII 裡剛好消失、沒有變黑」。"""
    p = np.asarray(planes, np.float32)
    a = naive_response(counts).astype(np.float32)
    o = np.tensordot(a[1], p, axes=1) - np.float32(leak) * (p[0] - np.float32(sky_r))
    return p[0].copy(), o.astype(np.float32)


# ---------------------------------------------------------------------- 分離


def solver(m: np.ndarray, sigma=None) -> tuple[np.ndarray, np.ndarray]:
    """加權最小平方的解算子 A（2×3，F＝A·p）與殘差方向 n（3，殘差＝n·(p/σ)，單位是 σ）。
    sigma：各色版的噪聲（None＝一樣）。"""
    m = np.asarray(m, float)
    s = np.ones(3) if sigma is None else np.asarray(sigma, float)
    w = 1.0 / s ** 2
    mw = m.T * w                                       # MᵀW
    a = np.linalg.solve(mw @ m, mw)
    # W^½·M 兩欄的外積＝跟兩欄都垂直的方向（加權空間裡），殘差投影到它上面
    ms = m / s[:, None]
    n = np.cross(ms[:, 0], ms[:, 1])
    n = n / np.linalg.norm(n)
    return a, n


def unmix(planes: np.ndarray, resp: Response | np.ndarray, sigma=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(3, H, W) 線性 → (Ha, OIII, 殘差)。殘差帶正負號、以各色版噪聲為單位（sigma 沒給時是原始單位）。
    線性，不夾負值（噪聲、扣串擾會有負值，交給後面的去光梯度與拉伸）。"""
    m = resp.matrix if isinstance(resp, Response) else resp
    a, n = solver(m, sigma)
    p = np.asarray(planes, np.float32)
    ha = np.tensordot(a[0].astype(np.float32), p, axes=1)
    o3 = np.tensordot(a[1].astype(np.float32), p, axes=1)
    s = np.ones(3, np.float32) if sigma is None else np.asarray(sigma, np.float32)
    res = np.tensordot((n / s).astype(np.float32), p, axes=1)
    return ha.astype(np.float32), o3.astype(np.float32), res.astype(np.float32)


def naive(planes: np.ndarray, counts=(1, 2, 1)) -> tuple[np.ndarray, np.ndarray]:
    """Photons 的簡單擷取（對照用）。"""
    a = naive_response(counts).astype(np.float32)
    p = np.asarray(planes, np.float32)
    return np.tensordot(a[0], p, axes=1), np.tensordot(a[1], p, axes=1)


def naive_gain(resp: Response | np.ndarray, counts=(1, 2, 1)) -> np.ndarray:
    """簡單擷取對兩條線的響應（2×2）：列＝輸出（Ha、OIII），欄＝線。對角＝訊號倍率、非對角＝串擾。"""
    m = resp.matrix if isinstance(resp, Response) else np.asarray(resp, float)
    return naive_response(counts) @ m


# ---------------------------------------------------------------------- 驗證用的估計


def fit_response(samples: np.ndarray, truth: np.ndarray, extra: np.ndarray | None = None,
                 clip: float = 4.0, iters: int = 4) -> tuple[np.ndarray, dict]:
    """實測響應：每個色版對 [真實 Ha, 真實 OIII, extra…] 做迴歸（extra 放背景多項式、連續光…）。
    samples (N, 3)、truth (N, 2)、extra (N, k)。回傳 (3×2 係數, 資訊)。只有欄內比例有意義
    （兩邊的絕對亮度不同）。離群（星點沒遮乾淨、壞像素）用殘差 MAD 剔除。"""
    x = truth if extra is None else np.column_stack([truth, extra])
    keep = np.ones(len(samples), bool)
    coef = np.zeros((x.shape[1], 3))
    for _ in range(iters):
        coef, *_ = np.linalg.lstsq(x[keep], samples[keep], rcond=None)
        r = samples - x @ coef
        mad = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep], axis=0)), axis=0) + 1e-12
        new = np.all(np.abs(r) < clip * mad, axis=1)
        if new.sum() < x.shape[1] * 3 or (new == keep).all():
            break
        keep = new
    # 兩個真實圖的相關：越像，兩欄越難分開
    t = truth[keep] - truth[keep].mean(axis=0)
    corr = float((t[:, 0] * t[:, 1]).sum() / (np.linalg.norm(t[:, 0]) * np.linalg.norm(t[:, 1]) + 1e-30))
    xs = x[keep] - x[keep].mean(axis=0)
    cond = float(np.linalg.cond(xs[:, :2] / (np.linalg.norm(xs[:, :2], axis=0) + 1e-30)))
    return coef[:2].T.copy(), {"n": int(keep.sum()), "n_total": len(samples), "truth_corr": corr, "cond": cond,
                               "extra_coef": coef[2:].T.copy() if extra is not None else None}


def star_continuum(dual_flux: np.ndarray, ha_flux: np.ndarray, oiii_flux: np.ndarray) -> dict:
    """連續光的常數（星點就是純連續光）：c＝連續光在雙峰三色的比例、kH／kO＝同一份連續光在單色 Ha／OIII 的量
    （都以雙峰三色和為 1 單位）。dual_flux (N, 3)、ha_flux (N,)、oiii_flux (N,)：同一批星的孔徑光通量。
    星的顏色各不相同（溫度），取中位數；星雲的連續光（散射星光）顏色可能不一樣，是近似。"""
    f = np.asarray(dual_flux, float)
    tot = f.sum(axis=1)
    ok = (tot > 0) & np.isfinite(ha_flux) & np.isfinite(oiii_flux)
    c = np.median(f[ok] / tot[ok, None], axis=0)
    return {"c": c / c.sum(), "kH": float(np.median(np.asarray(ha_flux)[ok] / tot[ok])),
            "kO": float(np.median(np.asarray(oiii_flux)[ok] / tot[ok])), "n": int(ok.sum())}


def fit_response_continuum(samples: np.ndarray, truth: np.ndarray, extra: np.ndarray | None, cont: dict,
                           iters: int = 30, clip: float = 4.0) -> tuple[np.ndarray, dict]:
    """實測響應，扣掉連續光的影響。單色答案也含連續光（通帶寬度跟雙峰不同），星雲裡的連續光（散射星光、
    沒解析的暗星）又跟 Ha 的分布相關，fit_response 會把它算進 Ha 欄（NGC7635：Ha 欄的 G 隨發射區門檻
    0.21 → 0.17，越亮越少）。模型（每個分箱 i，C_i＝連續光量，未知）：
        p_i ＝ K·(t_i − k·C_i) ＋ c·C_i ＋ 背景_i
    t＝單色答案 (Ha, OIII)、k＝(kH, kO)、c＝連續光在雙峰三色的方向（star_continuum 從星點量）。
    交替最小平方：固定 K 解每個 C_i（殘差投影到 c − K·k 上）；固定 C 解 K 與背景。C_i 限制 ≥ 0。
    samples (N, 3)、truth (N, 2)、extra (N, m)：背景多項式。回傳 (3×2 K, 資訊)。"""
    p = np.asarray(samples, float)
    t = np.asarray(truth, float)
    x_bg = np.zeros((len(p), 0)) if extra is None else np.asarray(extra, float)
    c = np.asarray(cont["c"], float)
    k = np.array([cont["kH"], cont["kO"]], float)
    K, info0 = fit_response(p, t, extra, clip=clip)
    C = np.zeros(len(p))
    keep = np.ones(len(p), bool)
    hist = []
    for it in range(iters):
        bg = np.linalg.lstsq(x_bg[keep], (p - (t - np.outer(C, k)) @ K.T - np.outer(C, c))[keep], rcond=None)[0] \
            if x_bg.shape[1] else np.zeros((0, 3))
        v = c - K @ k                                   # 每單位連續光，模型扣掉線之後剩在三色的方向
        r = p - t @ K.T - x_bg @ bg
        C = np.maximum((r @ v) / max(float(v @ v), 1e-30), 0.0)
        # 固定 C：(p − c·C) 對 (t − k·C) 與背景迴歸
        y = p - np.outer(C, c)
        xx = np.column_stack([t - np.outer(C, k), x_bg])
        coef = np.linalg.lstsq(xx[keep], y[keep], rcond=None)[0]
        K_new = coef[:2].T
        change = float(np.abs(K_new / K_new.sum(axis=0) - K / K.sum(axis=0)).max())
        K = K_new
        hist.append(change)
        if change < 1e-5:
            break
    frac = float(np.median((np.outer(C, c).sum(axis=1)) / np.maximum(p.sum(axis=1) - (x_bg @ bg).sum(axis=1)
                                                                       if x_bg.shape[1] else p.sum(axis=1), 1e-30)))
    return K, {"iterations": len(hist), "last_change": hist[-1] if hist else float("nan"), "n": int(keep.sum()),
               "continuum_fraction": frac, "C": C, "plain": info0}


def cone_edge(samples: np.ndarray, snr: np.ndarray | None = None, quantile: float = 0.98) -> dict:
    """自我校準 Ha 欄的方向：扣過背景的發射區，資料落在兩欄張成的錐內，純 Ha 的地方是錐的邊緣。
    在色度平面（各色版除以三色和）上資料是一條線段，一端是 Ha 欄、一端是 OIII 欄；Ha 那端（R 多）取高分位數。
    samples (N, 3)：高 SNR 的分箱（扣過背景，三色都要 > 0 才算）。回傳 Ha 方向、線段方向、在邊緣附近的樣本數。
    OIII 那端沒有純 OIII 的地方，量不到（只知道線段的方向）。"""
    s = np.asarray(samples, float)
    tot = s.sum(axis=1)
    ok = tot > 0
    if snr is not None:
        ok &= np.isfinite(snr)
    c = s[ok] / tot[ok, None]
    if len(c) < 20:
        return {"ok": False, "n": int(len(c))}
    xy = c[:, :2]                                       # 色度平面（R、G；B＝1−R−G）
    mu = np.median(xy, axis=0)
    u, sv, vt = np.linalg.svd(xy - mu, full_matrices=False)
    d = vt[0] if vt[0][0] > 0 else -vt[0]               # 往 R 多的方向
    proj = (xy - mu) @ d
    lo, hi = np.quantile(proj, [1 - quantile, quantile])
    edge = mu + hi * d
    ha_dir = np.array([edge[0], edge[1], 1 - edge.sum()])
    width = float(np.median(np.abs((xy - mu) @ vt[1])))
    near = int((proj > hi - 0.05 * (hi - lo)).sum())
    return {"ok": True, "ha_dir": ha_dir, "line_dir": np.array([d[0], d[1], -d.sum()]), "n": int(len(c)),
            "n_edge": near, "span": float(hi - lo), "width": width}


def structure_mode(vectors: np.ndarray, weights: np.ndarray | None = None, width_deg: float = 1.0) -> dict:
    """自我校準 Ha 欄的方向，不受背景影響的版本：用局部結構（高通後的分箱）。
    兩條線的結構都在兩欄張成的平面上；純 Ha 的地方，結構向量正好沿著 Ha 欄（正負號不管），
    有 OIII 的地方則分散在平面上各個方向。所以在平面上看方向角的分布，純 Ha 區是一個尖峰。
    天空、光害梯度、各色版的偏移都被高通拿掉，不用先扣背景（cone_edge 要）。
    vectors (N, 3)：高通後的分箱（只取結構夠強的）；weights：權重（None＝|v|²）。
    回傳 Ha 方向（加總為 1）、資料擬合的平面法線（可以跟曲線矩陣的殘差方向比）、峰值的強度。"""
    v = np.asarray(vectors, float)
    if len(v) < 30:
        return {"ok": False, "n": int(len(v))}
    norm = np.linalg.norm(v, axis=1)
    u = v / norm[:, None]
    u = u * np.where(u.sum(axis=1) < 0, -1, 1)[:, None]        # 正負號折成同一邊
    w = norm ** 2 if weights is None else np.asarray(weights, float)
    # 平面：加權的二階矩，最小的特徵向量是法線
    cov = (u * w[:, None]).T @ u
    ev, vec = np.linalg.eigh(cov)
    normal = vec[:, 0] * (1 if vec[:, 0][0] >= 0 else -1)
    e1, e2 = vec[:, 2], vec[:, 1]
    ang = np.degrees(np.arctan2(u @ e2, u @ e1)) % 180          # 平面上的方向角（0～180，正負號已折）
    bins = np.arange(0, 180 + width_deg, width_deg)
    hist, _ = np.histogram(ang, bins, weights=w)
    k = np.exp(-0.5 * (np.arange(-4, 5) * width_deg / (1.5 * width_deg)) ** 2)
    sm = np.convolve(np.concatenate([hist[-4:], hist, hist[:4]]), k / k.sum(), mode="same")[4:-4]
    peak = (np.argmax(sm) + 0.5) * width_deg
    d = (ang - peak + 90) % 180 - 90                             # 跟峰值的角度差（環狀）
    near = np.abs(d) < 2 * width_deg
    ref = peak + float((d[near] * w[near]).sum() / w[near].sum())
    t = np.radians(ref)
    direc = np.cos(t) * e1 + np.sin(t) * e2
    direc = direc * (1 if direc.sum() > 0 else -1)
    return {"ok": True, "ha_dir": direc / direc.sum(), "normal": normal, "n": int(len(v)),
            "peak_fraction": float(w[near].sum() / w.sum()), "peak_deg": float(ref),
            "planarity": float(ev[0] / ev.sum())}


def highpass_bins(planes: np.ndarray, valid: np.ndarray | None = None, k: int = 4, radius: int = 7) -> np.ndarray:
    """自我校準用的高通分箱：k×k 分箱平均，減掉周圍 (2·radius+1) 個分箱的平均（只算有效的分箱，正規化）。
    無效的分箱（星點、沒資料）是 NaN；不把有效範圍往內侵蝕（星多的視野會整片沒了）。"""
    c, h, w = planes.shape
    hb, wb = h // k, w // k
    ok = np.ones((h, w), bool) if valid is None else np.asarray(valid, bool)
    okb = ok[:hb * k, :wb * k].reshape(hb, k, wb, k)
    n = okb.sum(axis=(1, 3))
    use = n >= 0.75 * k * k
    out = np.full((c, hb, wb), np.nan, np.float32)
    wsum = _box(use.astype(np.float64), radius)
    for i in range(c):
        b = np.where(ok, planes[i], 0)[:hb * k, :wb * k].reshape(hb, k, wb, k).sum(axis=(1, 3)) / np.maximum(n, 1)
        loc = _box(np.where(use, b, 0.0), radius) / np.maximum(wsum, 1e-9)
        out[i] = np.where(use & (wsum > 0.3), b - loc, np.nan)
    return out


def structure_tail(hp: np.ndarray, noise: float | None = None, tile: int = 8, strong: float = 10.0,
                   oned: float = 2.0, min_tiles: int = 5, keep_sigma: float = 3.0) -> dict:
    """自我校準 Ha 欄方向（取代 structure_mode 的峰值）：分區，每一塊用高通向量的主方向，只取最偏 Ha 那端的塊。
    為什麼不取峰值：實際星雲的 Ha 與 OIII 細結構有物理相關（電離前緣、殼層），有 OIII 的地方結構向量集中在
    「Ha＋k·OIII」的方向，比純 Ha 區還多時峰值就跑到混合方向（合成：純 Ha 區 15%、相關 ρ＝0.9 時偏 0.23）。
    做法：每塊（tile×tile 個分箱）對高通向量做 SVD，只用「真正一維」的塊：主成分夠強（> strong×噪聲）、
    第二成分跟噪聲一樣小（< oned×噪聲）。純 Ha 的塊符合；有獨立 OIII 結構的混合塊不管相關多少都有第二成分。
    純 Ha 的塊方向都一樣，在 R 比例上擠成一團；所以找「R 最高、而且 ±2σ 內至少 2×min_tiles 塊」的那一團當錨，
    留下兩側都在 keep_sigma 倍「這塊方向的不確定度」以內的塊，重新置中一次後加權平均。
    - 不用固定取前幾成：一維的塊裡還有 OIII 弱到看不出來的混合區（R 比較低），純 Ha 區小時會混進來
    - 不用最高的幾塊當錨：ρ≈0 時有些塊的 Ha、OIII 起伏剛好反向，主方向比純 Ha 還偏 R，零星分散
    噪聲：兩條線只張成一個平面，每塊的第三奇異值一定是平面外的純噪聲（分箱尺度、含解馬賽克的空間相關），
    取所有塊的中位數當「一個方向的噪聲」。相鄰像素差估的噪聲不可靠：解馬賽克後偏低（合成 CFA：低估約 2.7 倍）、
    星雲紋理多時偏高。noise 有給就用給的（同樣是一個方向的噪聲）。
    **可靠度（合成測試，2026-11-23 定版 strong 10、oned 2.0 後用沒看過的種子跑）**：中位數偏差 0.002～0.003；
    但尾巴不穩：CFA＋陡的紋理功率譜（k⁻³）偏 0.058 或沒有結果、殼層＋k⁻³＋2 倍噪聲＋殘留梯度一起時偏到 0.037；
    門檻（strong、oned）稍微改一點，同一組資料的最大偏差就在 0.003 與失敗之間跳。
    **分不出「沒有純 Ha 區」**：某一區 OIII 以固定的小比例跟著 Ha 走時，它在資料裡跟純 Ha 一樣（合成 OIII/Ha ≥ 0.05：
    偏 0.012～0.045，錨那團的離散 chi 跟有純 Ha 時重疊，不能拿來判斷）。
    偏差兩個方向都有（留出 35 個：R 比例偏高 23 個、偏低 12 個；最大 −0.058 與 +0.037），跨目標不能取極值。
    所以這個結果只當檢查：有 QE 曲線或實測矩陣時用它們（choose_ha_direction），自我校準拿來比對。
    hp：(3, H, W) 高通後的分箱影像（highpass_bins），NaN＝無效。回傳的 chi（錨那團的離散 ÷ 預期誤差）只當參考。"""
    c, h, w = hp.shape
    hb, wb = h // tile, w // tile
    blocks = []
    for i in range(hb):
        for j in range(wb):
            v = hp[:, i * tile:(i + 1) * tile, j * tile:(j + 1) * tile].reshape(3, -1).T
            v = v[np.isfinite(v).all(axis=1)]
            if len(v) < tile * tile // 2:
                continue
            # 先扣塊內平均：要的是塊內的起伏。沒扣的話，殘留梯度的二次項在方框高通後留下的常數偏移
            # 會被當成很強的一維結構（方向＝梯度的顏色；合成 CFA＋殘留梯度偏到 0.06）
            _u, s, vt = np.linalg.svd(v - v.mean(axis=0), full_matrices=False)
            blocks.append((s / np.sqrt(len(v)), vt, len(v)))
    if len(blocks) < min_tiles:
        return {"ok": False, "tiles": 0, "reason": "有效的塊太少"}
    sig = float(np.median([b[0][2] for b in blocks])) if noise is None else float(noise)
    dirs, wts, errs = [], [], []
    for s, vt, n in blocks:
        if s[0] < strong * sig or s[1] > oned * sig:
            continue
        d = vt[0] if vt[0].sum() > 0 else -vt[0]
        if d.sum() <= 0:
            continue
        dirs.append(d / d.sum())
        wts.append(s[0] ** 2)
        errs.append(sig / s[0] / np.sqrt(n) / d.sum())          # 主方向的角度誤差，換到加總為 1 的比例
    base = {"tiles": len(dirs), "blocks": len(blocks), "noise": sig}
    if len(dirs) < min_tiles:
        return {"ok": False, "reason": "一維的塊太少", **base}
    dirs, wts, errs = np.array(dirs), np.array(wts), np.array(errs)
    r = dirs[:, 0]
    e = np.maximum(errs, 1e-4)
    dens = np.array([(np.abs(r - r[i]) < 2 * np.maximum(e, e[i])).sum() for i in range(len(r))])
    cand = np.flatnonzero(dens >= 2 * min_tiles)
    if len(cand) == 0:
        cand = np.flatnonzero(dens >= min_tiles)
    if len(cand) == 0:
        return {"ok": False, "reason": "沒有聚成一團的方向", **base}
    anchor = float(r[cand].max())
    sel = np.flatnonzero(np.abs(r - anchor) < keep_sigma * e)
    for _ in range(3):                                   # 兩側都篩、重新置中
        if len(sel) < min_tiles:
            break
        anchor = float(np.median(r[sel]))
        sel = np.flatnonzero(np.abs(r - anchor) < keep_sigma * e)
    if len(sel) < min_tiles:
        return {"ok": False, "reason": "錨附近的塊太少", **base}
    ha = (dirs[sel] * wts[sel, None]).sum(axis=0) / wts[sel].sum()
    return {"ok": True, "chi": float(np.std(r[sel]) / np.median(e[sel])), "ha_dir": ha / ha.sum(),
            "used": int(len(sel)), "spread": float(np.std(r[sel])), **base}


def choose_ha_direction(tail: dict, curve: Response | None = None, measured: np.ndarray | None = None,
                        tol: float = 0.01) -> tuple[np.ndarray | None, str]:
    """Ha 欄方向用哪一個：實測矩陣（單色當答案，最可靠）＞ QE 曲線 ＞ 自我校準（只有前兩個都沒有時才用，標成未驗證）。
    自我校準跟採用的那個差超過 tol 時寫在說明裡（可能是曲線的相機不對、或資料本身的問題，也可能是自我校準偏了）。"""
    t = tail["ha_dir"] if tail.get("ok") else None
    for name, ref in (("實測矩陣", measured), ("QE 曲線", curve.directions()[:, 0] if curve is not None else None)):
        if ref is None:
            continue
        note = name
        if t is not None:
            diff = float(np.abs(t - ref).max())
            note += f"（自我校準差 {diff:.3f}{'，超過 ' + str(tol) if diff > tol else ''}）"
        return np.asarray(ref, float), note
    if t is not None:
        return t, "自我校準（未驗證：沒有 QE 曲線也沒有實測矩陣；沒有純 Ha 區時會偏向 OIII）"
    return None, f"沒有可用的 Ha 欄（自我校準：{tail.get('reason', '')}）"


def combine_targets(results: list[dict]) -> dict:
    """跨目標累積自我校準的 Ha 欄方向：**只報告分布，不自動取值**。
    原本打算取 R 比例的極值（以為每個目標只會因為殘留的 OIII 往 OIII 偏），但合成留出測試兩邊都偏：
    CFA＋陡紋理偏向 OIII（R −0.058，高估串擾）、CFA＋殼層＋陡紋理＋2 倍噪聲＋梯度偏向 R（+0.037，低估串擾），
    非 CFA 系統性偏 R（+0.001～+0.014）、CFA 多半偏 OIII。所以取極值會選到離群的那個，取中位數也有系統偏差；
    分布交給人看（或之後的實拍驗證決定怎麼取）。只用 ok 的結果。"""
    good = [(i, r) for i, r in enumerate(results) if r.get("ok")]
    if not good:
        return {"ok": False, "n": 0}
    d = np.array([r["ha_dir"] for _i, r in good], float)
    q = np.quantile(d[:, 0], [0.0, 0.25, 0.5, 0.75, 1.0])
    return {"ok": True, "n": len(good), "index": [i for i, _r in good], "ha_dirs": d,
            "r_min": float(q[0]), "r_q1": float(q[1]), "r_median": float(q[2]), "r_q3": float(q[3]), "r_max": float(q[4]),
            "r_spread": float(np.std(d[:, 0]))}


def _box(a: np.ndarray, r: int) -> np.ndarray:
    """方框平均（只用 numpy：兩個方向各做一次累加和）。邊緣用縮小的框。"""
    out = np.asarray(a, np.float64)
    for axis in (0, 1):
        n = out.shape[axis]
        c = np.concatenate([np.zeros_like(np.take(out, [0], axis=axis)), np.cumsum(out, axis=axis)], axis=axis)
        i0 = np.clip(np.arange(n) - r, 0, n)
        i1 = np.clip(np.arange(n) + r + 1, 0, n)
        cnt = (i1 - i0).astype(np.float64)
        shape = [1, 1]
        shape[axis] = n
        out = (np.take(c, i1, axis=axis) - np.take(c, i0, axis=axis)) / cnt.reshape(shape)
    return out


def crosstalk_metrics(ha: np.ndarray, oiii: np.ndarray, valid: np.ndarray | None = None, snr_min: float = 30.0,
                      bin_size: int = 8, radius: int = 12) -> dict:
    """殘差看不到的平面內誤差（串擾）：
    - 下包絡斜率：Ha 亮度分 8 組，每組取 OIII 的 p05，看它隨 Ha 變的斜率（OIII 每單位 Ha）。純 Ha 的區域
      決定下包絡；串擾對的話下包絡是平的。系統性往下＝G/B 的 Ha 串擾高估。用斜率不用比值：天空、背景沒扣乾淨
      的偏移只會讓下包絡整條上下移，不改斜率
    - 結構相關：高通後 OIII 對 Ha 的斜率與相關。殘留的正相關＝串擾低估（Ha 的結構還留在 OIII 裡）。
      真實的 OIII 跟 Ha 本來就有點相關，所以這是「上限」：要跟標準答案或別的方法比較才看得出來
    ha、oiii：同一單位（unmix 的輸出）。valid：可用的像素（沒有星點、在覆蓋範圍內）。"""
    h, w = ha.shape
    hb, wb = h // bin_size, w // bin_size
    v = np.ones((h, w), bool) if valid is None else valid

    def bins(a):
        a = np.where(v, a, 0)[:hb * bin_size, :wb * bin_size]
        return a.reshape(hb, bin_size, wb, bin_size).sum(axis=(1, 3))
    n = bins(np.ones((h, w)))
    full = n >= 0.9 * bin_size ** 2
    bh, bo = bins(ha) / np.maximum(n, 1), bins(oiii) / np.maximum(n, 1)
    # 分箱後的噪聲：相鄰分箱差的 MAD（背景結構大多在大尺度）
    d = np.diff(bh, axis=1)[full[:, :-1] & full[:, 1:]]
    sh = 1.4826 * float(np.median(np.abs(d - np.median(d)))) / np.sqrt(2) + 1e-30
    hp_h = bh - _box(bh, max(1, radius // bin_size * 2))
    hp_o = bo - _box(bo, max(1, radius // bin_size * 2))
    level = bh - np.quantile(bh[full], 0.1)            # 扣掉大致的天空（只用來挑亮的分箱）
    bright = full & (level > snr_min * sh)
    out = {"bins": int(full.sum()), "bright_bins": int(bright.sum()), "ha_bin_noise": float(sh)}
    if bright.sum() >= 80:
        x, y = bh[bright], bo[bright]
        edges = np.quantile(x, np.linspace(0, 1, 9))
        gx, gy = [], []
        for a_, b_ in zip(edges[:-1], edges[1:]):
            m = (x >= a_) & (x <= b_)
            if m.sum() >= 10:
                gx.append(float(np.median(x[m])))
                gy.append(float(np.quantile(y[m], 0.05)))
        if len(gx) >= 4:
            out["env_slope"] = float(np.polyfit(gx, gy, 1)[0])
        xh, yh = hp_h[bright], hp_o[bright]
        out["hp_slope"] = float((xh * yh).sum() / ((xh * xh).sum() + 1e-30))
        out["hp_corr"] = float(np.corrcoef(xh, yh)[0, 1]) if xh.std() > 0 and yh.std() > 0 else float("nan")
    return out


def measured_noise_gain(sep: np.ndarray, nai: np.ndarray, sep_gain: float, naive_gain_: float,
                        sky: np.ndarray, radius: int = 4) -> float:
    """噪聲放大（實測）：同樣的線訊號下，分離後的噪聲 ÷ 簡單擷取的噪聲。>1＝分離比較吵。
    天空區（sky）用高通後的 MAD 量（解馬賽克後噪聲在空間上相關、X-Trans 色版之間也相關，不能從權重推算）。
    sep_gain、naive_gain_：兩者對這條線的訊號倍率（分離＝1，簡單擷取＝naive_gain 的對角）。"""
    def noise(a):
        hp = a - _box(a, radius)
        x = hp[sky]
        return 1.4826 * float(np.median(np.abs(x - np.median(x))))
    return (noise(sep) / sep_gain) / (noise(nai) / naive_gain_)
