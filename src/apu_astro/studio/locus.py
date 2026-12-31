"""寬頻 RGB 的恆星色軌（stellar locus）白平衡：不解星、不用星表。

只有 R、G、B 三個通道時，恆星在 (B−G, G−R) 圖上幾乎排成一條直線（Wien 近似下兩個色指數都跟 1/T 成線性），
星際紅化的方向也幾乎沿著這條線。所以白平衡拆成兩個軸：
- 色偏軸（垂直色軌，綠↔洋紅）：白點定義成 G2V，校正後色軌必定通過原點 → 擬合出的直線離原點多遠，
  就是這張圖要修的色偏。每張圖自己就量得到
- 色溫軸（沿色軌，藍↔黃）：量不到（星的平均溫度每個天區不同，紅化也沿這個方向）。要外部基準：
  濾鏡設定檔（along_ref：校正後「中位數星」在色軌上的位置）、經驗累積、airmass 修正
增益在色指數空間裡只是平移：x＝B−G 平移 −2.5·log(gB/gG)、y＝G−R 平移 −2.5·log(gG/gR)。

用在兩個地方：校色的「色軌（實驗）」（tools/color.py 的 locus_gains：色偏軸用這裡量的，色溫軸照依星點顏色）；
detect_filter 從色軌方向猜濾鏡，開檔時給介面提示用。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import psf

APERTURE = 2.0          # 孔徑半徑＝三色中最大的 FWHM 的倍數
ANNULUS = (3.5, 5.5)    # 背景環（FWHM 的倍數）
COG = (1.5, 3.0)        # curve of growth 檢查的兩個孔徑
SAT_FRACTION = 0.75     # 任一色版峰值超過「該色版上限」的這個比例就排除
SNR_MIN = 50.0          # 三色都要超過（0.02 mag 約要 SNR 50）


# ---------------------------------------------------------------------- 測光


@dataclass
class Photometry:
    y: np.ndarray
    x: np.ndarray
    flux: np.ndarray            # (N, 3)
    snr: np.ndarray             # (N, 3)
    fwhm: tuple[float, float, float]
    radius: float               # 孔徑半徑（px）
    cog: np.ndarray             # (N, 2)：孔徑 COG[0]→COG[1] 時 (B−G, G−R) 的變化
    rejected: dict = field(default_factory=dict)


def channel_fwhm(planes: np.ndarray, ys, xs, radius) -> tuple[float, float, float]:
    """各色版的 FWHM（同一批星、各自量二階矩，取中位數）。"""
    out = []
    for c in planes:
        _y, _x, cov = psf.measure_stars(np.asarray(c, np.float32), positions=(ys, xs, radius))
        if len(cov) == 0:
            out.append(float("nan"))
            continue
        ev = np.linalg.eigvalsh(cov)
        out.append(float(np.median(2.3548 * np.sqrt(np.maximum(ev.mean(axis=1), 1e-6)))))
    return tuple(out)


def _aperture(cut: np.ndarray, d: np.ndarray, r: float, ann: tuple[float, float]) -> tuple[float, float, int, int]:
    ring = cut[(d >= ann[0]) & (d < ann[1])]
    bg = float(np.median(ring))
    sig = 1.4826 * float(np.median(np.abs(ring - bg)))
    inside = d <= r
    return float((cut[inside] - bg).sum()), sig, int(inside.sum()), int(ring.size)


def photometry(planes: np.ndarray, aperture: float = APERTURE, annulus=ANNULUS, sat_fraction: float = SAT_FRACTION,
               snr_min: float = SNR_MIN, max_stars: int = 5000) -> Photometry:
    """孔徑測光（三色各自，扣局部背景環的中位數）。星：psf.measure_stars 挑的孤立、沒飽和的星；
    再排除任一色版峰值 > sat_fraction × 上限、背景環碰到邊緣或沒資料（0）、任一色版 SNR < snr_min 的。
    SNR 只算背景噪聲（master 沒有增益資訊，量不到光子噪聲），亮星的 SNR 會高估。"""
    p = np.asarray(planes, np.float32)
    L = p.mean(axis=0)
    ys, xs, _cov, rad = psf.pick_stars(L, max_stars)
    fw = channel_fwhm(p, ys, xs, rad)
    f_max = float(np.nanmax(fw)) if np.isfinite(fw).any() else 3.0
    r = aperture * f_max
    ann = (annulus[0] * f_max, annulus[1] * f_max)
    r_cog = (COG[0] * f_max, COG[1] * f_max)
    R = int(np.ceil(max(ann[1], r_cog[1]))) + 1
    tops = [float(c.max()) for c in p]
    h, w = L.shape
    rej = {"saturated": 0, "edge": 0, "low_snr": 0}
    out_y, out_x, out_f, out_s, out_c = [], [], [], [], []
    for y, x in zip(ys, xs):
        yi, xi = int(round(y)), int(round(x))
        if yi < R or xi < R or yi >= h - R or xi >= w - R:
            rej["edge"] += 1
            continue
        cut = p[:, yi - R:yi + R + 1, xi - R:xi + R + 1]
        if (cut == 0).any():                                    # 疊圖邊上沒資料的地方
            rej["edge"] += 1
            continue
        if any(float(cut[c, R - 1:R + 2, R - 1:R + 2].max()) > sat_fraction * tops[c] for c in range(3)):
            rej["saturated"] += 1
            continue
        yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
        d = np.hypot(yy - (y - yi), xx - (x - xi))
        f, s = np.zeros(3), np.zeros(3)
        fc = np.zeros((2, 3))
        for c in range(3):
            flux, sig, n_ap, n_ann = _aperture(cut[c], d, r, ann)
            f[c] = flux
            s[c] = flux / max(sig * np.sqrt(n_ap * (1 + n_ap / max(n_ann, 1))), 1e-30)
            for k, rr in enumerate(r_cog):
                fc[k, c] = _aperture(cut[c], d, rr, ann)[0]
        if (s < snr_min).any() or (f <= 0).any() or (fc <= 0).any():
            rej["low_snr"] += 1
            continue
        out_y.append(y)
        out_x.append(x)
        out_f.append(f)
        out_s.append(s)
        c0, c1 = colors(fc[0][None]), colors(fc[1][None])
        out_c.append(np.array([c1[0][0] - c0[0][0], c1[1][0] - c0[1][0]]))
    return Photometry(np.array(out_y), np.array(out_x), np.array(out_f).reshape(-1, 3), np.array(out_s).reshape(-1, 3),
                      fw, r, np.array(out_c).reshape(-1, 2), rej)


def colors(flux: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3) 光通量 → (B−G, G−R)，星等。"""
    f = np.asarray(flux, float)
    return -2.5 * np.log10(f[:, 2] / f[:, 1]), -2.5 * np.log10(f[:, 1] / f[:, 0])


# ---------------------------------------------------------------------- 色軌


@dataclass
class Locus:
    n: int
    direction: np.ndarray       # 沿色軌的單位向量 (dx, dy)，往紅（x、y 變大）
    normal: np.ndarray          # 垂直色軌的單位向量
    offset: float               # 直線離原點的距離（帶正負號，沿 normal）；校正後應為 0
    along: float                # 星的中位數在色軌上的位置（沿 direction，從原點量）
    scatter: float              # 垂直殘差的 robust σ（mag）
    curvature: float            # 垂直殘差對沿線位置的二次項係數（mag / mag²）
    offset_err: float = float("nan")
    along_err: float = float("nan")


def fit_locus(x: np.ndarray, y: np.ndarray, clip: float = 3.0, iters: int = 5, bootstrap: int = 200,
              seed: int = 0) -> Locus:
    """總最小平方直線（垂直距離），sigma clipping 去掉雙星、離群點；bootstrap 估 offset、along 的誤差。"""
    pts = np.column_stack([x, y]).astype(float)
    keep = np.isfinite(pts).all(axis=1)
    if not keep.any():  # 不然先對空陣列取中位數（Mean of empty slice 警告）、SVD 再丟 IndexError；呼叫的地方本來就接例外
        raise ValueError("色軌沒有量到星")

    def solve(sel):
        q = pts[sel]
        c = np.median(q, axis=0)
        _u, _s, vt = np.linalg.svd(q - c, full_matrices=False)
        d = vt[0] if vt[0].sum() > 0 else -vt[0]
        n = np.array([-d[1], d[0]])
        return c, d, n

    c, d, n = solve(keep)
    for _ in range(iters):
        r = (pts - c) @ n
        s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep])))
        new = np.isfinite(pts).all(axis=1) & (np.abs(r - np.median(r[keep])) < clip * max(s, 1e-4))
        if new.sum() < 10 or (new == keep).all():
            break
        keep = new
        c, d, n = solve(keep)
    q = pts[keep]
    t = (q - c) @ d
    r = (q - c) @ n
    curv = float(np.polyfit(t, r, 2)[0]) if len(t) >= 10 else float("nan")
    loc = Locus(int(keep.sum()), d, n, float(c @ n), float(np.median(q @ d)),
                float(1.4826 * np.median(np.abs(r - np.median(r)))), curv)
    if bootstrap and keep.sum() >= 10:
        rng = np.random.default_rng(seed)
        idx = np.flatnonzero(keep)
        offs, alns = [], []
        for _ in range(bootstrap):
            sel = np.zeros(len(pts), bool)
            sel[rng.choice(idx, len(idx))] = True
            cc, dd, nn = solve(sel)
            nn = nn if nn @ n > 0 else -nn
            dd = dd if dd @ d > 0 else -dd
            offs.append(cc @ nn)
            alns.append(np.median(pts[sel] @ dd))
        loc.offset_err, loc.along_err = float(np.std(offs)), float(np.std(alns))
    return loc


def delta_to_gains(dx: float, dy: float) -> tuple[float, float, float]:
    """色指數的修正量 (Δ(B−G), Δ(G−R)) → 三色增益（G＝1）。x' ＝ x − 2.5·log gB、y' ＝ y + 2.5·log gR。"""
    return 10 ** (0.4 * dy), 1.0, 10 ** (-0.4 * dx)


def gains_to_delta(gains) -> tuple[float, float]:
    gr, gg, gb = (float(g) for g in gains)
    return -2.5 * np.log10(gb / gg), -2.5 * np.log10(gg / gr)


@dataclass
class Balance:
    gains: tuple[float, float, float]       # 乘到 R、G、B（G＝1）
    tint: float                             # 色偏軸的修正（mag，沿 normal）
    temperature: float | None               # 色溫軸的修正（mag，沿 direction）；沒有基準時 None
    locus: Locus
    phot: Photometry


def balance(planes: np.ndarray, along_ref: float | None = None, **kw) -> Balance:
    """量一張圖：色偏軸一定修；along_ref（校正後中位數星在色軌上的位置，從設定檔或經驗累積來）有給才修色溫軸。"""
    ph = photometry(planes, **kw)
    x, y = colors(ph.flux)
    loc = fit_locus(x, y)
    tint = -loc.offset
    delta = tint * loc.normal
    temp = None
    if along_ref is not None:
        # 先修色偏，中位數星的沿線位置不變（normal ⟂ direction）
        temp = float(along_ref - loc.along)
        delta = delta + temp * loc.direction
    return Balance(delta_to_gains(*delta), float(tint), temp, loc, ph)


# ---------------------------------------------------------------------- 認濾鏡
# 色軌方向（(B−G, G−R) 圖上往紅的角度）跟濾鏡的通帶有關，跟目標、光害、色偏無關（增益只平移、不轉方向）。
# ASI183MC 實拍 20 張（2026-11-24，tools/validate_locus.py；縮小 2 倍量的偏差 ≤ 3.4°）：
#   寬頻（沒有濾鏡）51.4 ± 0.7°（3 張）；Antlia Triband RGB Ultra 這一類 62.4 ± 1.2°（7 張）；
#   Antlia ALP-T 雙峰這一類 89.1 ± 0.3°（10 張）。其他相機、濾鏡還沒量過 → 區間留空隙，落在中間就說「分不出來」
FILTER_BANDS = {"broadband": (35.0, 55.5), "triband": (57.5, 72.0), "dualband": (82.0, 97.0)}
DETECT_BIN = 2          # 縮小倍率（每張 3～6 秒；3 倍時 IC434 偏到 67°）
DETECT_MIN_STARS = 60


@dataclass
class FilterGuess:
    kind: str               # broadband／triband／dualband／unknown
    angle: float            # 色軌方向（度）
    angle_err: float        # bootstrap（度）
    n: int


def locus_angle(loc: Locus) -> float:
    return float(np.degrees(np.arctan2(loc.direction[1], loc.direction[0])))


def classify_angle(angle: float, err: float = 0.0) -> str:
    """色軌方向 → 濾鏡種類；誤差範圍跨出區間（或落在空隙）就是 unknown。"""
    for kind, (lo, hi) in FILTER_BANDS.items():
        if lo <= angle - err and angle + err <= hi:
            return kind
    return "unknown"


def detect_filter(planes: np.ndarray, bin_factor: int = DETECT_BIN, seed: int = 0) -> FilterGuess:
    """從星色排成的方向猜濾鏡（彩色相機的 master）。只用來提示，不改任何處理。"""
    p = np.asarray(planes, np.float32)
    if p.ndim != 3 or p.shape[0] < 3:
        return FilterGuess("unknown", float("nan"), float("nan"), 0)
    p = p[:3]
    k = max(int(bin_factor), 1)
    if k > 1:
        c, h, w = p.shape
        h, w = h // k * k, w // k * k
        p = p[:, :h, :w].reshape(c, h // k, k, w // k, k).mean(axis=(2, 4))
    try:
        ph = photometry(p, snr_min=30.0, max_stars=1500)
    except Exception:  # noqa: BLE001  找不到星之類：當作分不出來
        return FilterGuess("unknown", float("nan"), float("nan"), 0)
    if len(ph.flux) < DETECT_MIN_STARS:
        return FilterGuess("unknown", float("nan"), float("nan"), len(ph.flux))
    x, y = colors(ph.flux)
    loc = fit_locus(x, y, bootstrap=0)
    ang = locus_angle(loc)
    # 方向的 bootstrap（只重算 SVD，很快）
    pts = np.column_stack([x, y])
    keep = np.isfinite(pts).all(axis=1)
    r = (pts - np.median(pts[keep], axis=0)) @ loc.normal
    keep &= np.abs(r - np.median(r[keep])) < 3 * max(loc.scatter, 1e-4)
    q = pts[keep]
    rng = np.random.default_rng(seed)
    angs = []
    for _ in range(100):
        s = q[rng.integers(0, len(q), len(q))]
        d = np.linalg.svd(s - np.median(s, axis=0), full_matrices=False)[2][0]
        d = d if d @ loc.direction > 0 else -d
        angs.append(np.degrees(np.arctan2(d[1], d[0])))
    err = float(np.std(angs))
    return FilterGuess(classify_angle(ang, err), ang, err, loc.n)
