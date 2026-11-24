"""寬頻恆星色軌白平衡（studio/locus.py）：合成星場只驗證程式正確（星色＝黑體 × 假設的 RGB 穿透帶）。"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest

from apu_astro.studio import locus

LAM = np.linspace(380, 720, 341)                                   # nm
BANDS = {"R": (610, 35), "G": (530, 35), "B": (465, 30)}          # 中心、σ（nm），假設的彩色相機
G2V = 5772.0


def _planck_photons(T: float) -> np.ndarray:
    lam = LAM * 1e-9
    return 1 / lam ** 4 / np.expm1(1.4388e-2 / (lam * T))           # B_λ·λ（光子數，常數省略）


def _band_flux(T: float, ebv: float = 0.0) -> np.ndarray:
    ext = 10 ** (-0.4 * 3.1 * ebv * (LAM / 550) ** -1.3)
    s = _planck_photons(T) * ext
    return np.array([np.trapezoid(s * np.exp(-0.5 * ((LAM - c) / w) ** 2), LAM) for c, w in BANDS.values()])


@lru_cache(maxsize=None)
def _calibrated(T: float, ebv: float = 0.0) -> tuple:
    """校正後（G2V＝白）的三色比。"""
    return tuple(_band_flux(T, ebv) / _band_flux(G2V))


def _temps(n: int, rng) -> np.ndarray:
    return np.clip(np.exp(rng.normal(np.log(5600), 0.28, n)), 3600, 12000)


def _field(gains=(1.0, 1.0, 1.0), n=420, size=1024, seed=1, fwhm=(3.0, 3.0, 3.0), ebv=0.0, offsets=(0, 0, 0),
           gradient=0.0, noise=0.0008, edge_stars=0, saturate=0):
    """(3, H, W)：觀測到的影像＝校正後的星色 ÷ gains（套 gains 就回到 G2V 白），所以正確的增益就是 gains。"""
    rng = np.random.default_rng(seed)
    T = _temps(n, rng)
    ys, xs = rng.uniform(30, size - 30, n), rng.uniform(30, size - 30, n)
    if edge_stars:
        ys[:edge_stars] = rng.uniform(2, 6, edge_stars)
    amp = 10 ** rng.uniform(-1.3, -0.4, n)                          # G 的峰值 0.05～0.4
    if saturate:
        amp[edge_stars:edge_stars + saturate] = 3.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    img = np.zeros((3, size, size), np.float32)
    cols = np.array([_calibrated(round(float(t), 0), ebv) for t in T]) / np.asarray(gains)[None]
    for c in range(3):
        s = fwhm[c] / 2.3548
        norm = (fwhm[1] / fwhm[c]) ** 2                              # 總光通量不隨 FWHM 變
        for y, x, a, col in zip(ys, xs, amp, cols):
            y0, y1, x0, x1 = int(y) - 15, int(y) + 16, int(x) - 15, int(x) + 16
            y0, x0 = max(y0, 0), max(x0, 0)
            img[c, y0:y1, x0:x1] += (a * col[c] * norm
                                     * np.exp(-((yy[y0:y1, x0:x1] - y) ** 2 + (xx[y0:y1, x0:x1] - x) ** 2) / (2 * s * s)))
    sky = 0.05 + gradient * (xx / size + 0.5 * yy / size)
    img = img + sky[None] + np.asarray(offsets, np.float32)[:, None, None]
    img = img + rng.normal(0, noise, img.shape).astype(np.float32)
    return np.clip(img, 0, 1).astype(np.float32), (ys, xs), cols * np.asarray(gains)[None]


def _true_delta(gains) -> np.ndarray:
    return np.array(locus.gains_to_delta(gains))


def _perp_error(b: locus.Balance, gains) -> float:
    """量到的修正 vs 正確修正，在垂直色軌方向上的差（mag）。"""
    got = np.array(locus.gains_to_delta(b.gains))
    return float((got - _true_delta(gains)) @ b.locus.normal)


def test_blackbody_locus_is_nearly_straight():
    """色軌直不直：4000–10000K 偏離直線多少（這組假設的穿透帶下），紅化方向跟色軌的夾角。"""
    T = np.geomspace(4000, 10000, 40)
    c = np.array([_calibrated(t) for t in T])
    x, y = locus.colors(c)
    loc = locus.fit_locus(x, y, bootstrap=0, clip=100)
    dev = np.abs((np.column_stack([x, y]) - np.median(np.column_stack([x, y]), 0)) @ loc.normal)
    r0 = np.array(locus.colors(np.array([_calibrated(G2V, 0.0)])))[:, 0]
    r1 = np.array(locus.colors(np.array([_calibrated(G2V, 0.5)])))[:, 0]
    red = (r1 - r0) / np.linalg.norm(r1 - r0)
    angle = np.degrees(np.arcsin(abs(red @ loc.normal)))
    print(f"\n黑體色軌偏離直線最大 {dev.max():.4f} mag；紅化向量與色軌夾角 {angle:.2f}°")
    assert abs(loc.offset) < 0.02                  # G2V 在色軌上
    assert dev.max() < 0.03
    assert angle < 5


@pytest.mark.parametrize("gains", [(1.3, 1.0, 0.8), (0.85, 1.0, 1.25)])
def test_tint_recovered(gains):
    img, *_ = _field(gains)
    b = locus.balance(img)
    assert b.locus.n > 100
    assert abs(_perp_error(b, gains)) < 0.01
    assert b.temperature is None


def test_full_gains_with_reference():
    """色溫軸給了基準（設定檔）時，兩個軸都還原。"""
    gains = (1.3, 1.0, 0.8)
    img, (ys, xs), cal = _field(gains)
    first = locus.balance(img)
    # 基準要用同一套篩選（SNR、飽和）下的星：篩選本身偏某些顏色，實拍累積的基準也是這樣來的
    near = [int(np.argmin((ys - y) ** 2 + (xs - x) ** 2)) for y, x in zip(first.phot.y, first.phot.x)]
    cx, cy = locus.colors(cal[near])
    ref = float(np.median(np.column_stack([cx, cy]) @ first.locus.direction))
    b = locus.balance(img, along_ref=ref)
    got = np.array(locus.gains_to_delta(b.gains))
    assert np.abs(got - _true_delta(gains)).max() < 0.02


def test_along_shift_invisible_perpendicular_shift_measured():
    """沿色軌的偏移量不到（色偏軸的修正不變）；垂直的偏移量得到。"""
    base, *_ = _field()
    b0 = locus.balance(base)
    d, n = b0.locus.direction, b0.locus.normal
    g_along = locus.delta_to_gains(*(-0.3 * d))          # 觀測色指數沿色軌移 0.3 mag
    assert abs(locus.balance(_field(g_along)[0]).tint - b0.tint) < 0.01
    g_perp = locus.delta_to_gains(*(-0.15 * n))          # 垂直移 0.15 mag
    b = locus.balance(_field(g_perp)[0])
    assert abs(_perp_error(b, g_perp)) < 0.01
    assert abs((b.tint - b0.tint) + 0.15) < 0.01          # 觀測移了 +0.15 → 修正 −0.15


def test_rejects_saturated_and_edge_stars():
    img, *_ = _field(edge_stars=12, saturate=8)
    ph = locus.photometry(img)
    assert ph.rejected["saturated"] + ph.rejected["edge"] > 0
    tops = img.reshape(3, -1).max(axis=1)
    for y, x in zip(ph.y, ph.x):
        yi, xi = int(round(y)), int(round(x))
        assert all(img[c, yi - 1:yi + 2, xi - 1:xi + 2].max() <= locus.SAT_FRACTION * tops[c] for c in range(3))
    assert (ph.y > 8).all()


def test_low_snr_rejected():
    img, *_ = _field(noise=0.004)
    ph = locus.photometry(img)
    assert ph.rejected["low_snr"] > 0
    assert (ph.snr >= locus.SNR_MIN).all()


def test_reddening_barely_moves_tint():
    gains = (1.2, 1.0, 0.9)
    a = locus.balance(_field(gains)[0])
    b = locus.balance(_field(gains, ebv=0.4)[0])
    assert abs(a.tint - b.tint) < 0.02


def test_unequal_fwhm():
    """R 的 FWHM 比 G 大 15%：孔徑依最大的 FWHM，色偏軸誤差 < 0.01 mag。"""
    gains = (1.3, 1.0, 0.8)
    img, *_ = _field(gains, fwhm=(3.45, 3.0, 3.0))
    b = locus.balance(img)
    assert b.phot.fwhm[0] > 1.1 * b.phot.fwhm[1]
    assert abs(_perp_error(b, gains)) < 0.01
    # curve of growth：1.5 → 3×FWHM 色指數的變化（中位數）也要小
    assert np.abs(np.median(b.phot.cog, axis=0)).max() < 0.02


def test_gradient_and_channel_offsets():
    """殘留的線性梯度＋各通道各自的背景偏移：局部背景環扣得掉。"""
    gains = (1.3, 1.0, 0.8)
    clean = locus.balance(_field(gains)[0])
    dirty = locus.balance(_field(gains, gradient=0.05, offsets=(0.01, -0.005, 0.02))[0])
    assert abs(_perp_error(dirty, gains)) < 0.01
    assert abs(dirty.tint - clean.tint) < 0.01


def test_gain_delta_roundtrip():
    g = (1.37, 1.0, 0.72)
    assert np.allclose(locus.delta_to_gains(*locus.gains_to_delta(g)), g)


def test_classify_angle_bands():
    """ASI183MC 實拍的三群（51°、62°、89°）各落在自己的區間；中間的空隙、誤差跨出區間的都說分不出來。"""
    assert locus.classify_angle(51.4) == "broadband"
    assert locus.classify_angle(62.4) == "triband"
    assert locus.classify_angle(89.1) == "dualband"
    assert locus.classify_angle(56.5) == "unknown"
    assert locus.classify_angle(77.0) == "unknown"
    assert locus.classify_angle(54.3, 2.0) == "unknown"


def test_detect_filter_matches_full_resolution():
    """縮小 2 倍量的色軌方向跟完整解析度一樣（合成黑體星場）；單色、沒有星的回 unknown。"""
    img, _pos, _cols = _field(fwhm=(5.0, 5.0, 5.0), size=1200, n=500)
    full = locus.balance(img).locus
    g = locus.detect_filter(img)
    assert g.n >= locus.DETECT_MIN_STARS
    assert abs(g.angle - locus.locus_angle(full)) < 1.5
    assert g.angle_err < 1.0
    assert g.kind == locus.classify_angle(g.angle, g.angle_err)
    assert locus.detect_filter(img[0]).kind == "unknown"
    flat = np.full((3, 200, 200), 0.1, np.float32)
    assert locus.detect_filter(flat).kind == "unknown"


def test_color_cal_locus_mode_fixes_tint_keeps_star_temperature():
    """校色的「色軌」模式：色偏軸照色軌修（再扣對照參考定的固定修正）；色溫軸＝依星點顏色＋依濾鏡的固定修正。"""
    from apu_astro.studio.tools import Ctx, State, get
    from apu_astro.studio.tools import color as tcolor
    gains = (1.25, 1.0, 0.8)
    img, _pos, _cols = _field(gains=gains, seed=3)
    tool = get("color_cal")
    ctx = Ctx(1.0)
    p = {**tool.defaults(), "balance": "locus", "neutralize": False}
    out = tool.run(State({"main": img}, {"main": "linear"}), p, "auto", None, ctx)
    info = ctx.view["locus"]
    assert info["gains"] is not None and not out.warnings
    bias = tcolor.LOCUS_TINT_BIAS if info["angle"] < tcolor.LOCUS_DUAL_ANGLE else 0.0
    assert info["tint"] == pytest.approx(info["tint_raw"] - bias)
    loc = locus.balance(out.layers["main"]).locus
    assert abs(loc.offset + bias) < 0.01                 # 修完色軌離原點剛好是固定修正量
    stars = np.array(locus.gains_to_delta(ctx.stats[("balance", "main")].gains))
    d_new = np.array(locus.gains_to_delta(info["gains"]))
    temp = tcolor.LOCUS_TEMP_BIAS.get(info["kind"], 0.0)
    assert abs((d_new - stars) @ loc.direction - temp) < 0.005


def test_color_cal_locus_falls_back_without_stars():
    from apu_astro.studio.tools import Ctx, State, get
    rng = np.random.default_rng(0)
    img = (0.1 + 0.01 * rng.standard_normal((3, 120, 160))).astype(np.float32)
    tool = get("color_cal")
    out = tool.run(State({"main": img}, {"main": "linear"}), {**tool.defaults(), "balance": "locus"}, "auto", None,
                   Ctx(1.0))
    assert any("色軌" in str(w) for w in out.warnings)
    assert np.isfinite(out.layers["main"]).all()


@pytest.mark.parametrize("mode", ["locus", "stars", "none"])
def test_fits_export_records_white_balance(tmp_path, mode):
    """出圖 FITS 的標頭記下白平衡：倍率（G＝1）、來源；色軌模式加色偏、濾鏡類別、散佈。不做白平衡就不寫。"""
    from astropy.io import fits
    from apu_astro.studio import export
    from apu_astro.studio.tools import Ctx, State, get
    img, _pos, _cols = _field(gains=(1.25, 1.0, 0.8), seed=3)
    tool = get("color_cal")
    ctx = Ctx(1.0)
    out = tool.run(State({"main": img}, {"main": "linear"}), {**tool.defaults(), "balance": mode}, "auto", None, ctx)
    cards = export.wb_cards(out.notes)
    path = tmp_path / "x.fits"
    export.save(np.zeros((3, 8, 8), np.float32), path, export.ExportOptions(), fits.Header({"OBJECT": "M42"}),
                out.layers["main"], cards)
    h = fits.getheader(path)
    assert h["OBJECT"] == "M42"
    if mode == "none":
        assert "APUWB_R" not in h
        return
    g = ctx.view["gains"]
    assert h["APUWB_R"] == pytest.approx(g[0] / g[1], rel=1e-5)
    assert h["APUWB_B"] == pytest.approx(g[2] / g[1], rel=1e-5)
    assert h["APUWBSRC"] == mode and h["APUWBVER"] == export.WB_VERSION
    if mode == "locus":
        assert h["APUWBTNT"] == pytest.approx(ctx.view["locus"]["tint"], abs=1e-4)
        assert h["APUWBPRF"] in ("broadband", "triband", "dualband", "unknown") and h["APUWBRES"] > 0
    else:
        assert "APUWBTNT" not in h
