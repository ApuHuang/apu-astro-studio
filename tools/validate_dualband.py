"""雙峰 Ha／OIII 線性分離的實拍驗證（studio/dualband.py）。

    .venv\\Scripts\\python tools\\validate_dualband.py --dual 雙峰彩色master.fits --ha 單色Ha.fits --oiii 單色OIII.fits \\
        [--sensor 型號 | --qe "Ha=r,g,b;OIII=r,g,b[;Hb=r,g,b]"] [--tri-band] [--counts 1,2,1] [--continuum 連續光濾鏡master]
        [--out output/dualband/<名稱>]

做的事：
1. 單色 master 對齊到雙峰 master 的座標（Photons register：相似變換＋fit_distortion 的畸變多項式）、星點大小調成一樣
2. 星點遮罩（含暗星）、背景用 3 階多項式（Photons 的 local normalization 也是 3 階，梯度不是平面）
3. (a) 分離後的 OIII／Ha 對真實的殘差（跟 Photons 的簡單擷取並排）
   (b) 用單色當答案反推實測的串擾矩陣（只用高面亮度的發射區），跟曲線算的比欄內比例
   (c) 自我校準：只用雙峰資料找錐的邊緣（純 Ha），估 Ha 欄方向，跟 (b) 比
4. 串擾指標（殘差圖看不到的平面內誤差）、實測噪聲放大、連續光的影響
輸出：report.md、summary.json、殘差圖 PNG、分離後的 Ha／OIII FITS。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

from apu_astro.studio import dualband as db
from apu_astro.studio import io as sio

POLY_DEGREE = 3
EN = {"簡單擷取": "naive", "曲線矩陣": "curve", "實測矩陣": "measured"}


# ---------------------------------------------------------------------- 讀檔、對齊


def load(path: Path) -> tuple[np.ndarray, object]:
    img, hdr = sio.load_image(path)
    return np.asarray(img, np.float32), hdr


def mono(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else img.mean(axis=0)


def detect(img: np.ndarray):
    from apu_photons import stars as pstars
    return pstars.detect(np.asarray(img, np.float32), None)


def expected_scale(src_hdr, ref_hdr) -> float | None:
    """src 的 1 px 等於 ref 的幾 px（header 的 FOCALLEN、XPIXSZ；缺一個就 None）。"""
    try:
        s = float(src_hdr["XPIXSZ"]) / float(src_hdr["FOCALLEN"])
        r = float(ref_hdr["XPIXSZ"]) / float(ref_hdr["FOCALLEN"])
        return s / r
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None


def register_to(src: np.ndarray, ref: np.ndarray, log, scale: float | None = None) -> tuple[np.ndarray, dict]:
    """把 src（單色）對齊到 ref（雙峰亮度）的座標。回傳（重取樣後的影像, 資訊）；對不到的地方是 NaN。
    不同望遠鏡時（scale 從 header 算）兩邊視野差很多：Photons register 的三角形只用最亮的 25 顆，src 視野大的話
    大多落在 ref 視野外 → 只用 src 上「ref 視野那麼大」的一塊裡的星，先試中央，不行再分區掃。"""
    from apu_photons import register as preg
    s, r = detect(src), detect(ref)
    sxy, rxy = np.column_stack([s.x, s.y]), np.column_stack([r.x, r.y])
    windows = [None]
    if scale is not None and scale > 1.15:
        h, w = src.shape
        wh, ww = min(h, 1.3 * ref.shape[0] / scale), min(w, 1.3 * ref.shape[1] / scale)
        cys = np.linspace(wh / 2, h - wh / 2, 5)
        cxs = np.linspace(ww / 2, w - ww / 2, 5)
        cands = sorted(((cy, cx) for cy in cys for cx in cxs), key=lambda c: (c[0] - h / 2) ** 2 + (c[1] - w / 2) ** 2)
        windows = [(cy, cx, wh, ww) for cy, cx in cands]
    m = rms = None
    last = None
    for win in windows:
        sel = np.ones(len(sxy), bool) if win is None else (
            (np.abs(sxy[:, 1] - win[0]) < win[2] / 2) & (np.abs(sxy[:, 0] - win[1]) < win[3] / 2))
        if sel.sum() < 8:
            continue
        try:
            m, rms, _i, _j = preg.register(sxy[sel], rxy, expected_scale=scale, max_residual=5.0)
            break
        except preg.RegistrationError as e:
            last = e
    if m is None:
        raise last or RuntimeError("對不齊")
    info = {"scale": preg.scale_of(m), "expected_scale": scale, "rms_similarity": rms, "stars_src": len(s.x),
            "stars_ref": len(r.x)}
    dist = preg.fit_distortion(sxy, rxy, m, src.shape, ref.shape)
    inv_m = np.linalg.inv(m)
    if dist is not None:
        d, rms_d, _i, _j = dist
        info.update(rms_distortion=rms_d, distortion_max_px=d["max"])
    log(f"  對齊：倍率 {info['scale']:.4f}、相似變換殘差 {rms:.3f} px"
        + (f"、加畸變 {info['rms_distortion']:.3f} px（最大修正 {info['distortion_max_px']:.2f} px）" if dist else "、沒有用畸變修正"))
    h, w = ref.shape
    out = np.full((h, w), np.nan, np.float32)
    xs = np.arange(w, dtype=np.float64)
    for y0 in range(0, h, 256):
        y1 = min(h, y0 + 256)
        gy, gx = np.meshgrid(np.arange(y0, y1, dtype=np.float64), xs, indexing="ij")
        pts = np.column_stack([gx.ravel(), gy.ravel()])
        sp = preg.apply(inv_m, pts)
        if dist is not None:
            sp = sp + preg._poly(dist[0]["inv"], pts, ref.shape)
        vals = ndimage.map_coordinates(src, [sp[:, 1], sp[:, 0]], order=3, mode="constant", cval=np.nan)
        inside = (sp[:, 0] >= 1) & (sp[:, 0] <= src.shape[1] - 2) & (sp[:, 1] >= 1) & (sp[:, 1] <= src.shape[0] - 2)
        vals[~inside] = np.nan
        out[y0:y1] = vals.reshape(y1 - y0, w)
    return out, info


def fwhm_of(img: np.ndarray) -> float:
    a = np.nan_to_num(img, nan=float(np.nanmedian(img)))
    f = detect(a).fwhm
    return float(f) if np.isfinite(f) else float("nan")


def blur_to(img: np.ndarray, fwhm: float, target: float) -> np.ndarray:
    if not (np.isfinite(fwhm) and np.isfinite(target)) or target <= fwhm + 1e-3:
        return img
    s = np.sqrt(target ** 2 - fwhm ** 2) / 2.3548
    nan = ~np.isfinite(img)
    a = ndimage.gaussian_filter(np.where(nan, 0, img), s)
    wgt = ndimage.gaussian_filter((~nan).astype(np.float32), s)
    out = a / np.maximum(wgt, 1e-6)
    out[nan] = np.nan
    return out.astype(np.float32)


# ---------------------------------------------------------------------- 遮罩、背景、分箱


def robust_sigma(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return 1.4826 * float(np.median(np.abs(x - np.median(x)))) if x.size else float("nan")


def star_mask(images: list[np.ndarray], fwhm: float, threshold: float = 3.0) -> np.ndarray:
    """星點遮罩（含暗星）：DAOStarFinder 找點光源（sharpness／roundness 篩掉星雲的延展結構；用細結構的高通找的話，
    星雲紋理整片被當成星），每顆畫一個圓，半徑依峰值：1×FWHM 起（高斯星 94% 的光在裡面），每亮 10 倍多 0.8×FWHM
    （最多 40 px）。以前 2×FWHM 起：NGC7635（銀河裡、3σ 找到 1.9 萬顆）三張聯集蓋掉 82%。"""
    from photutils.detection import DAOStarFinder
    out = None
    for img in images:
        a = np.nan_to_num(img, nan=float(np.nanmedian(img))).astype(np.float32)
        sub = a - ndimage.median_filter(a[::4, ::4], size=9).repeat(4, 0).repeat(4, 1)[:a.shape[0], :a.shape[1]]
        hp = sub - ndimage.gaussian_filter(sub, 2 * fwhm)
        sig = robust_sigma(hp[::3, ::3])
        tbl = DAOStarFinder(threshold * sig, fwhm, sharplo=0.2, sharphi=1.0, roundlo=-0.8, roundhi=0.8)(sub)
        m = np.zeros(a.shape, bool)
        if tbl is not None and len(tbl):
            xc = "x_centroid" if "x_centroid" in tbl.colnames else "xcentroid"
            xs, ys = np.asarray(tbl[xc], float), np.asarray(tbl[xc.replace("x", "y", 1)], float)
            peak = np.asarray(tbl["peak"], float)
            r = np.minimum(40, fwhm * (1 + 0.8 * np.log10(np.maximum(peak / (threshold * sig), 1))))
            h, w = a.shape
            for x, y, rr in zip(xs, ys, r):
                R = int(np.ceil(rr))
                y0, y1, x0, x1 = max(0, int(y) - R), min(h, int(y) + R + 1), max(0, int(x) - R), min(w, int(x) + R + 1)
                yy, xx = np.mgrid[y0:y1, x0:x1]
                m[y0:y1, x0:x1] |= (yy - y) ** 2 + (xx - x) ** 2 <= rr * rr
        out = m if out is None else out | m
    return out


def binned(img: np.ndarray, ok: np.ndarray, b: int) -> tuple[np.ndarray, np.ndarray]:
    """b×b 分箱的平均（只算 ok 的像素）與可用比例。"""
    h, w = img.shape
    hb, wb = h // b, w // b
    v = np.where(ok, img, 0)[:hb * b, :wb * b].reshape(hb, b, wb, b).sum(axis=(1, 3))
    n = ok[:hb * b, :wb * b].reshape(hb, b, wb, b).sum(axis=(1, 3))
    return v / np.maximum(n, 1), n / (b * b)


def poly_terms(u: np.ndarray, v: np.ndarray, degree: int = POLY_DEGREE) -> np.ndarray:
    """u、v 在 −0.5～0.5。順序跟 Photons localnorm 的 _basis 一樣。"""
    return np.column_stack([u ** i * v ** (d - i) for d in range(degree + 1) for i in range(d, -1, -1)])


def bin_coords(shape_b: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    hb, wb = shape_b
    v, u = np.mgrid[0:hb, 0:wb].astype(float)
    return u / max(wb - 1, 1) - 0.5, v / max(hb - 1, 1) - 0.5


def fit_background(b: np.ndarray, sky: np.ndarray, degree: int = POLY_DEGREE) -> np.ndarray:
    """分箱影像在天空分箱上擬合多項式（剔除離群），回傳整個分箱網格上的背景。"""
    u, v = bin_coords(b.shape)
    a = poly_terms(u[sky], v[sky], degree)
    y = b[sky]
    keep = np.ones(len(y), bool)
    c = np.zeros(a.shape[1])
    for _ in range(4):
        c, *_ = np.linalg.lstsq(a[keep], y[keep], rcond=None)
        r = y - a @ c
        s = robust_sigma(r[keep])
        keep = np.abs(r) < 3 * s
    return (poly_terms(u.ravel(), v.ravel(), degree) @ c).reshape(b.shape)


def upsample(b: np.ndarray, shape: tuple[int, int], k: int) -> np.ndarray:
    """分箱網格上的平滑面放大回完整尺寸（雙線性）。"""
    h, w = shape
    yy = (np.arange(h) + 0.5) / k - 0.5
    xx = (np.arange(w) + 0.5) / k - 0.5
    return ndimage.map_coordinates(b, np.meshgrid(yy, xx, indexing="ij"), order=1, mode="nearest").astype(np.float32)


# ---------------------------------------------------------------------- 主流程


def parse_qe(text: str) -> dict:
    out = {}
    for part in text.split(";"):
        k, v = part.split("=")
        out[k.strip()] = [float(x) for x in v.split(",")]
    return out


def fmt3(v) -> str:
    return "[" + ", ".join(f"{x:.4f}" for x in v) + "]"


def scale_fit(sep_b, truth_b, use, u, v) -> tuple[float, np.ndarray]:
    """sep ≈ a·truth + 多項式背景，回傳 (a, 殘差分箱)。"""
    x = np.column_stack([truth_b[use], poly_terms(u[use], v[use])])
    c, *_ = np.linalg.lstsq(x, sep_b[use], rcond=None)
    full = np.column_stack([truth_b.ravel(), poly_terms(u.ravel(), v.ravel())]) @ c
    return float(c[0]), sep_b - full.reshape(sep_b.shape)


def aperture(img: np.ndarray, y: float, x: float, r: float) -> float:
    """孔徑光通量，背景用外圍環（r+3～r+7）的中位數。"""
    yi, xi = int(round(y)), int(round(x))
    R = int(np.ceil(r + 8))
    cut = img[yi - R:yi + R + 1, xi - R:xi + R + 1]
    if cut.shape != (2 * R + 1, 2 * R + 1) or not np.isfinite(cut).all():
        return float("nan")
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    d = np.hypot(yy - (y - yi), xx - (x - xi))
    ring = cut[(d > r + 3) & (d < r + 7)]
    return float((cut[d <= r] - np.median(ring)).sum())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dual", required=True, type=Path)
    ap.add_argument("--ha", required=True, type=Path)
    ap.add_argument("--oiii", required=True, type=Path)
    ap.add_argument("--sensor", help="assets/dualband_sensors.json 裡的型號")
    ap.add_argument("--qe", help='直接給 QE："Ha=r,g,b;OIII=r,g,b[;Hb=r,g,b]"')
    ap.add_argument("--tri-band", action="store_true", help="三峰濾鏡（Hβ 綁在 Hα 上）")
    ap.add_argument("--counts", default="1,2,1", help="簡單擷取的 R,G,B 像素數（Bayer 1,2,1；X-Trans 8,20,8）")
    ap.add_argument("--continuum", type=Path,
                    help="同目標用連續光濾鏡（避開譜線的窄帶）拍的 master：當連續光的迴歸項，估連續光佔比。"
                         "寬頻 RGB 不行：發射星雲裡寬頻也是以譜線為主，跟 Ha、OIII 共線")
    ap.add_argument("--bin", type=int, default=8)
    ap.add_argument("--snr", type=float, default=20.0, help="發射區門檻（分箱後雙峰亮度的 SNR）")
    ap.add_argument("--struct-bin", type=int, default=4, help="(c) 局部結構用的分箱大小")
    ap.add_argument("--struct-snr", type=float, default=6.0, help="(c) 結構強度門檻（高通後噪聲的倍數）")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = a.out or Path("output/dualband") / a.dual.stem
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    t0 = time.time()
    counts = tuple(float(x) for x in a.counts.split(","))
    dual, dhdr = load(a.dual)
    if dual.ndim != 3 or dual.shape[0] != 3:
        print("雙峰 master 要是三色", file=sys.stderr)
        return 2
    lum = dual.mean(axis=0)
    log(f"# 雙峰分離驗證：{a.dual.name}")
    log(f"- 雙峰：{a.dual}（{dual.shape[2]}×{dual.shape[1]}，FILTER {dhdr.get('FILTER', '?') if dhdr is not None else '?'}，"
        f"INSTRUME {dhdr.get('INSTRUME', '?') if dhdr is not None else '?'}）")
    truth = {}
    reg_info = {}
    for name, p in (("Ha", a.ha), ("OIII", a.oiii)):
        img, mh = load(p)
        sc = expected_scale(mh, dhdr)
        log(f"- 單色 {name}：{p}" + (f"（header 推算的倍率 {sc:.3f}）" if sc else ""))
        truth[name], reg_info[name] = register_to(mono(img), lum, log, sc)

    # 星點大小一致：全部模糊到最胖的那個
    fw = {f"dual_{c}": fwhm_of(dual[i]) for i, c in enumerate("RGB")}
    fw.update({k: fwhm_of(v) for k, v in truth.items()})
    target = float(np.nanmax(list(fw.values())))
    log(f"- FWHM（px）：" + "、".join(f"{k} {v:.2f}" for k, v in fw.items()) + f" → 全部調到 {target:.2f}")
    dual = np.stack([blur_to(dual[i], fw[f"dual_{c}"], target) for i, c in enumerate("RGB")])
    for k in truth:
        truth[k] = blur_to(truth[k], fw[k], target)
    broad = None
    if a.continuum:
        bimg, _ = load(a.continuum)
        broad, reg_info["continuum"] = register_to(mono(bimg), lum, log)
        broad = blur_to(broad, fwhm_of(broad), target)

    valid = np.isfinite(truth["Ha"]) & np.isfinite(truth["OIII"]) & np.all(np.isfinite(dual), axis=0) & (lum != 0)
    if broad is not None:
        valid &= np.isfinite(broad)
    stars = star_mask([dual.mean(axis=0), truth["Ha"], truth["OIII"]], target)
    ok = valid & ~stars
    log(f"- 可用像素 {valid.mean():.1%}、星點遮罩 {stars[valid].mean():.1%}")

    # ---- 分箱、背景、發射區
    k = a.bin
    full_ok = lambda frac: frac >= 0.8  # noqa: E731
    db_c = []
    for i in range(3):
        b, frac = binned(dual[i], ok, k)
        db_c.append(b)
    use = full_ok(frac)
    tb = {n: binned(np.nan_to_num(truth[n]), ok, k)[0] for n in truth}
    bb = binned(np.nan_to_num(broad), ok, k)[0] if broad is not None else None
    lum_b = sum(db_c)
    # 天空：亮度最低的 30%（先粗擬合一次再取）
    sky0 = use & (lum_b < np.quantile(lum_b[use], 0.3))
    bg0 = fit_background(lum_b, sky0)
    lvl = lum_b - bg0
    noise_b = robust_sigma(np.diff(lvl, axis=1)[use[:, :-1] & use[:, 1:]]) / np.sqrt(2)
    sky = use & (lvl < 2 * noise_b)
    bg = [fit_background(b, sky) for b in db_c]
    sub = np.stack([b - g for b, g in zip(db_c, bg)])
    lvl = sub.sum(axis=0)
    emis = use & (lvl > a.snr * noise_b)
    tbg = {n: fit_background(tb[n], sky) for n in tb}
    log(f"- 分箱 {k}×{k}：可用 {use.sum()}、天空 {sky.sum()}、發射區（SNR>{a.snr:g}）{emis.sum()}")

    # ---- 曲線的矩陣
    curve = None
    if a.qe:
        curve = db.response(parse_qe(a.qe), tri_band=a.tri_band, source="--qe")
    elif a.sensor:
        sens = db.load_sensors()
        if a.sensor not in sens:
            print(f"感光元件表裡沒有 {a.sensor}（有：{', '.join(sens) or '無'}）", file=sys.stderr)
            return 2
        curve = db.response(sens[a.sensor]["qe"], tri_band=a.tri_band, source=a.sensor)
    summary: dict = {"dual": str(a.dual), "ha": str(a.ha), "oiii": str(a.oiii), "fwhm": fw, "fwhm_target": target,
                     "registration": reg_info, "bins": {"use": int(use.sum()), "sky": int(sky.sum()),
                                                        "emission": int(emis.sum())}}

    # ---- (b) 實測矩陣
    u, v = bin_coords(use.shape)
    samples = np.column_stack([db_c[i][emis] for i in range(3)])
    tr = np.column_stack([tb["Ha"][emis], tb["OIII"][emis]])
    extra = poly_terms(u[emis], v[emis])
    if bb is not None:
        extra = np.column_stack([bb[emis], extra])
    coef, finfo = db.fit_response(samples, tr, extra)
    # 實測只有欄內比例有意義（兩組資料的絕對亮度不同）；欄的大小沿用曲線的（沒有曲線時每欄加總 1）
    md0 = db.Response(coef).directions()
    measured = db.from_directions(md0[:, 0], md0[:, 1], curve, "實測（單色當答案）")
    log("\n## (b) 實測串擾矩陣（欄內比例 R, G, B）")
    log(f"- 迴歸用 {finfo['n']}/{finfo['n_total']} 個發射區分箱；真實 Ha 與 OIII 的相關 {finfo['truth_corr']:.3f}"
        f"（越接近 1 兩欄越難分開）；條件數 {finfo['cond']:.1f}")
    md = measured.directions()
    log(f"- 實測 Ha 欄 {fmt3(md[:, 0])}、OIII 欄 {fmt3(md[:, 1])}")
    summary["measured"] = {"matrix": coef.tolist(), "directions": md.tolist(), **{k_: v_ for k_, v_ in finfo.items()
                                                                                  if k_ != "extra_coef"}}
    # 另外兩種扣連續光的做法（只報告，(b) 主結果仍是一般迴歸，等實拍比較後再決定用哪一個）
    #  1. 加連續光項：星點（純連續光）量連續光在雙峰三色的方向與在單色的量，交替最小平方解每個分箱的連續光。
    #     限制：跟單色 Ha 答案成正比的連續光跟 Ha 欄分不開（數學上等價），只扣得掉不成正比的部分
    #  2. 高通迴歸：分箱先高通（減掉周圍 15 個分箱的平均），平滑的連續光與背景都拿掉，只用 Ha、OIII 的細結構
    stars_ = detect(np.nan_to_num(lum))
    rows = []
    for x, y in zip(stars_.x[:400], stars_.y[:400]):
        vals = [aperture(img, y, x, 1.5 * target) for img in (dual[0], dual[1], dual[2], truth["Ha"], truth["OIII"])]
        if all(np.isfinite(vals)) and min(vals) > 0:
            rows.append(vals)
    variants_b = {}
    if len(rows) >= 20:
        sv = np.array(rows)
        cont = db.star_continuum(sv[:, :3], sv[:, 3], sv[:, 4])
        Kc, cinfo = db.fit_response_continuum(samples, tr, extra, cont, iters=2000)
        variants_b["加連續光項"] = db.Response(Kc).directions()
        log(f"- 星點量的連續光：雙峰三色 {fmt3(cont['c'])}、單色 Ha {cont['kH']:.3g}、OIII {cont['kO']:.3g}"
            f"（{cont['n']} 顆星）；發射區連續光佔比估 {cinfo['continuum_fraction']:.1%}")
        summary["continuum_fit"] = {"c": cont["c"].tolist(), "kH": cont["kH"], "kO": cont["kO"],
                                    "fraction": cinfo["continuum_fraction"], "iterations": cinfo["iterations"]}
    hp_d = db.highpass_bins(np.nan_to_num(dual), ok, k, radius=7)
    hp_t = db.highpass_bins(np.stack([np.nan_to_num(truth["Ha"]), np.nan_to_num(truth["OIII"])]), ok, k, radius=7)
    sel_hp = emis & np.isfinite(hp_d).all(axis=0) & np.isfinite(hp_t).all(axis=0)
    if sel_hp.sum() >= 30:
        Kh, hinfo = db.fit_response(hp_d[:, sel_hp].T, hp_t[:, sel_hp].T, None)
        variants_b["高通迴歸"] = db.Response(Kh).directions()
        summary["highpass_fit"] = {"n": hinfo["n"], "truth_corr": hinfo["truth_corr"]}
    for name_, dd in variants_b.items():
        log(f"- {name_}：Ha 欄 {fmt3(dd[:, 0])}、OIII 欄 {fmt3(dd[:, 1])}")
        summary.setdefault("measured_variants", {})[name_] = dd.tolist()
    if curve is not None:
        cd = curve.directions()
        log(f"- 曲線 Ha 欄 {fmt3(cd[:, 0])}、OIII 欄 {fmt3(cd[:, 1])}（{curve.source}）")
        log(f"- 差（實測 − 曲線）Ha {fmt3(md[:, 0] - cd[:, 0])}、OIII {fmt3(md[:, 1] - cd[:, 1])}")
        summary["curve"] = {"matrix": curve.matrix.tolist(), "directions": cd.tolist(), "source": curve.source,
                            "notes": curve.notes}

    # ---- 連續光
    log("\n## 連續光")
    if bb is not None:
        z = np.column_stack([tr, extra[:, 0]])
        z = (z - z.mean(axis=0)) / (z.std(axis=0) + 1e-30)
        cond3 = float(np.linalg.cond(z))
        summary["continuum_cond"] = cond3
        if cond3 > 20:
            log(f"- **連續光項跟 Ha、OIII 幾乎共線（條件數 {cond3:.0f}）：這張 master 多半含譜線，估計不可靠，"
                "(b) 的實測矩陣也會被帶偏**")
        pred = samples - (extra[:, 1:] @ finfo["extra_coef"][:, 1:].T if extra.shape[1] > 1 else 0)
        cont = np.outer(extra[:, 0], finfo["extra_coef"][:, 0])
        frac_c = float(np.median(cont.sum(axis=1) / np.maximum(pred.sum(axis=1), 1e-12)))
        log(f"- 連續光 master 當迴歸項：發射區連續光佔雙峰訊號的中位數 {frac_c:.1%}（已從欄內比例裡扣掉；條件數 {cond3:.1f}）")
        summary["continuum_fraction"] = frac_c
    else:
        log("- 沒給 --continuum：星雲裡的連續光佔比量不到。下面用星點估兩邊帶寬的差，連續光會讓欄內比例偏多少")

    # ---- 分離
    sig = []
    sky_px = ok & upsample(sky.astype(np.float32), ok.shape, k).astype(bool)
    for i in range(3):
        hp = dual[i] - ndimage.uniform_filter(np.nan_to_num(dual[i]), 9)
        sig.append(robust_sigma(hp[sky_px][::7]))
    log(f"\n- 各色版天空噪聲（高通後）R {sig[0]:.3g}、G {sig[1]:.3g}、B {sig[2]:.3g}")
    dual0 = np.nan_to_num(dual)
    variants = {"簡單擷取": None, "實測矩陣": measured}
    if curve is not None:
        variants = {"簡單擷取": None, "曲線矩陣": curve, "實測矩陣": measured}
    nh, no = db.naive(dual0, counts)
    results = {}
    for name, resp in variants.items():
        if resp is None:
            h, o, res = nh, no, None
            gain = db.naive_gain(curve or measured, counts)
        else:
            h, o, res = db.unmix(dual0, resp, sig)
            gain = np.eye(2)
        results[name] = (h, o, res, gain)

    # ---- (a) 殘差
    log("\n## (a) 分離結果 vs 單色答案（分箱、遮掉星點；sep ≈ a·答案 ＋ 3 階背景）")
    log("| 方法 | 線 | 倍率 a | 殘差 RMS／訊號 | 殘差 RMS／噪聲底線 |")
    log("|---|---|---|---|---|")
    summary["residual"] = {}
    fit_use = use & (emis | sky)
    figs = {}
    for name, (h, o, res, _g) in results.items():
        for line, img in (("Ha", h), ("OIII", o)):
            sb = binned(img, ok, k)[0]
            a_, r_ = scale_fit(sb, tb[line], fit_use, u, v)
            signal = float(np.std(a_ * (tb[line] - tbg[line])[emis]))
            pair = (use & sky)[:, :-1] & (use & sky)[:, 1:]
            floor = robust_sigma(np.diff(sb, axis=1)[pair]) / np.sqrt(2)
            rms = float(np.sqrt(np.mean(r_[emis] ** 2)))
            log(f"| {name} | {line} | {a_:.4g} | {rms / signal:.4f} | {rms / floor:.2f} |")
            summary["residual"][f"{name}/{line}"] = {"a": a_, "rms_over_signal": rms / signal,
                                                     "rms_over_floor": rms / floor}
            figs[(name, line)] = np.where(use, r_ / max(signal, 1e-30), np.nan)
    log("- 「噪聲底線」＝分箱後的噪聲（相鄰分箱差）；接近 1 表示殘差只剩噪聲")
    log("- Ha 殘差若有結構：兩邊濾鏡帶寬不同時 [NII] 654.8／658.4 進來的比例不同，殘差會出現 [NII] 的結構。"
        "**這不是串擾**（[NII] 與 Hα 的 QE 比幾乎一樣，不影響欄內比例）")
    log("- 倍率 a 是兩組資料的絕對亮度比（不同相機、曝光），Ha:OIII 的光子比例校準（t）這裡驗證不到")

    # ---- 串擾指標
    log("\n## 串擾指標（殘差看不到的平面內誤差）")
    log("| 方法 | 下包絡斜率（OIII p05 對 Ha） | 高通 OIII 對 Ha 斜率 | 高通相關 |")
    log("|---|---|---|---|")
    summary["crosstalk"] = {}
    # 背景先扣掉（3 階多項式）再看
    for name, (h, o, _res, g) in results.items():
        hb_, _ = binned(h, ok, k)
        ob_, _ = binned(o, ok, k)
        hs = h - upsample(fit_background(hb_, sky), h.shape, k)
        os_ = o - upsample(fit_background(ob_, sky), o.shape, k)
        if np.ndim(g) == 2 and name == "簡單擷取":
            hs, os_ = hs / g[0, 0], os_ / g[1, 1]           # 換成同一個訊號單位
        m = db.crosstalk_metrics(hs, os_, ok, snr_min=a.snr, bin_size=k)
        summary["crosstalk"][name] = m
        if "hp_slope" in m:
            log(f"| {name} | {m.get('env_slope', float('nan')):+.4f} | {m['hp_slope']:+.4f} | {m['hp_corr']:+.3f} |")
        else:
            log(f"| {name} | （Ha 夠亮的分箱只有 {m['bright_bins']} 個） | | |")
    # 答案本身：用 (a) 的倍率換成跟分離結果同一個單位，數值才能比
    best = "曲線矩陣" if "曲線矩陣" in results else "實測矩陣"
    ah, ao = summary["residual"][f"{best}/Ha"]["a"], summary["residual"][f"{best}/OIII"]["a"]
    tm = db.crosstalk_metrics(ah * (np.nan_to_num(truth["Ha"]) - upsample(tbg["Ha"], ok.shape, k)),
                              ao * (np.nan_to_num(truth["OIII"]) - upsample(tbg["OIII"], ok.shape, k)), ok,
                              snr_min=a.snr, bin_size=k)
    summary["crosstalk"]["單色答案"] = tm
    if "hp_slope" in tm:
        log(f"| 單色答案（換成{best}的單位） | {tm.get('env_slope', float('nan')):+.4f} | {tm['hp_slope']:+.4f} | "
            f"{tm['hp_corr']:+.3f} |")
    log("- **下包絡斜率**：負斜率可信＝G/B 的 Ha 串擾高估（純 Ha 區被扣成負的）。正斜率只有在每個 Ha 亮度組都有"
        "純 Ha 像素時才代表低估；純 Ha 只出現在部分亮度時，矩陣正確也會是正的（合成：純 Ha 15%，+0.13～+0.33）。"
        "跟單色答案的值比較最可靠")
    log("- **高通斜率／相關**：只有在有單色標準答案時有意義（跟答案那一列比，大＝串擾低估）。真實星雲 Ha 與 OIII 的細結構"
        "有物理相關，正確分離也不會是 0（合成：相關 ρ＝0.3／0.6／0.9 時斜率 +0.11／+0.21／+0.31）")

    # ---- (c) 自我校準
    log("\n## (c) 自我校準：只用雙峰資料估 Ha 欄方向")
    tojson = lambda d: {k_: (v_.tolist() if isinstance(v_, np.ndarray) else v_) for k_, v_ in d.items()}  # noqa: E731
    # 高通後的分箱（天空、光害梯度、各色版偏移都被拿掉，不用先扣背景）；噪聲由每塊的第三奇異值估（平面外的純噪聲）
    hp = db.highpass_bins(dual, ok, a.struct_bin)
    st = db.structure_tail(hp)
    summary["self_calibration"] = {"tail": tojson(st)}
    if st.get("ok"):
        log(f"- **分區法**：Ha 欄方向 {fmt3(st['ha_dir'])}（{st['tiles']}/{st['blocks']} 個一維的塊、用了 {st['used']} 個；"
            f"離散 chi {st['chi']:.2f}，只當參考）")
        log(f"  - 跟 (b) 實測的差 {fmt3(st['ha_dir'] - md[:, 0])}")
        if curve is not None:
            log(f"  - 跟曲線的差 {fmt3(st['ha_dir'] - curve.directions()[:, 0])}")
    else:
        log(f"- 分區法：沒有結果（{st.get('reason', '')}，一維的塊 {st.get('tiles')} 個）")
    chosen, why = db.choose_ha_direction(st, curve, md[:, 0])
    log(f"- 採用的 Ha 欄：{why}")
    # 對照一：方向分布的峰值（Ha、OIII 細結構相關、純 Ha 區小時會跑到混合方向）
    v = hp.reshape(3, -1).T
    v = v[np.isfinite(v).all(axis=1)]
    sm = db.structure_mode(v[np.linalg.norm(v, axis=1) > a.struct_snr * st.get("noise", np.inf) * np.sqrt(3)])
    summary["self_calibration"]["mode"] = tojson(sm)
    if sm.get("ok"):
        line = f"- 峰值法（對照）：Ha 欄方向 {fmt3(sm['ha_dir'])}，跟 (b) 差 {fmt3(sm['ha_dir'] - md[:, 0])}"
        if curve is not None:
            ang = np.degrees(np.arccos(min(1.0, abs(float(sm["normal"] @ db.solver(curve.matrix)[1])))))
            line += f"；資料平面的法線跟曲線殘差方向夾角 {ang:.2f}°"
        log(line)
    # 對照二：錐的邊緣（要先扣乾淨背景；星雲佈滿視野時背景多項式會吃掉一部分訊號）
    ce = db.cone_edge(sub[:, emis].T)
    summary["self_calibration"]["cone"] = tojson(ce)
    if ce.get("ok"):
        log(f"- 錐的邊緣（對照）：Ha 欄方向 {fmt3(ce['ha_dir'])}，跟 (b) 差 {fmt3(ce['ha_dir'] - md[:, 0])}"
            f"（邊緣附近 {ce['n_edge']} 個分箱）")
    log("- 適用條件：分區法要畫面裡有純 Ha 的區域。合成測試（沒看過的種子）中位數偏差 0.002～0.003，但尾巴不穩"
        "（CFA＋陡紋理 0.058、殼層＋陡紋理＋2 倍噪聲＋梯度 0.037）；**沒有純 Ha 區時偏 0.012～0.045，而且看不出來**。"
        "所以只當檢查，有實測矩陣或 QE 曲線時用它們。峰值法在 ρ≥0.6、純 Ha 15% 時偏 0.17～0.22。"
        "OIII 欄沒有純 OIII 的區域，量不到")

    # ---- 噪聲放大（實測）
    log("\n## 噪聲放大（天空區實測；同樣的線訊號下，分離 ÷ 簡單擷取）")
    summary["noise_gain"] = {}
    ref_g = db.naive_gain(curve or measured, counts)
    for name, (h, o, _res, _g) in results.items():
        if name == "簡單擷取":
            continue
        gh = db.measured_noise_gain(h, nh, 1.0, ref_g[0, 0], sky_px)
        go = db.measured_noise_gain(o, no, 1.0, ref_g[1, 1], sky_px)
        summary["noise_gain"][name] = {"Ha": gh, "OIII": go}
        log(f"- {name}：Ha {gh:.3f}×、OIII {go:.3f}×")

    # ---- 星點：兩邊帶寬的差
    log("\n## 星點估的帶寬比（連續光的靈敏度）")
    st = detect(np.nan_to_num(lum))
    r_ap = 1.5 * target
    sel = []
    hh, oo = results["實測矩陣"][0], results["實測矩陣"][1]
    for x, y in zip(st.x[:300], st.y[:300]):
        vals = [aperture(img, y, x, r_ap) for img in (hh, oo, truth["Ha"], truth["OIII"])]
        if all(np.isfinite(vals)) and vals[2] > 0 and vals[3] > 0:
            sel.append(vals)
    if len(sel) >= 10:
        sv = np.array(sel)
        a_h = summary["residual"]["實測矩陣/Ha"]["a"]
        a_o = summary["residual"]["實測矩陣/OIII"]["a"]
        rho_h = float(np.median(sv[:, 0] / sv[:, 2]) / a_h)
        rho_o = float(np.median(sv[:, 1] / sv[:, 3]) / a_o)
        log(f"- {len(sv)} 顆星：連續光的（雙峰／單色）比 ÷ 譜線的比 → Ha 通帶 {rho_h:.2f}、OIII 通帶 {rho_o:.2f}"
            "（1＝兩邊帶寬一樣）")
        log(f"- 星雲裡連續光佔 f 時，實測欄的大小約偏 f×(ρ−1)：f＝10% 時 Ha 欄 {0.1 * (rho_h - 1):+.1%}、"
            f"OIII 欄 {0.1 * (rho_o - 1):+.1%}；欄內比例偏多少要看連續光在三色的分配，有 --continuum 才扣得掉")
        summary["bandwidth_ratio"] = {"Ha": rho_h, "OIII": rho_o, "stars": len(sv)}
    else:
        log(f"- 可用的星不夠（{len(sel)} 顆）")

    # ---- 輸出
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = list(results)
        fig, axes = plt.subplots(2, len(names), figsize=(5 * len(names), 7), squeeze=False)
        for j, name in enumerate(names):
            for i, line in enumerate(("Ha", "OIII")):
                ax = axes[i][j]
                im = ax.imshow(figs[(name, line)], cmap="RdBu_r", vmin=-0.1, vmax=0.1)
                ax.set_title(f"{EN.get(name, name)} {line} residual / signal")
                ax.axis("off")
        fig.colorbar(im, ax=axes, shrink=0.6)
        fig.savefig(out / "residuals.png", dpi=110)
        plt.close(fig)
        if results["實測矩陣"][2] is not None:
            res = results["實測矩陣"][2]
            fig, ax = plt.subplots(figsize=(8, 6))
            im = ax.imshow(res, cmap="RdBu_r", vmin=-5, vmax=5)
            ax.set_title("3-channel residual (sigma), measured matrix")
            ax.axis("off")
            fig.colorbar(im, ax=ax)
            fig.savefig(out / "unmix_residual.png", dpi=110)
            plt.close(fig)
    except ImportError:
        log("- 沒有 matplotlib，不畫圖")
    from astropy.io import fits
    for line, img in (("Ha", results[best][0]), ("OIII", results[best][1])):
        fits.PrimaryHDU(img.astype(np.float32)).writeto(out / f"{line}_{best}.fits", overwrite=True)
    log(f"\n（{time.time() - t0:.0f} 秒；輸出在 {out}）")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
