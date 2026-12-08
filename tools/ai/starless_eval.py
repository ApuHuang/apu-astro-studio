"""AI 去星 vs 傳統去星：在評估用的實拍 master（沒拿來訓練）上比。

每塊預覽區（REGIONS，中心＋半徑 R，四周多算 PAD）：
- 圖：原圖｜傳統無星圖｜AI 無星圖｜AI 星點層，固定的強拉伸（asinh，噪聲 2 倍、200σ 到頂），另外放大最亮的星附近
- 星心殘影：在原圖找的星（5σ、像星的），無星圖上星心（r≤2）平均 − 外圈（12～18 px）中位數，σ 單位；
  依星的峰值分組，列中位數與超過 1σ 的比例（沒有星的地方這個量法本身就有 17～29% 超過 1σ，見 CLAUDE.md）
- 噪聲：無星圖的相鄰像素噪聲 ÷ 原圖的（1＝紋理保留；小於 1＝被抹平）
- halo_6_12：亮星（≥200σ）周圍 6～12 px 一圈的殘留（正＝星暈沒去乾淨、負＝挖過頭），far：離星 12 px 以外被改了多少

python tools/ai/starless_eval.py --model output/ai/starless_v1/starless.onnx --out output/ai/starless_v1/eval
（用 .venv：要讀 XISF、跑傳統去星、onnxruntime）
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage
from PIL import Image

from apu_astro.studio import io, ops
from apu_astro.studio.tools import Ctx, State
from apu_astro.studio.tools import ai
from apu_astro.studio.tools import stars as tstars

LBN576 = r"D:\Astro\LBN576\WBPP\master\masterLight_BIN-1_5496x3672_EXPOSURE-600.00s_FILTER-NoFilter_RGB.xisf"
NGC6888 = (r"E:\AstroPhotography\1130803 NGC6888 ASI183MC\183m\WBPP\master"
           r"\masterLight_BIN-1_5544x3684_EXPOSURE-300.00s_FILTER-Ha_mono_autocrop.xisf")
NGC2244 = r"D:\Astro\NGC2244\WBPP\master\masterLight_BIN-1_5496x3672_EXPOSURE-300.00s_FILTER-NoFilter_RGB.xisf"
IC434 = r"E:\AstroPhotography\IC434\WBPP\master\masterLight_BIN-1_6024x4024_EXPOSURE-302.00s_FILTER-NoFilter_RGB.xisf"
M31 = r"E:\AstroPhotography\M31\M31 WBPP\master\masterLight_BIN-1_4920x3276_EXPOSURE-300.00s_FILTER-NoFilter_RGB.xisf"
REGIONS = [
    ("LBN576_bright", LBN576, 610, 2133),
    ("LBN576_centre", LBN576, 1836, 2748),
    ("NGC6888_core", NGC6888, 1800, 2900),
    ("NGC2244_centre", NGC2244, None, None),
    ("IC434_left", IC434, 2000, 1000),
    ("M31_disc", M31, None, None),
]
R = 500
TRAD_CACHE = Path("output/ai/starless_eval_trad")
PAD = 200
BIN_EDGES = (5, 20, 200, 2000, 20000, 1e9)


def stretch(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    if x.shape[0] == 1:
        x = np.repeat(x, 3, axis=0)
    y = np.arcsinh(x / 2.0) / np.arcsinh(200 / 2.0)
    return (np.clip(y.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)


def block_mean(p: np.ndarray, f: int) -> np.ndarray:
    C, h, w = p.shape
    h2, w2 = h // f * f, w // f * f
    return p[:, :h2, :w2].reshape(C, h2 // f, f, w2 // f, f).mean(axis=(2, 4)).astype(np.float32)


def traditional(x: np.ndarray) -> np.ndarray:
    tool = tstars.StarSplit()
    st = State(layers={"main": x.copy() if x.shape[0] > 1 else x[0].copy()}, phase={"main": "linear"})
    res = tool.run(st, tool.defaults() | {"ai_fill": False}, "main", None, Ctx(scale=1.0))
    return ops.planes(res.layers["starless"])


def centre_residual(orig: np.ndarray, starless: np.ndarray) -> dict:
    """見檔頭。orig、starless：(C, H, W) σ 單位（只量中間，不含 PAD）。"""
    L = orig.mean(axis=0)
    S = starless.mean(axis=0)
    sig = ops.pixel_noise(L)
    st = tstars.detect_stars(L, 5.0)
    st = tstars.recenter_stars(L, st, 1.0)
    hp = L - tstars._background(L)
    flat = tstars.saturated_tops(hp, 1.0)
    st = tstars.keep_stars(st, tstars.star_like(L, st, 1.0, hp, flat))
    h, w = L.shape
    yy, xx = np.mgrid[-18:19, -18:19]
    rr = np.hypot(yy, xx)
    core, ring = rr <= 2, (rr >= 12) & (rr <= 18)
    out = {}
    res, peaks = [], []
    for y, x in zip(st.y, st.x):
        iy, ix = int(round(y)), int(round(x))
        if iy < 18 or ix < 18 or iy >= h - 18 or ix >= w - 18:
            continue
        win = S[iy - 18:iy + 19, ix - 18:ix + 19]
        res.append((win[core].mean() - np.median(win[ring])) / sig)
        peaks.append(hp[iy, ix] / sig if not flat[iy, ix] else 1e8)
    res, peaks = np.array(res), np.array(peaks)
    for lo, hi in zip(BIN_EDGES[:-1], BIN_EDGES[1:]):
        sel = (peaks >= lo) & (peaks < hi)
        name = f"{lo:g}-{hi:g}" if hi < 1e9 else "sat"
        if sel.sum():
            out[name] = (int(sel.sum()), round(float(np.median(res[sel])), 2), round(float((res[sel] > 1).mean()), 2))
    out["noise_ratio"] = round(ops.pixel_noise(S) / max(ops.pixel_noise(L), 1e-12), 3)
    # 亮星（≥200σ）的星暈殘留：無星圖上 6～12 px 一圈的平均 − 20～30 px 一圈的中位數（正＝星暈沒去乾淨，負＝挖過頭）
    yy2, xx2 = np.mgrid[-30:31, -30:31]
    r2 = np.hypot(yy2, xx2)
    inner, outer = (r2 >= 6) & (r2 <= 12), (r2 >= 20) & (r2 <= 30)
    halo = []
    for y, x in zip(st.y, st.x):
        iy, ix = int(round(y)), int(round(x))
        if iy < 30 or ix < 30 or iy >= h - 30 or ix >= w - 30:
            continue
        if hp[iy, ix] / sig < 200 and not flat[iy, ix]:
            continue
        win = S[iy - 30:iy + 31, ix - 30:ix + 31]
        halo.append((win[inner].mean() - np.median(win[outer])) / sig)
    if halo:
        out["halo_6_12"] = (len(halo), round(float(np.median(halo)), 2))
    # 離星遠的地方（3σ 找到的星 12 px 以外）不該被改：差先模糊 2 px，平均（偏差）與平均絕對值，σ 單位
    faint = tstars.detect_stars(L, 3.0)
    seeds = np.ones((h, w), bool)
    for y, x in zip(faint.y, faint.x):
        seeds[min(h - 1, max(0, int(round(y)))), min(w - 1, max(0, int(round(x))))] = False
    far = ndimage.distance_transform_edt(seeds) > 12
    if far.any():
        d = ops.blur((S - L).astype(np.float32), 2.0)[far] / sig
        out["far"] = (round(float(far.mean()), 2), round(float(d.mean()), 3), round(float(np.abs(d).mean()), 3))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--no-traditional", action="store_true")
    ap.add_argument("--quick", action="store_true", help="另外比快速預覽：縮小 4 倍再跑 AI，跟完整解析度的結果縮小後比")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ai.MODEL_STARLESS = Path(a.model)
    ai._session_starless = None
    cache: dict[str, tuple] = {}
    report = {}
    for name, path, cy, cx in REGIONS:
        if a.only and a.only.lower() not in name.lower():
            continue
        if path not in cache:
            img, _ = io.load_image(path)
            p = np.nan_to_num(ops.planes(img).astype(np.float32))
            units = [ai.sky_sigma(p[c], dist=1) for c in range(p.shape[0])]
            cache.clear()
            cache[path] = (p, units)
        p, units = cache[path]
        C, H, W = p.shape
        cy = H // 2 if cy is None else cy
        cx = W // 2 if cx is None else cx
        y0, y1 = max(0, cy - R - PAD), min(H, cy + R + PAD)
        x0, x1 = max(0, cx - R - PAD), min(W, cx + R + PAD)
        crop = np.ascontiguousarray(p[:, y0:y1, x0:x1])
        norm = np.stack([(crop[c] - s) / g for c, (s, g) in enumerate(units)]).astype(np.float32)
        t0 = time.time()
        aiout = ai.starless_planes(crop, units)
        t_ai = time.time() - t0
        ai_n = np.stack([(aiout[c] - s) / g for c, (s, g) in enumerate(units)]).astype(np.float32)
        inner = (slice(None), slice(cy - R - y0, cy + R - y0), slice(cx - R - x0, cx + R - x0))
        row = {"ai": centre_residual(norm[inner], ai_n[inner]), "ai_seconds": round(t_ai, 1)}
        panels = [stretch(norm[inner]), None, stretch(ai_n[inner]), stretch(np.maximum(norm[inner] - ai_n[inner], 0))]
        if not a.no_traditional:
            # 傳統去星的結果不隨模型變：第一次算好存起來（TRAD_CACHE），量法改了就刪掉重算
            tc = TRAD_CACHE / f"{name}.npz"
            if tc.is_file():
                z = np.load(tc)
                tr_n, row["traditional_seconds"] = z["starless"], float(z["seconds"])
            else:
                t0 = time.time()
                tr_n = traditional(norm)
                row["traditional_seconds"] = round(time.time() - t0, 1)
                TRAD_CACHE.mkdir(parents=True, exist_ok=True)
                np.savez(tc, starless=tr_n, seconds=row["traditional_seconds"])
            row["traditional"] = centre_residual(norm[inner], tr_n[inner])
            panels[1] = stretch(tr_n[inner])
        else:
            panels[1] = np.zeros_like(panels[0])
        report[name] = row
        print(name, json.dumps(row, ensure_ascii=False), flush=True)
        Image.fromarray(np.concatenate(panels, axis=1)).save(out / f"{name}.png")
        # 最亮的星附近放大 3 倍（原圖｜傳統｜AI）
        L = norm[inner].mean(axis=0)
        sm = L.copy()
        sm[:60], sm[-60:], sm[:, :60], sm[:, -60:] = -1e9, -1e9, -1e9, -1e9
        by, bx = np.unravel_index(int(np.argmax(sm)), sm.shape)
        zs = (slice(None), slice(by - 60, by + 60), slice(bx - 60, bx + 60))
        zoom = [norm[inner][zs], (tr_n[inner][zs] if not a.no_traditional else np.zeros_like(norm[inner][zs])),
                ai_n[inner][zs]]
        z = np.concatenate([stretch(v) for v in zoom], axis=1)
        Image.fromarray(z).resize((z.shape[1] * 3, z.shape[0] * 3), Image.NEAREST).save(out / f"{name}_zoom.png")
        if a.quick:
            f = 4
            down = block_mean(crop, f)
            uq = [(s, ai.sky_sigma(down[c], dist=1)[1]) for c, (s, _g) in enumerate(units)]
            aq = ai.starless_planes(down, uq)
            ref = block_mean(aiout, f)
            sq = np.array([g for _s, g in uq])[:, None, None]
            dn = (down - np.array([s for s, _g in uq])[:, None, None]) / sq
            aqn = (aq - np.array([s for s, _g in uq])[:, None, None]) / sq
            refn = (ref - np.array([s for s, _g in uq])[:, None, None]) / sq
            qi = (slice(None), slice((cy - R - y0) // f, (cy + R - y0) // f), slice((cx - R - x0) // f, (cx + R - x0) // f))
            d = (aqn - refn)[qi].mean(axis=0)
            removed = (dn - refn)[qi].mean(axis=0) > 3
            row["quick"] = {"mean_abs_all": round(float(np.abs(d).mean()), 3),
                            "mean_abs_stars": round(float(np.abs(d[removed]).mean()), 3) if removed.any() else None,
                            "bias_stars": round(float(d[removed].mean()), 3) if removed.any() else None,
                            "left_in_quick": round(float(((dn - aqn)[qi].mean(axis=0) < 1.5)[removed].mean()), 3)
                            if removed.any() else None}
            print("  quick:", row["quick"], flush=True)
            q = np.concatenate([stretch(dn[qi]), stretch(aqn[qi]), stretch(refn[qi])], axis=1)
            Image.fromarray(q).resize((q.shape[1] * 2, q.shape[0] * 2), Image.NEAREST).save(out / f"{name}_quick.png")
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
