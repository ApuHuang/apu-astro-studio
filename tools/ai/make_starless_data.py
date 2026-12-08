"""AI 去星的訓練資料：每個 master 先用傳統去星（門檻放低）做成「幾乎沒有星的背景」，切小塊；另外剪下真實的亮星。

訓練時（train_starless.py）在背景上放合成的星點（剪下的真實亮星縮小後貼上，或用參數畫的星），輸入＝背景＋星點，
答案＝背景。星點底下的答案是這張圖真的星雲與噪聲（星點是隨機放的），不是補出來的；不需要任何人的無星圖，
也不用付費軟體的輸出。
- 背景：StarSplit（門檻 3σ、外擴 2 px、星暈與繞射芒、噪聲紋理），完整解析度。門檻比預設（5σ）低：背景裡留下的
  暗星，模型會學成「要保留」，跟要去掉的合成暗星衝突
- 單位：每個色版扣天空、除以相鄰像素差的 σ（ai.sky_sigma，dist=1），跟推論時一樣
- 先裁掉疊圖邊緣（0）；小塊（CROP）四成挑亮的地方（星雲），其他隨機
- 真實亮星（stamps）：沒飽和、峰值 150σ 以上、附近 24 px 沒有更亮 1/30 以上的星、外圈（18～24 px）平坦；
  扣外圈中位數、移到正中心、除以亮度（三色平均）的峰值。貼的時候縮小 20 倍以上，噪聲、旁邊的暗星都變成可以忽略
- 評估用的影像（EVAL_MASTERS、holdout）另外標成 val，不拿來訓練

輸出（--out，預設 output/ai/starless）：<name>_B.npy、<name>_I.npy（小塊 (N, C, CROP, CROP) float32：背景、原圖）、
<name>_stamps.npy（(K, C, 49, 49) float16）、meta.json

python tools/ai/make_starless_data.py [--out output/ai/starless] [--crops 40] [--only 名稱的一部分]
（用 .venv：要讀 XISF、用去星的函式；跑完全部約一小時）
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

from apu_astro.studio import io, ops
from apu_astro.studio.tools import Ctx, State
from apu_astro.studio.tools import ai
from apu_astro.studio.tools import stars as tstars

CROP = 384
EVAL_MASTERS = ("LBN576", "IC434", "M31", "M16", "NGC2244", "NGC6888", "M81")
THRESHOLD = 3.0
STAMP_R = 24
STAMP_MIN_PEAK = 150.0
STAMPS_PER_MASTER = 400


def valid_box(p: np.ndarray) -> tuple[int, int, int, int] | None:
    """裁掉疊圖邊緣（任何一個色版是 0 或不是數字）：從每邊最多 0 的那邊往內 8 px，直到框裡沒有。"""
    v = np.all((p != 0) & np.isfinite(p), axis=0)
    rows = np.flatnonzero(v.mean(axis=1) > 0.5)
    cols = np.flatnonzero(v.mean(axis=0) > 0.5)
    if not len(rows) or not len(cols):
        return None
    y0, y1, x0, x1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    for _ in range(2000):
        box = v[y0:y1, x0:x1]
        if box.all() or y1 - y0 < 2 * CROP or x1 - x0 < 2 * CROP:
            break
        bad = [(~box[:8]).mean(), (~box[-8:]).mean(), (~box[:, :8]).mean(), (~box[:, -8:]).mean()]
        k = int(np.argmax(bad))
        if k == 0:
            y0 += 8
        elif k == 1:
            y1 -= 8
        elif k == 2:
            x0 += 8
        else:
            x1 -= 8
    y0, y1, x0, x1 = y0 + 8, y1 - 8, x0 + 8, x1 - 8
    if y1 - y0 < 2 * CROP or x1 - x0 < 2 * CROP or not v[y0:y1, x0:x1].all():
        return None
    return y0, y1, x0, x1


def fix_isolated(p: np.ndarray) -> None:
    """零星的 0／壞點（不到 50 個像素連在一起）換成附近 5×5 有效像素的中位數（RedCat 的 master 中間有一個 0，
    整張被當成疊圖邊緣略過）。疊圖邊緣是一大片，不動。"""
    bad = ~np.all((p != 0) & np.isfinite(p), axis=0)
    if not bad.any():
        return
    lab, n = ndimage.label(bad)
    sizes = np.bincount(lab.ravel())
    small = sizes < 50
    small[0] = False
    ys, xs = np.nonzero(small[lab])
    H, W = bad.shape
    for y, x in zip(ys, xs):
        y0, y1, x0, x1 = max(0, y - 2), min(H, y + 3), max(0, x - 2), min(W, x + 3)
        ok = ~bad[y0:y1, x0:x1]
        if ok.any():
            for c in range(p.shape[0]):
                p[c, y, x] = float(np.median(p[c, y0:y1, x0:x1][ok]))


def starsplit(planes: np.ndarray) -> tuple[np.ndarray, int]:
    st = State(layers={"main": planes if planes.shape[0] > 1 else planes[0]}, phase={"main": "linear"})
    ctx = Ctx(scale=1.0)
    params = {"threshold": THRESHOLD, "grow": 2.0, "texture": True, "spikes": True, "fringes": True,
              "ai_fill": False}
    out = tstars.StarSplit().run(st, params, "main", None, ctx)
    return ops.planes(out.layers["starless"]).astype(np.float32), int(ctx.view.get("stars_found", 0))


def pick_crops(L: np.ndarray, n: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    H, W = L.shape
    sub = 8
    Ls = ndimage.uniform_filter(L[::sub, ::sub], 5)
    m = CROP // 2 // sub + 1
    inner = np.zeros(Ls.shape, bool)
    inner[m:-m, m:-m] = True
    bright = np.argwhere((Ls > np.quantile(Ls[inner], 0.8)) & inner) * sub
    out = []
    for i in range(n):
        if i < 0.4 * n and len(bright):
            cy, cx = bright[int(rng.integers(len(bright)))]
            y0 = int(np.clip(cy - CROP // 2, 0, H - CROP))
            x0 = int(np.clip(cx - CROP // 2, 0, W - CROP))
        else:
            y0, x0 = int(rng.integers(0, H - CROP + 1)), int(rng.integers(0, W - CROP + 1))
        out.append((y0, x0))
    return out


def cut_stamps(In: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """真實亮星（見檔頭）。回傳 (stamps (K, C, 49, 49) float16, 峰值 σ (K,))。"""
    C, H, W = In.shape
    L = In.mean(axis=0)
    st = tstars.detect_stars(L, 5.0)
    st = tstars.recenter_stars(L, st, 1.0)
    if len(st.y) == 0:
        return np.zeros((0, C, 2 * STAMP_R + 1, 2 * STAMP_R + 1), np.float16), np.zeros(0)
    hp = L - tstars._background(L)
    flat = tstars.saturated_tops(hp, 1.0)
    like = tstars.star_like(L, st, 1.0, hp, flat)
    y = np.round(st.y).astype(int)
    x = np.round(st.x).astype(int)
    inside = (y >= STAMP_R + 3) & (y < H - STAMP_R - 3) & (x >= STAMP_R + 3) & (x < W - STAMP_R - 3)
    yc, xc = np.clip(y, 0, H - 1), np.clip(x, 0, W - 1)
    peak = hp[yc, xc]
    # 飽和：星心附近有平頂（星心本身不一定在平頂上）
    near_flat = ndimage.maximum_filter(flat, size=7)[yc, xc]
    cand = np.flatnonzero(like & inside & ~near_flat & (peak > STAMP_MIN_PEAK))
    if len(cand) == 0:
        return np.zeros((0, C, 2 * STAMP_R + 1, 2 * STAMP_R + 1), np.float16), np.zeros(0)
    # 附近 24 px 有更亮 1/30 以上的星（不含自己）就不要
    from scipy.spatial import cKDTree
    tree = cKDTree(np.stack([st.y, st.x], axis=1))
    keep = []
    for i in cand:
        nb = tree.query_ball_point([st.y[i], st.x[i]], r=STAMP_R)
        if any(j != i and peak[j] > peak[i] / 30 for j in nb):
            continue
        keep.append(i)
    keep = np.array(keep, int)
    if len(keep) > STAMPS_PER_MASTER:          # 亮度平均分布：照峰值排序後等間隔挑
        keep = keep[np.argsort(peak[keep])][np.linspace(0, len(keep) - 1, STAMPS_PER_MASTER).astype(int)]
    yy, xx = np.mgrid[-STAMP_R:STAMP_R + 1, -STAMP_R:STAMP_R + 1]
    rr = np.hypot(yy, xx)
    ring = (rr >= 18) & (rr <= STAMP_R)
    out, peaks = [], []
    for i in keep:
        cy, cx = int(y[i]), int(x[i])
        win = In[:, cy - STAMP_R - 2:cy + STAMP_R + 3, cx - STAMP_R - 2:cx + STAMP_R + 3].astype(np.float64)
        # 移到正中心（小數位置）
        dy, dx = float(st.y[i]) - cy, float(st.x[i]) - cx
        win = np.stack([ndimage.shift(w, (-dy, -dx), order=3, mode="nearest") for w in win])[:, 2:-2, 2:-2]
        base = np.median(win[:, ring], axis=1)
        ringL = win.mean(axis=0)[ring]
        spread = 1.4826 * np.median(np.abs(ringL - np.median(ringL)))
        if spread > 1.5:                       # 外圈不平（星雲、旁邊的星）：不要
            continue
        win = win - base[:, None, None]
        pk = float(win.mean(axis=0)[STAMP_R, STAMP_R])
        if pk < STAMP_MIN_PEAK * 0.8:
            continue
        out.append((win / pk).astype(np.float16))
        peaks.append(pk)
    if not out:
        return np.zeros((0, C, 2 * STAMP_R + 1, 2 * STAMP_R + 1), np.float16), np.zeros(0)
    return np.stack(out), np.array(peaks)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output/ai/starless")
    ap.add_argument("--crops", type=int, default=40)
    ap.add_argument("--val-crops", type=int, default=24)
    ap.add_argument("--synth-meta", default="output/ai/synth/meta.json", help="master 清單（跟降噪的模擬配對同一份）")
    ap.add_argument("--only", default="", help="只做名稱或路徑含這段文字的")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    masters = json.loads(Path(a.synth_meta).read_text(encoding="utf-8"))
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else []
    done = {m["name"] for m in meta}
    t_all = time.time()
    for k, m in enumerate(masters):
        name = m["name"]
        if a.only and a.only.lower() not in (name + m["path"]).lower():
            continue
        if name in done:
            continue
        val = bool(m["holdout"]) or any(t.lower() in m["path"].lower() for t in EVAL_MASTERS)
        t0 = time.time()
        try:
            img, _ = io.load_image(m["path"])
        except Exception as e:  # noqa: BLE001
            print(f"[{k}] {name} 讀檔失敗：{e}", flush=True)
            continue
        p = np.nan_to_num(ops.planes(img).astype(np.float32))
        fix_isolated(p)
        box = valid_box(p)
        if box is None:
            print(f"[{k}] {name} 有效範圍太小，略過", flush=True)
            continue
        y0, y1, x0, x1 = box
        p = np.ascontiguousarray(p[:, y0:y1, x0:x1])
        C = p.shape[0]
        try:
            B, nstars = starsplit(p)
        except Exception as e:  # noqa: BLE001
            print(f"[{k}] {name} 去星失敗：{e}", flush=True)
            continue
        t_split = time.time() - t0
        units = [ai.sky_sigma(p[c], dist=1) for c in range(C)]
        In = np.stack([(p[c] - s) / g for c, (s, g) in enumerate(units)]).astype(np.float32)
        Bn = np.stack([(B[c] - s) / g for c, (s, g) in enumerate(units)]).astype(np.float32)
        del p, B
        rng = np.random.default_rng(1000 + k)
        pos = pick_crops(In.mean(axis=0), a.val_crops if val else a.crops, rng)
        np.save(out / f"{name}_I.npy", np.stack([In[:, y:y + CROP, x:x + CROP] for y, x in pos]))
        np.save(out / f"{name}_B.npy", np.stack([Bn[:, y:y + CROP, x:x + CROP] for y, x in pos]))
        stamps, peaks = cut_stamps(In, rng)
        np.save(out / f"{name}_stamps.npy", stamps)
        removed = float(np.mean(np.abs(In - Bn) > 1.0))
        meta.append({"name": name, "path": m["path"], "val": val, "C": C, "n": len(pos), "box": list(box),
                     "units": [[float(s), float(g)] for s, g in units], "stars_found": nstars,
                     "stamps": int(len(stamps)), "stamp_peaks": [float(v) for v in np.percentile(peaks, [5, 50, 95])]
                     if len(peaks) else [], "removed_frac": removed,
                     "max_sigma": float(np.percentile(In.mean(axis=0), 99.999))})
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{k}] {name} C={C} {In.shape[1]}x{In.shape[2]} 星 {nstars} 改動>1σ {removed:.1%} 亮星 {len(stamps)} "
              f"去星 {t_split:.0f}s 共 {time.time() - t0:.0f}s {'val' if val else ''}", flush=True)
        del In, Bn
    print(f"done {(time.time() - t_all) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
