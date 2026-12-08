"""訓練 AI 去星：輸入有星的影像，輸出無星圖（線性、每色版天空 σ 單位）。

資料（make_starless_data.py）：每個 master 用傳統去星做成的背景小塊 B（384×384）＋剪下的真實亮星。訓練時在 B 上
放合成的星點 S（見 StarField），輸入＝B＋S＋星光的光子噪聲（飽和的地方截掉），答案＝B。合成的星：
- 位置隨機（整塊 384，含要訓練的中間 320 以外：外面的星暈、繞射芒也會伸進來），數量 15～1200 顆、亮度冪次分布，
  峰值 2σ 起（STAR_MIN_PEAK；以前 1σ：一半的星只有 1～3σ，模型學會把正的噪聲起伏削掉，背景整片變暗 0.1～0.2σ）
- 暗到中等的星一半用剪下的真實亮星縮小（20 倍以上，噪聲可以忽略）：真的星形、顏色、色差；其他用參數畫：
  Moffat（FWHM 0.8～6 px、β 1.8～5、橢圓、跨畫面漸變）、各色版大小與位置不同（色差，大小比例照實拍）、寬的星暈、
  暗環（疊圖插值、反摺積的振鈴）、繞射芒（含色散的色帶）、飽和（星光截在飽和值，柔和的膝；飽和值各色版接近白色，跟星色無關）
- 光子噪聲：方差＝星光÷天空亮度（天空 15～400σ），紋理用真實噪聲庫（make_noise_bank.py）
- 單色的 master：三個色版一樣（推論時單色影像複製成三份）
- 亮背景（pedestal，35%）：2～300σ 的平滑一片＋它的光子噪聲；星色多半照這個 master 真實亮星的顏色（stamp_colour）
- 又大又亮、不是星的東西（extended，25%）：星系核心、亮的星雲團（Sérsic），輸入與答案都有
輸入與答案都先扣掉輸入的局部背景（skybg.local_background：32 px 一格的中位數，格子上 7×7 中位數＋3×3 平均，
不被亮星抬高；推論也一樣）。
網路：U-Net（3→3），輸入 asinh(影像/3)，輸出 d，無星圖＝3·sinh(asinh(影像/3) − d)；沒有星的地方 d＝0（頭初始化成 0）。
asinh 空間的結果夾在 ±13（±6.6 萬σ，上下對稱；第五版以前下限 −3＝−30σ，見 forward）。
損失：asinh 空間的 Charbonnier，星光（S > 0.2σ，外擴 2 px）的地方權重 10 倍；沒有星光的地方另外加線性誤差（LIN_W，第七版起）。
背景：一部分樣本加亮背景（pedestal）、又大又亮不是星的東西（extended）、把原本的星雲加亮（nebula_boost，第七版起）。
驗證：評估用的 master 合成的固定樣本，答案與結果先模糊 1.5 px（答案本身有噪聲）再比，分星核（依星的亮度分組）、
外圍（0.3～3σ）、背景（S < 0.05σ，應該完全不變）；跟傳統去星在同一批樣本上比（第一次算好存起來）。

PYTHONPATH=src .venv-ai\\Scripts\\python tools/ai/train_starless.py --data output/ai/starless --bank output/ai/noise_bank --out output/ai/starless_v1
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from starless_common import load_val, metrics, score, summarize  # noqa: E402
from apu_astro.studio.skybg import local_background  # noqa: E402  （PYTHONPATH=src）

CANVAS = 384
PATCH = 320
SOFT = 3.0                      # asinh(x / SOFT)
WIDTHS = (32, 64, 128, 192, 256, 256)
RMAX = 150                      # 一顆星最遠畫到幾 px
LAMBDA = np.array([1.2, 1.0, 0.85], np.float32)     # R、G、B 的相對波長（繞射芒的色帶）
STAMP_MIN_SCALE = 20.0          # 真實亮星至少縮小幾倍才用
COLOUR_JITTER = 0.35            # 每顆星各色版獨立抖動的上限（對數常態 σ，每塊隨機 0～這個值）
STAR_MIN_PEAK = 2.0             # 合成星的峰值下限（σ）
EXTENDED_P = 0.25               # 多少樣本加「又大又亮、不是星」的東西（extended）
NEB_BOOST_P = 0.25              # 多少樣本把背景原本的星雲加亮（nebula_boost）
LIN_W = 0.1                     # 沒有星光的地方另外加的線性誤差（σ 單位，模糊 1.5 px）權重（見 loss_fn）
_r = np.hypot(*np.mgrid[-12:13, -12:13])
FAINT_TAPER = np.clip((12.5 - _r) / 2.5, 0, 1).astype(np.float32)     # 暗星的小窗：外圍漸漸到 0
# 不拿來訓練：固定腳架（富士山銀河）星點拉成線，傳統去星去不掉、留在背景裡，模型會學成「拉線的星要保留」
EXCLUDE = ("fuji",)


# ---------------------------------------------------------------------- 資料

def load_meta(root: Path) -> list[dict]:
    return json.loads((root / "meta.json").read_text(encoding="utf-8"))


class Bank:
    """真實噪聲庫：(張數, 256, 256) 單色、σ＝1 的噪聲塊。"""

    def __init__(self, root: Path):
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        self.sets = [np.load(root / f"{b['name']}.npy", mmap_mode="r") for b in meta]

    def tile(self, rng: np.random.Generator, size: int) -> np.ndarray:
        s = self.sets[int(rng.integers(len(self.sets)))]
        t = np.asarray(s[int(rng.integers(len(s)))], np.float32)
        t = np.nan_to_num(np.clip(t, -50, 50))
        t = np.rot90(t, int(rng.integers(4)))
        if rng.random() < 0.5:
            t = t[:, ::-1]
        reps = -(-size // t.shape[0])
        if reps > 1:
            t = np.pad(t, ((0, reps * t.shape[0] - t.shape[0]), (0, reps * t.shape[1] - t.shape[1])), mode="reflect")
        return np.ascontiguousarray(t[:size, :size])


def moffat_alpha(fwhm: float, beta: float) -> float:
    return fwhm / (2.0 * math.sqrt(2.0 ** (1.0 / beta) - 1.0))


class StarField:
    """一塊 CANVAS×CANVAS 的合成星點（見檔頭）。render 回傳 (無噪聲的星光 S (C, H, W), 輸入 I, 每像素最亮星的峰值)。"""

    def __init__(self, rng: np.random.Generator, C: int, stamps: np.ndarray | None, stamp_peaks: np.ndarray | None,
                 colour: np.ndarray | None = None):
        self.rng = rng
        self.C = C
        self.stamps = stamps
        self.stamp_peaks = stamp_peaks
        r = rng
        small = r.random() < 0.15
        self.fwhm = float(np.exp(r.uniform(np.log(0.8), np.log(1.5)))) if small else \
            float(np.exp(r.uniform(np.log(1.3), np.log(6.0))))
        self.beta = float(r.uniform(1.8, 5.0))
        self.ell = float(r.uniform(0, 0.25) if r.random() < 0.9 else r.uniform(0.25, 0.5))
        self.theta = float(r.uniform(0, np.pi))
        self.grad = r.uniform(-0.2, 0.2, size=2).astype(np.float32)        # FWHM 跨畫面漸變
        # 色差：各色版的大小、位置
        if C == 3:
            # 實拍 43 個 OSC master 亮星（二階矩半徑，6 px 內）：R/G p10/50/90 1.00／1.06／1.15、B/G 1.00／1.03／1.10
            # （第五版以前 B 是 0.95～1.25，平均比實拍大 7%：LBN576 最亮的星藍色版外圍多扣約 1.3σ）
            self.size_c = np.array([1 + r.uniform(-0.05, 0.15), 1.0, 1 + r.uniform(-0.03, 0.15)], np.float32)
            d = float(r.uniform(0, 0.6)) if r.random() < 0.6 else 0.0
            a = float(r.uniform(0, 2 * np.pi))
            self.off_c = np.array([[d * np.sin(a), d * np.cos(a)], [0, 0], [-d * np.sin(a), -d * np.cos(a)]], np.float32)
            # 相機的色版增益（σ 單位的星色）：多半用這個 master 自己真實亮星的中位數顏色（stamp_colour）再抖一點，
            # 不然用一般的範圍（實拍 OSC 的 σ 單位星色 B/G 常常只有 0.5～0.7，一般範圍的中心是 1）
            if colour is not None and r.random() < 0.8:
                g = np.asarray(colour, np.float64) * np.exp(r.uniform(np.log(0.87), np.log(1.15), size=3))
            else:
                g = np.exp(r.uniform(np.log(0.75), np.log(1.33), size=3))
            self.gain = (g / g[1]).astype(np.float32)
            self.colourless = r.random() < 0.1
            # 每顆星各色版再獨立抖一點（對數常態，σ 0～COLOUR_JITTER）：星色不能從整片的平均顏色猜，
            # 要每個色版自己量（第三版：LBN576 綠的去不夠、紅藍挖過頭，模型照「平均的星色」分配）
            self.jitter = float(r.uniform(0, COLOUR_JITTER))
        else:
            self.size_c = np.ones(1, np.float32)
            self.off_c = np.zeros((1, 2), np.float32)
            self.gain = np.ones(1, np.float32)
            self.colourless = True
            self.jitter = 0.0
        self.halo = None
        if r.random() < 0.7:
            amp = float(np.exp(r.uniform(np.log(5e-4), np.log(1e-2))))
            self.halo = (float(r.uniform(2.5, 8)), float(r.uniform(1.5, 2.5)),
                         (amp * np.exp(r.uniform(np.log(0.7), np.log(1.5), size=C))).astype(np.float32))
        self.ring = (float(r.uniform(1.2, 2.2)), float(np.exp(r.uniform(np.log(0.005), np.log(0.03))))) \
            if r.random() < 0.25 else None
        self.spikes = None
        if r.random() < 0.4:
            n = 4 if r.random() < 0.85 else (6 if r.random() < 0.5 else 2)
            self.spikes = dict(n=n, angle=float(r.uniform(0, np.pi)), amp=float(np.exp(r.uniform(np.log(2e-3), np.log(2e-2)))),
                               p=float(r.uniform(1.0, 1.8)), width=float(r.uniform(0.4, 0.9)),
                               band=float(r.uniform(0, 0.4)), period=float(r.uniform(4, 15)), phase=float(r.uniform(0, 6.3)))
        self.sat = float(np.exp(r.uniform(np.log(200), np.log(2e4)))) if r.random() < 0.6 else None
        # 飽和值各色版（σ 單位）跟星色無關：感光元件同一個 ADU 上限÷各色版的噪聲，接近白色
        # （LBN576 最亮的星平頂 R 5488、G 5160、B 5500）。第五版以前截在 sat × 星色：平頂跟星一樣的顏色
        self.sat_col = np.exp(r.uniform(np.log(0.8), np.log(1.25), size=C)).astype(np.float32) if C == 3 \
            else np.ones(1, np.float32)
        self.sky = float(np.exp(r.uniform(np.log(15), np.log(400))))
        self.use_stamps = stamps is not None and len(stamps) > 0 and r.random() < 0.7

    # 每顆星的大小、形狀、顏色（一次算一批）
    def _fw(self, y: np.ndarray, x: np.ndarray, P: np.ndarray) -> np.ndarray:
        k = 1 + self.grad[0] * (y / CANVAS - 0.5) * 2 + self.grad[1] * (x / CANVAS - 0.5) * 2
        return self.fwhm * np.clip(k, 0.6, 1.5) * (1 + 0.05 * np.log10(np.maximum(P, 1.0)))

    def _colours(self, n: int) -> np.ndarray:
        """星色 (n, C)，各星平均 1：色溫 3500～12000 K 的粗略近似（G＝1）× 相機的色版增益。"""
        if self.C == 1:
            return np.ones((n, 1), np.float32)
        if self.colourless:
            col = np.ones((n, 3), np.float64)
        else:
            t = np.exp(self.rng.uniform(np.log(3500), np.log(12000), size=n)) / 6500
            col = np.stack([t ** -0.7, np.ones(n), t ** 0.8], axis=1)
        col = col * self.gain
        if self.jitter > 0:
            col = col * np.exp(self.rng.normal(0, self.jitter, size=col.shape))
        return (col / col.mean(axis=1, keepdims=True)).astype(np.float32)

    def _radius(self, fw: np.ndarray, P: np.ndarray) -> np.ndarray:
        """畫到多遠（px）：星光（含星暈）降到 0.02σ 的地方。"""
        q = 1 - self.ell
        alpha = moffat_alpha(fw * float(self.size_c.max()), self.beta)
        r = alpha * np.sqrt(np.maximum((P * 1.5 / 0.02) ** (1 / self.beta) - 1, 0)) / q
        if self.halo is not None:
            fac, bh, amp = self.halo
            r = np.maximum(r, alpha * fac * np.sqrt(np.maximum((P * float(amp.max()) / 0.02) ** (1 / bh) - 1, 0)))
        return np.minimum(np.maximum(r, 3.0) + 2, RMAX).astype(np.int64)

    def _profile(self, c: int, dy: np.ndarray, dx: np.ndarray, fw) -> np.ndarray:
        """第 c 色版的星形（峰值 1 的 Moffat＋星暈－暗環）；dy、dx 是到星心（含色差位移）的距離。"""
        ct, st = math.cos(self.theta), math.sin(self.theta)
        q = 1 - self.ell
        u = dx * ct + dy * st
        v = (dy * ct - dx * st) / q
        r2 = u * u + v * v
        a = moffat_alpha(fw * float(self.size_c[c]), self.beta)
        a2 = np.asarray(a * a, np.float32)
        prof = (1 + r2 / a2) ** np.float32(-self.beta)
        if self.halo is not None:
            fac, bh, amp = self.halo
            prof += amp[c] * (1 + r2 / (a2 * np.float32(fac * fac))) ** np.float32(-bh)
        if self.ring is not None:
            rf, k = self.ring
            f = np.asarray(fw, np.float32)
            prof -= np.float32(k) * np.exp(-0.5 * ((np.sqrt(r2) - rf * f) / (0.5 * f)) ** 2)
        return prof

    def _paint_analytic(self, S: np.ndarray, peakmap: np.ndarray, y: np.ndarray, x: np.ndarray, P: np.ndarray) -> None:
        """參數畫的星（一批）：小的依大小分組向量化一起畫，很大的一顆顆畫；亮的加繞射芒。"""
        if len(P) == 0:
            return
        fw = self._fw(y, x, P)
        col = self._colours(len(P))
        r = self._radius(fw, P)
        done = np.zeros(len(P), bool)
        for K in (8, 12, 16, 24, 32, 48, 64, 96, 128):
            sel = ~done & (2 * r + 2 <= K)
            if sel.any():
                self._paint_batch(S, peakmap, y[sel], x[sel], P[sel], fw[sel], col[sel], K)
                done |= sel
        for i in np.flatnonzero(~done):
            self._paint_one(S, peakmap, float(y[i]), float(x[i]), float(P[i]), float(fw[i]), col[i], int(r[i]))
        if self.spikes is not None:
            for i in np.flatnonzero(P > 20):
                self._paint_spikes(S, float(y[i]), float(x[i]), P[i] * col[i], float(fw[i]))

    def _paint_batch(self, S: np.ndarray, peakmap: np.ndarray, y, x, P, fw, col, K: int) -> None:
        """一批星，每顆畫在自己的 K×K 窗（左上角 floor(星心)−(K/2−1)），用 bincount 加回去。"""
        C, H, W = S.shape
        half = K // 2 - 1
        g = np.arange(K)
        gy = np.floor(y).astype(np.int64)[:, None] - half + g          # (n, K)
        gx = np.floor(x).astype(np.int64)[:, None] - half + g
        valid = ((gy >= 0) & (gy < H))[:, :, None] & ((gx >= 0) & (gx < W))[:, None, :]
        idx = (np.clip(gy, 0, H - 1)[:, :, None] * W + np.clip(gx, 0, W - 1)[:, None, :])[valid]
        f3 = fw.astype(np.float32)[:, None, None]
        Pf = P.astype(np.float32)[:, None, None]
        for c in range(C):
            dy = (gy - (y + self.off_c[c, 0])[:, None]).astype(np.float32)[:, :, None]
            dx = (gx - (x + self.off_c[c, 1])[:, None]).astype(np.float32)[:, None, :]
            prof = self._profile(c, dy, dx, f3)
            if c == 0:
                cm = (prof * Pf > 3.0) & valid
                if cm.any():
                    np.maximum.at(peakmap.reshape(-1), (np.clip(gy, 0, H - 1)[:, :, None] * W
                                                        + np.clip(gx, 0, W - 1)[:, None, :])[cm],
                                  np.broadcast_to(Pf, cm.shape)[cm])
            vals = (prof * (Pf * col[:, c][:, None, None]))[valid]
            S[c] += np.bincount(idx, vals, minlength=H * W).reshape(H, W).astype(np.float32)

    def _paint_one(self, S: np.ndarray, peakmap: np.ndarray, y: float, x: float, P: float, fw: float,
                   col: np.ndarray, r: int) -> None:
        """一顆很大的星（窗 2r＋2）；畫到 RMAX 的外圍漸漸到 0（不要一道硬邊）。"""
        C, H, W = S.shape
        y0, y1 = max(0, int(y) - r), min(H, int(y) + r + 2)
        x0, x1 = max(0, int(x) - r), min(W, int(x) + r + 2)
        if y1 <= y0 or x1 <= x0:
            return
        yy = np.arange(y0, y1, dtype=np.float32)[:, None]
        xx = np.arange(x0, x1, dtype=np.float32)[None, :]
        for c in range(C):
            dy = yy - np.float32(y + self.off_c[c, 0])
            dx = xx - np.float32(x + self.off_c[c, 1])
            prof = self._profile(c, dy, dx, fw)
            if r >= RMAX:
                prof = prof * np.clip((RMAX - np.sqrt(dy * dy + dx * dx)) / (0.15 * RMAX), 0, 1)
            if c == 0:
                core = prof * P > 3.0
                np.maximum(peakmap[y0:y1, x0:x1], np.where(core, np.float32(P), 0), out=peakmap[y0:y1, x0:x1])
            S[c, y0:y1, x0:x1] += P * float(col[c]) * prof

    def _paint_spikes(self, S: np.ndarray, y: float, x: float, Pc: np.ndarray, fw: float) -> None:
        C, H, W = S.shape
        sp = self.spikes
        t0 = fw
        P = float(Pc.mean())
        length = min(t0 * (P * sp["amp"] / 0.05) ** (1 / sp["p"]), 300.0)
        if length < 2 * fw:
            return
        w = max(0.6, sp["width"] * fw / 2.355 * 2)
        for k in range(sp["n"]):
            ang = sp["angle"] + 2 * np.pi * k / sp["n"]
            ca, sa = math.cos(ang), math.sin(ang)
            ex, ey = x + ca * length, y + sa * length
            pad = 4 * w + 2
            y0, y1 = int(max(0, min(y, ey) - pad)), int(min(H, max(y, ey) + pad + 1))
            x0, x1 = int(max(0, min(x, ex) - pad)), int(min(W, max(x, ex) + pad + 1))
            if y1 <= y0 or x1 <= x0:
                continue
            dy = np.arange(y0, y1, dtype=np.float32)[:, None] - np.float32(y)
            dx = np.arange(x0, x1, dtype=np.float32)[None, :] - np.float32(x)
            t = dx * ca + dy * sa
            u = dy * ca - dx * sa
            iy, ix = np.nonzero((t > 0) & (t < length) & (np.abs(u) < 4 * w))       # 只算芒上的像素
            if len(iy) == 0:
                continue
            t, u = t[iy, ix], u[iy, ix]
            fade = np.clip((length - t) / (0.2 * length), 0, 1)
            along = sp["amp"] * (1 + (t / t0) ** 2) ** (-sp["p"] / 2) * fade
            for c in range(C):
                lam = float(LAMBDA[c]) if C == 3 else 1.0
                band = 1 + sp["band"] * np.cos(2 * np.pi * t / (sp["period"] * lam) + sp["phase"])
                wc = w * math.sqrt(lam)
                S[c, y0 + iy, x0 + ix] += (float(Pc[c]) * along * band * np.exp(-0.5 * (u / wc) ** 2)).astype(np.float32)

    def _paint_stamps(self, S: np.ndarray, peakmap: np.ndarray, y: np.ndarray, x: np.ndarray, P: np.ndarray) -> np.ndarray:
        """真實亮星縮小（一批）：每顆從夠亮（≥ STAMP_MIN_SCALE 倍）的真實星裡隨機挑一顆，隨機轉 90°／翻面，
        雙線性位移到星心。回傳畫了哪幾顆（沒有夠亮的真實星就沒畫，改用參數畫）。"""
        C, H, W = S.shape
        rng = self.rng
        done = np.zeros(len(P), bool)
        if len(P) == 0:
            return done
        order = np.argsort(self.stamp_peaks, kind="stable")
        start = np.searchsorted(self.stamp_peaks[order], STAMP_MIN_SCALE * P, side="left")
        cnt = len(order) - start
        done = cnt > 0
        if not done.any():
            return done
        pick = order[start[done] + (rng.random(int(done.sum())) * cnt[done]).astype(np.int64)]
        st = np.asarray(self.stamps[np.sort(pick)], np.float32)[np.argsort(np.argsort(pick, kind="stable"), kind="stable")]
        m = len(st)
        k = rng.integers(4, size=m)
        flip = rng.random(m) < 0.5
        for kk in range(1, 4):
            sel = k == kk
            if sel.any():
                st[sel] = np.rot90(st[sel], kk, axes=(2, 3))
        st[flip] = st[flip][..., ::-1]
        if st.shape[1] != C:
            st = np.repeat(st.mean(axis=1, keepdims=True), C, axis=1)
        elif C == 3 and self.jitter > 0:                       # 真實的星也照樣抖顏色（亮度平均不變）
            j = np.exp(rng.normal(0, self.jitter, size=(m, 3))).astype(np.float32)
            st = st * (j / j.mean(axis=1, keepdims=True))[:, :, None, None]
        y, x, Pd = y[done], x[done], P[done].astype(np.float32)
        R = st.shape[2] // 2
        # 暗的星（< 30σ）只用中間 25×25、外圍 10～12.5 px 漸漸到 0（真實亮星在 12 px 處中位數是峰值的 0.06%、
        # p99 0.4%：截掉的星光通常 < 0.06σ），省下大部分的計算
        small = Pd < 30
        if small.any():
            self._splat(S, peakmap, st[small][:, :, R - 12:R + 13, R - 12:R + 13] * FAINT_TAPER, y[small], x[small],
                        Pd[small])
        if (~small).any():
            self._splat(S, peakmap, st[~small], y[~small], x[~small], Pd[~small])
        return done

    @staticmethod
    def _splat(S: np.ndarray, peakmap: np.ndarray, st: np.ndarray, y: np.ndarray, x: np.ndarray, Pd: np.ndarray) -> None:
        """把一批小圖（m, C, n, n；峰值 1、星心在正中間）乘上亮度、雙線性位移到星心，用 bincount 加進 S。"""
        C, H, W = S.shape
        m, _, n0, _ = st.shape
        fy = (y - np.floor(y)).astype(np.float32)[:, None, None, None]
        fx = (x - np.floor(x)).astype(np.float32)[:, None, None, None]
        st = st * Pd[:, None, None, None]
        K = n0 + 1                                                   # 雙線性位移往右下多一格
        out = np.zeros((m, C, K, K), np.float32)
        out[:, :, :-1, :-1] += (1 - fy) * (1 - fx) * st
        out[:, :, 1:, :-1] += fy * (1 - fx) * st
        out[:, :, :-1, 1:] += (1 - fy) * fx * st
        out[:, :, 1:, 1:] += fy * fx * st
        R = n0 // 2
        g = np.arange(K)
        gy = np.floor(y).astype(np.int64)[:, None] - R + g
        gx = np.floor(x).astype(np.int64)[:, None] - R + g
        valid = ((gy >= 0) & (gy < H))[:, :, None] & ((gx >= 0) & (gx < W))[:, None, :]
        flat = np.clip(gy, 0, H - 1)[:, :, None] * W + np.clip(gx, 0, W - 1)[:, None, :]
        idx = flat[valid]
        for c in range(C):
            S[c] += np.bincount(idx, out[:, c][valid], minlength=H * W).reshape(H, W).astype(np.float32)
        cm = (out.mean(axis=1) > 3.0) & valid
        if cm.any():
            np.maximum.at(peakmap.reshape(-1), flat[cm], np.broadcast_to(Pd[:, None, None], cm.shape)[cm])

    def render(self, B: np.ndarray, bank: Bank) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = self.rng
        C, H, W = B.shape
        S = np.zeros((C, H, W), np.float32)
        peakmap = np.zeros((H, W), np.float32)
        n = int(np.exp(r.uniform(np.log(15), np.log(1200)))) if r.random() > 0.05 else 0
        gamma = float(r.uniform(0.5, 1.0))
        P = np.minimum(STAR_MIN_PEAK * (r.pareto(gamma, n) + 1.0), 2e5).astype(np.float64)
        if r.random() < 0.5:                                          # 多放幾顆亮星
            P = np.concatenate([P, np.exp(r.uniform(np.log(300), np.log(1e5), size=int(r.integers(1, 4))))])
        ys = r.uniform(0, H, size=len(P))
        xs = r.uniform(0, W, size=len(P))
        rest = np.ones(len(P), bool)
        if self.use_stamps:
            cand = np.flatnonzero((P < 500) & (r.random(len(P)) < 0.5))
            rest[cand] = ~self._paint_stamps(S, peakmap, ys[cand], xs[cand], P[cand])
        self._paint_analytic(S, peakmap, ys[rest], xs[rest], P[rest])
        # 光子噪聲（真實噪聲的紋理）＋飽和
        I = np.empty_like(B)
        for c in range(C):
            noise = bank.tile(r, H) * np.sqrt(np.maximum(S[c], 0) / self.sky)
            star = S[c] + noise
            if self.sat is not None:
                cap = np.maximum(self.sat * float(self.sat_col[c]) - B[c], 0)
                k = 0.02 * self.sat * float(self.sat_col[c])
                m = np.minimum(star, cap)
                star = m - k * np.log1p(np.exp(-np.abs(star - cap) / k))
                star = np.maximum(star, np.minimum(S[c] + noise, 0))      # 只截亮的那邊
            I[c] = B[c] + star
        return S, I, peakmap


class Data(torch.utils.data.IterableDataset):
    def __init__(self, root: Path, bank_root: Path, seed: int = 0):
        self.root, self.bank_root = root, bank_root
        self.meta = [m for m in load_meta(root) if not m["val"] and not any(k in m["path"].lower() for k in EXCLUDE)]
        self.seed = seed
        for m in self.meta:
            save_remnants(root, m["name"])

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (info.id if info else 0) * 7919 + int(time.time()))
        bank = Bank(self.bank_root)
        arrs = [(np.load(self.root / f"{m['name']}_B.npy", mmap_mode="r"),
                 np.load(self.root / f"{m['name']}_I.npy", mmap_mode="r")) for m in self.meta]
        stamps = [np.load(self.root / f"{m['name']}_stamps.npy") for m in self.meta]
        speaks = [stamp_peaks(s) for s in stamps]
        colours = [stamp_colour(s) for s in stamps]
        sizes = np.array([m["n"] for m in self.meta], np.float64)
        caches = [load_remnants(self.root, m["name"]) for m in self.meta]
        while True:
            j = int(rng.choice(len(arrs), p=sizes / sizes.sum()))
            got = make_sample(arrs[j], stamps[j], speaks[j], bank, rng, rem_cache=caches[j], colour=colours[j])
            if got is not None:
                yield got


def stamp_peaks(stamps: np.ndarray) -> np.ndarray:
    """剪下時已經除以峰值；縮小倍數要用原本的峰值：存在 stamps 裡的噪聲大小反推（噪聲 σ＝1/峰值）。"""
    if len(stamps) == 0:
        return np.zeros(0)
    yy, xx = np.mgrid[-24:25, -24:25]
    ring = np.hypot(yy, xx) >= 18
    s = stamps.astype(np.float32).mean(axis=1)[:, ring]
    sig = 1.4826 * np.median(np.abs(s - np.median(s, axis=1, keepdims=True)), axis=1)
    return 1.0 / np.maximum(sig, 1e-6) / math.sqrt(stamps.shape[1])


def stamp_colour(stamps: np.ndarray) -> np.ndarray | None:
    """這個 master 真實亮星的中位數顏色（σ 單位，各色版星核 3×3 的和，三色平均 1）；單色或亮星太少回傳 None。"""
    if stamps.ndim != 4 or stamps.shape[1] != 3 or len(stamps) < 10:
        return None
    R = stamps.shape[2] // 2
    core = stamps[:, :, R - 1:R + 2, R - 1:R + 2].astype(np.float32).sum(axis=(2, 3))
    core = core[core.min(axis=1) > 0]
    if len(core) < 10:
        return None
    col = np.median(core / core.mean(axis=1, keepdims=True), axis=0)
    return (col / col.mean()).astype(np.float32)


PEDESTAL_P = 0.35       # 多少樣本加亮背景


def pedestal(rng: np.random.Generator, C: int, sky: float, bank: Bank, size: int = CANVAS) -> np.ndarray:
    """亮背景（星雲、星系、沒扣乾淨的光害）：2～300σ 的一片，有梯度、低頻起伏、自己的顏色，加上它的光子噪聲
    （方差＝亮度÷天空亮度，真實噪聲的紋理）。訓練資料的背景塊大多在 0σ 附近（九成 < 3.6σ），不加的話模型在
    亮背景上幾乎不去星（第一版：IC434 左邊 10σ、M31 盤面）。"""
    level = float(np.exp(rng.uniform(np.log(2), np.log(300))))
    yy = (np.arange(size, dtype=np.float32) / size - 0.5)[:, None]
    xx = (np.arange(size, dtype=np.float32) / size - 0.5)[None, :]
    shape = 1 + float(rng.uniform(-1, 1)) * yy + float(rng.uniform(-1, 1)) * xx
    if rng.random() < 0.6:
        blob = ndimage.gaussian_filter(rng.standard_normal((size // 8, size // 8)).astype(np.float32),
                                       float(rng.uniform(1.5, 5)))
        blob = ndimage.zoom(blob / max(float(blob.std()), 1e-6), 8, order=1)[:size, :size]
        shape = shape * np.exp(float(rng.uniform(0.1, 0.8)) * blob)
    shape = np.maximum(shape, 0.05)
    tint = np.exp(rng.uniform(np.log(0.7), np.log(1.4), size=C)) if C == 3 else np.ones(1)
    P = (level * shape)[None] * tint[:, None, None].astype(np.float32)
    noise = np.stack([bank.tile(rng, size) for _ in range(C)]) * np.sqrt(P / sky)
    return (P + noise).astype(np.float32)


def nebula_boost(rng: np.random.Generator, B: np.ndarray, sky: float, bank: Bank) -> np.ndarray:
    """背景原本的星雲再加亮：B 模糊 1.5 px（天空以上的部分）× 0～8 倍，加上它的光子噪聲（輸入、答案都有）。
    第六版在實拍 NGC6888（單色 Hα）上把傳統去星沒動的星雲吃掉 18～29%（亮的邊緣 60% 以上），合成驗證集的 M16 柱子
    也是（背景平均 −8σ）：訓練資料裡又亮又銳利的星雲很少，亮的小東西幾乎都是星。"""
    k = float(np.exp(rng.uniform(np.log(1.0), np.log(9.0)))) - 1.0
    C, H, W = B.shape
    neb = np.stack([np.maximum(ndimage.gaussian_filter(B[c], 1.5), 0) for c in range(C)]) * np.float32(k)
    noise = np.stack([bank.tile(rng, H) for _ in range(C)]) * np.sqrt(neb / sky)
    return (neb + noise).astype(np.float32)


def extended(rng: np.random.Generator, C: int, sky: float, bank: Bank, fwhm: float, size: int = CANVAS) -> np.ndarray:
    """又大又亮、不是星的東西（星系、亮的星雲團），要留在無星圖：Sérsic（n 0.5～2.5）、半光半徑 r_e 從 4 倍星點 FWHM
    到 150 px、中心 3～3000σ，星核柔化（r_c ≥ 1.5 倍 FWHM：半高寬至少是星點的 3 倍，不會像星）、橢圓、自己的顏色、
    一半加一點內部起伏，加上它的光子噪聲。第四版以前沒有這種東西：M31 核心被當成巨大的星（一塊黃色、邊緣破碎）。"""
    out = np.zeros((C, size, size), np.float32)
    yy = np.arange(size, dtype=np.float32)[:, None]
    xx = np.arange(size, dtype=np.float32)[None, :]
    for _ in range(1 if rng.random() < 0.7 else int(rng.integers(2, 4))):
        n = float(rng.uniform(0.5, 2.5))
        b = 2 * n - 1 / 3 + 0.009876 / n
        re = float(np.exp(rng.uniform(np.log(max(4 * fwhm, 6.0)), np.log(150.0))))
        rc = max(1.5 * fwhm, 0.15 * re)
        q = float(rng.uniform(0.3, 1.0))
        th = float(rng.uniform(0, np.pi))
        ct, st = math.cos(th), math.sin(th)
        cy, cx = (float(v) for v in rng.uniform(-0.2, 1.2, size=2) * size)
        amp = float(np.exp(rng.uniform(np.log(3), np.log(3000))))
        dy, dx = yy - cy, xx - cx
        u = dx * ct + dy * st
        v = (dy * ct - dx * st) / q
        rho = np.sqrt(u * u + v * v + rc * rc) / re
        prof = np.exp(-b * (rho ** (1 / n) - (rc / re) ** (1 / n)))
        if rng.random() < 0.5:                      # 內部起伏（旋臂、塵埃的斑駁）
            g = ndimage.gaussian_filter(rng.standard_normal((size // 4, size // 4)).astype(np.float32), max(re / 12, 1.0))
            g = ndimage.zoom(g / max(float(g.std()), 1e-6), 4, order=1)[:size, :size]
            prof = prof * np.exp(float(rng.uniform(0.05, 0.3)) * g)
        tint = np.exp(rng.uniform(np.log(0.6), np.log(1.6), size=C)) if C == 3 else np.ones(1)
        out += (amp * prof)[None].astype(np.float32) * tint[:, None, None].astype(np.float32)
    noise = np.stack([bank.tile(rng, size) for _ in range(C)]) * np.sqrt(np.maximum(out, 0) / sky)
    return (out + noise).astype(np.float32)


REMNANT_SKIP = 8000.0    # 背景塊裡傳統去星拿掉的星超過這麼亮（σ）：整塊不用（繞射芒、星暈、方塊補痕留在背景裡）
REMNANT_MIN = 30.0       # 拿掉的星超過這麼亮的，周圍不算損失（半徑見 remnant_radius）


def remnant_radius(peak: float) -> float:
    """背景裡一顆被傳統去星拿掉的星，周圍多大不算損失：一般亮度的星殘跡小（星心殘影 ±0.4σ），1000σ 以上的
    星暈、繞射芒、方塊補痕大得多。"""
    if peak <= 1000:
        return 4 + 8 * math.log10(max(peak, REMNANT_MIN) / REMNANT_MIN)
    return 12 + 25 * math.log10(peak / REMNANT_MIN)


def remnant_mask(Ic: np.ndarray, Bc: np.ndarray) -> np.ndarray | None:
    """背景塊裡傳統去星動過、可能留下殘跡的地方（True＝不算損失）；有超亮的星就回傳 None（整塊不用）。
    背景裡留下的殘跡（繞射芒、星暈、補痕）在輸入和答案裡都有，模型會學成「要保留」，跟要去掉的合成星點衝突。
    評估用的 140 塊：1000σ 以上的星不用的話要丟掉七成，所以只丟最亮的，其他的周圍遮起來（約一成的面積）。"""
    D = (np.asarray(Ic, np.float32) - np.asarray(Bc, np.float32)).mean(axis=0)
    if float(D.max()) > REMNANT_SKIP:
        return None
    big = D > REMNANT_MIN
    out = np.zeros(D.shape, bool)
    if not big.any():
        return out
    lab, n = ndimage.label(big)
    idx = np.arange(1, n + 1)
    peaks = ndimage.maximum(D, lab, idx)
    centres = ndimage.maximum_position(D, lab, idx)
    H, W = D.shape
    for (y, x), pk in zip(centres, peaks):
        R = remnant_radius(float(pk))
        r = int(math.ceil(R))
        y0, y1, x0, x1 = max(0, y - r), min(H, y + r + 1), max(0, x - r), min(W, x + r + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        out[y0:y1, x0:x1] |= (yy - y) ** 2 + (xx - x) ** 2 <= R * R
    return out


def save_remnants(root: Path, name: str) -> None:
    """每塊的 remnant_mask 先算好存起來（<名稱>_rem.npz：packed＝packbits，skip＝整塊不用）。"""
    path = root / f"{name}_rem.npz"
    if path.is_file():
        return
    arrB = np.load(root / f"{name}_B.npy", mmap_mode="r")
    arrI = np.load(root / f"{name}_I.npy", mmap_mode="r")
    packed = np.zeros((len(arrB), CANVAS * CANVAS // 8), np.uint8)
    skip = np.zeros(len(arrB), bool)
    for i in range(len(arrB)):
        rem = remnant_mask(arrI[i], arrB[i])
        if rem is None:
            skip[i] = True
        else:
            packed[i] = np.packbits(rem)
    np.savez(path, packed=packed, skip=skip)


def load_remnants(root: Path, name: str) -> dict:
    """rem_cache 的格式（make_sample）：{第幾塊: packbits 或 None}。"""
    z = np.load(root / f"{name}_rem.npz")
    return {i: (None if sk else row) for i, (row, sk) in enumerate(zip(z["packed"], z["skip"]))}


def make_sample(arrs, stamps, speaks, bank: Bank, rng: np.random.Generator, with_info: bool = False,
                rem_cache: dict | None = None, colour: np.ndarray | None = None):
    """一個訓練樣本：(輸入, 答案, 損失權重)，輸入與答案都扣掉輸入的局部背景（skybg.local_background，推論也一樣）。
    rem_cache：每塊的 remnant_mask 只算一次（packbits；整塊不用的存 None）。colour：這個 master 的星色（stamp_colour）。"""
    arrB, arrI = arrs
    for _try in range(20):
        i = int(rng.integers(len(arrB)))
        if rem_cache is not None and i in rem_cache:
            packed = rem_cache[i]
            rem = None if packed is None else \
                np.unpackbits(packed, count=CANVAS * CANVAS).reshape(CANVAS, CANVAS).astype(bool)
        else:
            rem = remnant_mask(arrI[i], arrB[i])
            if rem_cache is not None:
                rem_cache[i] = None if rem is None else np.packbits(rem)
        if rem is not None:
            break
    else:
        return None
    B = np.nan_to_num(np.asarray(arrB[i], np.float32))
    B = np.clip(B, -50, 3e5)
    k = int(rng.integers(4))
    B = np.rot90(B, k, axes=(1, 2))
    rem = np.rot90(rem, k)
    if rng.random() < 0.5:
        B = B[:, :, ::-1]
        rem = rem[:, ::-1]
    B = np.ascontiguousarray(B)
    C = B.shape[0]
    field = StarField(rng, C, stamps, speaks, colour)
    if rng.random() < PEDESTAL_P:
        B = B + pedestal(rng, C, field.sky, bank)
    if rng.random() < EXTENDED_P:
        B = B + extended(rng, C, field.sky, bank, field.fwhm)
    if rng.random() < NEB_BOOST_P:
        B = B + nebula_boost(rng, B, field.sky, bank)
    S, I, peakmap = field.render(B, bank)
    bg = local_background(I)
    I, B = I - bg, B - bg
    u = float(np.exp(rng.uniform(np.log(0.8), np.log(1.25))))         # 噪聲量得不準一點
    oy, ox = (int(rng.integers(16, CANVAS - PATCH - 16 + 1)), int(rng.integers(16, CANVAS - PATCH - 16 + 1)))
    sl = (slice(None), slice(oy, oy + PATCH), slice(ox, ox + PATCH))
    I, B, S = I[sl] * u, B[sl] * u, S[sl] * u
    pm = peakmap[oy:oy + PATCH, ox:ox + PATCH] * u
    valid = ~rem[oy:oy + PATCH, ox:ox + PATCH]
    if C == 1:
        I, B, S = (np.repeat(a, 3, axis=0) for a in (I, B, S))
    star = ndimage.binary_dilation(S.max(axis=0) > 0.2, iterations=2)
    # 損失權重：星光的地方 10 倍；殘跡附近 0
    w = ((1.0 + 9.0 * star) * valid).astype(np.float32)
    out = (torch.from_numpy(np.ascontiguousarray(I)), torch.from_numpy(np.ascontiguousarray(B)),
           torch.from_numpy(w[None]))
    if with_info:
        return out + (S, pm, valid)
    return out


# ---------------------------------------------------------------------- 網路

def block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.LeakyReLU(0.1, inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.LeakyReLU(0.1, inplace=True))


def asinh(v: torch.Tensor) -> torch.Tensor:
    return torch.sign(v) * torch.log(torch.abs(v) + torch.sqrt(v * v + 1))


def sinh(v: torch.Tensor) -> torch.Tensor:
    return 0.5 * (torch.exp(v) - torch.exp(-v))


class StarlessNet(nn.Module):
    """輸入 (N, 3, H, W) σ 單位的影像，輸出無星圖（同單位）。邊長要是 32 的倍數。"""

    def __init__(self, ch: tuple[int, ...] = WIDTHS):
        super().__init__()
        self.enc = nn.ModuleList()
        cin = 3
        for c in ch:
            self.enc.append(block(cin, c))
            cin = c
        self.dec = nn.ModuleList()
        for c_skip, c in zip(reversed(ch[:-1]), reversed(ch[1:])):
            self.dec.append(block(c + c_skip, c_skip))
        self.head = nn.Conv2d(ch[0], 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def compress(self, x: torch.Tensor) -> torch.Tensor:
        return asinh(x.float() / SOFT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.compress(x)
        z = u / 2
        skips = []
        for i, e in enumerate(self.enc):
            z = e(z)
            if i < len(self.enc) - 1:
                skips.append(z)
                z = F.avg_pool2d(z, 2)
        for d in self.dec:
            s = skips.pop()
            z = F.interpolate(z, size=s.shape[-2:], mode="bilinear", align_corners=False)
            z = d(torch.cat([z, s], 1))
        dlt = self.head(z).float()
        # 上下對稱：扣局部背景後亮星雲旁邊的暗處可以到 −100σ 以下（AI 降噪後 σ 小 4～5 倍，更常見）。
        # 第五版以前下限是 −3（−30σ）：那些地方輸出被截住、等於加光，訓練時也沒有梯度（驗證 NGC2244 兩塊 31～45% 的像素）
        v = torch.clamp(u - dlt, -13.0, 13.0)
        return SOFT * sinh(v)


_KERNEL: dict = {}


def blur(v: torch.Tensor, sigma: float = 1.5) -> torch.Tensor:
    key = (v.device, sigma)
    if key not in _KERNEL:
        r = int(np.ceil(3 * sigma))
        g = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32) ** 2 / (2 * sigma * sigma))
        _KERNEL[key] = (g / g.sum()).to(v.device)
    k = _KERNEL[key]
    r = (len(k) - 1) // 2
    C = v.shape[1]
    v = F.pad(v, (r, r, r, r), mode="reflect")
    v = F.conv2d(v, k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    return F.conv2d(v, k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)


def loss_fn(pred: torch.Tensor, target: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    d = asinh(pred.float() / SOFT) - asinh(target.float() / SOFT)
    loss = (torch.sqrt(d * d + 1e-6) * w).sum() / (w.sum().clamp(min=1.0) * 3)
    if LIN_W > 0:
        # 沒有星光的地方（w＝1）另外看線性的誤差（σ 單位；模糊 1.5 px 只看偏差，那裡輸入＝答案、沒有猜不到的噪聲）：
        # asinh 空間裡亮處的誤差被壓得很小（150σ 的星雲扣掉 8σ，asinh 只差 0.05），模型吃掉亮的星雲幾乎不用付代價
        # （第六版：NGC6888、M16）；整片背景被壓暗 0.1～0.2σ 也是
        bgm = (w == 1.0).float()
        e = blur(pred.float() - target.float(), 1.5)
        loss = loss + LIN_W * (torch.sqrt(e * e + 1e-4) * bgm).sum() / (bgm.sum().clamp(min=1.0) * 3)
    return loss


# ---------------------------------------------------------------------- 驗證

def make_val(root: Path, bank_root: Path, cache: Path, n_per: int = 8) -> list:
    """評估用 master 合成的固定樣本；第一次產生後存到 cache（傳統去星的對照用 .venv 另外算，見 starless_common.py）。
    殘跡附近（remnant_mask）不算：S、pm 設成「不屬於任何一項」（S＝0.1、pm＝0），背景也不算。"""
    if cache.is_file():
        return load_val(cache)
    rng = np.random.default_rng(99)
    bank = Bank(bank_root)
    out = []
    for m in load_meta(root):
        if not m["val"]:
            continue
        arrs = (np.load(root / f"{m['name']}_B.npy", mmap_mode="r"), np.load(root / f"{m['name']}_I.npy", mmap_mode="r"))
        st = np.load(root / f"{m['name']}_stamps.npy")
        sp = stamp_peaks(st)
        col = stamp_colour(st)
        got = 0
        while got < n_per:
            r = make_sample(arrs, st, sp, bank, rng, with_info=True, colour=col)
            if r is None:
                break
            I, B, _w, S, pm, valid = r
            S = np.where(valid[None], S, 0.1).astype(np.float32)
            pm = np.where(valid, pm, 0).astype(np.float32)
            out.append((m["name"], I.numpy(), B.numpy(), S, pm))
            got += 1
    np.savez(cache, names=np.array([o[0] for o in out]), I=np.stack([o[1] for o in out]),
             B=np.stack([o[2] for o in out]), S=np.stack([o[3] for o in out]), pm=np.stack([o[4] for o in out]))
    return out


def validate(model, val, device) -> dict:
    model.eval()
    rows = []
    with torch.no_grad():
        for _name, I, B, S, pm in val:
            p = model(torch.from_numpy(I)[None].to(device))[0].float().cpu().numpy()
            rows.append(metrics(p, B, S, pm))
    model.train()
    return summarize(rows)


def export(model: nn.Module, path: Path, device) -> None:
    model.eval().float()
    dx = torch.zeros(1, 3, 256, 256, device=device)
    torch.onnx.export(model, (dx,), path, input_names=["x"], output_names=["y"], opset_version=17,
                      dynamic_axes={"x": {2: "h", 3: "w"}, "y": {2: "h", 3: "w"}}, dynamo=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="output/ai/starless")
    ap.add_argument("--bank", default="output/ai/noise_bank")
    ap.add_argument("--out", default="output/ai/starless_v1")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--ema", type=float, default=0.999, help="權重移動平均的衰減（驗證、存檔用平均過的）")
    ap.add_argument("--init")
    ap.add_argument("--val-only", action="store_true", help="只產生驗證樣本就結束")
    ap.add_argument("--export", help="只把這個權重（.pt）匯出成 --out 裡的 starless.onnx（訓練中途拿來評估）")
    a = ap.parse_args()
    root, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    model = StarlessNet().to(device).to(memory_format=torch.channels_last)
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=device))
    if a.export:
        model.load_state_dict(torch.load(a.export, map_location=device))
        export(model, out / "starless.onnx", device)
        print("exported", out / "starless.onnx", flush=True)
        return 0
    data = Data(root, Path(a.bank))
    print("train masters", len(data.meta), "crops", sum(m["n"] for m in data.meta), flush=True)
    val = make_val(root, Path(a.bank), out / "val.npz")
    print("val samples", len(val), flush=True)
    if a.val_only:
        return 0
    bfile = out / "baseline.json"
    base = json.loads(bfile.read_text(encoding="utf-8")) if bfile.is_file() else None
    print("traditional:", base, flush=True)
    ident = summarize([metrics(I, B, S, pm) for _n, I, B, S, pm in val])
    print("no removal:", ident, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    loader = torch.utils.data.DataLoader(data, batch_size=a.batch, num_workers=a.workers,
                                         persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None)
    # 權重的指數移動平均（EMA）：驗證、存檔都用它（學習率高的時候各步之間在「去不乾淨／挖過頭」之間擺盪，平均起來穩定）
    ema = StarlessNet().to(device).to(memory_format=torch.channels_last)
    ema.load_state_dict(model.state_dict())
    ema.requires_grad_(False)
    t0, run, best, log = time.time(), 0.0, None, []
    t_last = t0
    for step, (x, t, w) in enumerate(loader, start=1):
        x, t, w = (v.to(device, non_blocking=True) for v in (x, t, w))
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x)
        loss = loss_fn(pred, t, w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            dec = min(a.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - dec)
        lv = float(loss.detach())
        if not math.isfinite(lv):
            print(f"step {step} loss not finite, skip", flush=True)
            continue
        run = 0.98 * run + 0.02 * lv if step > 1 else lv
        if step % 200 == 0:
            now = time.time()
            print(f"step {step} loss {run:.4f} {(now - t_last) / 200 * 1000:.0f} ms/step", flush=True)
            t_last = now
        if step % a.val_every == 0 or step == a.steps:
            v = validate(ema, val, device)
            sc = score(v)
            log.append({"step": step, "val": v, "score": sc})
            if base is None and bfile.is_file():
                base = json.loads(bfile.read_text(encoding="utf-8"))
            tr = f"{score(base):.3f}" if base else "?"
            print(f"  val (score {sc:.3f}, traditional {tr}):", v, flush=True)
            if best is None or sc < best[0]:
                best = (sc, step)
                torch.save(ema.state_dict(), out / "starless.pt")
                print("  best so far", flush=True)
            (out / "log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
        if step >= a.steps:
            break
    model.load_state_dict(torch.load(out / "starless.pt"))
    print("export best step", best[1], flush=True)
    export(model, out / "starless.onnx", device)
    print("exported", out / "starless.onnx", f"total {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
