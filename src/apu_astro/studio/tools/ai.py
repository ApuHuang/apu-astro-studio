"""AI 降噪（Noise2Noise 訓練的 U-Net，ONNX 格式，用 DirectML 在 Windows 的顯示卡上跑，沒有就用 CPU）。

模型在使用者自己的資料上訓練：同一組對齊好的 sub 分兩半各自疊，學「同一片天空的兩份噪聲」之間的差，
不需要乾淨的標準答案（tools/ai/make_n2n.py、train_n2n.py）。
一個色版一個色版做；先換成「比天空亮幾倍噪聲」的單位，所以不同相機、不同張數共用同一個模型。

模型的修正量只有細的部分（輸出先減掉自己模糊過的版本，做在模型裡；模糊幾 px 寫在模型旁邊的 n2n.json，第十六版是 12 px）：
大範圍的亮度、顏色不該被改（第一版沒有這個限制，M81 的星系核心整片變暗變色）。
降噪後量到的噪聲變小，下游依噪聲決定的東西（自動拉伸、去星的門檻）都要把降了幾倍乘回去（State.notes 的 denoise_ratio）。
guard＝推論時再做一次高通（舊模型用；現在的模型已經內建，再做反而變差）。
"""

from __future__ import annotations

import atexit
import json
import math
import threading
from pathlib import Path

import numpy as np
from apu_processing import api as papi
from scipy import ndimage

from .. import backend, ops
from ..skybg import local_background
from . import T, Ctx, Tool, record_denoise_ratio, register, slider, toggle

MODEL = Path(__file__).resolve().parents[2] / "assets" / "n2n.onnx"
MODEL_RGB = Path(__file__).resolve().parents[2] / "assets" / "n2n_rgb.onnx"   # 彩色：三個色版一起看（有的話）
GUARD_SIGMA = 3.0
# DirectML 不支援同一個 session 同時被兩條執行緒 run（會當掉，segfault）。後製頁取消舊工作時不等它結束就開新的，
# 舊的那條還在跑目前這一塊；所以所有推論都排隊經過這把鎖（每塊之間會 ctx.check，取消的最多再跑完一塊）。
_run_lock = threading.Lock()
_nets: dict[tuple[Path, bool], object] = {}      # (模型檔, 用 CPU) → 載入好的 onnxruntime session；拿著 _run_lock 才能動
DML = "DmlExecutionProvider"


def available() -> bool:
    return MODEL.is_file()


def available_rgb() -> bool:
    return MODEL_RGB.is_file()


class Net:
    """一個模型的一次工作（一張影像的所有分塊）。cpu：顯示卡中途不行了，剩下的塊都用 CPU，不用每塊再試一次；
    下一次工作（重新拿一個 Net）再從顯示卡試起。"""

    def __init__(self, path: Path, cpu: bool = False):
        self.path, self.cpu = path, cpu


def _open(path: Path, cpu: bool = False):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    names = ("CPUExecutionProvider",) if cpu else (DML, "CPUExecutionProvider")
    providers = [p for p in names if p in ort.get_available_providers()]
    sess = ort.InferenceSession(str(path), opts, providers=providers)
    if DML in providers and DML not in sess.get_providers():        # 載入時 onnxruntime 自己改用 CPU（沒有說）
        backend.fell_back("ai")
    return sess


def _loaded(path: Path, cpu: bool):
    sess = _nets.get((path, cpu))
    if sess is None:
        sess = _nets[path, cpu] = _open(path, cpu)
    return sess


def _run(net: Net, feeds: dict) -> np.ndarray:
    """跑一次推論，回傳第一個輸出。一律經過 _run_lock（見上）。
    顯示卡記憶體不夠或出錯：清掉重載再試一次，還是不行就改用 CPU（慢很多，但不會整個失敗）。"""
    with _run_lock:
        for again in (True, False):
            if net.cpu:
                break
            try:
                sess = _loaded(net.path, False)
                return sess.run(None, feeds)[0]
            except Exception:  # noqa: BLE001  （DirectML 的錯誤只有一種 RuntimeException，分不出原因）
                sess = _nets.pop((net.path, False), None)
                if sess is not None and DML not in sess.get_providers():
                    raise                   # 本來就在 CPU 上：不是顯示卡的問題
            sess = None
            backend.free()
            if not again:
                net.cpu = True
                backend.fell_back("ai")
        return _loaded(net.path, True).run(None, feeds)[0]


def _release() -> None:
    """程式結束時先放掉 session（等進行中的推論跑完）：留到直譯器收尾的垃圾回收才釋放的話，
    DirectML 那時可能已經在拆，偶爾 access violation。"""
    with _run_lock:
        _nets.clear()
    import gc
    gc.collect()


atexit.register(_release)


def session() -> Net:
    return Net(MODEL)


def session_rgb() -> Net:
    return Net(MODEL_RGB)


# ---------------------------------------------------------------------- 去星的「仿製填滿」

MODEL_INPAINT = Path(__file__).resolve().parents[2] / "assets" / "inpaint.onnx"


def available_inpaint() -> bool:
    return MODEL_INPAINT.is_file()


def session_inpaint() -> Net:
    return Net(MODEL_INPAINT)


def inpaint_planes(planes: np.ndarray, mask: np.ndarray, base: np.ndarray, ctx: Ctx | None = None,
                   noise_ratio: float = 1.0, tile: int = 512, pad: int = 128,
                   only: np.ndarray | None = None) -> np.ndarray:
    """星點的洞用 AI 補（tools/ai/train_inpaint.py：在沒有星的地方挖洞、原圖當答案訓練的）。
    planes：(C, H, W) 線性；mask：洞；base：調和內插補好的（backend.harmonic_fill，模型在它上面加修正）。
    只補亮度（各色版平均），顏色照 base 的平滑內插：各色版各自補的話洞裡容易出色斑。每個色版加一樣的亮度修正
    （＝亮度用 AI 的、色差「色版−亮度」用平滑內插的；按各色佔亮度的比例分的話，去光梯度後天空接近 0，比例不穩）。
    noise_ratio：前面的降噪讓單一像素的噪聲降了幾倍（訓練用的是沒降噪的 master，噪聲單位要換回去）。
    only：只改這些洞（其他的洞模型也知道是洞，但結果照 base）。
    分塊算（tile＋四周 pad 當周圍的參考），沒有要改的洞的塊跳過。"""
    only = mask if only is None else only & mask
    if not only.any():
        return base
    L = planes.mean(axis=0)
    Lh = base.mean(axis=0)
    sky, sig = sky_sigma(L, dist=1)
    sig *= max(float(noise_ratio), 1.0)
    x = ((np.where(mask, Lh, L) - sky) / sig).astype(np.float32)
    m = mask.astype(np.float32)
    h, w = x.shape
    y = x.copy()
    sess = session_inpaint()
    jobs = [(yy, xx) for yy in range(0, h, tile) for xx in range(0, w, tile) if only[yy:yy + tile, xx:xx + tile].any()]
    for done, (yy, xx) in enumerate(jobs):
        if ctx is not None:
            ctx.check()
        y0, x0 = max(0, yy - pad), max(0, xx - pad)
        y1, x1 = min(h, yy + tile + pad), min(w, xx + tile + pad)
        bx, bm = x[y0:y1, x0:x1], m[y0:y1, x0:x1]
        ph, pw = (-bx.shape[0]) % 32, (-bx.shape[1]) % 32          # 網路縮小 5 次：邊長要是 32 的倍數
        if ph or pw:
            bx = np.pad(bx, ((0, ph), (0, pw)), mode="reflect")
            bm = np.pad(bm, ((0, ph), (0, pw)), mode="constant")
        res = _run(sess, {"x": bx[None, None], "mask": bm[None, None]})[0, 0]
        th, tw = min(tile, h - yy), min(tile, w - xx)
        y[yy:yy + th, xx:xx + tw] = res[yy - y0:yy - y0 + th, xx - x0:xx - x0 + tw]
        if ctx is not None:
            ctx.progress(0.4 + 0.3 * (done + 1) / len(jobs), "inpaint")
    delta = np.where(only, y * sig + sky - Lh, 0.0).astype(np.float32)
    return (base + delta[None]).astype(np.float32)


# ---------------------------------------------------------------------- AI 去星

MODEL_STARLESS = Path(__file__).resolve().parents[2] / "assets" / "starless.onnx"
STARLESS_TILE = 512
STARLESS_PAD = 160       # 分塊四周多算的範圍（模型看得到的範圍大：亮星的星暈、繞射芒）


def available_starless() -> bool:
    return MODEL_STARLESS.is_file()


def session_starless() -> Net:
    return Net(MODEL_STARLESS)


STARLESS_ZOOMS = (1, 2, 4)
ZOOM_WHOLE_MAX = 16_000_000      # 放大後不超過這麼多像素：整張放大一次再分塊（快速層、互動層）；更大的每個窗各自放大


def _half(a: np.ndarray) -> np.ndarray:
    """(..., H, W) 每 2×2 平均（H、W 是偶數）。比 _block_mean 的 reshape＋mean 快好幾倍。"""
    return (a[..., 0::2, 0::2] + a[..., 1::2, 0::2] + a[..., 0::2, 1::2] + a[..., 1::2, 1::2]) * np.float32(0.25)


def _shrink(a: np.ndarray, f: int) -> np.ndarray:
    """(C, H·f, W·f) → (C, H, W) 區塊平均（f＝2、4）。"""
    while f > 1:
        a, f = _half(a), f // 2
    return a


def _zoom_up(x: np.ndarray, f: int) -> np.ndarray:
    """(C, H, W) 放大 f 倍（雙線性，像素中心對齊；f＝4 是放大 2 倍兩次）。"""
    while f > 1:
        x = np.stack([_up2(_up2(c, 0), 1) for c in x])
        f //= 2
    return x


def _zoom_back(x: np.ndarray, up: np.ndarray, res: np.ndarray, f: int) -> np.ndarray:
    """放大過的影像 up 給模型得到 res，縮回 x 的尺寸。放大再縮回等於模糊一次（每軸 [⅛, ¾, ⅛]）：星點的地方（模型拿掉
    超過 2σ，外擴 1 px）用模糊過的結果（星點的光也是在模糊過的影像上拿掉的，才對得上；噪聲少一點，_run_ai 的紋理會補），
    其他地方原圖減模型拿掉的（沒動就是原圖）。試過的：全部用「原圖減拿掉的縮回來」→ 星心的光比模糊過的尖，扣不乾淨
    （IC434 縮小 4 倍的星點誤差 27σ）；放大後每格補回原值（區塊平均不變）→ 星心變方塊，放大 2 倍時挖過頭（IC434 −9σ）。"""
    removed = _shrink(up - res, f)
    smooth = _shrink(up, f) - removed
    core = ndimage.binary_dilation(removed.mean(axis=0) > 2.0, iterations=1)
    return np.where(core[None], smooth, x - removed).astype(np.float32)


def _starless_tiles(sess, x: np.ndarray, tile: int, pad: int, ctx: Ctx | None, zoom: int = 1) -> np.ndarray:
    """分塊跑模型（x：(3, H, W)，σ 單位、已扣局部背景）。zoom > 1：每個窗各自放大再給模型（窗在 x 上縮小 zoom 倍，
    送進模型的大小不變）。"""
    _C, h, w = x.shape
    y = np.empty_like(x)
    tile, pad = tile // zoom, pad // zoom
    win = tile + 2 * pad
    wh, ww = min(win, h), min(win, w)
    jobs = [(yy, xx) for yy in range(0, h, tile) for xx in range(0, w, tile)]
    for done, (yy, xx) in enumerate(jobs):
        if ctx is not None:
            ctx.check()
        y0 = min(max(0, yy - pad), h - wh)
        x0 = min(max(0, xx - pad), w - ww)
        block = x[:, y0:y0 + wh, x0:x0 + ww]
        feed = _zoom_up(block, zoom) if zoom > 1 else block
        fh, fw = feed.shape[1:]
        ph, pw = (-fh) % 32, (-fw) % 32
        if ph or pw:
            feed = np.pad(feed, ((0, 0), (0, ph), (0, pw)), mode="reflect")
        res = _run(sess, {"x": np.ascontiguousarray(feed[None], np.float32)})[0][:, :fh, :fw]
        if zoom > 1:
            res = _zoom_back(block, feed[:, :fh, :fw], res, zoom)
        th, tw = min(tile, h - yy), min(tile, w - xx)
        y[:, yy:yy + th, xx:xx + tw] = res[:, yy - y0:yy - y0 + th, xx - x0:xx - x0 + tw]
        if ctx is not None:
            ctx.progress(0.1 + 0.6 * (done + 1) / len(jobs), "ai")
    return y


# AI 去星的保護（模型輸出之後、加回局部背景，σ 單位，在目前的解析度上）
GUARD_CORE = 10.0       # 星核：拿掉的量（三色平均、模糊 1 px）超過這麼多 σ
GUARD_BRIGHT = 100.0    # 只管亮星：星核裡拿掉的量最大超過這麼多 σ
GUARD_REACH = 1.5       # 管的範圍：星核等效半徑的 1.5 倍＋GUARD_ADD px
GUARD_ADD = 4.0
GUARD_BLUR = 2.0        # 比的是模糊 2 px 的（噪聲紋理不動）
GUARD_EPS = 0.05        # 暗不到這麼多 σ 不補（模糊後還有約 0.1σ 的噪聲）
COLOUR_FOOT = 1.0       # 星點範圍：拿掉的量（模糊 1 px）超過這麼多 σ，再外擴 2 px
COLOUR_BLUR = 1.5
COLOUR_SOFT = 3.0    # 色彩保護：亮度遠大於這個（σ）的地方內插顏色的比值，暗天空內插差值


def guard_removed(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """模型拿掉的量（三色平均，模糊 1 px）：兩道保護共用。"""
    return ops.blur((x - y).mean(axis=0).astype(np.float32), 1.0)


def guard_dark(x: np.ndarray, y: np.ndarray, check=lambda: None, removed: np.ndarray | None = None) -> np.ndarray:
    """亮星挖過頭補回去：亮星星核外擴（GUARD_REACH）的範圍裡，無星圖（模糊 GUARD_BLUR）不能比外圈調和內插進來的暗，
    暗的補回去、最多補回這裡拿掉的量。x：模型的輸入、y：模型的輸出（(C, H, W)，σ 單位）。
    模型照訓練資料的星暈去扣：合成星的星暈平均比實拍的大，實拍的亮星常常扣過頭——NGC6888 星雲上的亮星中間比周圍
    暗 2σ 以上（一個暗洞），LBN576 最亮的星中間 −0.5σ；合成驗證集反而是去不夠（所以只補暗的、不往下修）。
    外圈的距離跟著星核大小：固定一圈的話大的星外圈還在暗盤裡，補不起來。"""
    C, H, W = y.shape
    Rm = guard_removed(x, y) if removed is None else removed
    core = Rm > GUARD_CORE
    lab, n = ndimage.label(core)
    if n == 0:
        return y
    # 星核的面積、哪些是亮星：只看星核的像素（bincount；scipy 的 labeled 統計掃整張，2000 萬像素 9000 個星核 3 秒）
    area = np.bincount(lab[core], minlength=n + 1)
    bright = np.zeros(n + 1, bool)
    bright[np.unique(lab[Rm > GUARD_BRIGHT])] = True
    bright[0] = False
    G = np.zeros((H, W), bool)
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None or not bright[i]:
            continue
        reach = math.sqrt(area[i] / math.pi) * GUARD_REACH + GUARD_ADD
        r = int(math.ceil(reach)) + 1
        y0, y1 = max(0, sl[0].start - r), min(H, sl[0].stop + r)
        x0, x1 = max(0, sl[1].start - r), min(W, sl[1].stop + r)
        # 每個像素歸最近的星核：亮星範圍裡的暗星（自己沒有要管）和它周圍一塊留在外面，當調和內插的邊界
        # （整片都算進來的話邊界退到很遠，NGC6888 星雲上的飽和星殘影 −0.2σ → −0.6σ）
        near_d, (iy, ix) = ndimage.distance_transform_edt(lab[y0:y1, x0:x1] == 0, return_indices=True)
        G[y0:y1, x0:x1] |= (lab[y0:y1, x0:x1][iy, ix] == i) & (near_d <= reach)
    if not G.any():
        return y
    out = y.copy()
    for c in range(C):
        check()
        yb = ops.blur(y[c], GUARD_BLUR)
        ref = backend.harmonic_fill(yb[None], G)[0]
        rb = ops.blur(x[c] - y[c], GUARD_BLUR)
        out[c] += np.where(G, np.clip(ref - yb - GUARD_EPS, 0, np.maximum(rb, 0)), 0).astype(np.float32)
    return out


def guard_colour(x: np.ndarray, y: np.ndarray, check=lambda: None, removed: np.ndarray | None = None) -> np.ndarray:
    """星點範圍裡的低頻色彩（各色版 − 三色平均，模糊 COLOUR_BLUR）改用周圍調和內插的；亮度、噪聲紋理不動。
    模型各色版各自去，扣多扣少不一樣：NGC2244 亮星的繞射芒留下綠色的十字暗影，LBN576 很紅的星留下一塊暗紅斑。"""
    C = y.shape[0]
    if C < 3:
        return y
    fp = (guard_removed(x, y) if removed is None else removed) > COLOUR_FOOT
    if not fp.any():
        return y
    fp = ndimage.binary_dilation(fp, iterations=2)
    lum = y.mean(axis=0)
    # 內插的是「色差 ÷ (亮度＋COLOUR_SOFT)」：σ 單位的色差跟亮度成正比，範圍大、亮度有梯度的地方（模型在 M31 核心
    # 拿掉一大片，範圍等效半徑 113 px）直接內插色差會把邊上的顏色按錯的比例搬進去，核心變黃（藍 −6σ）。
    # 暗天空（亮度 ≪ COLOUR_SOFT）跟直接內插色差一樣
    soft = (np.maximum(ops.blur(lum.astype(np.float32), COLOUR_BLUR), 0) + COLOUR_SOFT).astype(np.float32)
    out = y.copy()
    for c in range(C):
        check()
        cb = ops.blur((y[c] - lum).astype(np.float32), COLOUR_BLUR)
        ref = backend.harmonic_fill((cb / soft)[None], fp)[0] * soft
        out[c] += np.where(fp, ref - cb, 0).astype(np.float32)
    return out


DIFFUSE_OPEN = 8.0      # 大尺度：拿掉的量做 opening 的圓盤半徑（完整解析度 px），星點比這小的整顆被去掉
DIFFUSE_SHARP = 0.25    # 星核裡原圖的尖銳度（減掉模糊 4 px 的）最大值要有拿掉的量最大值的這個比例（飽和星平頂：M31 一顆 0.42）
DIFFUSE_BIG = 50        # 這麼大（完整解析度 px²）以上的星核另外檢查：原圖最亮的點要在這塊裡面（不是亮結構的邊）
DIFFUSE_REACH = 3.0     # 星點的範圍：星核等效半徑的 3 倍＋DIFFUSE_ADD px（亮星拿掉的量降到 0.2σ 的距離：LBN576、IC434
DIFFUSE_ADD = 10.0      # 等效半徑 8～23 px 的星是 25～75 px）；比 guard_dark 的範圍大，不然星暈被當成大尺度補回（ADD 4 的話 6～12 px 星暈殘留多 0.1～0.2σ）。
                        # 代價：M31 光帶上的星範圍大，光帶只補到 −0.8σ（沒補 −3.4σ，亮度約 50σ）


def guard_diffuse(x: np.ndarray, y: np.ndarray, check=lambda: None, removed: np.ndarray | None = None,
                  scale: float = 1.0) -> np.ndarray:
    """不在星點附近、大尺度地被拿掉的光補回去。模型在 M31 核心外圍（亮度急降的地方）把一條寬 80 px 的光帶當星暈扣掉
    （3～8%，拿掉的量 5～37σ，傳統去星沒動）。
    做法：星核（拿掉的量的頂、原圖也是尖的、大的還要原圖最亮的點在裡面）外擴（DIFFUSE_REACH 倍等效半徑＋DIFFUSE_ADD px）
    的範圍 Z 以外，拿掉的量做 opening（半徑 DIFFUSE_OPEN，比星點大的才留下）就是要補回去的；Z 裡面用調和內插接上
    （星點落在光帶上，星點底下的光帶也要補）。補的量不超過拿掉的量，顏色照拿掉的量（模糊 4 px）的比例。
    在縮小 2 倍的格子上量（scale＝這個解析度一個像素是完整解析度的幾個）。"""
    C, H, W = y.shape
    Rm = guard_removed(x, y) if removed is None else removed
    f = 2 if min(H, W) >= 64 else 1
    h2, w2 = -(-H // f), -(-W // f)

    def shrink(a):
        p = np.zeros((h2 * f, w2 * f), np.float32)
        p[:H, :W] = a
        return p.reshape(h2, f, w2, f).mean(axis=(1, 3))

    px = max(scale, 1e-3) * f                              # 格子的一格是完整解析度的幾 px
    Rs = shrink(np.maximum(Rm, 0))
    Ls = shrink(x.mean(axis=0))
    # 星核＝拿掉的量超過 GUARD_CORE 的連通區（不要用「超過附近最大值的幾成」切：亮星陡的星心會跟外圈分開，
    # 外圈那一圈不尖、被當成大尺度補回）
    core = Rs > GUARD_CORE
    lab, n = ndimage.label(core)
    if n == 0:
        return y
    check()
    idx = lab[core]
    area = np.bincount(idx, minlength=n + 1).astype(np.float32)
    S = Ls - ops.blur(Ls, max(0.5, 4 / px))
    pkS = np.full(n + 1, -np.inf, np.float32)
    pkR = np.zeros(n + 1, np.float32)
    np.maximum.at(pkS, idx, S[core])
    np.maximum.at(pkR, idx, Rs[core])
    star = pkS >= DIFFUSE_SHARP * pkR
    Lb = ops.blur(Ls, max(0.5, 1.5 / px))
    big = DIFFUSE_BIG / (px * px)
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None or not star[i] or area[i] < big:
            continue
        rr = int(math.ceil(math.sqrt(area[i] / math.pi))) + max(1, int(round(4 / px)))
        ys = slice(max(0, sl[0].start - rr), sl[0].stop + rr)
        xs = slice(max(0, sl[1].start - rr), sl[1].stop + rr)
        if Lb[ys, xs].max() > Lb[ys, xs][lab[ys, xs] == i].max() + 1.0:
            star[i] = False
    star[0] = False
    keep = star[lab]
    if keep.any():
        lab2, n2 = ndimage.label(keep)
        area2 = np.bincount(lab2[keep], minlength=n2 + 1).astype(np.float32)
        reach = np.sqrt(area2 / math.pi) * DIFFUSE_REACH + DIFFUSE_ADD / px
        reach[0] = 0
        dist, (iy, ix) = ndimage.distance_transform_edt(~keep, return_indices=True)
        Z = dist <= reach[lab2[iy, ix]]
        del dist, iy, ix
    else:
        Z = np.zeros_like(core)
    check()
    r = max(1, int(round(DIFFUSE_OPEN / px)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    op = ndimage.grey_opening(Rs, footprint=yy * yy + xx * xx <= r * r).astype(np.float32)
    if Z.any():
        op = backend.harmonic_fill(np.where(Z, 0, op).astype(np.float32)[None], Z)[0]
    if not (op > 0.05).any():
        return y
    D = np.kron(op, np.ones((f, f), np.float32))[:H, :W]
    if f > 1:
        D = ops.blur(D, f / 2)
    D = np.clip(D, 0, np.maximum(Rm, 0))
    check()
    # 顏色：照拿掉的量（模糊 4 px）各色版的比例
    Rc = np.stack([ops.blur((x[c] - y[c]).astype(np.float32), 4.0) for c in range(C)])
    Rcm = Rc.mean(axis=0)
    ok = Rcm > 0.05
    out = y.copy()
    for c in range(C):
        ratio = np.where(ok, np.clip(Rc[c] / np.where(ok, Rcm, 1), 0, 3), 1).astype(np.float32)
        out[c] += D * ratio
    return out


TEXTURE_FOOT = 0.5      # 紋理：模型拿掉的量（模糊 1 px）超過這麼多 σ 的地方，再外擴 2 px
TEXTURE_HP = 1.5        # 量細噪聲用的高通（減掉模糊這麼多 px 的）
TEXTURE_WIN = 1.5       # 局部噪聲強度：高通平方模糊這麼多 px 再開根號（3 px 的話小星的範圍被外圈的噪聲撐高，只補到 0.72～0.79）


def _local_rms(a: np.ndarray) -> np.ndarray:
    hp = (a - ops.blur(a, TEXTURE_HP)).astype(np.float32)
    return np.sqrt(np.maximum(ops.blur(hp * hp, TEXTURE_WIN), 0)).astype(np.float32)


def guard_texture(x: np.ndarray, y: np.ndarray, check=lambda: None, removed: np.ndarray | None = None,
                  scale: float = 1.0) -> np.ndarray:
    """模型拿掉星點的地方補回缺的噪聲紋理。模型在拿掉的地方輸出的是「平均的猜測」：細噪聲只剩周圍的 13～78%
    （越亮的星越平；output/ai/starless_scratch/disc_texture.py，六塊實拍），亮星的位置一塊沒有紋理的平滑圓盤，
    拉伸後像補過的痕跡（2026-12-09 跟 StarNet v1 比看到的，它那裡有紋理）。
    做法：拿掉的範圍裡量局部細噪聲（高通後的 RMS），跟範圍外調和內插進來的比，缺的部分（√(1−比²)）用傳統去星的
    match_texture 從這張圖別處搬噪聲紋理補上（亮度接近、沒有結構的地方，依噪聲隨亮度的曲線調強度）。
    本來就有噪聲的地方（比≈1）不加。"""
    from .stars import match_texture
    R = guard_removed(x, y) if removed is None else removed
    M = R > TEXTURE_FOOT
    if not M.any():
        return y
    px = 1.0 / max(scale, 1e-6)
    M = ndimage.binary_dilation(M, iterations=max(1, int(round(2 * px))))
    check()
    L = y.mean(axis=0).astype(np.float32)
    got = _local_rms(L)
    # 期望的噪聲：範圍外（再外擴 TEXTURE_WIN 才不被範圍裡的平滑拉低）的局部噪聲內插進來
    edge = ndimage.binary_dilation(M, iterations=int(math.ceil(2 * TEXTURE_WIN)))
    want = backend.harmonic_fill(got[None], edge)[0]
    ratio = got / np.maximum(want, 1e-6)
    w = np.sqrt(np.clip(1.0 - ratio * ratio, 0.0, 1.0)).astype(np.float32)
    w = np.where(M, ops.blur(w, 1.0), 0.0).astype(np.float32)
    if not (w > 0.05).any():
        return y
    check()
    tex = match_texture(y, M, y, scale) - y
    return (y + tex * w[None]).astype(np.float32)


def starless_zoom(fwhm: float | None, most: int = 4) -> int:
    """星點這麼小（這個解析度的 FWHM，px，不含像素本身的寬度）要先放大幾倍再給模型：放大後要有 2.2 px 左右。
    訓練的星大多 1.3～6 px，太小的漏很多（縮小 4 倍直接跑：LBN576、IC434、M31 漏掉 27～40% 的星點像素；
    縮小 2 倍：IC434 10%）。放大到 2.4 px 以上後都 ≤2%；只到 1.2～1.5 px 還漏 9～18%（scratchpad 的 quick_zoom.py）。
    快速預覽、互動層、欠取樣的廣角影像都會用到。most：最多放大幾倍（快速層放大 4 倍比完整解析度還慢，最多 2）。"""
    if fwhm is None or fwhm >= 2.2:
        return 1
    return 2 if fwhm >= 1.1 or most < 4 else 4


def starless_planes(planes: np.ndarray, units: list[tuple[float, float]], ctx: Ctx | None = None,
                    tile: int = STARLESS_TILE, pad: int = STARLESS_PAD, zoom: int = 1, guard: bool = True) -> np.ndarray:
    """AI 去星（tools/ai/train_starless.py：在真實背景上放合成星點訓練的 U-Net）：回傳無星圖 (C, H, W)，線性、跟輸入同單位。
    planes：(C, H, W) 線性；units：每色版的 (天空, 噪聲 σ)，模型吃「扣天空、除以 σ、再扣局部背景」的單位
    （skybg.local_background：亮背景上的星跟暗天空上的一樣）。單色複製成三份再平均回來。
    分塊算：每塊 tile×tile，連四周 pad 一起送進模型；送進去的窗一律同樣大（tile＋2·pad，影像邊上的窗往內移，
    不縮小），DirectML 每種輸入大小要編譯一次，大小一樣只編譯一次。影像比窗小就整張（邊長補到 32 的倍數）。
    zoom（starless_zoom）：先放大 zoom 倍再給模型、縮回來（_zoom_back）；局部背景的格子也縮小 zoom 倍（＝放大後的 32 px）。
    放大後不大（ZOOM_WHOLE_MAX）整張放大一次再分塊，不然每個窗各自放大。
    guard：模型的結果再過四道保護（guard_diffuse 離星點遠、大尺度被拿掉的光補回，guard_dark 亮星挖過頭補回、guard_colour 星點範圍的低頻色彩用周圍的、
    guard_texture 拿掉星點的地方補回缺的噪聲紋理）。"""
    C, h, w = planes.shape
    zoom = int(zoom) if int(zoom) in STARLESS_ZOOMS else 1
    x = np.stack([(p - s) / g for p, (s, g) in zip(planes, units)]).astype(np.float32)
    bg = local_background(x, block=max(4, 32 // zoom))
    x -= bg
    if C == 1:
        x = np.repeat(x, 3, axis=0)
    sess = session_starless()
    if zoom > 1 and h * w * zoom * zoom <= ZOOM_WHOLE_MAX:
        up = _zoom_up(x, zoom)
        y = _zoom_back(x, up, _starless_tiles(sess, up, tile, pad, ctx), zoom)
    else:
        y = _starless_tiles(sess, x, tile, pad, ctx, zoom)
    if C == 1:
        y = y.mean(axis=0, keepdims=True)
        x = x[:1]
    y += bg
    if guard:
        # 在加回局部背景之後比：局部背景在亮星上還是被抬高一點（0.1～0.2σ），扣掉它再比的話星心會補得比外圈亮
        x += bg
        check = ctx.check if ctx is not None else (lambda: None)
        removed = guard_removed(x, y)
        y = guard_diffuse(x, y, check, removed, ctx.scale if ctx is not None else 1.0)
        removed = guard_removed(x, y)
        y = guard_dark(x, y, check, removed)
        if C == 3:
            y = guard_colour(x, y, check, removed)
        y = guard_texture(x, y, check, removed, ctx.scale if ctx is not None else 1.0)
        if ctx is not None:
            ctx.progress(0.8, "ai")
    return np.stack([y[c] * g + s for c, (s, g) in enumerate(units)]).astype(np.float32)


_model_meta_cache: dict[str, dict] = {}


def _model_meta() -> dict:
    key = str(MODEL)
    if key not in _model_meta_cache:
        try:
            _model_meta_cache[key] = dict(json.loads(MODEL.with_suffix(".json").read_text(encoding="utf-8")))
        except (OSError, ValueError):
            _model_meta_cache[key] = {}
    return _model_meta_cache[key]


def noise_dist() -> int:
    """模型訓練時量噪聲用相隔幾列的像素差（模型旁邊的 n2n.json；沒有＝1，相鄰像素，第八版）。
    推論要跟訓練用一樣的量法，不然噪聲單位不一樣（見 tools/ai/train_n2n.py 的 robust_sky_sigma）。"""
    return int(_model_meta().get("noise_dist", 1))


def guard_sigma() -> float:
    """推論後在天空再高通一次的尺度：跟模型訓練時的修正量高通一樣（n2n.json 的 hp；沒有＝GUARD_SIGMA 3 px）。
    第十五版起模型可以改到 12 px 以上的斑，推論再切回 3 px 的話等於白練。"""
    return float(_model_meta().get("hp", GUARD_SIGMA))


def sky_sigma(a: np.ndarray, dist: int | None = None) -> tuple[float, float]:
    """天空與噪聲 σ。dist：量噪聲用相隔幾列的像素差；預設跟著目前的模型（評估工具比較不同模型時固定用 1）。"""
    sky = float(np.median(a[:: 4, :: 4]))
    dist = noise_dist() if dist is None else dist
    if dist == 1:
        d = (a[1::2, ::2] - a[:-1:2, ::2])[::2, ::2]
    else:
        d = (a[dist:, ::2] - a[:-dist, ::2])[::4, ::2]
    sigma = float(np.median(np.abs(d - np.median(d)))) * 1.4826 / math.sqrt(2)
    return sky, max(sigma, 1e-9)


DARK_LIMIT = 4.0      # 比周圍（5×5 中位數）暗這麼多倍局部噪聲的單點，先補掉
BRIGHT_FADE = 30.0    # 比天空亮這麼多倍噪聲的地方，AI 的修正漸漸減少（亮處噪聲本來就不明顯，模型在那裡也比較不準）


def _median5(x: np.ndarray) -> np.ndarray:
    """5×5 中位數；有 N 卡用 GPU（整張 2000 萬像素 0.02 秒，CPU 要 6 秒）。"""
    def run(cp):
        if cp is None:
            return ndimage.median_filter(x, size=5, mode="reflect")
        import cupyx.scipy.ndimage as cnd
        return cp.asnumpy(cnd.median_filter(cp.asarray(x, dtype=cp.float32), size=5, mode="reflect"))

    return backend.prefer_gpu(run, x.size > 1_000_000)


def fix_dark_pixels(x: np.ndarray) -> tuple[np.ndarray, int]:
    """x：噪聲單位的 2D 影像。比周圍暗很多的單點（壞點、對齊／去馬賽克留下的）換成周圍的中位數。
    天文影像裡沒有真的「一個像素比四周暗 4σ」的東西；亮的點（星）不動。
    不補的話 AI 只修得掉一部分（修正量有上限），四周變乾淨後反而更明顯，拉伸、銳化後變成黑點。"""
    med = _median5(x)
    s = np.sqrt(1 + np.maximum(med, 0) / 16)
    bad = (x - med) < -DARK_LIMIT * s
    n = int(bad.sum())
    if n:
        x = np.where(bad, med, x).astype(np.float32)
    return x, n


def bright_fade(pred: np.ndarray) -> np.ndarray:
    """AI 修正量的權重：天空 1，亮度到 BRIGHT_FADE 倍噪聲時 0.5，再亮就漸漸到 0。
    模擬驗證（NGC6888 Ha、NGC2244）：不淡出時亮處、星核的誤差比原圖多 10～30%，淡出後跟原圖一樣，天空不受影響。
    亮度先模糊 6 px：權重在星點周圍慢慢變（5 px 方塊平均時權重在星點邊緣突然掉到 0，
    星點周圍的修正被切掉一半，留下 0.2～0.3σ 的低頻光暈）。"""
    level = ops.blur(np.maximum(pred, 0).astype(np.float32), 6.0)
    return (1.0 / (1.0 + (level / BRIGHT_FADE) ** 2)).astype(np.float32)


def star_protect(fixed: list[np.ndarray]) -> np.ndarray:
    """星點範圍的權重（星心 1、往外平滑到 0）。AI 對三個色版各自降噪，暗星的輪廓會被修得不一樣，
    星色就偏了（模擬測試：11～19% 的星比加噪的輸入還偏）；星點範圍不修，只修星點之間的背景。
    預設不用：星點周圍留著原本的噪聲、背景乾淨，每顆星像長了一圈噪聲（比星色偏一點更明顯）。"""
    L = np.mean(fixed, axis=0)
    stars = papi.find_stars(L, 4.0)
    wgt = ndimage.maximum_filter(stars.weight.astype(np.float32), size=3)
    return ops.blur(wgt, 1.0)


def _block_mean(x: np.ndarray, f: int) -> np.ndarray:
    h, w = (x.shape[0] // f) * f, (x.shape[1] // f) * f
    return x[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3))


def _up2(c: np.ndarray, axis: int) -> np.ndarray:
    """沿一個軸放大 2 倍（線性，像素中心對齊）：新的像素 2i＝¾c[i]＋¼c[i−1]、2i＋1＝¾c[i]＋¼c[i＋1]。"""
    c = np.moveaxis(c, axis, 0)
    prev = np.concatenate([c[:1], c[:-1]])
    nxt = np.concatenate([c[1:], c[-1:]])
    out = np.empty((2 * c.shape[0],) + c.shape[1:], np.float32)
    out[0::2] = 0.75 * c + 0.25 * prev
    out[1::2] = 0.75 * c + 0.25 * nxt
    return np.moveaxis(out, 0, axis)


def _upsample(c: np.ndarray, f: int, shape: tuple[int, int]) -> np.ndarray:
    """_block_mean 的反向（雙線性，像素中心對齊）。"""
    h, w = shape
    if f == 2:          # 常用的情況：直接算，比 map_coordinates 快十倍（完整解析度三色省 3 秒）
        up = _up2(_up2(c.astype(np.float32), 0), 1)
        return np.pad(up, ((0, max(0, h - up.shape[0])), (0, max(0, w - up.shape[1]))), mode="edge")[:h, :w]
    yy = np.clip((np.arange(h, dtype=np.float32) + 0.5) / f - 0.5, 0, c.shape[0] - 1)
    xx = np.clip((np.arange(w, dtype=np.float32) + 0.5) / f - 0.5, 0, c.shape[1] - 1)
    Y, X = np.meshgrid(yy, xx, indexing="ij")
    return ndimage.map_coordinates(c, [Y, X], order=1).astype(np.float32)


COARSE = (2,)        # 完整解析度的 AI 之後，縮小幾倍再跑一次（處理斑駁；見 denoise_planes）
COARSE_LIMIT = 1.0   # 縮小那層每個像素最多改幾倍噪聲（斑駁只有 0.2～0.5σ）
COARSE_STRUCT = 3.0  # 縮小那層：中尺度的起伏超過斑駁典型起伏的幾倍就算結構，不改（見 denoise_planes）


FAINT_DETECT = 4.0   # 還暗星的光：輸入（模糊 FAINT_MF px）比局部背景亮這麼多倍噪聲的局部最大才算星（M81 假的 6%、NGC1893 0.4%；3.5 倍 14%／4%）
FAINT_MF = 1.0
FAINT_AP = 5         # 量拿走多少光：半徑 5 px 的圓（第十六版模型的修正量到 12 px，3 px 的圈量不到；M81／NGC1893 p10 0.85／0.75 → 0.93／0.81），扣掉外面 7～10 px 一圈的平均（背景被改的部分不算）
FAINT_PSF = 1.5      # 還回去的形狀（高斯，σ px）
FAINT_MAX = 60.0     # 比背景亮這麼多 σ 以上的星 AI 本來就淡出不動


def _excess(L: np.ndarray, sigma: float):
    mf = ops.blur(L.astype(np.float32), sigma)
    bg = ndimage.median_filter(mf[::4, ::4], 9)
    bg = ndimage.zoom(bg, (mf.shape[0] / bg.shape[0], mf.shape[1] / bg.shape[1]), order=1)
    bg = np.pad(bg, ((0, max(0, mf.shape[0] - bg.shape[0])), (0, max(0, mf.shape[1] - bg.shape[1]))), mode="edge")
    bg = bg[:mf.shape[0], :mf.shape[1]]
    d = mf - bg
    v = d[:: max(1, d.shape[0] // 1024), :: max(1, d.shape[1] // 1024)]
    return d, float(np.median(np.abs(v - np.median(v)))) * 1.4826, bg


def restore_faint(xs: list[np.ndarray], outs: list[np.ndarray], scale: float = 1.0,
                  amount: float = 1.0) -> tuple[list[np.ndarray], int]:
    """AI 降噪把暗星的光拿走一部分（M81／NGC1893 實拍深答案：最暗一成的星光度 p10 只剩 0.57～0.72，
    GraXpert 0.86～0.94）。MSE 的模型對「孤立的一點」只能猜平均，暗星跟噪聲的尖峰分不清就留一半。
    降噪後把每顆暗星被拿走的光（降噪前後差在 3 px 圓裡的總和、扣掉外圈的平均）照星點的形狀放回去：
    只還光、不還噪聲（放回去的是平滑的高斯）。找星在降噪前的輸入上（xs，σ 單位），門檻 4 倍噪聲：
    比較低的話假星（噪聲尖峰）急增（3 倍時 M81 36%）。實拍：p10 M81 0.72 → 0.92、NGC1893 0.57 → 0.84，
    天空、斑駁、色彩不變。回傳 (結果, 還了幾顆)。"""
    x = np.stack(xs).astype(np.float32)
    L = x.mean(axis=0)
    px = 1.0 / max(scale, 1e-6)
    d, s, bg = _excess(L, max(FAINT_MF * px, 0.5))
    peak = (d == ndimage.maximum_filter(d, 5)) & (d > FAINT_DETECT * s) & (L - bg < FAINT_MAX)
    H, W = L.shape
    r1 = int(math.ceil(max(FAINT_AP * px, 1.0) + max(5 * px, 3.0)))
    peak[:r1], peak[-r1:], peak[:, :r1], peak[:, -r1:] = False, False, False, False
    iy, ix = np.nonzero(peak)
    if iy.size == 0:
        return outs, 0
    yy, xx = np.mgrid[-r1:r1 + 1, -r1:r1 + 1]
    rr = np.hypot(yy, xx)
    ap = max(FAINT_AP * px, 1.0)                       # 快速預覽（縮小 4 倍）星點只有 1～2 px：圈不能小於 1 px
    inner = rr <= ap
    ring = (rr >= ap + max(2 * px, 1.0)) & (rr <= ap + max(5 * px, 3.0))
    oy_in, ox_in = yy[inner], xx[inner]
    oy_r, ox_r = yy[ring], xx[ring]
    res = []
    for xc, oc in zip(xs, outs):
        R = (xc - oc).astype(np.float32)
        tot = R[iy[:, None] + oy_in, ix[:, None] + ox_in].sum(1)
        rim = R[iy[:, None] + oy_r, ix[:, None] + ox_r].mean(1)
        D = np.maximum(tot - rim * inner.sum(), 0) * amount
        delta = np.zeros((H, W), np.float32)
        np.add.at(delta, (iy, ix), D.astype(np.float32))
        res.append((oc + ops.blur(delta, max(FAINT_PSF * px, 0.5))).astype(np.float32))
    return res, int(iy.size)


GRAIN_SIGMAS = (0.0, 0.7, 1.5, 3.0, 6.0)   # 層 j＝G(σj) − G(σj+1)：約 1、2、4、8 px（完整尺寸的像素）
GRAIN_LAYERS = 3                            # 只調 1～4 px 那三層；8 px 以上本來就剩很多，不動


def _grain_layers(e: np.ndarray, scale: float) -> list[np.ndarray]:
    """e 拆成 GRAIN_SIGMAS 的 DoG 層（σ 換算成這個解析度的像素；太小的 σ 當成 0）。"""
    g = []
    for s in GRAIN_SIGMAS:
        s = s / max(scale, 1e-6)
        g.append(e if s < 0.25 else ops.blur(e.astype(np.float32), s))
    return [g[j] - g[j + 1] for j in range(len(GRAIN_SIGMAS) - 1)]


def grain_gains(fixed: list[np.ndarray], outs: list[np.ndarray], target: float, scale: float = 1.0) -> list[float]:
    """各尺度分開調強度的倍數 a_j：只看天空（輸入亮度 < 中位數），量亮度第 j 層降噪後剩多少（r_j），
    1～4 px 那幾層的修正量乘 a_j＝(1−t)/(1−r_j)（最多 1），讓每層都剩約 t。不用答案、只看這張圖自己。"""
    X = np.mean(fixed, axis=0).astype(np.float32)
    Y = np.mean(outs, axis=0).astype(np.float32)
    sky = X < np.quantile(X[:: 4, :: 4], 0.5)
    lx, ly = _grain_layers(X, scale), _grain_layers(Y, scale)
    a = []
    for j in range(GRAIN_LAYERS):
        ex = float(np.mean(lx[j][sky] ** 2))
        if ex <= 1e-12:            # 這一層在這個解析度不存在（快速預覽上 1～2 px 那幾層）
            a.append(1.0)
            continue
        r = math.sqrt(float(np.mean(ly[j][sky] ** 2)) / ex)
        a.append(float(min(1.0, (1 - target) / max(1 - r, 1e-3))))
    return a


def keep_grain(fixed: list[np.ndarray], outs: list[np.ndarray], gains: list[float],
               scale: float = 1.0) -> list[np.ndarray]:
    """「保留細顆粒」：AI 降噪細的（1～2 px）剩 18%、8 px 的斑駁剩 64～68%，看起來像油畫（深疊的每一層剩一樣多）。
    把 1～4 px 那幾層的修正量打折（gains，見 grain_gains），每層剩約一樣多，看起來像疊了更多張，不是被抹平。
    M81／NGC1893 實拍深答案（去斑＋色彩＋保留暗星，t 0.30）：粗/細 3.3～3.9 → 1.5～1.65，暗星不變。"""
    if all(g >= 1.0 for g in gains):
        return outs
    res = []
    for x, y in zip(fixed, outs):
        fl = _grain_layers((y - x).astype(np.float32), scale)
        add = sum((g - 1.0) * f for g, f in zip(gains, fl[:len(gains)]) if g < 1.0)
        res.append((y + add).astype(np.float32))
    return res


def denoise_planes(xs: list[np.ndarray], amount: float = 1.0, ctx: Ctx | None = None,
                   protect_stars: bool = False, coarse: tuple[int, ...] = (),
                   chroma: float = 0.0, rgb: bool | None = None,
                   faint: bool = False, scale: float = 1.0, grain: float = 0.0,
                   grain_gains_fn=None) -> tuple[list[np.ndarray], list[np.ndarray], int]:
    """一組色版（各自的噪聲單位）完整的 AI 降噪：補暗點 → 模型 → 亮處淡出 → 去掉淡出造成的低頻。
    淡出權重三色共用（用三色平均的亮度）：各自算的話，偏黃的星系裡紅色版淡出得多、藍色版修得多，星點會變色。
    coarse：再縮小這幾倍各跑一次，只取修正量放大加回去（亮處照完整解析度的亮度淡出）。模型只看得到幾個像素的
    噪聲，4 px 以上的斑駁只減 15%；縮小一半後斑駁變成細顆粒，同一個模型就處理得到。M81 實拍驗證（4 張 vs 另外
    20 張的平均）：斑駁 0.166 → 0.142σ，比後面再接 Processing 降噪（0.154）好，暗星也保留得比較多（0.92 vs 0.88）；
    縮小 4 倍那層暗星掉太多（0.83），不用。細節見 _coarse_pass。chroma：色彩降噪模糊幾 px（見 smooth_chroma）。
    回傳 (補過暗點的輸入, 結果, 補了幾個暗點)。後製工作室與 tools/ai/artifact_audit.py 都用這個。"""
    fixed, n_dark = [], 0
    for x in xs:
        f, n = fix_dark_pixels(x)
        fixed.append(f)
        n_dark += n
    if rgb is None:
        rgb = available_rgb()
    if rgb and len(fixed) == 3:
        # 彩色模型：三色一起看（分得出三色一起亮的結構和只有一色的噪聲）
        preds = list(denoise_rgb(np.stack(fixed), ctx))
    else:
        preds = []
        for i, x in enumerate(fixed):
            preds.append(denoise_plane(x, ctx))
            if ctx is not None:
                ctx.progress((i + 1) / len(fixed), "ai")
    w = bright_fade(np.mean(preds, axis=0))
    if protect_stars:
        w = w * (1 - star_protect(fixed))
    outs = []
    for x, pred in zip(fixed, preds):
        fix = (pred - x) * w
        # 淡出後修正量又有一點低頻（星點周圍）；在權重高的地方再高通一次，星點核心（權重低）不動
        fix = fix - ops.blur(fix.astype(np.float32), guard_sigma()) * w
        outs.append((x + fix * amount).astype(np.float32))
    for f in coarse:
        outs = _coarse_pass(outs, f, amount, ctx)
    if chroma > 0 and len(outs) >= 3:
        outs = smooth_chroma(outs, chroma)
    if grain > 0:
        # grain_gains_fn：後製工作室用 ctx.stat 包起來（完整解析度量的回灌給快速層與預覽區）
        gains = (grain_gains_fn(fixed, outs) if grain_gains_fn is not None
                 else grain_gains(fixed, outs, grain, scale))
        outs = keep_grain(fixed, outs, gains, scale)
    if faint:
        outs, _n = restore_faint(fixed, outs, scale, amount)
    return fixed, outs, n_dark


def _coarse_pass(outs: list[np.ndarray], f: int, amount: float, ctx: Ctx | None) -> list[np.ndarray]:
    """縮小 f 倍再跑一次模型，只取修正量放大加回去（去斑駁）。
    1. 星點先「仿製填滿」（調和內插補掉）再給模型看：縮小後星點只剩 1～2 px，模型會把它當噪聲削掉、旁邊留下暗環
       （IC434）。以前改成星點附近不修，結果星點附近留著原本的斑、遠處很平滑，一塊塊交錯（LBN576，使用者：「星點周邊
       有點斑駁」）。填掉之後星點附近的斑也修得到，星點本身由完整解析度的亮度淡出保護。
       星點範圍（外擴 2 px）裡的修正量不用模型的（填平的平台模型會去壓），改用周圍修正量的「平均」（模糊 3 px，
       只算範圍外的）：修正量大部分是每個像素都不一樣的細噪聲（每色版 ±0.3σ），直接把邊上的值延伸進去等於把幾個
       隨機的值抹成一塊，每顆星旁邊一塊藍紫、綠色的斑（LBN576）。大星點中間離周圍太遠的地方就不修
    2. 修正量限制 ±COARSE_LIMIT（斑駁只有 0.2～0.5σ）
    3. 避開有結構的地方：縮小後暗帶變窄，模型把它當暗的噪聲斑填掉（NGC2244 暗帶模糊 6 px 後 −0.8σ → −0.5σ）。
       在填掉星點的縮小圖上量中尺度（完整尺寸 6 px 對 24 px）的起伏，周圍 12 px 取最大（邊緣正中間是 0），
       超過斑駁典型起伏 COARSE_STRUCT 倍就不改"""

    from . import stars as tstars
    small = np.stack([_block_mean(x, f) for x in outs]).astype(np.float32)
    units = [sky_sigma(c) for c in small]                      # 噪聲用沒填的量（填過的地方沒有噪聲，會量得太小）
    # 只填星核：每顆星自己的範圍（亮度降到噪聲以下為止，暗星 2～6 px）。用星點遮罩（含外圍淡淡的一圈）的話每顆星
    # 周圍 10～16 px 都被填平，模型看不到那裡的斑，密集星場星點旁邊一塊塊沒修到（LBN576）
    Ls = small.mean(axis=0)
    found = papi.find_stars(Ls, 3.0)   # 縮小後暗星的峰值掉得比噪聲多，門檻放低（多填一些沒關係）
    holes = tstars.star_footprints(Ls, found, float(f), 1.0)[0] if len(found.y) else np.zeros(Ls.shape, bool)
    filled = backend.harmonic_fill(small, holes) if holes.any() else small
    Lf = filled.mean(axis=0)
    band = ops.blur(Lf, 6.0 / f) - ops.blur(Lf, 24.0 / f)
    typical = 1.4826 * float(np.median(np.abs(band[::2, ::2] - np.median(band[::2, ::2])))) + 1e-6
    struct = ndimage.maximum_filter(np.abs(band), size=2 * max(1, int(round(6.0 / f))) + 1)
    gate = 1.0 / (1.0 + (struct / (COARSE_STRUCT * typical)) ** 4)
    w = bright_fade(np.mean(outs, axis=0))
    near = ndimage.binary_dilation(holes, iterations=2) if holes.any() else holes
    fixes = np.stack([(denoise_plane((c - sky) / max(sig, 1e-12), ctx) * sig + sky - c) * gate
                      for c, (sky, sig) in zip(filled, units)])
    # 修正量只留斑駁的尺度（縮小圖上模糊 1 px＝完整尺寸 2 px；更細的噪聲完整解析度那次已經處理），星點範圍外平均，
    # 星點範圍裡用調和內插平順地補進去：補的是平滑的斑駁修正量，星點旁邊的斑也修得到（以前用周圍的平均，周圍大多是
    # 細噪聲、平均起來幾乎是 0，等於星點旁邊沒修，其他地方都乾淨了，星旁邊剩下的暗斑看起來像黑圈：使用者 2026-10-19）
    valid = (~near).astype(np.float32)
    wsum = ops.blur(valid, 1.0)
    for k in range(len(fixes)):
        fixes[k] = ops.blur(fixes[k] * valid, 1.0) / np.maximum(wsum, 1e-3)
    inside = wsum < 0.3
    if inside.any():
        fixes = backend.harmonic_fill(fixes, inside)
    nxt = []
    for x, fx in zip(outs, fixes):
        fix = np.clip(_upsample(fx, f, x.shape), -COARSE_LIMIT, COARSE_LIMIT)
        nxt.append((x + fix * w * amount).astype(np.float32))
    return nxt


CHROMA_SIGMA = 1.5   # 色彩降噪：色彩差異模糊幾 px（完整尺寸）
CHROMA_FADE = 3.0    # 色彩降噪：比天空亮這麼多倍噪聲的地方只做一半（星點、星雲保留顏色；10 的時候星色變差的星 6% → 20%）


def smooth_chroma(outs: list[np.ndarray], sigma: float) -> list[np.ndarray]:
    """色彩降噪：每個色版跟三色平均的差（色彩）模糊 sigma px，三色平均（亮度）不動。AI 每個色版各自降噪，剩下的噪聲
    不一樣，背景變平滑之後一顆顆綠色、紅色的小點很明顯（LBN576，使用者：「背景有點人造物綠斑」）。顏色細節本來就比
    亮度細節少，背景的色彩模糊一點看不出來；亮的地方（星點、星雲）漸漸不做，保留星色。"""
    L = np.mean(outs, axis=0).astype(np.float32)
    # 亮度用附近 5 px 內最亮的值：星點整顆（含外圍）都算亮，不會只保護到星心
    level = ops.blur(ndimage.maximum_filter(np.maximum(L, 0), size=5), 1.0)
    wgt = 1.0 / (1.0 + (level / CHROMA_FADE) ** 2)
    out = []
    for o in outs:
        c = (o - L).astype(np.float32)
        out.append((o + (ops.blur(c, sigma) - c) * wgt).astype(np.float32))
    return out


def denoise_rgb(x: np.ndarray, ctx: Ctx | None = None, tile: int = 640, pad: int = 96) -> np.ndarray:
    """彩色模型：x 是 (3, H, W)、每色已換成自己的噪聲單位。分塊方式跟 denoise_plane 一樣（沒有接縫）。"""
    sess = session_rgb()
    _c, h, w = x.shape
    out = np.empty_like(x, np.float32)
    n_tiles = ((h + tile - 1) // tile) * ((w + tile - 1) // tile)
    done = 0
    for y in range(0, h, tile):
        for xx in range(0, w, tile):
            if ctx is not None:
                ctx.check()
            y0, x0 = max(0, y - pad), max(0, xx - pad)
            y1, x1 = min(h, y + tile + pad), min(w, xx + tile + pad)
            block = np.ascontiguousarray(x[:, y0:y1, x0:x1], np.float32)
            ph, pw = (-block.shape[1]) % 8, (-block.shape[2]) % 8
            if ph or pw:
                block = np.pad(block, ((0, 0), (0, ph), (0, pw)), mode="reflect")
            res = _run(sess, {"x": block[None]})[0]
            th, tw = min(tile, h - y), min(tile, w - xx)
            out[:, y:y + th, xx:xx + tw] = res[:, y - y0:y - y0 + th, xx - x0:xx - x0 + tw]
            done += 1
            if ctx is not None:
                ctx.progress(done / n_tiles, "ai")
    return out


def denoise_plane(x: np.ndarray, ctx: Ctx | None = None, tile: int = 640, pad: int = 96,
                  guard: bool = False) -> np.ndarray:
    """x：已換成噪聲單位的 2D 影像。分塊跑，每塊四周多 pad 像素：96 px 比模型看得到的範圍大，
    錯開分塊位置算出來完全一樣（32 px 時富士山、IC434、M31 有 0.3～0.8σ 的接縫）。guard：修正量只留細的部分。"""
    sess = session()
    h, w = x.shape
    out = np.empty_like(x, np.float32)
    for y in range(0, h, tile):
        for xx in range(0, w, tile):
            if ctx is not None:
                ctx.check()
            y0, x0 = max(0, y - pad), max(0, xx - pad)
            y1, x1 = min(h, y + tile + pad), min(w, xx + tile + pad)
            block = np.ascontiguousarray(x[y0:y1, x0:x1], np.float32)
            # U-Net 下採樣三次：尺寸補到 8 的倍數
            ph, pw = (-block.shape[0]) % 8, (-block.shape[1]) % 8
            if ph or pw:
                block = np.pad(block, ((0, ph), (0, pw)), mode="reflect")
            res = _run(sess, {"x": block[None, None]})[0, 0]
            th, tw = min(tile, h - y), min(tile, w - xx)
            out[y:y + th, xx:xx + tw] = res[y - y0:y - y0 + th, xx - x0:xx - x0 + tw]
    if guard:
        fix = x - out
        out = x - (fix - ops.blur(fix.astype(np.float32), guard_sigma()))
    return out


def detail_noise(planes: np.ndarray) -> float:
    """找星用的噪聲（apu_processing 的 fine_noise，跟 find_stars 的門檻同單位）；彩色用三色平均的亮度。"""
    return papi.fine_noise(planes.mean(axis=0) if planes.shape[0] > 1 else planes[0])


class AIDenoise(Tool):
    kind = "ai_denoise"
    title = T("AI 降噪", "AI Noise Reduction")
    help = T("用你自己的資料訓練的 AI 模型（Noise2Noise）：去掉噪聲顆粒和大顆的斑駁，星點與細節的形狀保留得比一般降噪好。"
             "在拉伸前做效果最好。",
             "An AI model trained on your own data (Noise2Noise). It removes grain and blotchy mottle while keeping "
             "stars and detail sharper than conventional noise reduction. Best before stretching.")
    phase = "linear"
    icon = "denoise"

    def defaults(self) -> dict:
        # 去斑、色彩降噪預設關（2026-10-19 使用者試過，覺得沒有它們的第一版效果最好）
        return {"amount": 0.85, "mottle": False, "chroma": False, "faint": True, "grain": 0.0}

    def controls(self) -> list[dict]:
        return [slider("amount", T("強度", "Amount"), 0, 1, 0.05, "{:.0%}",
                       help=T("100%＝完全用 AI 的結果；保留一點原圖會有比較自然的顆粒。",
                              "100% uses the AI result fully; keeping a little of the original looks more natural.")),
                toggle("mottle", T("也去掉大顆的斑駁", "Also remove mottle"),
                       help=T("縮小一半再跑一次 AI，去掉一塊塊的大顆噪聲。只在完整解析度做（快速預覽本來就看不到）。",
                              "Runs the AI again at half size to remove blotchy large-scale noise. Full resolution "
                              "only (the quick preview doesn't show it anyway).")),
                toggle("faint", T("保留暗星", "Keep faint stars"),
                       help=T("AI 會把很暗的星當成噪聲拿掉一部分；打開後把被拿走的光照星點的形狀還回去（不還噪聲）。",
                              "The AI partly removes very faint stars as if they were noise; this puts their light back "
                              "in the shape of a star (without the noise).")),
                slider("grain", T("保留細顆粒", "Keep fine grain"), 0, 0.6, 0.05, "{:.0%}",
                       help=T("AI 把細的顆粒去得很乾淨、大顆的斑留比較多，看起來像油畫。打開後細的顆粒留下這麼多"
                              "（跟大顆的差不多），看起來像疊了更多張。0＝不調。",
                              "The AI removes fine grain almost completely but leaves more of the larger blotches, "
                              "which looks painterly. This keeps this much of the fine grain (about as much as the "
                              "coarse), so it looks like a deeper stack. 0 = off.")),
                toggle("chroma", T("色彩降噪", "Colour noise reduction"),
                       help=T("背景的彩色小點（綠點、紅點）抹平，亮度細節不動；星點與亮的地方保留顏色。只在完整解析度做。",
                              "Smooths coloured specks in the background without touching luminance detail; stars and "
                              "bright areas keep their colour. Full resolution only."))]

    def run(self, state, params, layer, mask, ctx):
        if not available():
            out = state.copy()
            out.warnings.append(T("AI 降噪的模型還沒準備好（還在訓練或沒有安裝）", "The AI denoise model isn't available yet"))
            return out
        out = super().run(state, params, layer, mask, ctx)
        record_denoise_ratio(state, out, self.target_layers(state, layer), ctx)
        # 記下噪聲（8 px 尺度）降了幾倍：去星量星暈的門檻會乘回去
        for name in self.target_layers(state, layer):
            if state.phase.get(name, "linear") != "linear":
                continue
            before = ops.planes(state.layers[name])
            after = ops.planes(out.layers[name])
            nb = papi.measure_stretch_noise(before[0] if before.shape[0] == 1 else before, ctx.scale)
            na = papi.measure_stretch_noise(after[0] if after.shape[0] == 1 else after, ctx.scale)
            rl = nb.sigma / max(na.sigma, 1e-12)
            rc = [b / max(a, 1e-12) for b, a in zip(nb.channel_sigma, na.channel_sigma)]
            old = out.notes.get(name, {}).get("noise_ratio")
            if old is not None:
                rl, rc = rl * old[0], [r * o for r, o in zip(rc, old[1])]
            out.notes.setdefault(name, {})["noise_ratio"] = (float(rl), [float(r) for r in rc])
            # 找星用的細節尺度（8 px 以下）噪聲降了幾倍：去星找星時門檻乘回去，不然噪聲變小後
            # 星系的塵埃帶、一團團的雲氣也被當成星點補掉（M31 上留下大片不規則的補痕）
            rs = detail_noise(before) / max(detail_noise(after), 1e-12)
            old = out.notes[name].get("detail_noise_ratio")
            out.notes[name]["detail_noise_ratio"] = float(rs * (old or 1.0))
            # 單一像素的噪聲（相鄰像素差）降了幾倍：AI 補星點的洞要換回沒降噪的單位（訓練用的是原始 master）
            rp = sky_sigma(before.mean(axis=0), dist=1)[1] / max(sky_sigma(after.mean(axis=0), dist=1)[1], 1e-12)
            old = out.notes[name].get("pixel_noise_ratio")
            out.notes[name]["pixel_noise_ratio"] = float(rp * (old or 1.0))
            ctx.view["noise_ratio"] = round(float(rl), 2)
        return out

    def apply(self, img: np.ndarray, params: dict, ctx: Ctx, linear: bool) -> np.ndarray:
        amount = float(params.get("amount", 0.85))
        if amount <= 0:
            return img
        whole = ctx.whole(img)
        units = []
        for c in range(img.shape[0]):
            sky, sig = sky_sigma(img[c])
            full_sky = ctx.peek(("sky_own", ctx.layer, c)) if ctx.stats_read else None
            if full_sky is not None:     # 完整解析度量過：天空用它的；噪聲是這個解析度的，用自己量
                sky = full_sky
            elif whole is not img:       # 天空從快速層的整張量
                sky = ctx.stat(("sky", ctx.layer, c), lambda c=c: float(np.median(whole[c][:: 2, :: 2])))
            else:
                ctx.put(("sky_own", ctx.layer, c), sky)
            units.append((sky, sig))
        # 縮小再跑的那層：快速預覽本身已經縮小（一個像素＝完整尺寸 4 px），斑駁在快速預覽上就是細顆粒，不用再跑
        # 色彩降噪也只在完整解析度做（快速預覽縮小時色彩噪聲已經平均掉了）
        full = ctx.scale < 1.5
        coarse = COARSE if full and params.get("mottle", False) else ()
        chroma = CHROMA_SIGMA / ctx.scale if full and params.get("chroma", False) else 0.0
        faint = bool(params.get("faint", True))
        grain = float(params.get("grain", 0.0))
        gkey = ("grain", ctx.layer, round(grain, 3), round(amount, 3), bool(params.get("mottle", False)),
                bool(params.get("chroma", False)), faint)

        def gains_fn(fixed, outs):
            # 每層剩多少在完整解析度量（有去斑、色彩降噪），回灌給快速層、互動層、預覽區（層的 σ 依倍率換算）；
            # 完整解析度還沒算過時，快速層量自己的（另一個鍵，不污染完整解析度的）
            if full:
                return ctx.stat(gkey + ("full",), lambda: grain_gains(fixed, outs, grain, ctx.scale))
            for d in ctx.stats_read:
                if gkey + ("full",) in d:
                    return d[gkey + ("full",)]
            return ctx.stat(gkey + ("quick",), lambda: grain_gains(fixed, outs, grain, ctx.scale))

        _fixed, outs, n_dark = denoise_planes([(img[c] - sky) / sig for c, (sky, sig) in enumerate(units)],
                                              amount, ctx, coarse=coarse, chroma=chroma,
                                              faint=faint, scale=ctx.scale, grain=grain, grain_gains_fn=gains_fn)
        ctx.view["dark_fixed"] = n_dark
        return np.stack([o * sig + sky for o, (sky, sig) in zip(outs, units)]).astype(np.float32)


register(AIDenoise())

__all__ = ["AIDenoise", "available", "ops"]
