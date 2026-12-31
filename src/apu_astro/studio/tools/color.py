"""色彩：校色（拉伸前）、調色與曲線（拉伸後）。

調色在 OKLab／OKLCh 裡做：轉色相時亮度不變、加飽和不會讓某些顏色突然變亮，比 HSV 自然。
"""

from __future__ import annotations

import math

import numpy as np
from apu_processing import api as papi
from scipy import ndimage

from .. import ops, psf
from . import T, Ctx, Tool, choice, register, section, slider, special, toggle

# ---------------------------------------------------------------------- 校色

LOCUS_MIN_STARS = 40      # 色軌模式：量到的星少於這個就退回依星點顏色
# 跟星表校色的參考對照（tools/validate_locus_ref.py，16 組同一張圖校色前後的配對，2026-11-24）：
# - 色偏軸：雙峰（色軌方向 ≥ 80°）色軌跟參考差 ±0.01 mag，不修；寬頻與三峰色軌固定多修 0.05～0.10 mag
#   （7 張中位數 0.072，離散 0.03；參考的白點比 G2V 暖，寬譜帶下帶出一點色偏軸的分量）
# - 色溫軸：寬頻「依星點顏色」固定少修 0.22 mag（3 張，離散 0.02）；三峰、雙峰的差太散（離散 0.09），不修
LOCUS_TINT_BIAS = 0.072   # 色軌方向 < LOCUS_DUAL_ANGLE 時，色偏軸少修這麼多
LOCUS_DUAL_ANGLE = 80.0
LOCUS_TEMP_BIAS = {"broadband": 0.217}   # 依濾鏡（locus.classify_angle）在色溫軸多修這麼多


def locus_gains(whole: np.ndarray, star_gains) -> dict:
    """色軌模式的倍率：色偏軸（垂直色軌，綠↔洋紅）用恆星色軌量（studio/locus.py，每張自己量得到），
    色溫軸（沿色軌，藍↔黃）用「依星點顏色」的結果（色軌量不到色溫）；兩軸各加上跟星表校色參考對照出的
    固定修正（LOCUS_TINT_BIAS、LOCUS_TEMP_BIAS）。倍率跟依星點顏色一樣正規化成平均 1。
    回傳 {"gains", "tint", "stars_tint", "angle", "n", "kind"}；量不到時 gains 為 None。"""
    from .. import locus
    try:
        b = locus.balance(whole)
    except Exception:  # noqa: BLE001  找不到星之類
        return {"gains": None, "n": 0}
    loc = b.locus
    if loc.n < LOCUS_MIN_STARS:
        return {"gains": None, "n": int(loc.n)}
    d_stars = np.array(locus.gains_to_delta(star_gains))
    ang = locus.locus_angle(loc)
    kind = locus.classify_angle(ang, 0.0)
    tint = float(b.tint) - (LOCUS_TINT_BIAS if ang < LOCUS_DUAL_ANGLE else 0.0)
    along = float(d_stars @ loc.direction) + LOCUS_TEMP_BIAS.get(kind, 0.0)
    delta = tint * loc.normal + along * loc.direction
    g = np.array(locus.delta_to_gains(*delta))
    g /= g.mean()
    return {"gains": tuple(float(v) for v in g), "tint": tint, "tint_raw": float(b.tint),
            "stars_tint": float(d_stars @ loc.normal), "along": along, "angle": ang, "n": int(loc.n), "kind": kind,
            "scatter": float(loc.scatter)}



class ColorCalibration(Tool):
    kind = "color_cal"
    cost = "cheap"
    title = T("校色", "Colour Calibration")
    help = T("背景中性化：讓天空三色一樣。白平衡：用很多顆星的平均顏色校正（近似星表校色的結果）。"
             "色軌（實驗）：綠↔洋紅的色偏改用恆星排成的直線量（不受星雲、星場平均顏色影響），藍↔黃照依星點顏色。"
             "窄帶合成通常不做。",
             "Background neutralization makes the sky neutral. White balance uses the average colour of many stars "
             "(close to catalogue-based calibration). Stellar locus (experimental): the green–magenta tint comes from "
             "the line the stars form (independent of nebulae and the field's average star colour); blue–yellow "
             "still from star colours. Usually skipped for narrowband.")
    phase = "linear"
    icon = "color"
    maskable = False
    auto_layer = "main"

    def defaults(self) -> dict:
        return {"neutralize": True, "balance": "stars", "strength": 1.0}

    def controls(self) -> list[dict]:
        return [
            toggle("neutralize", T("背景中性化", "Neutralize background")),
            choice("balance", T("白平衡", "White balance"), [("stars", T("依星點顏色", "From star colours")),
                                                           ("locus", T("色軌（實驗）", "Stellar locus (exp.)")),
                                                           ("none", T("不做", "None"))]),
            slider("strength", T("白平衡強度", "Balance strength"), 0, 1, 0.05, "{:.0%}",
                   show=lambda p: p.get("balance") in ("stars", "locus")),
        ]

    def apply(self, img: np.ndarray, params: dict, ctx: Ctx, linear: bool) -> np.ndarray:
        if img.shape[0] < 3:
            return img
        out = img
        # 白平衡倍率、天空、飽和星的上限都從整張量（預覽區時用整張的縮圖量）
        # 倍率、天空都依輸入快取（各解析度共用快速層量的值）：拖強度滑桿時不用重量
        whole = ctx.whole(img)
        scale = ctx.whole_scale
        lay = ctx.layer
        gains = None
        mode = params.get("balance", "stars")
        if mode in ("stars", "locus"):
            bal = ctx.stat(("balance", lay), lambda: papi.measure_balance(whole))
            base = bal.gains
            if mode == "locus":
                info = ctx.stat(("locus_balance", lay), lambda: locus_gains(whole, bal.gains))
                ctx.view["locus"] = info
                if info.get("gains") is not None:
                    base = info["gains"]
            k = float(params.get("strength", 1.0))
            gains = tuple(1 + (g - 1) * k for g in base)
            ctx.view["gains"] = gains
            noise = ctx.stat(("noise", lay), lambda: papi.measure_stretch_noise(whole, scale))
            wtops = [float(c.max()) for c in whole]
            tops = [max(float(img[c].max()), wtops[c]) for c in range(img.shape[0])]
            # 飽和區只跟影像有關（跟倍率無關）：依輸入快取，拖強度時不用重找
            near = ctx.cache.get(("sat", lay))
            if near is None:
                near = ctx.cache[("sat", lay)] = psf.saturation_mask(img, tops=tops)
            out = _apply_gains(out, gains, noise.sky, tops, ctx.scale, near)
        balanced = out
        if params.get("neutralize", True):
            def neutral_sky() -> np.ndarray:
                if gains is None:
                    w = whole
                elif whole is img:
                    w = balanced    # 不是預覽區：整張就是這張，上面套好的就是（上限、解析度、飽和區都一樣）
                else:
                    # 遮罩跟解析度有關：放這個解析度自己的快取，不放回灌的統計
                    wnear = ctx.cache.get(("sat_whole", lay))
                    if wnear is None:
                        wnear = ctx.cache[("sat_whole", lay)] = psf.saturation_mask(whole, tops=wtops)
                    w = _apply_gains(whole, gains, noise.sky, wtops, scale, wnear)
                return np.asarray(papi.measure_stretch_noise(w, scale).sky, np.float32)

            last = ctx.peek(("neutral_sky_last", lay))
            if ctx.interactive and last is not None:
                sky = last          # 拖曳中（互動層）沿用這個輸入上次量的天空，放手後快速層重量（凍結統計）
            else:
                sky = ctx.stat(("neutral_sky", lay, gains), neutral_sky)
                ctx.put(("neutral_sky_last", lay), sky)
            shift = (sky - sky.mean())[:, None, None]
            if out is img:
                out = out - shift
            else:
                out -= shift    # 套倍率產生的新陣列：就地減（不是輸入本身，不會改到上一步的結果）
        return out.astype(np.float32, copy=out is img)

    def run(self, state, params, layer, mask, ctx):
        out = super().run(state, params, layer, mask, ctx)
        info = ctx.view.get("locus") if params.get("balance") == "locus" else None
        if info is not None:
            if info.get("gains") is None:
                out.warnings.append(T(f"色軌只量到 {info.get('n', 0)} 顆星（至少 {LOCUS_MIN_STARS}），改用依星點顏色",
                                      f"Only {info.get('n', 0)} stars for the stellar locus; using star colours"))
            elif info.get("kind") == "dualband":
                out.warnings.append(T("星色看起來是雙峰濾鏡拍的：白平衡在雙峰下沒有標準答案，色軌的色偏只當參考",
                                      "Looks like a dual-band filter: white balance has no reference here"))
        # 白平衡紀錄：往下傳（State.notes），出圖時寫進 FITS 標頭（export.wb_cards）
        gains = ctx.view.get("gains")
        mode = params.get("balance", "stars")
        wb = {"source": mode if gains is not None else "none", "gains": gains}
        if mode == "locus" and info is not None:
            if info.get("gains") is None:
                wb["source"] = "stars"                  # 量不到色軌，退回依星點顏色
            else:
                wb.update(tint=info["tint"], profile=info["kind"], residual=info["scatter"])
        for name in self.target_layers(state, layer):
            out.notes.setdefault(name, {})["wb"] = wb
        return out


def _apply_gains(image: np.ndarray, gains, sky, tops: list[float], scale: float = 1.0,
                 near: np.ndarray | None = None) -> np.ndarray:
    """(x − 天空)·倍率 + 天空；已經飽和的區域另外處理。

    飽和用「局部平頂」判斷（psf.saturation_mask）：WBPP 的 master 每顆飽和星停在不同高度（0.93～0.97），
    跟整張最大值比只抓得到一兩顆，其他的星核乘上不同倍率後變成粉紅色、外圍一圈紅（甜甜圈）。
    飽和區本身沒有顏色資訊（被截掉了）：亮度取三色最大值，顏色——
    - 大的（星系核心）：外圍一圈的顏色（改成白色的話，M31 整個飽和的核心變成一顆藍白色的蛋）
    - 小的（星點）：中性白。光暈的顏色不等於星的顏色（紅光的星點比較大，光暈偏紅）；用外圈的顏色的話，
      紅色星雲裡的亮星核心變成一塊粉紅色的圓盤

    飽和星通常只有幾顆：只在它們附近的小框裡算（_saturated_boxes），結果跟整張算相同
    （NGC1499 完整解析度 0.78 → 0.21 秒）；框太多（合成的幾千顆飽和星）時整張算比較快。"""
    sky = np.asarray(sky, np.float32)[:, None, None]
    g = np.asarray(gains, np.float32)[:, None, None]
    out = image - sky
    out *= g
    out += sky
    out = out.astype(np.float32, copy=False)
    if near is None:
        near = psf.saturation_mask(image, tops=tops)
    if not near.any() or near.mean() > 0.05:
        return out
    boxes = _saturated_boxes(near)
    if boxes is None:
        return _saturated_blend(out, sky, near, scale)
    for (y0, y1, x0, x1), own in boxes:
        sub, touched = _saturated_blend(out[:, y0:y1, x0:x1], sky, near[y0:y1, x0:x1] & own, scale, touched=True)
        view = out[:, y0:y1, x0:x1]
        view[:, touched] = sub[:, touched]
    return out


SAT_BLOCK = 16            # 分群用的方塊（px）
SAT_MAX_BOXES = 300       # 群數超過這個、或框加起來超過整張的 SAT_MAX_AREA，就整張算
SAT_MAX_AREA = 0.25       # （合成的 3000 顆飽和星：281 個框加起來 1.3 張，分框算 1.03 秒、整張 0.68 秒）


def _saturated_boxes(near: np.ndarray):
    """把飽和像素依 16 px 方塊分群（有飽和像素的方塊往外擴一格、八方向相連算同一群），回傳每群的
    ((y0, y1, x0, x1), 這群自己的方塊遮罩)；群數太多或框太大回傳 None。
    不同群的飽和像素至少相隔 49 px，而 _saturated_blend 影響的範圍只有 2 px 膨脹＋6 px 高斯（大的再加 4 px 外圈），
    框邊也離飽和像素至少 14 px（高斯的 reflect 邊界碰不到），所以每群在自己的框裡算跟整張算逐位元相同。"""
    h, w = near.shape
    b = SAT_BLOCK
    bh, bw = -(-h // b), -(-w // b)
    pad = np.zeros((bh * b, bw * b), bool)
    pad[:h, :w] = near
    occ = pad.reshape(bh, b, bw, b).any(axis=(1, 3))
    eight = np.ones((3, 3), bool)
    lab, n = ndimage.label(ndimage.binary_dilation(occ, structure=eight), structure=eight)
    if n > SAT_MAX_BOXES:
        return None
    boxes = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        y0, y1 = sl[0].start * b, min(h, sl[0].stop * b)
        x0, x1 = sl[1].start * b, min(w, sl[1].stop * b)
        own = np.repeat(np.repeat(lab[sl] == i, b, 0), b, 1)[:y1 - y0, :x1 - x0]
        boxes.append(((y0, y1, x0, x1), own))
    if sum((y1 - y0) * (x1 - x0) for (y0, y1, x0, x1), _ in boxes) > SAT_MAX_AREA * h * w:
        return None
    return boxes


def _saturated_blend(out: np.ndarray, sky: np.ndarray, near: np.ndarray, scale: float, touched: bool = False):
    """飽和區換成目標顏色（亮度取三色最大值），邊緣柔和混合。touched：另外回傳有改到的像素（柔邊 > 0）。"""
    region = ndimage.binary_dilation(near, iterations=2)
    soft = ndimage.gaussian_filter(region.astype(np.float32), 1.5)
    target = out.copy()
    lab, n = ndimage.label(region)
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        pad = 6
        y0, y1 = max(0, sl[0].start - pad), min(out.shape[1], sl[0].stop + pad)
        x0, x1 = max(0, sl[1].start - pad), min(out.shape[2], sl[1].stop + pad)
        comp = lab[y0:y1, x0:x1] == i
        patch = out[:, y0:y1, x0:x1]
        col = np.ones(out.shape[0])
        if comp.sum() > 400 / scale ** 2:                    # 大的（星系核心）：外圍一圈的顏色
            ring = ndimage.binary_dilation(comp, iterations=4) & ~region[y0:y1, x0:x1]
            if ring.sum() >= 4:
                col = np.maximum(np.array([np.median(patch[c][ring]) for c in range(out.shape[0])]) - sky[:, 0, 0], 0)
        col = col / col.max() if col.max() > 0 else np.ones(out.shape[0])
        bright = patch.max(axis=0)
        t = sky[:, 0, 0, None, None] + (bright - sky.max())[None] * col[:, None, None]
        target[:, y0:y1, x0:x1][:, comp] = t[:, comp]
    res = out + soft[None] * (target - out)
    return (res, soft > 0) if touched else res


register(ColorCalibration())

# ---------------------------------------------------------------------- 調色

PALETTES = {
    "none": [],
    # SHO 金藍：綠色往金色轉、青色往藍色轉（窄帶最常見的風格）
    "sho_gold": [(142, 80, -70, 1.15, 0.0), (195, 60, 45, 1.2, 0.0)],
    # SHO 橘青：綠色轉橘、加深青色
    "sho_orange": [(142, 80, -85, 1.25, 0.0), (195, 60, 10, 1.3, -0.02)],
    # HOO 紅青：紅色偏暖、青色提亮
    "hoo": [(29, 50, 8, 1.1, 0.0), (195, 70, -5, 1.2, 0.02)],
}


def _shift_hues(L, C, H, ops_list: list):
    """依序套用幾組 (中心色相, 範圍, 色相偏移, 飽和倍率, 明暗)；後一組看到的是前一組改過的顏色。"""
    for center, width, shift, csc, light in ops_list:
        w = ops.angular_weight(H, center, width, width * 0.5) * ops.smoothstep(0.005, 0.03, C)
        H = (H + shift * w) % 360
        C = C * (1 + (csc - 1) * w)
        L = L + light * w
    return L, C, H


def hue_after_palette(hue: float, chroma: float, palette: str) -> float:
    """輸入的一個顏色套完窄帶色盤後的色相。「選擇性色彩」做在色盤之後，滴管取的顏色要先照色盤轉過，
    不然 SHO 金藍點綠色的地方（已經轉成金色）會選到 142°，調了沒有任何反應。"""
    _L, _C, H = _shift_hues(np.zeros(1), np.array([float(chroma)]), np.array([float(hue)]), PALETTES.get(palette, []))
    return float(H[0])


class ColorGrade(Tool):
    kind = "color_grade"
    cost = "cheap"
    title = T("調色", "Colour Grading")
    help = T("三個色輪分別調暗部、中間調、亮部的色調；自然飽和度只加強原本不飽和的地方；"
             "選擇性色彩可以用滴管在畫面上點一個顏色再調整它。",
             "Wheels tint shadows, midtones and highlights; vibrance boosts only muted colours; "
             "selective colour lets you pick a colour from the image with the eyedropper and adjust it.")
    phase = "nonlinear"
    icon = "palette"

    def defaults(self) -> dict:
        d = {"saturation": 1.0, "vibrance": 0.0, "protect": 0.5, "palette": "none", "scnr": 0.0,
             "sel_on": False, "sel_hue": 142.0, "sel_width": 60.0, "sel_shift": 0.0, "sel_sat": 1.0, "sel_light": 0.0}
        for z in ("sh", "mid", "hi"):
            d.update({f"{z}_h": 0.0, f"{z}_a": 0.0, f"{z}_l": 0.0})
        return d

    def controls(self) -> list[dict]:
        sel = lambda p: bool(p.get("sel_on"))  # noqa: E731
        return [
            special("wheels", "", T("色輪（暗部／中間調／亮部）", "Wheels (shadows / midtones / highlights)")),
            section(T("飽和度", "Saturation")),
            slider("vibrance", T("自然飽和度", "Vibrance"), -1, 1, 0.05, "{:+.2f}",
                   help=T("只加強原本不飽和的顏色，已經很鮮豔的地方不太變。", "Boosts muted colours more than vivid ones.")),
            slider("saturation", T("飽和度", "Saturation"), 0, 2, 0.05, "{:.0%}"),
            slider("protect", T("保護背景", "Protect background"), 0, 1, 0.05, "{:.0%}",
                   help=T("暗的背景少加飽和，避免把背景噪聲加成彩色雜點。", "Adds less saturation in the dark sky so "
                                                                     "noise doesn't turn into colour speckles.")),
            section(T("窄帶色盤", "Narrowband palette")),
            choice("palette", T("色盤", "Palette"), [("none", T("不套用", "None")),
                                                    ("sho_gold", T("SHO 金藍", "SHO gold/blue")),
                                                    ("sho_orange", T("SHO 橘青", "SHO orange/teal")),
                                                    ("hoo", T("HOO 紅青", "HOO red/teal"))]),
            slider("scnr", T("去綠", "Remove green"), 0, 1, 0.05, "{:.0%}"),
            section(T("選擇性色彩", "Selective colour")),
            toggle("sel_on", T("啟用", "Enable")),
            special("eyedropper", "sel_hue", T("滴管：在畫面上點一個顏色", "Eyedropper: click a colour in the image"),
                    show=sel),
            slider("sel_hue", T("色相", "Hue"), 0, 360, 1, "{:.0f}°", show=sel),
            slider("sel_width", T("範圍", "Range"), 10, 180, 5, "{:.0f}°", show=sel),
            slider("sel_shift", T("色相偏移", "Hue shift"), -90, 90, 1, "{:+.0f}°", show=sel),
            slider("sel_sat", T("飽和度", "Saturation"), 0, 2, 0.05, "{:.0%}", show=sel),
            slider("sel_light", T("明暗", "Lightness"), -0.2, 0.2, 0.01, "{:+.2f}", show=sel),
        ]

    def apply(self, img: np.ndarray, params: dict, ctx: Ctx, linear: bool) -> np.ndarray:
        if img.shape[0] < 3:
            # 單色：只有色輪的明暗有意義
            Y = np.clip(img[0], 0, 1)
            out = Y.copy()
            for z, w in self._zones(Y):
                out += w * float(params.get(f"{z}_l", 0)) * 0.15
            return np.clip(out, 0, 1)[None].astype(np.float32)
        ops_list = list(PALETTES.get(params.get("palette", "none"), []))
        if params.get("sel_on"):
            ops_list.append((float(params.get("sel_hue", 142)), float(params.get("sel_width", 60)),
                             float(params.get("sel_shift", 0)), float(params.get("sel_sat", 1)),
                             float(params.get("sel_light", 0))))
        sat, vib = float(params.get("saturation", 1)), float(params.get("vibrance", 0))
        lch = bool(ops_list) or abs(sat - 1) > 1e-3 or abs(vib) > 1e-3
        protect = float(params.get("protect", 0.5))
        wheels = {z: (float(params.get(f"{z}_a", 0)), float(params.get(f"{z}_l", 0)),
                      ops.hue_rgb(float(params.get(f"{z}_h", 0)))[:, None, None]) for z in ("sh", "mid", "hi")}
        g = float(params.get("scnr", 0))
        # 全部是逐像素運算：切成橫條平行算（ops.map_rows，結果跟整張算逐位元相同；NGC1499 完整解析度 4.4 → 0.9 秒）
        h = img.shape[1]
        cached = None
        if lch:
            # 輸入的 OKLCh 依輸入快取（拖滑桿時輸入不變，只重算調整的部分）
            key = ("oklch", ctx.layer)
            if key not in ctx.cache:
                arrs = tuple(np.empty(img.shape[1:], np.float32) for _ in range(4))

                def forward(sl: slice) -> None:
                    q = np.clip(img[:, sl], 0, 1)
                    lab = ops.rgb_to_oklab(q)
                    arrs[0][sl] = lab[0]
                    arrs[1][sl] = np.hypot(lab[1], lab[2])
                    arrs[2][sl] = np.degrees(np.arctan2(lab[2], lab[1])) % 360
                    arrs[3][sl] = ops.luminance(q)

                ops.map_rows(forward, h, check=ctx.check)
                ctx.cache[key] = arrs
            cached = ctx.cache[key]
        out = np.empty(img.shape, np.float32)

        def body(sl: slice) -> None:
            if cached is not None:
                Lk, C, H, Y_in = (a[sl] for a in cached)
                Lk, C, H = _shift_hues(Lk, C, H, ops_list)
                if abs(sat - 1) > 1e-3 or abs(vib) > 1e-3:
                    guard = 1 - protect * (1 - ops.smoothstep(0.08, 0.35, Y_in))
                    boost = (sat - 1) + vib * (1 - ops.smoothstep(0.0, 0.18, C))
                    C = C * np.maximum(0, 1 + boost * guard)
                hr = np.radians(H)
                p = ops.oklab_to_rgb(np.stack([Lk, C * np.cos(hr), C * np.sin(hr)]))
            else:
                p = np.clip(img[:, sl], 0, 1)
            # 色輪：依亮度分三區各加一個色偏與明暗
            Y = ops.luminance(p)
            add = np.zeros_like(p)
            for z, w in self._zones(Y):
                amt, light, tint = wheels[z]
                if abs(amt) > 1e-4:
                    add += w[None] * (tint * amt * 0.12)
                if abs(light) > 1e-4:
                    add += w[None] * light * 0.15
            p = p + add
            if g > 1e-4:
                neutral = (p[0] + p[2]) * 0.5
                p[1] = p[1] - np.maximum(p[1] - neutral, 0) * g
            out[:, sl] = np.clip(p, 0, 1)

        ops.map_rows(body, h, check=ctx.check)
        return out

    @staticmethod
    def _zones(Y: np.ndarray):
        sh = np.clip(1 - Y / 0.55, 0, 1) ** 2
        hi = np.clip((Y - 0.45) / 0.55, 0, 1) ** 2
        mid = np.clip(1 - sh - hi, 0, 1)
        return (("sh", sh), ("mid", mid), ("hi", hi))


register(ColorGrade())

# ---------------------------------------------------------------------- 曲線


def identity_curves() -> dict:
    return {k: [[0.0, 0.0], [1.0, 1.0]] for k in ("master", "red", "green", "blue")}


class Curves(Tool):
    kind = "curves"
    cost = "cheap"
    title = T("曲線", "Curves")
    help = T("主曲線調明暗與對比，紅綠藍各自的曲線微調色調。雙擊加點、雙擊點刪除。",
             "The master curve sets brightness and contrast; the red, green and blue curves fine-tune colour. "
             "Double-click to add or remove points.")
    phase = "nonlinear"
    icon = "curves"

    def defaults(self) -> dict:
        return {"curves": identity_curves()}

    def controls(self) -> list[dict]:
        return [special("curves", "curves", T("曲線", "Curves"))]

    def apply(self, img: np.ndarray, params: dict, ctx: Ctx, linear: bool) -> np.ndarray:
        c = params.get("curves") or identity_curves()
        adj = papi.DisplayAdjustments(curves=papi.ToneCurves(**{k: [list(map(float, q)) for q in v]
                                                                       for k, v in c.items()}))
        if adj.is_neutral():
            return img
        src = np.clip(img, 0, 1)
        out = papi.apply_display(src[0] if src.shape[0] == 1 else src, adj)
        return ops.planes(np.asarray(out, np.float32))


register(Curves())

__all__ = ["ColorCalibration", "ColorGrade", "Curves", "math"]
