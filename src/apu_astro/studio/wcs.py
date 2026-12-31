"""天球座標（FITS 標頭的 WCS）跟著畫面變：讀檔時上下翻過、bin2 放大過、裁切、翻轉、轉 90° 之後都要換算，
不然匯出的 FITS 在星圖軟體裡位置是錯的（0.6.0 以前原封不動抄過去，連沒裁切的都上下顛倒）。

「第 1 列」在哪一邊：FITS 照檔案裡的順序；PixInsight 寫進 XISF 的關鍵字一律從最下面數（2026-12-29 用 ξ Cyg、ν And、
ξ Per、ι Ori 在四張 WBPP 成品、ASIAIR 的 M42、M45 單張上對過）。記憶體裡、匯出的 FITS 都是第 0 列在最上面。

換算的寫法：新的像素位置 p' = M·p + t（FITS 的像素從 1 開始數）。參考點跟著走，縮放矩陣乘 M⁻¹，SIP 畸變的係數跟著
換軸、換正負號。看不懂的（查表的畸變、數值壞掉）整組拿掉：沒有座標比錯的好。
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from astropy.io import fits

OLD = re.compile(r"(CDELT|CROTA)\d$|PC\d_\d$")            # 換算後一律寫成 CD，舊寫法不留
SIP = re.compile(r"(A|B|AP|BP)_(\d+)_(\d+)$")
KEYS = re.compile(r"(?:WCSAXES|WCSNAME|LONPOLE|LATPOLE|(?:CTYPE|CUNIT|CRVAL|CRPIX|CDELT|CROTA|CPDIS|CQDIS|CPERR|CQERR)\d"
                  r"|(?:CD|PC|PV|PS)\d_\d+|(?:A|B|AP|BP)_(?:ORDER|DMAX|\d+_\d+))([A-Z]?)$")      # 第 1 組：另外幾組座標的代號
TABLE = re.compile(r"(CPDIS|CQDIS|D2IMDIS)\d")               # 查表的畸變：對照表在別的地方，換算不了
ZENITHAL = ("TAN", "STG", "SIN", "ZEA")


def strip(header: fits.Header) -> fits.Header:
    """拿掉整組天球座標。"""
    out = header.copy()
    for key in {k for k in out if KEYS.match(k)}:
        out.remove(key, ignore_missing=True, remove_all=True)
    return out


def _matrix(h: fits.Header) -> np.ndarray:
    """像素 → 度的 2×2 矩陣：CD，或 CDELT 配 PC、CROTA2（舊寫法）。沒有就丟 KeyError。"""
    if any(f"CD{i}_{j}" in h for i in (1, 2) for j in (1, 2)):
        return np.array([[float(h.get(f"CD{i}_{j}", 0.0)) for j in (1, 2)] for i in (1, 2)])
    delt = np.diag([float(h["CDELT1"]), float(h["CDELT2"])])
    if any(f"PC{i}_{j}" in h for i in (1, 2) for j in (1, 2)):
        return delt @ np.array([[float(h.get(f"PC{i}_{j}", float(i == j))) for j in (1, 2)] for i in (1, 2)])
    r = np.radians(float(h.get("CROTA2", 0.0)))
    return np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]]) @ delt


def _move_sip(h: fits.Header, m: np.ndarray) -> None:
    """SIP 畸變：修正量 f(u) 是像素位移 u 的多項式，換成 f'(u') = M·f(M⁻¹·u')。M 只有縮放、正負號和兩軸對調，
    每一項還是一項。AP／BP（反方向的）一樣。"""
    swap = abs(m[0, 0]) < 1e-9
    # u＝新座標的第幾軸 ÷ 倍率：沒對調時 u = u'/m00、v = v'/m11；對調時 u = v'/m10、v = u'/m01
    mu, mv = (m[1, 0], m[0, 1]) if swap else (m[0, 0], m[1, 1])
    for a, b in (("A", "B"), ("AP", "BP")):
        old = {}
        for key in list(h):
            hit = SIP.match(key)
            if hit and hit[1] in (a, b):
                old[hit[1], int(hit[2]), int(hit[3])] = float(h[key])
                h.remove(key, ignore_missing=True, remove_all=True)
        for (which, p, q), value in old.items():
            value /= mu ** p * mv ** q
            if swap:
                which, p, q, value = (b, q, p, value * mu) if which == a else (a, q, p, value * mv)
            else:
                value *= mu if which == a else mv
            h[f"{which}_{p}_{q}"] = value
        if swap and (f"{a}_ORDER" in h or f"{b}_ORDER" in h):
            oa, ob = int(h.get(f"{a}_ORDER", 0)), int(h.get(f"{b}_ORDER", 0))
            h[f"{a}_ORDER"], h[f"{b}_ORDER"] = ob, oa
        h.remove(f"{a}_DMAX", ignore_missing=True)
        h.remove(f"{b}_DMAX", ignore_missing=True)


def move(header: fits.Header, m: np.ndarray, t: np.ndarray) -> fits.Header:
    """標頭的座標換成新的像素位置 p' = m·p + t。沒有座標的原封不動，換算不了的整組拿掉。"""
    if not any(KEYS.match(k) for k in header):
        return header
    if any(TABLE.match(k) for k in header):
        return strip(header)
    out = header.copy()
    try:
        cd = _matrix(out) @ np.linalg.inv(m)
        ref = m @ np.array([float(out["CRPIX1"]), float(out["CRPIX2"])]) + t
        if not (np.isfinite(cd).all() and np.isfinite(ref).all() and abs(np.linalg.det(cd)) > 0):
            return strip(header)
        _move_sip(out, m)
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError):
        return strip(header)
    for key in {k for k in out if OLD.match(k) or (hit := KEYS.match(k)) and hit[1]}:
        out.remove(key, ignore_missing=True, remove_all=True)       # 舊寫法、另外幾組座標（結尾 A–Z）都沒有換算
    out["CRPIX1"], out["CRPIX2"] = float(ref[0]), float(ref[1])
    for i in (1, 2):
        for j in (1, 2):
            out[f"CD{i}_{j}"] = float(cd[i - 1, j - 1])
    if str(out.get("CTYPE1", ""))[5:8] in ZENITHAL and out.get("PV1_1") == 0 and out.get("PV1_2") == 0:
        # PixInsight 寫的「參考點的投影經緯度 0, 0」：照 FITS 標準這種投影的參考點在 90 度，標準的程式庫會讀出荒謬的位置
        del out["PV1_1"], out["PV1_2"]
    return out


def from_file(header: fits.Header, path: Path, loaded: tuple[int, int], shape: tuple[int, int]) -> fits.Header:
    """剛讀進來的標頭：座標換成記憶體裡這張的（第 0 列在最上面；bin2 放大過的話 loaded → shape）。"""
    h, w = loaded
    m, t = np.eye(2), np.zeros(2)
    top_down = str(header.get("ROWORDER", "")).strip().upper() == "TOP-DOWN"
    if Path(path).suffix.lower() == ".xisf" or not top_down:
        m, t = np.diag([1.0, -1.0]), np.array([0.0, h + 1.0])
    if (h, w) != tuple(shape):
        s = np.diag([shape[1] / w, shape[0] / h])
        m, t = s @ m, s @ (t - 0.5) + 0.5
    return move(header, m, t)


def follow(header: fits.Header, done: list[tuple[tuple, tuple]] | None) -> fits.Header:
    """座標跟著裁切、翻轉、旋轉走。done：[(基本動作, 動作之前的整張大小)…]（chain._geometry_ops）；
    None＝不知道裁到哪裡，拿掉座標。"""
    if done is None:
        return strip(header)
    m, t = np.eye(2), np.zeros(2)
    for op, (h, w) in done:
        if op[0] == "crop":
            t = t - np.array([op[2], op[1]], float)
            continue
        if op[0] == "flip_h":
            a, b = np.diag([-1.0, 1.0]), np.array([w + 1.0, 0.0])
        elif op[0] == "flip_v":
            a, b = np.diag([1.0, -1.0]), np.array([0.0, h + 1.0])
        else:                                       # 逆時針 90°：新的 x＝原本的 y，新的 y＝寬 + 1 − 原本的 x
            a, b = np.array([[0.0, 1.0], [-1.0, 0.0]]), np.array([0.0, w + 1.0])
        m, t = a @ m, a @ t + b
    return move(header, m, t)
