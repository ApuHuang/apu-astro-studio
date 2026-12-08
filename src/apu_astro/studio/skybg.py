"""平滑的局部背景：AI 去星的輸入先扣掉它，星點在亮背景（星雲、星系、沒去乾淨的光害）上跟在暗天空上看起來一樣。

只用 numpy／scipy：訓練腳本（tools/ai/train_starless.py，.venv-ai）跟推論（tools/ai.py）用同一個函式。

背景不能被星點抬高：輸入與答案扣的是同一個背景，背景被亮星（含星暈）抬高多少，模型就得在星的位置猜多少，
而抬高的量跟星落在格子的哪裡有關（猜不到）。第四版以前用格子上 3×3 中位數：LBN576 最亮的幾顆星被抬高
0.5～3.5σ、換個裁切位置差到 ±1σ，模型照平均猜 → 亮星的位置挖成暗圓盤（同一顆星 −1.1σ～−2.4σ，看裁切）。
改成 7×7 中位數再 3×3 平均：抬高 0～0.2σ、隨位置變 ±0.03σ（scratchpad 的 bg_variants.py）。代價是跟得比較慢
（M31 核心剩 17σ 的大尺度起伏，以前 8σ），那些留給模型（訓練加了星系那種大而亮的東西，見 train_starless.extended）。
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

BLOCK = 32
REACH = 7          # 格子上中位數的範圍（格）：亮星的星暈佔不到一半
SMOOTH = 3         # 再平均幾格（中位數的結果一塊塊的）


def local_background(x: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """x：(C, H, W)。每色版每 block×block 一格取中位數（格子裡隔一個像素取樣）→ 格子上 REACH×REACH 中位數（擋掉
    被亮星、星暈佔滿的格）→ SMOOTH×SMOOTH 平均 → 雙線性內插回原尺寸（格子中心對齊，邊上沿用最外面一格）。
    回傳 float32，跟 x 一樣大。"""
    x = np.asarray(x, np.float32)
    C, H, W = x.shape
    ny, nx = -(-H // block), -(-W // block)
    py, px = ny * block - H, nx * block - W
    if py or px:
        mode = "reflect" if (py < H and px < W) else "edge"
        a = np.pad(x, ((0, 0), (0, py), (0, px)), mode=mode)
    else:
        a = x
    g = a.reshape(C, ny, block, nx, block)[:, :, ::2, :, ::2]
    g = np.median(g.transpose(0, 1, 3, 2, 4).reshape(C, ny, nx, -1), axis=-1)
    if ny >= 3 and nx >= 3:
        g = ndimage.median_filter(g, size=(1, REACH, REACH), mode="nearest")
        g = ndimage.uniform_filter(g, size=(1, SMOOTH, SMOOTH), mode="nearest")

    def weights(n: int, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        f = np.clip((np.arange(size) + 0.5) / block - 0.5, 0, n - 1)
        i0 = np.floor(f).astype(np.int64)
        i1 = np.minimum(i0 + 1, n - 1)
        return i0, i1, (f - i0).astype(np.float32)

    y0, y1, wy = weights(ny, H)
    x0, x1, wx = weights(nx, W)
    rows = g[:, y0, :] * (1 - wy)[None, :, None] + g[:, y1, :] * wy[None, :, None]        # (C, H, nx)
    return (rows[:, :, x0] * (1 - wx) + rows[:, :, x1] * wx).astype(np.float32)
