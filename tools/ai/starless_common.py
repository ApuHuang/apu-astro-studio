"""AI 去星的評估（train_starless.py 與 .venv 的傳統去星對照共用；不 import torch）。

驗證樣本：評估用 master 的背景＋合成星點（答案已知）。誤差先模糊 1.5 px（答案本身有噪聲）再量，σ 單位：
- core_*：星核（那顆星的星光 > 3σ），依星的峰值分組：faint 3～30σ、mid 30～300、bright 300～3000、sat 3000 以上
- wing：星光 0.3～3σ、不在任何星核裡
- bg：星光 < 0.05σ（應該完全不動；不模糊）
每項回傳 (平均 |誤差|, 平均誤差)；平均誤差是正的＝留下星光（或補得太亮）。

python tools/ai/starless_common.py --out output/ai/starless_v1     （用 .venv：算傳統去星的對照 baseline.json）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

BINS = {"faint": (3, 30), "mid": (30, 300), "bright": (300, 3000), "sat": (3000, 1e9)}


def load_val(cache: Path) -> list:
    z = np.load(cache, allow_pickle=False)
    return [(str(n), I, B, S, pm) for n, I, B, S, pm in zip(z["names"], z["I"], z["B"], z["S"], z["pm"])]


def metrics(pred: np.ndarray, B: np.ndarray, S: np.ndarray, pm: np.ndarray) -> dict:
    e = ndimage.gaussian_filter(pred - B, (0, 1.5, 1.5)).mean(axis=0)
    Sl = S.mean(axis=0)
    out = {}
    for k, (lo, hi) in BINS.items():
        sel = (pm >= lo) & (pm < hi)
        out[f"core_{k}"] = (float(np.abs(e[sel]).sum()), float(e[sel].sum()), int(sel.sum()))
    wing = (Sl > 0.3) & (Sl < 3) & (pm == 0)
    out["wing"] = (float(np.abs(e[wing]).sum()), float(e[wing].sum()), int(wing.sum()))
    bg = np.abs(Sl) < 0.05
    d = (pred - B).mean(axis=0)
    out["bg"] = (float(np.abs(d[bg]).sum()), float(d[bg].sum()), int(bg.sum()))
    return out


def summarize(rows: list[dict]) -> dict:
    out = {}
    for k in rows[0]:
        a = sum(r[k][0] for r in rows)
        b = sum(r[k][1] for r in rows)
        n = sum(r[k][2] for r in rows)
        out[k] = (round(a / max(n, 1), 3), round(b / max(n, 1), 3))
    return out


def score(v: dict) -> float:
    """選最好的權重：各項 |誤差| 加總（背景加重：沒有星的地方一點都不該動）。"""
    return sum(v[k][0] for k in v if k.startswith("core")) + 2 * v["wing"][0] + 10 * v["bg"][0]


def traditional(I: np.ndarray, params: dict | None = None) -> np.ndarray:
    """傳統去星（StarSplit），輸入 (C, H, W) σ 單位。"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from apu_astro.studio import ops
    from apu_astro.studio.tools import Ctx, State
    from apu_astro.studio.tools import stars as tstars
    tool = tstars.StarSplit()
    st = State(layers={"main": I.copy()}, phase={"main": "linear"})
    res = tool.run(st, tool.defaults() | {"ai_fill": False} | (params or {}), "main", None, Ctx(scale=1.0))
    return ops.planes(res.layers["starless"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    val = load_val(out / "val.npz")
    rows = [metrics(traditional(I), B, S, pm) for _n, I, B, S, pm in val]
    res = summarize(rows)
    (out / "baseline.json").write_text(json.dumps(res), encoding="utf-8")
    print("traditional:", res, "score", round(score(res), 3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
