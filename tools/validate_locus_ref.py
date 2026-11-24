"""色軌白平衡 vs 星表校色的參考（同一張圖校色前後的配對）。

    .venv\\Scripts\\python tools\\validate_locus_ref.py <資料夾> [--out output/locus/ref]

資料夾裡每個子資料夾有 manifest 指定的 gc（去光梯度後、校色前）與它在 standardWorkflow 裡的下一步（星表校色後）兩張線性 FIT。
每組：
- 參考倍率：校色前後同一批星的孔徑測光比（扣局部背景，所以參考校色另外做的背景中性化不影響），G＝1
- 色軌在校色前的圖上量：色偏軸（tint）、沿色軌位置（along）、方向（認濾鏡）
- 參考倍率在色偏軸、色溫軸上的分量 → 色偏軸跟色軌差多少（色軌好不好）；色溫軸＝色溫基準 along_ref 的樣本
- 校色後的圖上再量一次色軌：offset 應該接近 0、along 就是 along_ref
- 依星點顏色（Processing measure_balance）的同樣分量，對照
輸出 report.md、summary.json。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from apu_astro.studio import io as sio
from apu_astro.studio import locus, ops


def fluxes_at(planes: np.ndarray, ph: locus.Photometry) -> np.ndarray:
    """在另一張圖的同樣位置、同樣孔徑測光（(N, 3)）。"""
    f_max = ph.radius / locus.APERTURE
    ann = (locus.ANNULUS[0] * f_max, locus.ANNULUS[1] * f_max)
    R = int(np.ceil(max(ann[1], locus.COG[1] * f_max))) + 1
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    out = np.full((len(ph.y), 3), np.nan)
    for i, (y, x) in enumerate(zip(ph.y, ph.x)):
        yi, xi = int(round(y)), int(round(x))
        cut = planes[:, yi - R:yi + R + 1, xi - R:xi + R + 1]
        if cut.shape[1:] != yy.shape:
            continue
        d = np.hypot(yy - (y - yi), xx - (x - xi))
        for c in range(3):
            out[i, c] = locus._aperture(cut[c], d, ph.radius, ann)[0]
    return out


def ref_gains(before: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, float]:
    """參考校色的倍率（G＝1）與各星比值的離散（確認是單純乘倍率）。"""
    ok = np.isfinite(after).all(axis=1) & (after > 0).all(axis=1) & (before > 0).all(axis=1)
    r = after[ok] / before[ok]
    r = r / r[:, 1:2]
    g = np.median(r, axis=0)
    spread = float(np.median(np.abs(np.log(r / g)), axis=0).max())
    return g, spread


def analyse(name: str, gc_path: Path, ref_path: Path, log) -> dict:
    from apu_processing import api as papi
    t0 = time.time()
    gc = ops.planes(sio.load_image(gc_path)[0]).astype(np.float32)
    ref = ops.planes(sio.load_image(ref_path)[0]).astype(np.float32)
    if gc.shape[0] < 3 or gc.shape != ref.shape:
        raise ValueError(f"形狀不對：{gc.shape} / {ref.shape}")
    b = locus.balance(gc)
    loc = b.locus
    g_ref, spread = ref_gains(b.phot.flux, fluxes_at(ref, b.phot))
    d_ref = np.array(locus.gains_to_delta(g_ref))
    d_stars = np.array(locus.gains_to_delta(papi.measure_balance(gc).gains))
    after = locus.balance(ref).locus
    guess = locus.detect_filter(gc)
    return {
        "name": name, "n": loc.n, "angle": locus.locus_angle(loc), "kind": guess.kind,
        "gains_ref": [float(v) for v in g_ref], "ref_spread": spread,
        "tint_locus": float(b.tint), "tint_ref": float(d_ref @ loc.normal), "tint_stars": float(d_stars @ loc.normal),
        "along_before": float(loc.along), "temp_ref": float(d_ref @ loc.direction),
        "temp_stars": float(d_stars @ loc.direction),
        "along_ref": float(loc.along + d_ref @ loc.direction),     # 參考校色後中位數星在色軌上的位置
        "after_offset": float(after.offset), "after_along": float(after.along), "after_n": after.n,
        "seconds": time.time() - t0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("output/locus/ref"))
    ap.add_argument("--only", nargs="*", default=[])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(next(a.root.glob("manifest*.json")).read_text(encoding="utf-8"))
    lines: list[str] = []

    def log(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    log("# 色軌白平衡 vs 星表校色的參考\n")
    log("色偏軸、色溫軸的值都是「要修多少」（mag，校色前的圖上；正＝往色軌法向／往紅）。\n")
    log("| 目標 | 濾鏡（色軌方向） | 星數 | 色偏：參考 | 色軌 | 色軌-參考 | 依星點顏色-參考 | 色溫：參考 | 依星點顏色-參考 | "
        "校色後 along | 校色後 offset | 比值離散 |")
    log("|---|---|---|---|---|---|---|---|---|---|---|---|")
    res = []
    flow = manifest.get("standardWorkflow", [])
    cal = flow[flow.index("gc") + 1] if "gc" in flow and flow.index("gc") + 1 < len(flow) else None
    for s in manifest["samples"]:
        files = s.get("files", {})
        if cal is None or "gc" not in files or cal not in files or (a.only and s["id"] not in a.only):
            continue
        folder = a.root / s["folder"]
        try:
            r = analyse(s["id"], folder / files["gc"], folder / files[cal], log)
        except Exception as e:  # noqa: BLE001
            log(f"| {s['id']} | 失敗：{e} |")
            continue
        res.append(r)
        log(f"| {r['name']} | {r['kind']}（{r['angle']:.1f}°） | {r['n']} | {r['tint_ref']:+.3f} | {r['tint_locus']:+.3f} | "
            f"{r['tint_locus'] - r['tint_ref']:+.3f} | {r['tint_stars'] - r['tint_ref']:+.3f} | {r['temp_ref']:+.3f} | "
            f"{r['temp_stars'] - r['temp_ref']:+.3f} | {r['after_along']:+.3f} | {r['after_offset']:+.3f} | "
            f"{r['ref_spread']:.3f} |")
    for kind in ("broadband", "triband", "dualband", "unknown"):
        g = [r for r in res if r["kind"] == kind]
        if not g:
            continue
        sd = lambda v: float(1.4826 * np.median(np.abs(np.asarray(v) - np.median(v)))) if len(v) > 1 else float("nan")  # noqa: E731
        dl = [r["tint_locus"] - r["tint_ref"] for r in g]
        ds = [r["tint_stars"] - r["tint_ref"] for r in g]
        dt = [r["temp_stars"] - r["temp_ref"] for r in g]
        al = [r["after_along"] for r in g]
        log(f"\n## {kind}（{len(g)} 張）")
        log(f"- 色偏軸：色軌-參考 中位數 {np.median(dl):+.3f}、離散 {sd(dl):.3f}、最大 |差| {np.max(np.abs(dl)):.3f}；"
            f"依星點顏色-參考 中位數 {np.median(ds):+.3f}、離散 {sd(ds):.3f}、最大 |差| {np.max(np.abs(ds)):.3f}")
        log(f"- 色溫軸：依星點顏色-參考 中位數 {np.median(dt):+.3f}、離散 {sd(dt):.3f}")
        log(f"- 校色後的 along（色溫基準 along_ref 的候選）：中位數 {np.median(al):+.3f}、離散 {sd(al):.3f}、"
            f"範圍 {np.min(al):+.3f}～{np.max(al):+.3f}")
    (a.out / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (a.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\n輸出在 {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
