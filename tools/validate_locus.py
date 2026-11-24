"""寬頻恆星色軌白平衡（studio/locus.py）的實拍穩定度。

    .venv\\Scripts\\python tools\\validate_locus.py <master…> [--ref-dual <雙峰 master…>] [--out output/locus/<名稱>]

每張：色偏軸（bootstrap 誤差、左右半張各量一次的差）、色溫軸（沿色軌的中位色）、色軌方向、彎曲、星數、
curve of growth；跟現在的「依星點顏色」（Processing measure_balance）在色偏軸上差多少。
跨張（同一個 INSTRUME、FILTER）：色偏軸與色溫軸的離散、色溫軸要累積幾張才收斂到 0.02 mag、色軌方向一不一致。
--ref-dual：已知是雙峰／三峰濾鏡的 master，當對照（雙峰下星色也排成一條線，但方向不同）。
輸出：report.md、summary.json、每張的色軌圖。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from apu_astro.studio import io as sio
from apu_astro.studio import locus


def half_tint(ph: locus.Photometry, width: int) -> float:
    """左右半張各擬合一次，色偏軸的差（量測本身的穩定度，含視野內的色偏變化）。"""
    out = []
    for sel in (ph.x < width / 2, ph.x >= width / 2):
        if sel.sum() < 20:
            return float("nan")
        x, y = locus.colors(ph.flux[sel])
        out.append(locus.fit_locus(x, y, bootstrap=0).offset)
    return float(out[0] - out[1])


def measure(path: Path, log) -> dict | None:
    from apu_processing import api as papi
    t0 = time.time()
    img, hdr = sio.load_image(path)
    if img.ndim != 3 or img.shape[0] != 3:
        log(f"- 跳過（不是三色）：{path}")
        return None
    b = locus.balance(img)
    loc = b.locus
    ang = float(np.degrees(np.arctan2(loc.direction[1], loc.direction[0])))
    sb = papi.measure_balance(img)
    d_stars = np.array(locus.gains_to_delta(sb.gains))
    d_locus = np.array(locus.gains_to_delta(b.gains))
    x, y = locus.colors(b.phot.flux)
    r = {"path": str(path), "filter": str(hdr.get("FILTER", "")).strip() if hdr is not None else "",
         "instrument": str(hdr.get("INSTRUME", "")).strip() if hdr is not None else "",
         "object": str(hdr.get("OBJECT", "")).strip() if hdr is not None else "",
         "n": loc.n, "rejected": b.phot.rejected, "fwhm": b.phot.fwhm, "radius": b.phot.radius,
         "tint": b.tint, "tint_err": loc.offset_err, "tint_half_diff": half_tint(b.phot, img.shape[2]),
         "along": loc.along, "along_err": loc.along_err, "angle": ang, "scatter": loc.scatter,
         "curvature": loc.curvature, "cog": [float(v) for v in np.median(b.phot.cog, axis=0)] if len(b.phot.cog) else None,
         "gains_locus_tint": list(b.gains), "gains_stars": list(sb.gains),
         "stars_mode_tint_diff": float((d_stars - d_locus) @ loc.normal),
         "stars_mode_along": float(d_stars @ loc.direction), "seconds": time.time() - t0,
         "_xy": (x, y), "_loc": loc}
    return r


def plot(r: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, y = r["_xy"]
    loc = r["_loc"]
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.scatter(x, y, s=3, alpha=0.4)
    t = np.linspace(-1.5, 1.5, 50)
    c = loc.offset * loc.normal
    ax.plot(c[0] + t * loc.direction[0], c[1] + t * loc.direction[1], "r-", lw=1)
    ax.plot([0], [0], "k+", ms=12)
    ax.set_xlabel("B-G (mag)")
    ax.set_ylabel("G-R (mag)")
    ax.set_title(f"{Path(r['path']).parent.parent.parent.name[:30]}  n={r['n']}  tint={r['tint']:+.3f}", fontsize=8)
    lo = np.nanpercentile(np.concatenate([x, y]), [1, 99])
    ax.set_xlim(lo[0] - 0.3, lo[1] + 0.3)
    ax.set_ylim(lo[0] - 0.3, lo[1] + 0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("masters", nargs="+", type=Path)
    ap.add_argument("--ref-dual", nargs="*", type=Path, default=[])
    ap.add_argument("--out", type=Path, default=Path("output/locus/run"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    log("# 寬頻色軌白平衡：實拍穩定度\n")
    log("| # | 目標 | 星數 | 色偏軸 tint | ±bootstrap | 左右半張差 | 色溫軸 along | ± | 色軌方向° | 垂直散佈 | "
        "依星點顏色 − 色軌（色偏軸） | COG |")
    log("|---|---|---|---|---|---|---|---|---|---|---|---|")
    res, dual = [], []
    for group, paths in (("寬頻", a.masters), ("雙峰對照", a.ref_dual)):
        for p in paths:
            try:
                r = measure(p, log)
            except Exception as e:  # noqa: BLE001  一張壞掉不影響其他張
                log(f"| | {p.name} | 失敗：{e} |")
                continue
            if r is None:
                continue
            r["group"] = group
            (dual if group == "雙峰對照" else res).append(r)
            i = len(res) + len(dual)
            plot(r, a.out / f"locus_{i:02d}.png")
            name = (r["object"] or p.parent.parent.parent.name)[:22] + ("（雙峰對照）" if group == "雙峰對照" else "")
            cog = r["cog"] or [float("nan")] * 2
            log(f"| {i} | {name} | {r['n']} | {r['tint']:+.3f} | {r['tint_err']:.3f} | {r['tint_half_diff']:+.3f} | "
                f"{r['along']:+.3f} | {r['along_err']:.3f} | {r['angle']:.1f} | {r['scatter']:.3f} | "
                f"{r['stars_mode_tint_diff']:+.3f} | {cog[0]:+.3f}/{cog[1]:+.3f} |")
    if res:
        tint = np.array([r["tint"] for r in res])
        along = np.array([r["along"] for r in res])
        ang = np.array([r["angle"] for r in res])
        half = np.array([r["tint_half_diff"] for r in res])
        err = np.array([r["tint_err"] for r in res])
        sd = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v))))  # noqa: E731
        n_need = (sd(along) / 0.02) ** 2
        log("\n## 跨張（寬頻）")
        log(f"- {len(res)} 張。色偏軸 tint：中位數 {np.median(tint):+.3f}、離散（robust σ）{sd(tint):.3f} mag、"
            f"範圍 {tint.min():+.3f}～{tint.max():+.3f}；單張 bootstrap 誤差中位數 {np.median(err):.3f}")
        log(f"- 左右半張的差：中位數 |差| {np.median(np.abs(half)):.3f} mag（含視野內的色偏變化、光害梯度沒扣乾淨的影響）")
        log(f"- 色溫軸 along：中位數 {np.median(along):+.3f}、離散 {sd(along):.3f} mag → 要收斂到 0.02 mag 約需 "
            f"{n_need:.0f} 個視野（假設各視野獨立；銀河裡的紅化是系統偏差，不會照 1/√N 收斂）")
        log(f"- 色軌方向：中位數 {np.median(ang):.1f}°、離散 {sd(ang):.1f}°")
        if dual:
            log(f"- 雙峰對照的色軌方向：" + "、".join(f"{r['angle']:.1f}°" for r in dual)
                + "（跟寬頻差很多的話，可以用方向自動認出雙峰的 master）")
        log("\n說明：tint 是「這張要修多少色偏」，各張不同是正常的（光害、大氣、處理）；要看的是單張誤差與左右半張的差"
            "夠不夠小（< 0.02 mag）。色溫軸量不到這張的真值，跨張離散代表「同一台相機、不同天區的星平均顏色」差多少。")
    strip = lambda r: {k: v for k, v in r.items() if not k.startswith("_")}  # noqa: E731
    (a.out / "summary.json").write_text(json.dumps([strip(r) for r in res + dual], ensure_ascii=False, indent=1,
                                                   default=float), encoding="utf-8")
    (a.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\n輸出在 {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
