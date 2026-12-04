"""後製速度量測：用一張實拍影像跑標準流程（--apu：阿噗流程），模擬「改第 k 步的參數」之後要等多久。

    .venv\\Scripts\\python tools\\bench_studio.py <影像> [--full] [--repeat 2]

量的東西（每一步各量一次，改參數的方式是加一個不影響結果的參數，讓那一步和下游的快取失效）：
- 互動層→成品：拖曳中畫面要等多久（現在介面顯示的是選到的那一步；之後要改成一律顯示成品，所以量成品）
- 快速層→這一步／→成品：放手後的預覽（現在的行為／改成顯示成品之後）
- 完整解析度→成品（--full）：背景的完整解析度要多久（會跟介面搶 CPU／顯示卡）。跟介面一樣接在同一組參數的
  快速層後面算（讀得到快速層量的整張統計）；不要再改參數，不然完整解析度要自己量白平衡、天空，多 9～10 秒
另外列出第一次開檔時每一步在快速層、完整解析度各花多少。
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from apu_astro.studio import chain as ch  # noqa: E402
from apu_astro.studio.tools import get  # noqa: E402

_bump = 0


def touch(step: ch.Step) -> None:
    """改參數：加一個工具不讀的參數，鍵變了，這一步和下游都要重算（結果不變）。"""
    global _bump
    _bump += 1
    step.params["_bench"] = _bump


def timed(chain: ch.Chain, upto: int, res: str) -> tuple[float, list]:
    t0 = time.perf_counter()
    r = chain.evaluate(upto, res)
    return time.perf_counter() - t0, r.timings


def name(step: ch.Step) -> str:
    title = get(step.kind).title.zh
    return title + (f"（{step.layer}）" if step.layer not in ("auto", "") else "")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--full", action="store_true", help="也量完整解析度（大圖要好幾分鐘）")
    ap.add_argument("--repeat", type=int, default=1, help="每項量幾次取中位數")
    ap.add_argument("--apu", action="store_true", help="用阿噗流程的步驟（預設是標準）")
    args = ap.parse_args()

    t0 = time.perf_counter()
    src = ch.open_source([args.image])
    print(f"開檔 {time.perf_counter() - t0:.1f} 秒：{args.image.name} {src.image.shape[-1]}×{src.image.shape[-2]}"
          f"（{'彩色' if src.color else '單色'}，濾鏡 {src.narrowband or '寬頻'}）")
    chain = ch.Chain()
    chain.set_source(src)
    chain.steps = (ch.apu_steps if args.apu else ch.standard_steps)(src.color, src.narrowband)
    steps = chain.steps
    last = len(steps) - 1
    print(f"快速層縮小 {chain.quick_factor()} 倍，互動層再縮 {ch.INTER_FACTOR} 倍（互動層{'有' if chain.inter_ok() else '不'}用）")
    print("步驟：" + " → ".join(f"{i + 1}.{name(s)}" for i, s in enumerate(steps)))

    print("\n== 第一次（開檔後）每一步花的秒數 ==")
    cold = {}
    for res in ("quick", "full") if args.full else ("quick",):
        wall, tim = timed(chain, last, res)
        cold[res] = {i: sec for i, _k, sec in tim}
        print(f"{res:6s} 合計 {wall:6.2f} 秒")
    hdr = f"{'#':>2} {'步驟':<16}" + "".join(f"{r:>9}" for r in cold)
    print(hdr)
    for i, s in enumerate(steps):
        print(f"{i + 1:>2} {name(s):<16}" + "".join(f"{cold[r].get(i, 0):9.2f}" for r in cold))

    print("\n== 改第 k 步之後要等多久（秒）==")
    cols = ["互動→成品", "快速→這步", "快速→成品"] + (["完整→成品"] if args.full else [])
    print(f"{'#':>2} {'改這一步':<16}" + "".join(f"{c:>10}" for c in cols) + "   最慢的（快速→成品）")
    for k, s in enumerate(steps):
        if not s.enabled:
            continue
        rows: dict[str, list[float]] = {c: [] for c in cols}
        slow = ""
        for _ in range(args.repeat):
            if chain.inter_ok():
                touch(s)
                rows["互動→成品"].append(timed(chain, last, "inter")[0])
            touch(s)
            a, _t = timed(chain, k, "quick")
            b, tim = timed(chain, last, "quick")
            rows["快速→這步"].append(a)
            rows["快速→成品"].append(a + b)
            whole = sorted(((sec, kd) for _i, kd, sec in _t + tim), reverse=True)[:2]
            slow = "、".join(f"{get(kd).title.zh} {sec:.2f}" for sec, kd in whole)
            if args.full:
                rows["完整→成品"].append(timed(chain, last, "full")[0])
        cells = "".join(f"{statistics.median(v):10.2f}" if v else f"{'—':>10}" for v in rows.values())
        print(f"{k + 1:>2} {name(s):<16}{cells}   {slow}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
