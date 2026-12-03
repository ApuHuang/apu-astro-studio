"""後製的速度紀錄：每次預覽／完整解析度算完寫一行 JSON 到設定資料夾的 perf.jsonl（超過 2 MB 換新檔，舊的留一份 .1）。

一行的內容：時間、解析度層（inter／quick／full／region:…）、算到第幾步、影像大小、
從改參數到這張出來的秒數（since_change）、背景算的總秒數（wall）、真的重算的每一步（kind, 秒）、轉成顯示用的毫秒數。
用 tools/perf_report.py 整理成表。
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from .settings import settings_path

MAX_BYTES = 2 * 2 ** 20
_lock = threading.Lock()


def path() -> Path:
    """設定檔旁邊（跟 error.log 一樣）：測試、打包的冒煙測試把設定指到暫存資料夾時，速度紀錄也跟著過去，
    不會寫進使用者的（0.3.0 以前用 config_dir，測試的假資料混進使用者的 perf.jsonl）。"""
    return settings_path().with_name("perf.jsonl")


def record(entry: dict) -> None:
    """寫一行；寫不進去（唯讀、磁碟滿）就算了，不影響修圖。"""
    entry = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), **entry}
    try:
        p = path()
        with _lock:
            p.parent.mkdir(parents=True, exist_ok=True)
            if p.exists() and p.stat().st_size > MAX_BYTES:
                p.replace(p.with_suffix(".jsonl.1"))
            with p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


def slowest(timings: list) -> tuple[str, float] | None:
    """[(第幾步, kind, 秒)] 裡最慢的一步。"""
    if not timings:
        return None
    _i, kind, sec = max(timings, key=lambda t: t[2])
    return kind, sec
