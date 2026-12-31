"""整合版自己的設定（語言、面板收合、視窗大小、上次在哪一步），存在系統的應用程式設定資料夾。

各步驟的處理參數（挑片的權重、疊圖的參數、後製的設定）照舊用各自套件的設定檔，跟獨立版共用：
同一個人在獨立版調好的參數，整合版打開就是一樣的。
"""

from __future__ import annotations

import datetime
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path

APP_NAME = "APU Astro"


def config_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / APP_NAME


def settings_path() -> Path:
    override = os.environ.get("APU_ASTRO_SETTINGS")  # 測試用
    return Path(override) if override else config_dir() / "settings.json"


def _number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


# 各個設定該有的樣子。對不上的當作沒設定：設定檔被改壞、別的版本留下不一樣的格式時，程式照樣要開得起來
_VALID: dict[str, Callable[[object], bool]] = {
    **{k: lambda v: isinstance(v, bool) for k in ("maximized", "check_updates", "studio_full_preview", "studio_gpu")},
    **{k: lambda v: isinstance(v, str) for k in ("language", "step", "studio_dir")},
    **{k: lambda v: isinstance(v, dict) for k in ("panel", "panel_widths", "update", "studio_export", "studio_presets")},
    "geometry": lambda v: isinstance(v, list) and len(v) == 2 and all(_number(x) and 100 <= x <= 20000 for x in v),
    "studio_memory_gb": lambda v: _number(v) and v > 0,
}

broken: list[Path] = []              # 這次發現壞掉、改名留著的設定檔（開窗後告訴使用者，app.py）
_lock = threading.RLock()


def write_atomic(path: Path, text: str) -> None:
    """先寫暫存檔、確定寫進磁碟再換名：寫到一半當機、斷電、磁碟滿了，原本的檔案還在。
    （沒有 fsync 的話，藍屏後常常留下長度對、內容全是 0 的檔案。）"""
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _keep_broken(path: Path) -> bool:
    """讀不懂的設定檔改名留著（裡面可能有自訂的預設集），不直接蓋掉。"""
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    dst = path.with_name(f"{path.stem}.broken-{stamp}{path.suffix}")
    try:
        os.replace(path, dst)
    except OSError:
        return False
    broken.append(dst)
    return True


def number(data: object, key: str, default: float, low: float, high: float) -> float:
    """設定裡的一個數字；不是數字、超出範圍就用預設。挑片、疊圖的設定檔跟獨立版共用，內容不一定是這裡寫的。"""
    try:
        v = float(data.get(key, default))
    except (AttributeError, TypeError, ValueError):
        return default
    return v if low <= v <= high else default


def choice(data: object, key: str, options: Sequence, default):
    """設定裡的一個選項；不在清單裡就用預設。"""
    v = data.get(key, default) if isinstance(data, dict) else default
    return v if v in options else default


def _read() -> dict | None:
    """設定檔的內容。沒有檔案、內容壞掉（改名留著）是 {}；有檔案但現在讀不到（被防毒、同步軟體鎖住）是 None。"""
    path = settings_path()
    for wait in (0.0, 0.05, 0.2):
        time.sleep(wait)
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))     # 記事本存的會多一個 BOM
        except FileNotFoundError:
            return {}
        except OSError:
            continue
        except ValueError:
            data = None
        if isinstance(data, dict):
            return data
        return {} if _keep_broken(path) else None
    return None


def load_settings() -> dict:
    with _lock:
        data = _read() or {}
    return {k: v for k, v in data.items() if k not in _VALID or _VALID[k](v)}


def save_settings(**values: object) -> None:
    """合併寫入；存不進去就算了，只是下次要重選。"""
    with _lock:
        data = _read()
        if data is None:
            return                     # 讀不到現在的內容：不寫，免得把其他設定洗掉
        data.update(values)
        path = settings_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_atomic(path, json.dumps(data, ensure_ascii=False, indent=2))
        except OSError:
            pass
