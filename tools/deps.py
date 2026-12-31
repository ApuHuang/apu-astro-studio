"""Studio 的 .venv 裡三個組件（Pick、Photons、Processing）裝哪個版本。

    .venv\\Scripts\\python tools\\deps.py status
    .venv\\Scripts\\python tools\\deps.py pin [--dry-run]          # 照 packaging/constraints.txt 裝標籤版（非 editable）
    .venv\\Scripts\\python tools\\deps.py editable <pick|photons|processing|all>   # 切回 editable（跟著工作目錄的分支走）

為什麼：editable 指向各組件的工作目錄，別的對話切分支（例如 Photons 的 halow-gpu）時 Studio 跟著變，
測試與驗證腳本跑到的不是 constraints.txt 寫的版本。pin 用 pip 的 git+file 從本機 repo 的標籤裝：pip 把 repo clone 到
暫存資料夾再裝，不動工作目錄、分支，也不動組件自己的 .venv。路徑有空格、pip 不接受 git+file 網址時，改用
git archive 把標籤的內容解到暫存資料夾再裝（不改資料夾名稱）。
第一次 pin 前把目前的狀態存在 .deps-state.json（不進 git），editable 就是照它退回。
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path
from urllib.parse import quote, unquote

ROOT = Path(__file__).resolve().parent.parent
CONSTRAINTS = ROOT / "packaging" / "constraints.txt"
STATE = ROOT / ".deps-state.json"
# 名稱 → (套件名稱, 預設的本機 repo 資料夾)；模組名稱不是套件名稱換底線的另外寫
COMPONENTS = {
    "pick": ("apu-pick", ROOT.parent / "astro-light-selector"),
    "photons": ("apu-photons", ROOT.parent / "ApuPhotonsUtility"),
    "processing": ("apu-processing", ROOT.parent / "APU Processing"),
}
MODULES = {"apu-pick": "astro_light_selector"}
PIP = [sys.executable, "-m", "pip"]


def pinned() -> dict[str, str]:
    out = {}
    for line in CONSTRAINTS.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*(apu-[a-z]+)\s*==\s*([0-9][^\s#]*)", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def installed(dist: str) -> dict:
    """版本、是不是 editable、從哪裡裝的（PEP 610 的 direct_url.json）。"""
    try:
        d = metadata.distribution(dist)
    except metadata.PackageNotFoundError:
        return {"version": None}
    info = {"version": d.version, "editable": False, "source": "PyPI／wheel"}
    raw = d.read_text("direct_url.json")
    if raw:
        u = json.loads(raw)
        info["editable"] = bool(u.get("dir_info", {}).get("editable"))
        vcs = u.get("vcs_info")
        info["source"] = u.get("url", "") + (f"@{vcs.get('requested_revision')}" if vcs else "")
    return info


def module_path(dist: str) -> str:
    mod = MODULES.get(dist, dist.replace("-", "_"))
    r = subprocess.run([sys.executable, "-c", f"import {mod}; print({mod}.__file__)"], capture_output=True, text=True)
    return r.stdout.strip() or r.stderr.strip().splitlines()[-1]


def cmd_status(_a) -> int:
    want = pinned()
    for name, (dist, repo) in COMPONENTS.items():
        i = installed(dist)
        kind = "editable" if i.get("editable") else "固定"
        ok = "✓" if i["version"] == want.get(dist) else "✗"
        print(f"{dist:15s} {i['version'] or '沒裝'}（constraints {want.get(dist)} {ok}）{kind}  {i.get('source', '')}")
        print(f"{'':15s} 載入：{module_path(dist)}")
    return 0


def git_url(repo: Path, tag: str) -> str:
    return "git+file:///" + quote(repo.as_posix(), safe="/:") + "@" + tag


def run(cmd: list[str], dry: bool) -> bool:
    print("  $ " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    return subprocess.run(cmd).returncode == 0


def install_from_archive(dist: str, repo: Path, tag: str, dry: bool) -> bool:
    """git archive 標籤的內容到暫存資料夾再裝（git+file 網址不被接受時用）。"""
    with tempfile.TemporaryDirectory(prefix=f"{dist}-{tag}-") as tmp:
        tar = Path(tmp) / "src.tar"
        if subprocess.run(["git", "-C", str(repo), "archive", "-o", str(tar), tag]).returncode != 0:
            return False
        dest = Path(tmp) / "src"
        dest.mkdir()
        if subprocess.run(["tar", "-xf", str(tar), "-C", str(dest)]).returncode != 0:
            return False
        extra = ["--dry-run"] if dry else ["--force-reinstall"]
        return run(PIP + ["install", "--no-deps", "--no-build-isolation", *extra, str(dest)], dry)


def save_state() -> None:
    if STATE.exists():
        print(f"（{STATE.name} 已經有了，不覆蓋：它記的是第一次 pin 之前的狀態）")
        return
    state = {}
    for name, (dist, repo) in COMPONENTS.items():
        i = installed(dist)
        path = i.get("source", "")
        state[name] = {"dist": dist, "version": i["version"], "editable": i.get("editable"),
                       "path": unquote(path[len("file:///"):]) if path.startswith("file:///") else str(repo)}
    freeze = subprocess.run(PIP + ["freeze"], capture_output=True, text=True).stdout
    STATE.write_text(json.dumps({"components": state, "freeze": freeze.splitlines()}, ensure_ascii=False, indent=1),
                     encoding="utf-8")
    print(f"目前的狀態存到 {STATE}")


def cmd_pin(a) -> int:
    want = pinned()
    if not a.dry_run:
        save_state()
    failed = []
    for name, (dist, repo) in COMPONENTS.items():
        tag = "v" + want[dist]
        print(f"[{dist}] {repo} 標籤 {tag}")
        if subprocess.run(["git", "-C", str(repo), "rev-parse", "-q", "--verify", f"refs/tags/{tag}"],
                          capture_output=True).returncode != 0:
            print(f"  ✗ {repo} 沒有標籤 {tag}")
            failed.append(dist)
            continue
        extra = ["--dry-run"] if a.dry_run else ["--force-reinstall"]
        ok = run(PIP + ["install", "--no-deps", "--no-build-isolation", *extra, f"{dist} @ {git_url(repo, tag)}"],
                 a.dry_run)
        if not ok:
            print("  git+file 不行，改用 git archive")
            ok = install_from_archive(dist, repo, tag, a.dry_run)
        if not ok:
            failed.append(dist)
    if failed:
        print("失敗：" + "、".join(failed))
        return 1
    return 0 if a.dry_run else cmd_status(a)


def cmd_editable(a) -> int:
    names = list(COMPONENTS) if a.name == "all" else [a.name]
    state = json.loads(STATE.read_text(encoding="utf-8"))["components"] if STATE.exists() else {}
    paths = []
    for n in names:
        p = unquote(state.get(n, {}).get("path") or str(COMPONENTS[n][1]))
        paths += ["-e", p]
    ok = run(PIP + ["install", "--no-deps", "--no-build-isolation", *paths], False)
    return cmd_status(a) if ok else 1


def main() -> int:
    for stream in (sys.stdout, sys.stderr):  # 輸出接到檔案或別的程式時預設是 Big5，印不出 ✓ 會當掉
        stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    p = sub.add_parser("pin")
    p.add_argument("--dry-run", action="store_true")
    e = sub.add_parser("editable")
    e.add_argument("name", choices=[*COMPONENTS, "all"])
    a = ap.parse_args()
    return {"status": cmd_status, "pin": cmd_pin, "editable": cmd_editable}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
