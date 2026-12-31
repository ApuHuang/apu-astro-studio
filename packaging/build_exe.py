"""打包整合版。發布用的在 GitHub Actions 打包：Windows 是 .github/workflows/windows.yml，macOS 是 .github/workflows/macos.yml
（PyInstaller 不能跨平台），兩個都是跑這支程式。在自己的電腦打包試用：

    .venv\\Scripts\\python packaging\\build_exe.py [--dist 資料夾]

→ Windows：dist/APUAstro/APUAstro.exe 與 dist/APUAstro-<版本>-win64.zip
→ macOS：dist/APUAstro.app 與 dist/APUAstro-<版本>-macos-<arm64|x86_64>.zip

- 三個原本的專案用 editable 安裝的 repo（GitHub 上是標籤的版本），或用 tools/deps.py pin 照標籤安裝（見 README）；打包前對照
  packaging/constraints.txt 的版本，不對就停下來，免得打包到另一個分支的程式。
- GPU（只有 Windows）：跟 APU Photons 一樣包進 CuPy 與 CUDA runtime／NVRTC，有 NVIDIA 顯示卡就用、沒有就用 CPU；
  用不到的 cuBLAS、cuFFT… 打包後刪掉（省 1.8 GB；電腦裝了 CUDA Toolkit 時 PyInstaller 才會收進來）。
  macOS 沒有 CUDA：疊圖用 CPU，AI 降噪用 onnxruntime 的 CPU（不包 CuPy）。
- GitHub 的 Windows 主機沒有 NVIDIA 顯示卡，冒煙測試只跑得到 CPU：這裡只能確認 CuPy 載得進來、GPU 要用的檔案都在（check_gpu_files）。
  公開之前要下載 zip，在有顯示卡的電腦上補跑：APUAstro.exe --smoke-test <light 資料夾> <結果檔> --expect-gpu
  （步驟在 README 的「打包與發布」）。
- 不包 tkinter、matplotlib（整合版的介面是 Qt，執行時不會載入它們）。
- 打包完用合成星場實際跑一次打包好的程式（視窗、挑片多行程量測、CPU 疊圖、有顯示卡時再用 GPU 疊一次、後製），都正常才算成功。
  合成星場用 APU Photons 測試裡的產生器：打包前就先載入，找不到就停下來（不要打包十分鐘才失敗）。
- 舊的 dist/APUAstro 正在執行（開著 APUAstro.exe）時先停下來：PyInstaller 會先刪舊資料夾，刪到一半遇到鎖住的檔案才失敗，
  開著的程式就少了檔案（2026-10-17 發生過）。要保留開著的版本就用 --dist 打包到別的資料夾。
- 打包成功後刪掉 build/（PyInstaller 的中間檔）：裡面也有一個 APUAstro.exe，但沒有 _internal，
  直接開會出現「找不到指定的模組」（2026-10-18 使用者開錯過）。打包失敗時留著，方便查原因。
"""

from __future__ import annotations

import argparse
import os
import platform
import plistlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from apu_astro import __version__  # noqa: E402

NAME = "APUAstro"
MAC = sys.platform == "darwin"
DIST = ROOT / "dist"
BUILD = ROOT / "build"
EXCLUDES = ["pytest", "IPython", "PyQt5", "PyQt6", "PySide2", "notebook", "sphinx", "matplotlib", "tkinter",
            "_tkinter", "astro_light_selector.gui", "astro_light_selector.plot", "astro_light_selector.darkroom",
            "apu_photons.gui", "apu_photons.darkroom", "apu_photons.zoomview", "apu_processing.gui",
            "apu_processing.darkroom", "apu_processing.canvas", "apu_processing.curves"]
GPU_CUDA_LIBS = ["cuda_runtime", "cuda_nvrtc"]
UNUSED_CUDA = ("cublas", "cufft", "curand", "cusolver", "cusparse", "nvjitlink")
# 顯示卡執行時要用的檔案（在 _internal 底下）：CUDA runtime、NVRTC、兩邊的標頭檔、AI 用的 DirectML
GPU_FILES = ("nvidia/cuda_runtime/bin/cudart64_*.dll", "nvidia/cuda_runtime/include/cuda_fp8.h",
             "nvidia/cuda_nvrtc/bin/nvrtc64_*.dll", "nvidia/cuda_nvrtc/bin/nvrtc-builtins64_*.dll",
             "cupy/_core/include/cupy/_cccl/cub/cub/cub.cuh", "onnxruntime/capi/DirectML.dll")
# 用不到的 Qt 模組（WebEngine 等很大）
QT_EXCLUDES = ["PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
               "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.QtQuick", "PySide6.QtQml", "PySide6.QtCharts",
               "PySide6.QtDataVisualization", "PySide6.QtMultimedia", "PySide6.QtPdf", "PySide6.QtDesigner",
               "PySide6.QtBluetooth", "PySide6.QtLocation", "PySide6.QtPositioning", "PySide6.QtSql",
               "PySide6.QtTest", "PySide6.QtWebSockets", "PySide6.QtNetwork"]


def pinned_components() -> dict[str, str]:
    """packaging/constraints.txt 裡三個組件的確切版本 {"apu-pick": "0.9.0", …}。"""
    out = {}
    for raw in (ROOT / "packaging" / "constraints.txt").read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        name, sep, version = line.partition("==")
        if sep and name.strip() in ("apu-pick", "apu-photons", "apu-processing"):
            out[name.strip()] = version.strip()
    return out


def check_versions() -> None:
    """實際載入的三個組件要跟 constraints.txt 寫的版本完全一樣（不然打包出來的不是測過的組合）。"""
    from apu_astro import components

    pinned = pinned_components()
    print("打包的組件：" + "、".join(f"{n} {v}" for n, v, _u in components.versions()))  # 主控台是 cp950，印不出「・」
    wrong = []
    for (name, dist, _module, _url), (_n, found, _u) in zip(components.COMPONENTS, components.versions()):
        want = pinned.get(dist)
        if want is None:
            wrong.append(f"constraints.txt 沒寫 {dist}")
        elif found != want:
            wrong.append(f"APU {name} 是 {found}，constraints.txt 要 {want}")
    if wrong:
        raise SystemExit("組件版本不符：" + "；".join(wrong) + "。請切到對應的標籤或更新 packaging/constraints.txt")


def ensure_not_running(bundle: Path) -> None:
    """資料夾裡的程式正在執行時 Windows 不能改名：先試著改名再改回來。"""
    if not bundle.exists():
        return
    probe = bundle.with_name(bundle.name + ".check")
    try:
        os.rename(bundle, probe)
    except OSError:
        raise SystemExit(f"{bundle} 裡的程式正在執行：請先關掉 APUAstro.exe，或用 --dist 打包到別的資料夾") from None
    os.rename(probe, bundle)


def build() -> Path:
    import PyInstaller.__main__

    assets = ROOT / "src" / "apu_astro" / "assets"
    args = [
        str(ROOT / "packaging" / "gui_entry.py"),
        "--name", NAME, "--windowed", "--noconfirm", "--clean",
        "--paths", str(ROOT / "src"),
        "--add-data", f"{assets}{os.pathsep}apu_astro/assets",
        "--collect-submodules", "apu_astro",
        "--collect-submodules", "photutils",
        "--collect-all", "rawpy",
        "--collect-all", "onnxruntime",
        "--hidden-import", "lz4.block", "--hidden-import", "zstandard",
        "--copy-metadata", "photutils",
        # astropy／photutils 載入時用 importlib.metadata 查 scipy、numpy 的版本：沒包 metadata 的話疊圖頁一開就
        # PackageNotFoundError（macOS 第一次打包；APU Photons 自己打包也遇過，3f5428d）
        "--copy-metadata", "scipy", "--copy-metadata", "numpy",
        "--distpath", str(DIST), "--workpath", str(BUILD), "--specpath", str(BUILD),
    ]
    # macOS 的圖示用 PNG（PyInstaller 用 Pillow 轉成 .icns）
    icon = assets / ("icon_256.png" if MAC else "app.ico")
    if icon.is_file():
        args += ["--icon", str(icon)]
    if MAC:
        args += ["--osx-bundle-identifier", "io.github.apuhuang.apuastro"]
        for mod in ("cupy", "cupyx", "cupy_backends", "cuda_pathfinder", "nvidia", "fastrlock"):
            args += ["--exclude-module", mod]
    else:
        args += gpu_args()
    for mod in EXCLUDES + QT_EXCLUDES:
        args += ["--exclude-module", mod]
    PyInstaller.__main__.run(args)
    if MAC:
        app = DIST / f"{NAME}.app"
        info = app / "Contents" / "Info.plist"
        with info.open("rb") as f:
            plist = plistlib.load(f)
        plist.update(CFBundleName="APU Astro", CFBundleDisplayName="APU Astro",
                     CFBundleShortVersionString=__version__, CFBundleVersion=__version__)
        with info.open("wb") as f:
            plistlib.dump(plist, f)
        # 改了 Info.plist 要重新簽（ad-hoc）；Apple 晶片上沒有簽章的程式根本不能執行
        subprocess.run(["codesign", "--force", "--deep", "--sign", "-", str(app)], check=True)
        return app / "Contents" / "MacOS" / NAME
    prune_cuda(DIST / NAME)
    check_gpu_files(DIST / NAME)
    return DIST / NAME / f"{NAME}.exe"


def gpu_args() -> list[str]:
    """Windows 的 GPU：CuPy、CUDA runtime／NVRTC 的 DLL 和標頭檔。"""
    import nvidia

    args = ["--collect-all", "cupy", "--collect-all", "cupyx", "--collect-all", "cupy_backends",
            "--collect-all", "cuda_pathfinder", "--hidden-import", "graphlib", "--copy-metadata", "cupy-cuda12x"]
    base = Path(list(nvidia.__path__)[0])
    for lib in GPU_CUDA_LIBS:
        for dll in (base / lib).rglob("*"):
            if dll.suffix.lower() in (".dll", ".so") or ".so." in dll.name:
                rel = dll.parent.relative_to(base.parent)
                args += ["--add-binary", f"{dll}{os.pathsep}{rel.as_posix()}"]
        args += ["--copy-metadata", f"nvidia-{lib.replace('_', '-')}-cu12"]
    # CuPy 用 NVRTC 編譯 kernel 要 CUDA 標頭檔，且必須與 NVRTC 同版。沒包的話會用使用者自己裝的 CUDA Toolkit，
    # 比 NVRTC 舊就編譯失敗（2026-10-26：__nv_fp8_e8m0 incomplete type）。gui_entry.py 會把 CUDA_PATH 指過來
    args += ["--add-data", f"{base / 'cuda_runtime' / 'include'}{os.pathsep}nvidia/cuda_runtime/include"]
    return args


def prune_cuda(bundle: Path) -> None:
    removed = 0
    for dll in (bundle / "_internal").rglob("*.dll"):
        if dll.name.lower().startswith(UNUSED_CUDA):
            removed += dll.stat().st_size
            dll.unlink()
    print(f"移除用不到的 CUDA 函式庫 {removed / 2**20:.0f} MB")


def check_gpu_files(bundle: Path) -> None:
    """GPU 要用的檔案都包進去了。沒有顯示卡的主機打包時，少了這些冒煙測試也照樣會過
    （0.1.3 漏了 CUDA 標頭檔，到別人的電腦上才發現）。"""
    missing = [p for p in GPU_FILES if not any((bundle / "_internal").glob(p))]
    if missing:
        raise SystemExit("打包少了顯示卡要用的檔案：" + "、".join(missing))
    print(f"顯示卡要用的檔案都在（{len(GPU_FILES)} 項）")


def photons_tests(dest: Path) -> Path:
    """APU Photons 測試產生器所在的資料夾（裡面有 tests/，要放進 sys.path）。

    editable 安裝（README、macOS 打包）：套件就在 repo 的 src 底下，直接用 repo 的 tests/。
    照標籤安裝（tools/deps.py pin）：套件在 site-packages，沒有 tests/。從 pip 記的來源（direct_url.json）或
    預設位置（主 repo 旁邊的 ApuPhotonsUtility）找到 repo，用 git archive 把安裝的那個 commit 的 tests/ 解到 dest
    （repo 的工作目錄可能切在別的分支，不能直接用）。那個 commit 取不到就用 constraints.txt 的標籤：標籤重打過時
    舊 commit 只剩 reflog，git gc 之後就沒了（Photons v0.5.0 發生過，兩者只差 SPEC.md）。
    """
    import io
    import json
    import tarfile
    from importlib import metadata
    from urllib.parse import urlparse
    from urllib.request import url2pathname

    repo = Path(__import__("apu_photons").__file__).resolve().parents[2]
    if (repo / "tests" / "test_pipeline.py").is_file():
        return repo
    source = json.loads(metadata.distribution("apu-photons").read_text("direct_url.json") or "{}")
    tag = "v" + pinned_components()["apu-photons"]
    revs = list(dict.fromkeys(r for r in (source.get("vcs_info", {}).get("commit_id"), tag) if r))
    repos = []
    if source.get("url", "").startswith("file:"):
        repos.append(Path(url2pathname(urlparse(source["url"]).path)))
    common = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                            capture_output=True, text=True).stdout.strip()
    if common:  # 在 worktree 裡打包時 ROOT.parent 不是放三個 repo 的那層，從主 repo 的 .git 往上找
        repos.append(Path(common).parent.parent / "ApuPhotonsUtility")
    for repo in repos:
        for rev in revs:
            tar = subprocess.run(["git", "-C", str(repo), "archive", rev, "tests"], capture_output=True)
            if tar.returncode == 0:
                with tarfile.open(fileobj=io.BytesIO(tar.stdout)) as t:
                    t.extractall(dest, filter="data")
                print(f"冒煙測試用 APU Photons 的測試產生器：{repo} {rev[:12]}")
                return dest
    raise SystemExit("找不到 APU Photons 的測試產生器（冒煙測試的合成星場要用）：試過 "
                     + "、".join(str(r) for r in repos) + " 的 " + "、".join(r[:12] for r in revs)
                     + "。請用 editable 安裝 Photons，"
                     "或確認 Photons 的 repo 在主 repo 旁邊（tools/deps.py pin 裝的就是從那裡）")


def smoke_lights(tmp: Path):
    """合成星場的產生器：APU Photons 測試裡的（已知位移、熱像素），產生 10 張彩色 CFA。"""
    sys.path.insert(0, str(photons_tests(tmp / "photons")))
    from tests.test_drizzle import _dithered
    from tests.test_pipeline import _make

    return lambda folder: _make(folder, bayer="RGGB", with_cal=False, shifts=_dithered(10))[0]


def smoke_test(exe: Path, make_lights) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        light = make_lights(Path(tmp))
        out = Path(tmp) / "smoke.txt"
        cmd = [str(exe), "--smoke-test", str(light), str(out)] + ([] if MAC else ["--expect-gpu"])
        proc = subprocess.run(cmd, timeout=1800)
        text = out.read_text(encoding="utf-8") if out.exists() else "(沒有輸出)"
        if proc.returncode != 0 or not text.startswith("ok "):
            raise SystemExit(f"打包好的程式測試失敗（exit {proc.returncode}）：\n{text}")
        print(f"打包好的程式測試通過：{text.strip()}")


def archive() -> Path:
    if MAC:
        # ditto 保留 .app 裡的符號連結、執行權限和簽章（shutil 的 zip 會弄壞）
        path = DIST / f"{NAME}-{__version__}-macos-{platform.machine()}.zip"
        subprocess.run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", str(DIST / f"{NAME}.app"), str(path)],
                       check=True)
    else:
        zip_base = DIST / f"{NAME}-{__version__}-win64"
        path = Path(shutil.make_archive(str(zip_base), "zip", DIST, NAME))
    print(f"壓縮檔：{path}（{path.stat().st_size / 2**20:.0f} MB）")
    return path


def main() -> int:
    if sys.platform not in ("win32", "darwin"):
        raise SystemExit("整合版只打包 Windows 和 macOS 版")
    for stream in (sys.stdout, sys.stderr):  # 輸出導到檔案時預設是 Big5，中文訊息會變亂碼
        stream.reconfigure(encoding="utf-8")
    global DIST
    ap = argparse.ArgumentParser()
    ap.add_argument("--dist", type=Path, default=DIST)
    DIST = ap.parse_args().dist.resolve()
    check_versions()
    ensure_not_running(DIST / (f"{NAME}.app" if MAC else NAME))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        make_lights = smoke_lights(Path(tmp))  # 打包前先載入：找不到就不要打包
        exe = build()
        smoke_test(exe, make_lights)
    archive()
    shutil.rmtree(BUILD, ignore_errors=True)
    print(f"已刪除中間檔 {BUILD}（要執行的是 {exe}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
