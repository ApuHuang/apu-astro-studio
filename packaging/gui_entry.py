"""APU Astro 打包用的進入點（PyInstaller）。

multiprocessing.freeze_support() 一定要最先呼叫：挑片的量測、疊圖的校正與整合都會開子行程，
打包後子行程跑的也是這個 exe，少了它每個子行程都會再開一個視窗。

--smoke-test <light 資料夾> <結果檔> [--expect-gpu]：確認打包好的程式三個步驟都能真的跑
（build_exe.py 打包完會自動執行）：
1. 視窗：三個步驟的頁面都建得起來、換語言重建不出錯（offscreen，不開視窗）
2. 挑片：多行程量測合成星場
3. 疊圖：CPU 疊一次；這台有 NVIDIA GPU 時再用 GPU 疊一次
4. 後製：把疊好的 master 跑標準、阿噗流程，再跑一次全部步驟＋AI 去星，都存成 PNG
"""

import multiprocessing
import sys


def use_bundled_cuda_headers() -> None:
    """CuPy 編譯 kernel 用包進來、與 NVRTC 同版的 CUDA 標頭檔，不用使用者自己裝的 CUDA Toolkit（見 build_exe.py）。
    只影響這個程式與它開的子行程。"""
    import os

    cuda = os.path.join(getattr(sys, "_MEIPASS", ""), "nvidia", "cuda_runtime")
    if getattr(sys, "frozen", False) and os.path.isfile(os.path.join(cuda, "include", "cuda_fp8.h")):
        os.environ["CUDA_PATH"] = cuda
        os.environ.pop("CUDA_HOME", None)


def smoke_test(folder: str, out: str, expect_gpu: bool) -> int:
    import os
    import shutil
    import tempfile
    import traceback
    from pathlib import Path

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    # 設定一律寫到暫存資料夾（跟 tests/conftest.py 一樣）：打包時的冒煙測試不能動到這台電腦使用者的設定
    # （0.3.0 以前會把 settings.json 的頁面、後製資料夾改掉）
    settings_dir = Path(tempfile.mkdtemp(prefix="apu_astro_smoke_"))
    os.environ["APU_ASTRO_SETTINGS"] = str(settings_dir / "astro.json")
    os.environ["APU_PHOTONS_SETTINGS"] = str(settings_dir / "photons.json")
    os.environ["APU_PROCESSING_SETTINGS"] = str(settings_dir / "processing.json")
    result = Path(out)
    lines = []
    try:
        from astro_light_selector import settings as pick_settings
        pick_settings.config_dir = lambda: settings_dir / "pick"      # APU Pick 的設定沒有環境變數可以改
        import rawpy
        from PySide6.QtWidgets import QApplication

        assert rawpy.libraw_version
        app = QApplication.instance() or QApplication([])
        from apu_astro.i18n import set_language
        from apu_astro.theme import apply_theme
        from apu_astro.window import MainWindow

        apply_theme(app)
        win = MainWindow()
        for key in ("pick", "stack", "process"):
            win.step.set(key)
            app.processEvents()
        set_language("en")
        for page in win.pages.values():
            page.rebuild()
        set_language("zh")
        for page in win.pages.values():
            page.rebuild()
        lines.append("gui")

        from astro_light_selector.pipeline import collect_files, measure_files
        files, home = collect_files(Path(folder), None, False)
        frames = measure_files(files, 2, home_of=home)
        assert len(frames) == len(files) and all(f.error is None for f in frames), [f.error for f in frames]
        lines.append(f"pick={len(frames)}")
        # 清單右邊的資訊、直方圖、像場：文字用 Pick 的 detail 模組（打包後沒有 matplotlib，要靠空殼載入），像場實際量一張
        from astro_light_selector.field import analyze_frame
        from astro_light_selector.preview import make_preview

        from apu_astro.pages.pick_detail import pick_detail
        detail = pick_detail()
        assert detail.histogram_stats(make_preview(files[0])), "histogram_stats 沒有內容"
        assert detail.field_lines(analyze_frame(files[0])), "field_lines 沒有內容"
        lines.append("detail")

        from apu_photons import backend
        from apu_photons.engine import Settings, run
        has_gpu = backend.select("auto").gpu
        if not has_gpu and expect_gpu:
            assert backend.last_error and "ModuleNotFound" not in backend.last_error \
                and "ImportError" not in backend.last_error, f"CuPy 沒有打包好：{backend.last_error}"
            lines.append(f"gpu=none({backend.last_error})")
        master = None
        for mode in ["cpu"] + (["gpu"] if has_gpu else []):
            res = run([Path(folder)], result.parent / f"smoke_{mode}",
                      Settings(drizzle=0, workers=2, gpu=mode, crop_common=False), echo=None)
            master = res.output
            lines.append(f"{mode}:frames={res.qc['frames_integrated']}")

        # 後製工作室：標準流程（開新影像用的）、阿噗流程照原樣各跑一次；再把全部步驟打開、去星改用 AI 跑一次
        from apu_astro.studio import backend as studio_gpu
        from apu_astro.studio import chain as ch
        from apu_astro.studio import export, presets, xisf
        from apu_astro.studio.tools import ai
        fell: list[str] = []
        studio_gpu.on_fallback = fell.append     # 顯示卡不行時會改用 CPU 算完，不會出錯：這裡要自己看有沒有發生
        assert ai.available() and ai.available_starless(), "AI 模型沒有打包進去"
        src = ch.open_source([master])
        runs = {name: presets.template(name, src.color, src.narrowband) for name in (presets.STANDARD, presets.APU)}
        runs["all_ai"] = ch.default_steps(src.color, src.narrowband)
        for s in runs["all_ai"]:
            s.enabled = True
            if s.kind == "star_split":
                s.params["ai"] = True
        for name, steps in runs.items():
            c = ch.Chain()
            c.set_source(src)
            c.steps = steps
            r = c.evaluate(len(steps) - 1, "full")
            assert not any("AI" in str(w) for w in r.state.warnings), r.state.warnings
            export.save(ch.display_of(r.state), result.parent / f"smoke_{name}.png", export.ExportOptions(long_side=512))
            lines.append(f"studio:{name}")
        if has_gpu:
            assert studio_gpu.gpu() is not None and not fell, f"後製沒有用到顯示卡，改用 CPU 算的：{fell}"
        elif fell:
            lines.append(f"cpu({','.join(sorted(set(fell)))})")
        assert xisf.SIGNATURE == b"XISF0100"
        import lz4.block  # noqa: F401  壓縮過的 XISF 要用
        import zstandard  # noqa: F401
        result.write_text("ok " + "; ".join(lines) + "\n", encoding="utf-8")
        return 0
    except Exception:  # noqa: BLE001
        result.write_text("; ".join(lines) + "\n" + traceback.format_exc(), encoding="utf-8")
        return 1
    finally:
        shutil.rmtree(settings_dir, ignore_errors=True)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    use_bundled_cuda_headers()
    if len(sys.argv) >= 4 and sys.argv[1] == "--smoke-test":
        sys.exit(smoke_test(sys.argv[2], sys.argv[3], "--expect-gpu" in sys.argv[4:]))
    from apu_astro.app import main

    sys.exit(main())
