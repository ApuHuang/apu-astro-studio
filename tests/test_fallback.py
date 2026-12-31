"""顯示卡算到一半不行（記憶體被別的程式占滿、驅動重啟）：改用 CPU 接著算、說一聲，不會整個失敗。
計算出錯時說得出是哪一步，詳細內容按了才顯示。"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest
from conftest import pump
from PySide6.QtWidgets import QMessageBox, QPlainTextEdit

from apu_astro.studio import backend, psf
from apu_astro.studio.tools import Cancelled, ai
from apu_astro.ui import widgets


class NoMemory(MemoryError):
    __module__ = "cupy.cuda.memory"


class DriverReset(RuntimeError):
    __module__ = "cupy_backends.cuda.api.runtime"


@pytest.fixture
def told(monkeypatch):
    out = []
    monkeypatch.setattr(backend, "on_fallback", out.append)
    return out


@pytest.fixture
def broken_gpu(monkeypatch):
    """一張碰到就出錯的顯示卡：broken_gpu.error 是要丟的例外，broken_gpu.tries 是試了幾次。"""
    class Card:
        error, tries = NoMemory("Out of memory allocating 80,000,000 bytes"), 0

        def __getattr__(self, name):
            self.tries += 1
            raise self.error

    card = Card()
    monkeypatch.setattr(backend, "enabled", True)
    monkeypatch.setattr(backend, "_checked", True)
    monkeypatch.setattr(backend, "_cupy", card)
    monkeypatch.setattr(backend, "free", lambda: None)
    for name in ("cupyx", "cupyx.scipy", "cupyx.scipy.ndimage"):           # 沒裝 CuPy 的電腦（GitHub 的主機）也測得到
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    return card


def _cpu(monkeypatch, fn):
    with monkeypatch.context() as m:
        m.setattr(backend, "enabled", False)
        return fn()


def _jobs():
    rng = np.random.default_rng(0)
    big = rng.uniform(0.1, 1, (1010, 1000)).astype(np.float32)
    small = big[:128, :160]
    k = np.outer(*[np.exp(-0.5 * (np.arange(-4, 5) / 1.4) ** 2)] * 2)
    hole = np.zeros(small.shape, bool)
    hole[40:60, 50:80] = True
    shift = np.full(small.shape, 0.4, np.float32)
    return {"gaussian": lambda: backend.gaussian(big, 2.0),
            "rl": lambda: backend.richardson_lucy(small, 1.3, 3),
            "rl_kernel": lambda: backend.richardson_lucy_kernel(small, k / k.sum(), 3, ~hole),
            "fill": lambda: backend.harmonic_fill(small[None], hole),
            "warp": lambda: psf._warp(small, shift, shift),
            "median": lambda: ai._median5(big)}


@pytest.mark.parametrize("name", list(_jobs()))
def test_out_of_gpu_memory_continues_on_the_cpu(monkeypatch, broken_gpu, told, name):
    job = _jobs()[name]
    got = job()
    np.testing.assert_array_equal(got, _cpu(monkeypatch, job))
    assert told == ["memory"] and broken_gpu.tries == 2                    # 先清掉自己留著的再試一次
    assert backend.gpu() is broken_gpu                                     # 下一次還是先試顯示卡


def test_broken_driver_stops_using_the_gpu(monkeypatch, broken_gpu, told):
    broken_gpu.error = DriverReset("cudaErrorLaunchTimeout")
    job = _jobs()["rl"]
    np.testing.assert_array_equal(job(), _cpu(monkeypatch, job))
    assert told == ["error"] and backend.gpu() is None
    job()
    assert told == ["error"] and broken_gpu.tries == 1                     # 之後直接用 CPU，不再試、不再說


def test_cancel_and_real_errors_are_not_swallowed(broken_gpu, told):
    for exc in (Cancelled(), ValueError("算錯了")):
        broken_gpu.error = exc
        with pytest.raises(type(exc)):
            _jobs()["rl"]()
    assert told == []


@pytest.mark.skipif(backend.gpu() is None, reason="沒有 NVIDIA 顯示卡")
def test_real_card_out_of_memory(monkeypatch, told):
    pool = backend.gpu().get_default_memory_pool()
    job = _jobs()["rl"]
    want = _cpu(monkeypatch, job)
    pool.free_all_blocks()
    pool.set_limit(size=100_000)                                           # 一張 128×160 要 82 kB，放不下兩張
    try:
        got = job()
    finally:
        pool.set_limit(size=0)
    np.testing.assert_array_equal(got, want)
    assert told == ["memory"]
    assert backend.gpu() is not None and np.allclose(job(), want, atol=1e-4) and told == ["memory"]


# ---------------------------------------------------------------------- AI 模型（DirectML）


class Model:
    """假的模型：輸出＝輸入 × 2；顯示卡上的前 fails 次會失敗。"""
    fails, log = 0, []

    def __init__(self, path, cpu=False, providers=None):
        self.cpu, self.providers = cpu, providers or ([] if cpu else [ai.DML]) + ["CPUExecutionProvider"]
        Model.log.append("open cpu" if cpu else "open gpu")

    def get_providers(self):
        return self.providers

    def run(self, _outputs, feeds):
        Model.log.append("cpu" if self.cpu else "gpu")
        if not self.cpu and Model.fails > 0:
            Model.fails -= 1
            raise RuntimeError("8007000E Not enough memory resources are available to complete this operation.")
        return [feeds["x"] * 2]


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(ai, "_nets", {})
    monkeypatch.setattr(ai, "_open", Model)
    monkeypatch.setattr(Model, "fails", 0)
    monkeypatch.setattr(Model, "log", [])
    return Model


def test_ai_reloads_once_then_uses_the_cpu(model, told):
    x = np.random.default_rng(0).normal(size=(700, 1300)).astype(np.float32)       # 兩列三欄的分塊
    model.fails = 1
    np.testing.assert_array_equal(ai.denoise_plane(x), x * 2)
    assert model.log[:4] == ["open gpu", "gpu", "open gpu", "gpu"] and "cpu" not in model.log and told == []
    model.fails = 99
    model.log.clear()
    np.testing.assert_array_equal(ai.denoise_plane(x), x * 2)
    assert told == ["ai"]
    assert model.log.count("gpu") == 2 and model.log.count("cpu") == 6             # 剩下的塊不再每塊試一次
    model.fails = 0
    model.log.clear()
    ai.denoise_plane(x)                                                            # 下一次再從顯示卡試起
    assert "cpu" not in model.log and model.log.count("gpu") == 6


def test_ai_error_on_the_cpu_is_reported(model, told, monkeypatch):
    """沒有顯示卡的電腦（載入時就在 CPU 上）：模型真的出錯要說出來，不要又跑一次。"""
    monkeypatch.setattr(ai, "_open", lambda path, cpu=False: Model(path, cpu, ["CPUExecutionProvider"]))
    model.fails = 1
    with pytest.raises(RuntimeError):
        ai.denoise_plane(np.zeros((32, 32), np.float32))
    assert told == []


# ---------------------------------------------------------------------- 畫面


def test_error_dialog_hides_the_details(app, monkeypatch):
    seen = {}

    def look(box):
        view = box.findChild(QPlainTextEdit)
        more = next(b for b in box.buttons() if b.text() in ("顯示詳細", "Show details"))
        seen["hidden"] = view.isHidden()
        more.click()
        seen["shown"], seen["open"], seen["text"] = not view.isHidden(), box.isVisible() or True, view.toPlainText()
        seen["label"] = more.text()
        seen["result"] = box.result()
        return 0

    monkeypatch.setattr(QMessageBox, "exec", look)
    widgets.error(None, "這一步出錯", details="Traceback…\nRuntimeError: x")
    assert seen["hidden"] and seen["shown"] and "RuntimeError: x" in seen["text"]
    assert seen["label"] in ("收起詳細", "Hide details")
    monkeypatch.setattr(QMessageBox, "exec", lambda box: seen.update(plain=box.findChild(QPlainTextEdit)))
    widgets.error(None, "沒有詳細內容")
    assert seen["plain"] is None


def test_page_names_the_step_that_failed(app, window, tmp_path, monkeypatch):
    from test_eyedropper import _open

    from apu_astro.pages import studio
    from apu_astro.studio import chain as ch
    from apu_astro.studio import tools

    shown = []
    monkeypatch.setattr(studio, "error", lambda _w, text, title="", details="": shown.append((text, details)))
    page = _open(app, window, tmp_path / "m.xisf", np.full((3, 200, 260), 0.1, np.float32))
    pump(app, 30, lambda: page._job is None)
    monkeypatch.setattr(tools.get("sharpen"), "apply", lambda *a: 1 / 0)
    page.chain.steps = [ch.new_step("sharpen")]
    page._structure_changed()
    pump(app, 30, lambda: bool(shown))
    text, details = shown[0]
    assert "銳化" in text or "Sharpen" in text
    assert "Traceback" not in text and "ZeroDivisionError" in details
    page.image.set_note(None)
    backend.fell_back("ai")
    pump(app, 5, lambda: "ai" in page._gpu_told)
    first = page._gpu_told["ai"]
    backend.fell_back("ai")
    pump(app, 0.3, lambda: False)
    assert page._gpu_told["ai"] == first                                           # 一分鐘內不重複說


def test_gradient_says_when_there_is_no_sky_to_sample():
    from pathlib import Path

    from apu_astro.studio import chain as ch
    from apu_astro.studio.tools import gradient

    img = np.random.default_rng(0).normal(0.1, 0.002, (3, 240, 320)).astype(np.float32)
    c = ch.Chain()
    c.set_source(ch.Source([Path("a.fits")], image=img))
    c.steps = [ch.new_step("gradient", exclude=[[160, 120, 400, True]])]           # 整張都塗掉
    for _ in range(2):                                                             # 第二次用存起來的統計，一樣要說
        r = c.evaluate(0, "quick")
        assert r.state.warnings == [gradient.TOO_FEW]
        np.testing.assert_array_equal(r.state.layers["main"], img)
        c._cache.clear()
        c._layer_cache.clear()
    c.steps[0].params["exclude"] = []
    assert c.evaluate(0, "quick").state.warnings == []
