"""後製工作室：XISF 讀檔、步驟鏈的快取（只重算改到的之後）、去星分支、各工具、出圖、介面的基本操作。"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np
import pytest
from conftest import pump

from apu_astro.studio import chain as ch
from apu_astro.studio import export, masks, ops, xisf
from apu_astro.studio.tools import NO_STARS_LAYER, Ctx, get


def _star_field(h=240, w=320, color=True, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    sky = 0.01 + 0.004 * (xx / w) + 0.002 * (yy / h)            # 光害梯度
    neb = 0.006 * np.exp(-(((xx - w * 0.5) / (w * 0.2)) ** 2 + ((yy - h * 0.5) / (h * 0.25)) ** 2))
    img = sky + neb
    for _ in range(60):
        cy, cx, f = rng.uniform(5, h - 5), rng.uniform(5, w - 5), rng.uniform(0.02, 0.4)
        img = img + f * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 1.3 ** 2))
    img = img + rng.normal(0, 0.0008, img.shape)
    if color:
        return np.stack([img * 1.05, img * 1.25, img * 0.9]).astype(np.float32)
    return img[None].astype(np.float32)


def _write_xisf(path: Path, data: np.ndarray, compress: bool = False, note: str = "") -> None:
    """測試用的最小 XISF（Planar、Float32、可選 zlib＋shuffle；note 寫進標頭裡影像前面的屬性）。"""
    c, h, w = data.shape
    raw = np.ascontiguousarray(data, "<f4").tobytes()
    comp_attr = ""
    if compress:
        n = len(raw) // 4
        shuffled = np.frombuffer(raw, np.uint8).reshape(n, 4).T.tobytes()
        payload = zlib.compress(shuffled)
        comp_attr = f' compression="zlib+sh:{len(raw)}:4"'
    else:
        payload = raw
    def header(pos: int) -> bytes:
        xml = (f'<?xml version="1.0" encoding="UTF-8"?><xisf version="1.0" xmlns="http://www.pixinsight.com/xisf">'
               f'<Metadata><Property id="XISF:Note" type="String">{note}</Property></Metadata>'
               f'<Image geometry="{w}:{h}:{c}" sampleFormat="Float32" bounds="0:1" '
               f'colorSpace="{"RGB" if c == 3 else "Gray"}" location="attachment:{pos}:{len(payload)}"{comp_attr}>'
               f'<FITSKeyword name="FILTER" value="\'Ha\'" comment="filter"/>'
               f'<FITSKeyword name="FOCALLEN" value="430.5" comment=""/></Image></xisf>').encode()
        return xml
    pos = 4096
    xml = header(pos)
    blob = b"XISF0100" + struct.pack("<II", len(xml), 0) + xml
    blob += b"\0" * (pos - len(blob))
    path.write_bytes(blob + payload)


@pytest.mark.parametrize("compress", [False, True])
def test_xisf_roundtrip(tmp_path, compress):
    data = _star_field(40, 60)
    p = tmp_path / "x.xisf"
    _write_xisf(p, data, compress)
    img = xisf.read(p)
    assert img.data.shape == (3, 40, 60)
    np.testing.assert_allclose(img.data, data, atol=1e-7)
    h = img.header()
    assert h["FILTER"] == "Ha" and abs(h["FOCALLEN"] - 430.5) < 1e-6


def test_xisf_header_with_control_characters(tmp_path):
    """PixInsight 把中文資料夾寫進標頭時每個字只留低位元組：「一」→ 0x00、「頂」→ 0x02，照樣要開得起來。"""
    data = _star_field(40, 60)
    note = "".join(chr(ord(c) & 0xFF) if ord(c) > 0xFF else c for c in "D:/屋頂派/獵戶一.xisf")
    assert "\x00" in note and "\x02" in note
    p = tmp_path / "x.xisf"
    _write_xisf(p, data, note=note)
    img = xisf.read(p)
    np.testing.assert_allclose(img.data, data, atol=1e-7)
    assert img.header()["FILTER"] == "Ha"
    # Mac 複製到外接硬碟時留下的附屬檔：說清楚該開哪一個
    p = tmp_path / "._x.xisf"
    p.write_bytes(b"\x00\x05\x16\x07" + bytes(200))
    with pytest.raises(xisf.XISFError, match=r"附屬檔.*請開 x\.xisf"):
        xisf.read(p)


def _chain(color=True) -> ch.Chain:
    src = ch.Source([Path("synthetic.fits")], image=_star_field(color=color))
    c = ch.Chain()
    c.set_source(src)
    c.steps = ch.default_steps(color)
    return c


def test_default_workflow_runs():
    c = _chain()
    kinds = [s.kind for s in c.steps]
    # 10/18 的流程：去星 → 分開拉伸 → 合成星點，全部打開
    assert kinds.index("star_split") < kinds.index("stretch") < kinds.index("star_merge") == len(kinds) - 1
    assert all(s.enabled for s in c.steps)
    r = c.evaluate(len(c.steps) - 1, "full")
    assert list(r.state.layers) == ["main"] and r.state.phase["main"] == "nonlinear"
    out = r.state.layers["main"]
    assert out.shape == (3, 240, 320) and np.isfinite(out).all() and 0 <= out.min() and out.max() <= 1


def test_star_split_recombines():
    # 去星不在預設流程裡，但舊專案檔可能有：無星圖＋星點層 ≈ 原圖（星點範圍外完全一樣）
    c = _chain()
    c.steps = [ch.new_step("geometry", auto_edges=True), ch.new_step("star_split")]
    mid = c.evaluate(1, "full").state
    assert set(mid.layers) == {"starless", "stars"}
    before = c.evaluate(0, "full").state.layers["main"]
    recon = mid.layers["starless"] + mid.layers["stars"]
    assert float(np.median(np.abs(recon - before))) < 2e-3


@pytest.mark.parametrize("make", [ch.standard_steps, ch.apu_steps, ch.default_steps])
def test_star_removal_off_is_not_stretched_twice(make):
    """關掉去星：指定作用在星點層的步驟沒有作用（0.6.0 以前會做在整張上，整張拉伸兩次、嚴重過曝）。"""
    def run(also_stars_off: bool):
        c = _chain()
        c.steps = make(True)
        next(s for s in c.steps if s.kind == "star_split").enabled = False
        stars = [i for i, s in enumerate(c.steps) if s.layer == "stars"]
        for i in stars:
            c.steps[i].enabled = not also_stars_off
        out = c.evaluate(len(c.steps) - 1, "full").state.layers["main"]
        return out, [[str(w) for w in c.cached(i, "full").state.warnings] for i in stars]

    got, said = run(False)
    want, quiet = run(True)
    np.testing.assert_array_equal(got, want)
    assert float(np.median(got)) < 0.4
    assert said and all(w == [str(NO_STARS_LAYER)] for w in said) and not any(quiet)


def test_cache_recomputes_only_after_changed_step(monkeypatch):
    c = _chain(color=False)
    for s in c.steps:                    # 拉伸以後的步驟預設關著
        s.enabled = True
    c.evaluate(len(c.steps) - 1, "quick")
    calls = []
    for kind in ("gradient", "deconv", "sharpen"):
        tool = get(kind)
        orig = tool.apply

        def spy(img, params, ctx, linear, orig=orig, kind=kind):
            calls.append(kind)
            return orig(img, params, ctx, linear)
        monkeypatch.setattr(tool, "apply", spy)
    sharpen = next(s for s in c.steps if s.kind == "sharpen")
    sharpen.params["detail"] = 1.2
    c.evaluate(len(c.steps) - 1, "quick")
    assert calls == ["sharpen"]          # 前面的去光梯度、反摺積都沿用快取
    calls.clear()
    c.steps[0].params["view"] = "model"  # 只影響畫面的參數：不用重算
    c.evaluate(len(c.steps) - 1, "quick")
    assert calls == []


def test_ghs_is_monotonic_and_normalized():
    x = np.linspace(0, 1, 2001, dtype=np.float32)
    for b in (-1.0, -0.5, 0.0, 1.0, 4.0):
        y = ops.ghs(x, 6.0, b, 0.05, 0.01, 0.9)
        assert abs(float(y[0])) < 1e-6 and abs(float(y[-1]) - 1) < 1e-6
        assert np.all(np.diff(y) >= -1e-6)


def test_gradient_removes_slope_and_keeps_level():
    img = _star_field(color=False)
    tool = get("gradient")
    out = tool.apply(img, tool.defaults(), Ctx(1.0), True)
    cols = np.arange(320)

    def slope(a):  # 上方天空每一欄的中位數，對欄位做直線擬合；星雲左右對稱，不影響斜率
        return np.polyfit(cols, np.median(a[0, 5:50], axis=0), 1)[0]
    assert abs(slope(out)) < 0.2 * abs(slope(img))
    assert abs(float(np.median(out)) - float(np.median(img))) < 2e-3


def test_masks_and_color_tools():
    img = _star_field()
    disp = ops.auto_display(img)
    m = masks.build({**masks.default_mask(), "mode": "bright", "lo": 0.5, "feather": 0}, disp, False, 1.0)
    assert m.shape == (240, 320) and m.max() > 0.9 and m.min() < 0.1
    strokes = [[50, 50, 10, True], [52, 52, 4, False]]
    r = masks.rasterize(strokes, (100, 100), 1.0)
    assert r[50, 45] == 1 and r[52, 52] == 0
    grade = get("color_grade")
    p = {**grade.defaults(), "sel_on": True, "sel_hue": 30, "sel_shift": 40, "mid_a": 0.5, "mid_h": 250}
    out = grade.apply(disp, p, Ctx(1.0), False)
    assert out.shape == disp.shape and np.isfinite(out).all()
    assert not np.allclose(out, disp)


def test_export_png_tiff_resize_watermark(tmp_path):
    disp = ops.auto_display(_star_field())
    o = export.ExportOptions(long_side=160, watermark="APU", sharpen=0.3)
    export.save(disp, tmp_path / "a.png", o)
    export.save(disp, tmp_path / "a.tif", export.ExportOptions())
    from PIL import Image
    with Image.open(tmp_path / "a.png") as im:
        assert max(im.size) == 160
    import tifffile
    t = tifffile.imread(tmp_path / "a.tif")
    assert t.dtype == np.uint16 and t.shape == (240, 320, 3)


def test_project_roundtrip(tmp_path):
    c = _chain()
    c.steps[0].params["exclude"] = [[10, 10, 5, True]]
    c.steps[2].mask = {**masks.default_mask(), "mode": "dark"}
    path = tmp_path / "p.apuastro"
    ch.save_project(c, path)
    src, steps, _meta = ch.load_project(path)
    assert [s.kind for s in steps] == [s.kind for s in c.steps]
    assert steps[0].params["exclude"] == [[10, 10, 5, True]] and steps[2].mask["mode"] == "dark"
    assert src["paths"] == ["synthetic.fits"]


def test_studio_page_opens_and_edits(app, window, tmp_path):
    p = tmp_path / "m.xisf"
    _write_xisf(p, _star_field())
    window.step.set("process")
    page = window.page("process")
    page.open_paths([p])
    pump(app, 30, lambda: page.chain.source is not None and not page.loading)
    page._preset_action("choose:apu")            # 完整清單（阿噗流程）：一步一步選
    last = len(page.chain.steps) - 1
    pump(app, 60, lambda: page.chain.cached(last, "quick") is not None and page._job is None)
    assert page.image.has_image
    page.steps_panel.select(0)                   # 去光梯度
    pump(app, 0.3)
    assert page.selected == 0
    page._set_tool("brush_exclude")
    page._stroke(100, 100, 30, True)
    page._stroke_done()
    assert page.chain.steps[0].params["exclude"] == [[100.0, 100.0, 30.0, True]]
    pump(app, 30, lambda: page.chain.cached(0, "quick") is not None and page._job is None)
    page.add_step("curves")
    assert page.chain.steps[1].kind == "curves"
    page.delete_step()
    assert all(s.kind != "curves" for s in page.chain.steps)
    page._set_tool(None)
    page.view_mode.set("compare")
    pump(app, 0.3)
    page.view_mode.set("result")
    # 預覽區：框一塊 → 只算那一塊，疊在畫面上；再按一次回到整張
    page.select(len(page.chain.steps) - 1)
    pump(app, 30, lambda: page.chain.cached(page.selected, "quick") is not None and page._job is None)
    page._toggle_region()
    assert page._tool_mode == "region" and page.region_btn.isChecked()
    page.image.set_crop_box((60.0, 50.0, 200.0, 150.0))
    assert page.chain.region is not None and page._tool_mode is None
    pump(app, 60, lambda: page.image.inset is not None and page._job is None)
    assert page.image.inset.shape[1:] == (100, 140) and page.image.inset_pos == (60.0, 50.0)
    page._toggle_region()
    assert page.chain.region is None and page.image.inset is None and not page.region_btn.isChecked()
    page.close_page()          # 取消並等背景工作（AI 推論）結束，不留到下一項測試
    assert page.wait_idle(0)


def test_perf_log_sits_next_to_settings(tmp_path, monkeypatch):
    """速度紀錄跟著設定檔走：測試、打包的冒煙測試把設定指到暫存資料夾時，不會寫進使用者的 perf.jsonl。"""
    from apu_astro import perflog
    monkeypatch.setenv("APU_ASTRO_SETTINGS", str(tmp_path / "settings.json"))
    perflog.record({"res": "quick"})
    assert perflog.path() == tmp_path / "perf.jsonl"
    assert (tmp_path / "perf.jsonl").read_text(encoding="utf-8").count("\n") == 1


def test_region_matches_full_resolution_crop():
    """預覽區（只算一塊）跟整張算的同一塊一樣；裁切、旋轉、翻轉之後位置也對得上。"""
    src = ch.Source([Path("synthetic.fits")], image=_star_field(color=True))
    c = ch.Chain()
    c.set_source(src)
    c.steps = [ch.new_step("geometry", box=[20, 10, 300, 230], turns=1, flip_h=True), ch.new_step("gradient"),
               ch.new_step("color_cal"), ch.new_step("stretch"), ch.new_step("color_grade", saturation=1.3)]
    last = len(c.steps) - 1
    full = c.evaluate(last, "full")
    c.evaluate(last, "quick")
    # 在最後一步的畫面上框一塊 → 換回來源座標 → 再換回來要一樣
    box = (40.0, 30.0, 160.0, 150.0)
    src_box = c.map_to_source(box, last)
    back = c.map_from_source(src_box, last)
    assert np.allclose(back, box)
    c.set_region(src_box)
    r = c.evaluate(last, c.region_res())
    disp, (x0, y0) = c.region_display(r)
    ref = ch.display_of(full.state)[:, y0:y0 + disp.shape[1], x0:x0 + disp.shape[2]]
    assert (x0, y0) == (30, 40) and disp.shape == ref.shape == (3, 120, 120)
    assert float(np.abs(disp - ref).max()) < 2e-3


def test_region_cropped_away_raises():
    from apu_astro.studio.tools import RegionOutside
    src = ch.Source([Path("synthetic.fits")], image=_star_field(color=False))
    c = ch.Chain()
    c.set_source(src)
    c.steps = [ch.new_step("geometry", box=[0, 0, 100, 100])]
    c.evaluate(0, "quick")
    c.set_region((150, 200, 220, 300))
    with pytest.raises(RegionOutside):
        c.evaluate(0, c.region_res())


@pytest.mark.parametrize("scale", [1.0, 3.0, 2.6])
def test_gradient_any_cell_size(scale):
    """取樣格不是內部小格整數倍時不能出錯（M31 4920×3276 縮小 3 倍 → 取樣格 21 px 曾經當掉）。"""
    from apu_astro.studio.tools import Ctx, get
    img = _star_field(1092, 1640)
    out = get("gradient").apply(img, get("gradient").defaults(), Ctx(scale), True)
    assert out.shape == img.shape and np.isfinite(out).all()


@pytest.mark.skipif(not __import__("apu_astro.studio.tools.ai", fromlist=["ai"]).available(), reason="沒有 AI 模型")
def test_ai_denoise_no_seams_no_lowfreq_and_keeps_bright():
    """AI 降噪的人造瑕疵：錯開分塊位置結果一樣（沒有接縫）、修正量沒有大範圍的成分、亮的地方幾乎不動。"""
    from scipy import ndimage

    from apu_astro.studio.tools import ai
    img = _star_field(900, 1400, color=False)[0]
    sky, sig = ai.sky_sigma(img)
    x = (img - sky) / sig
    a = ai.denoise_plane(x)
    b = ai.denoise_plane(x[200:, 200:])
    assert float(np.abs(b - a[200:, 200:])[160:-160, 160:-160].max()) < 1e-3
    _fixed, (out,), _n = ai.denoise_planes([x])
    fix = out - _fixed[0]
    assert float(np.abs(ndimage.gaussian_filter(fix, 16)).max()) < 0.15
    assert float(np.std(fix[x < 2])) > 0.3                        # 天空真的有降噪
    bright = x > 200
    assert float(np.abs(fix[bright]).max()) < 0.05 * float(x[bright].min())


def test_ai_coarse_pass_removes_mottle_keeps_dark_lane():
    """縮小一半那層：去掉斑駁（4～8 px 的低頻噪聲），但暗帶（中尺度的結構）不能被填亮（NGC2244 曾經從 −0.8σ 變 −0.5σ）。"""
    from scipy import ndimage

    from apu_astro.studio.tools import ai
    rng = np.random.default_rng(5)
    h, w = 768, 768
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    truth = 2.0 + 1.5 * np.exp(-((yy - 300) ** 2 + (xx - 400) ** 2) / (2 * 150.0 ** 2))
    lane = np.abs(xx - 0.4 * yy - 300) < 6                       # 斜的暗帶，寬 12 px
    truth = truth - 1.2 * ndimage.gaussian_filter(lane.astype(np.float32), 2.0)
    white = rng.standard_normal((h, w)).astype(np.float32)
    mottle = ndimage.gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), 3.0)
    mottle *= 0.35 / mottle.std()
    x = (truth + white + mottle).astype(np.float32)
    sky, sig = ai.sky_sigma(x)
    xs = [(x - sky) / sig]
    base = ai.denoise_planes(xs)[1][0] * sig + sky
    coarse = ai.denoise_planes(xs, coarse=ai.COARSE)[1][0] * sig + sky
    flat = ~ndimage.binary_dilation(lane, iterations=30)
    m_base = float(np.std(ndimage.gaussian_filter(base - truth, 4)[flat]))
    m_coarse = float(np.std(ndimage.gaussian_filter(coarse - truth, 4)[flat]))
    assert m_coarse < 0.9 * m_base                                 # 斑駁有減少
    core = ndimage.binary_erosion(lane, iterations=3)
    lane_base = float(ndimage.gaussian_filter(base, 3)[core].mean())
    lane_coarse = float(ndimage.gaussian_filter(coarse, 3)[core].mean())
    assert abs(lane_coarse - lane_base) < 0.1                      # 暗帶的深淺不變


def test_denoise_does_not_change_stretch_strength():
    """降噪（線性階段）不改變自動拉伸的深淺：有沒有降噪，拉伸後的天空與亮處差不多。"""
    src = ch.Source([Path("synthetic.fits")], image=_star_field(color=True))
    medians = []
    for steps in ([ch.new_step("stretch")], [ch.new_step("denoise", amount=0.8), ch.new_step("stretch")]):
        c = ch.Chain()
        c.set_source(src)
        c.steps = steps
        out = c.evaluate(len(steps) - 1, "full").state.layers["main"]
        medians.append((float(np.median(out)), float(np.quantile(out, 0.99))))
    assert abs(medians[0][0] - medians[1][0]) < 0.03 and abs(medians[0][1] - medians[1][1]) < 0.05


def test_denoise_keeps_measured_per_scale_noise(monkeypatch):
    """降噪固定用「每個尺度直接量、逐係數收縮」：Processing 0.2.2 起的預設（從 2 px 推算）接在 AI 降噪後面會留色斑。"""
    from apu_astro.studio.tools import noise
    seen = []
    real = noise.papi.reduce_noise
    monkeypatch.setattr(noise.papi, "reduce_noise", lambda img, s, cancel: seen.append(s) or real(img, s, cancel))
    get("denoise").apply(_star_field(), {"amount": 0.5}, Ctx(1.0), True)
    s = seen[0]
    assert getattr(s, "scale_noise", "measured") == "measured" and getattr(s, "shrink", "coefficient") == "coefficient"


def _elliptical_field(h=600, w=800, cov=((4.0, 1.2), (1.2, 2.6)), shift_r=(0.0, 0.0), sat_level=None, seed=1,
                      noise=0.0015):
    """合成星場：橢圓高斯星點（共變異數 cov，x/y 順序）；紅色版可以整體位移；可以把亮星截平成飽和。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    inv = np.linalg.inv(np.array(cov))
    planes = np.full((3, h, w), 0.02)
    for _ in range(120):
        cy, cx, f = rng.uniform(20, h - 20), rng.uniform(20, w - 20), rng.uniform(0.05, 0.6)
        for c in range(3):
            dy, dx = yy - cy - (shift_r[0] if c == 0 else 0), xx - cx - (shift_r[1] if c == 0 else 0)
            q = inv[0, 0] * dx * dx + 2 * inv[0, 1] * dx * dy + inv[1, 1] * dy * dy
            planes[c] += f * np.exp(-0.5 * q)
    planes += rng.normal(0, noise, planes.shape)
    if sat_level is not None:
        planes = np.minimum(planes, sat_level)
    return planes.astype(np.float32)


def test_psf_measure_and_saturation():
    from apu_astro.studio import psf
    img = _elliptical_field()
    grid = psf.measure_grid(img.mean(axis=0), 2)
    c = grid.overall
    ev, vec = np.linalg.eigh(np.array([[4.0, 1.2], [1.2, 2.6]]))
    true_e = 1 - np.sqrt(ev[0] / ev[1])
    true_angle = np.degrees(np.arctan2(vec[1, 1], vec[0, 1])) % 180
    assert abs(c.ellipticity - true_e) < 0.05 and abs(c.angle - true_angle) < 8
    sat = _elliptical_field(sat_level=0.3)              # 截平在 0.3（不是整張最大值以外的任何值）
    m = psf.saturation_mask(sat)
    assert m.any() and m.mean() < 0.05


def test_psf_moments_reject_hot_pixel():
    """光全在一個像素或一列上（熱點、壞行）：不是星，回傳 None；以前矩陣不能反轉、整個開檔失敗（M42 6 張的疊圖）。"""
    from apu_astro.studio import psf
    cut = np.zeros((13, 13))
    cut[6, 6] = 1.0
    assert psf._moments(cut, 1.0) is None
    cut[6, :] = 1.0
    assert psf._moments(cut, 1.0) is None


def test_channel_alignment_fixes_offset():
    from apu_astro.studio import psf
    img = _elliptical_field(cov=((2.5, 0.0), (0.0, 2.5)), shift_r=(0.4, 0.6))
    co = psf.channel_offsets(img)
    assert abs(co[0][0][0] - 0.4) < 0.08 and abs(co[0][1][0] - 0.6) < 0.08
    al, info = psf.align_channels(img)
    co2 = psf.channel_offsets(al)
    assert abs(co2[0][0][0]) < 0.05 and abs(co2[0][1][0]) < 0.05 and info[0] > 0.5


def test_deconvolution_makes_stars_round_without_donuts():
    from apu_astro.studio import psf
    # 噪聲大一點：星心最多 150 倍噪聲，在 GUARD_SNR（300）以下才會變圓；更亮的星不做（會振鈴，見下一個測試）
    img = _elliptical_field(sat_level=0.45, noise=0.003)
    src = ch.Source([Path("synthetic.fits")], image=img)
    c = ch.Chain()
    c.set_source(src)
    c.steps = [ch.new_step("deconv")]
    out = c.evaluate(0, "full").state.layers["main"]
    before = psf.measure_grid(img.mean(axis=0), 1).overall
    after = psf.measure_grid(out.mean(axis=0), 1).overall
    assert after.ellipticity < before.ellipticity * 0.6
    # 飽和的平頂星核：反摺積後不能比周圍暗（甜甜圈）
    m = psf.saturation_mask(img)
    lab, n = ndimage_label(m)
    for i in range(1, n + 1):
        core = lab == i
        assert float(out.mean(axis=0)[core].min()) >= 0.95 * float(img.mean(axis=0)[core].min())


def test_deconvolution_leaves_bright_stars_without_ring():
    """很亮的星（星心比背景亮幾千倍噪聲）：變圓那段會振鈴，長軸方向星核外先掉下去再亮起來一圈，拉伸後就是甜甜圈
    （LBN576）。用 Moffat 形狀的橢圓星（高斯星跟反摺積的模型一樣，不會振鈴）：沿長軸往外不准變亮超過 3 倍噪聲。"""
    from apu_processing import api as pdetail
    rng = np.random.default_rng(4)
    h = w = 320
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    img = np.full((h, w), 0.02)

    def moffat(cy, cx, f):
        return f * (1 + ((xx - cx) / 3.5) ** 2 + ((yy - cy) / 2.0) ** 2) ** -2.5
    for _ in range(12):
        img += moffat(rng.uniform(30, h - 30), rng.uniform(30, w - 30), rng.uniform(0.05, 0.8))
    for _ in range(80):                                # 暗星（量星點形狀用）
        img += moffat(rng.uniform(10, h - 10), rng.uniform(10, w - 10), rng.uniform(0.005, 0.04))
    noise = 0.0002
    img = np.stack([img + rng.normal(0, noise, img.shape)] * 3).astype(np.float32)
    src = ch.Source([Path("synthetic.fits")], image=img)
    c = ch.Chain()
    c.set_source(src)
    c.steps = [ch.new_step("deconv")]
    out = c.evaluate(0, "full").state.layers["main"].mean(axis=0)
    L = img.mean(axis=0)
    st = pdetail.find_stars(L)
    order = np.argsort(-L[np.round(st.y).astype(int), np.round(st.x).astype(int)])
    checked = 0
    for i in order[:6]:
        y, x = int(round(st.y[i])), int(round(st.x[i]))
        if not (20 <= y < h - 20 and 20 <= x < w - 20):
            continue
        prof = out[y, x:x + 14]                        # 長軸（x 方向）
        assert float(np.max(np.diff(prof))) < 3 * noise, prof
        checked += 1
    assert checked >= 3


def ndimage_label(m):
    from scipy import ndimage
    return ndimage.label(m)


def _star_split(img: np.ndarray, scale: float):
    from apu_astro.studio.tools import State
    tool = get("star_split")
    ctx = Ctx(scale)
    state = State(layers={"main": img}, phase={"main": "linear"})
    return tool.run(state, tool.defaults(), "main", None, ctx), ctx


@pytest.mark.parametrize("nebula", [0.0, 0.001])
def test_star_split_ai_removes_stars_and_keeps_background(nebula):
    # AI 去星（有模型檔時）：星的位置跟真正的背景差不到 1σ（跟傳統版同一個標準），沒有星的地方完全不動（< 0.1σ），
    # 星點層＋無星圖＝原圖
    from apu_astro.studio.tools import ai as tai
    if not tai.available_starless():
        pytest.skip("沒有 AI 去星模型")
    from apu_astro.studio.tools import State
    rng = np.random.default_rng(5)
    h, w = 400, 400
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    noise = 0.0005
    bg = 0.02 + nebula * np.sin(xx / 20.0) * np.cos(yy / 27.0)
    img = bg + rng.normal(0, noise, (h, w)).astype(np.float32)
    truth = img.copy()
    pos = []
    for _ in range(160):
        cy, cx = rng.uniform(20, h - 20), rng.uniform(20, w - 20)
        f = noise * 10 ** rng.uniform(np.log10(8), np.log10(1500))
        img += f * (1 + ((yy - cy) ** 2 + (xx - cx) ** 2) / 2.2 ** 2) ** -2.5
        pos.append((cy, cx, f))
    planes = np.stack([img] * 3).astype(np.float32)
    tool = get("star_split")
    out = tool.run(State(layers={"main": planes}, phase={"main": "linear"}), tool.defaults() | {"ai": True},
                   "main", None, Ctx(1.0))
    sl = out.layers["starless"].mean(axis=0)
    res = np.array([float((sl - truth)[np.hypot(yy - cy, xx - cx) < 8].mean()) / noise
                    for cy, cx, f in pos if f >= 20 * noise])
    assert np.mean(np.abs(res) > 1) <= 0.1
    far = np.ones((h, w), bool)
    for cy, cx, _f in pos:
        far &= np.hypot(yy - cy, xx - cx) > 20
    assert float(np.abs(sl - img.astype(np.float32))[far].mean()) < 0.1 * noise


def test_star_split_ai_falls_back_without_model(monkeypatch):
    # 「用 AI 去星」打開但沒有模型檔：照傳統方法做，並且告訴使用者
    from apu_astro.studio.tools import State
    from apu_astro.studio.tools import ai as tai
    monkeypatch.setattr(tai, "available_starless", lambda: False)
    tool = get("star_split")
    img = _star_field(h=240, w=320, seed=4)
    state = State(layers={"main": img}, phase={"main": "linear"})
    out = tool.run(state, tool.defaults() | {"ai": True}, "main", None, Ctx(1.0))
    ref = tool.run(state, tool.defaults(), "main", None, Ctx(1.0))
    assert any("AI" in str(w) for w in out.warnings)
    assert np.array_equal(out.layers["starless"], ref.layers["starless"])


def _moffat_field(fwhm: float, n: int = 150, size: int = 800, seed: int = 7) -> tuple[np.ndarray, list]:
    """σ＝1 的白噪聲上放 n 顆 Moffat（β 2.5）星，峰值 20～500σ，彼此至少隔 20 px。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    beta = 2.5
    a = fwhm / (2 * np.sqrt(2 ** (1 / beta) - 1))
    img = rng.normal(0, 1, (size, size)).astype(np.float32)
    pts: list = []
    while len(pts) < n:
        cy, cx = rng.uniform(15, size - 15, 2)
        if all((cy - py) ** 2 + (cx - px) ** 2 > 400 for py, px, _f in pts):
            pts.append((cy, cx, float(10 ** rng.uniform(np.log10(20), np.log10(500)))))
    for cy, cx, f in pts:
        img += f * (1 + ((yy - cy) ** 2 + (xx - cx) ** 2) / a ** 2) ** -beta
    return img, pts


def test_star_fwhm_measures_moffat_stars():
    # AI 去星決定要不要先放大用的星點大小：完整解析度量得準；縮小 2 倍量的換算回完整解析度也差不多（扣掉像素本身的寬度）
    from apu_astro.studio.tools import ai as tai
    from apu_astro.studio.tools import stars as ts
    for fwhm in (3.0, 4.0):
        img, _ = _moffat_field(fwhm)
        assert abs(ts.star_fwhm(img) - fwhm) < 0.12 * fwhm
        assert abs(ts.starless_fwhm(img[None], 1.0) - fwhm) < 0.12 * fwhm
        assert abs(ts.starless_fwhm(tai._block_mean(img, 2)[None], 2.0) - fwhm) < 0.15 * fwhm
    assert ts.star_fwhm(np.random.default_rng(1).normal(0, 1, (300, 300)).astype(np.float32)) is None


def test_starless_zoom_rule():
    # 星點小於 2.2 px 先放大 2 倍、小於 1.1 px 放大 4 倍；縮小過的層（快速、互動）最多 2 倍
    from apu_astro.studio.tools import ai as tai
    assert tai.starless_zoom(None) == 1
    assert tai.starless_zoom(3.0) == 1
    assert tai.starless_zoom(2.0) == 2
    assert tai.starless_zoom(1.0) == 4
    assert tai.starless_zoom(1.0, 2) == 2
    assert tai.starless_zoom(0.4, 2) == 2


def test_zoom_back_keeps_background_and_follows_blurred_stars():
    # 放大給模型再縮回：模型沒動的地方原封不動（噪聲不會被抹平）；模型把放大後的星整顆拿掉時，星點的地方
    # 拿到的是放大再縮回（模糊一次）的背景，不會留下比模糊過更尖的星心
    from apu_astro.studio.tools import ai as tai
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, (3, 64, 64)).astype(np.float32)
    for f in (2, 4):
        up = tai._zoom_up(x, f)
        assert up.shape == (3, 64 * f, 64 * f)
        assert np.allclose(tai._zoom_back(x, up, up, f), x, atol=1e-5)
    star = np.zeros((3, 64, 64), np.float32)
    star[:, 32, 32] = 400.0
    star[:, 31:34, 31:34] += 60.0
    up = tai._zoom_up(x + star, 2)
    starless_up = tai._zoom_up(x, 2)                         # 模型完美的話拿掉的就是放大後的星
    out = tai._zoom_back(x + star, up, starless_up, 2)
    assert np.allclose(out[:, 32, 32], tai._shrink(starless_up, 2)[:, 32, 32], atol=1e-3)
    assert np.abs(out - x)[:, 28:37, 28:37].max() < 3.0          # 只剩噪聲的差（模糊與否），沒有星光（星心 400）
    far = np.ones((64, 64), bool)
    far[24:41, 24:41] = False
    assert np.allclose(out[:, far], x[:, far], atol=1e-4)


def _bright_star(size: int = 160, peak: float = 3000.0, fwhm: float = 3.5) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    a = fwhm / (2 * np.sqrt(2 ** (1 / 3.0) - 1))
    r2 = (yy - size / 2) ** 2 + (xx - size / 2) ** 2
    return (peak * (1 + r2 / (a * a)) ** -3.0).astype(np.float32)


def test_guard_dark_fills_over_subtracted_bright_star():
    # 亮星挖過頭（模型輸出中間一個暗洞）補回外圈的水準；本來就對的不動；暗星不管
    from apu_astro.studio.tools import ai as tai
    rng = np.random.default_rng(5)
    n = 160
    yy, xx = np.mgrid[:n, :n].astype(np.float32)
    r = np.hypot(yy - n / 2, xx - n / 2)
    bg = 5.0 + 0.02 * xx                                            # 星雲：有梯度
    noise = rng.normal(0, 1, (3, n, n)).astype(np.float32)
    x = bg[None] + _bright_star(n)[None] + noise
    good = bg[None] + noise
    hole = good - 2.5 * np.exp(-0.5 * (r / 6.0) ** 2)[None]        # 中間暗 2.5σ
    fixed = tai.guard_dark(x, hole)
    centre = r < 4
    assert abs(float((fixed - good)[:, centre].mean())) < 0.3
    assert float((hole - good)[:, centre].mean()) < -2.0
    assert np.abs(fixed - hole)[:, r > 40].max() == 0               # 管的範圍外不動
    same = tai.guard_dark(x, good)
    assert abs(float((same - good)[:, r < 20].mean())) < 0.1        # 沒挖過頭：只差噪聲那一點
    faint = bg[None] + _bright_star(n, peak=60.0)[None] + noise     # 暗星（拿掉的量 < GUARD_BRIGHT）
    assert np.array_equal(tai.guard_dark(faint, hole), hole)


def test_guard_colour_removes_tinted_residual_keeps_luminance():
    # 星點範圍裡的色偏（R 多扣、B 少扣）改成周圍的顏色；亮度（三色平均）、範圍外不動
    from apu_astro.studio.tools import ai as tai
    rng = np.random.default_rng(6)
    n = 120
    yy, xx = np.mgrid[:n, :n].astype(np.float32)
    r = np.hypot(yy - n / 2, xx - n / 2)
    tint = np.array([3.0, 2.0, 1.0], np.float32)[:, None, None]   # 背景本身的顏色
    noise = rng.normal(0, 1, (3, n, n)).astype(np.float32)
    good = tint + noise
    x = good + _bright_star(n, peak=500.0)[None]
    blob = np.exp(-0.5 * (r / 3.0) ** 2)
    y = good + np.stack([-2.0 * blob, 0 * blob, 2.0 * blob])
    out = tai.guard_colour(x, y)
    c = r < 3
    before = float(np.abs((y - good)[0, c] - (y - good)[2, c]).mean())
    after = float(np.abs((out - good)[0, c] - (out - good)[2, c]).mean())
    assert before > 3.0 and after < 1.0                            # 剩的是比 COLOUR_BLUR 細的部分
    assert np.allclose(out.mean(axis=0), y.mean(axis=0), atol=1e-4)
    assert np.array_equal(out[:, r > 30], y[:, r > 30])
    mono = tai.guard_colour(x[:1], y[:1])
    assert np.array_equal(mono, y[:1])


def test_guard_colour_large_area_on_brightness_gradient_keeps_colour():
    # 模型拿掉一大片（星系核心）：範圍大、亮度從邊到中間差很多、顏色（比例）一樣 → 不能改顏色
    # （以前內插 σ 單位的色差，M31 核心變黃：藍 −6σ）
    from apu_astro.studio.tools import ai as tai
    n = 300
    yy, xx = np.mgrid[:n, :n].astype(np.float32)
    r = np.hypot(yy - n / 2, xx - n / 2)
    core = 20.0 + 400.0 * np.exp(-0.5 * (r / 50.0) ** 2)
    ratio = np.array([1.2, 1.0, 0.7], np.float32)[:, None, None]
    y = (core[None] * ratio).astype(np.float32)
    x = y + 3.0 * np.exp(-0.5 * (r / 90.0) ** 2)[None]               # 拿掉的量 > COLOUR_FOOT，範圍半徑一百多 px
    out = tai.guard_colour(x, y)
    c = r < 40
    assert float(np.abs(out - y)[:, c].max()) < 0.05 * float(core[c].min())


def _moffat(n, cy, cx, peak, alpha=2.5, beta=2.0):
    yy, xx = np.mgrid[:n, :n].astype(np.float32)
    return (peak * (1 + ((yy - cy) ** 2 + (xx - cx) ** 2) / alpha ** 2) ** -beta).astype(np.float32)


def test_guard_diffuse_restores_broad_band_off_stars():
    # 模型在 M31 核心外圍把一條寬 80 px 的光帶當星暈扣掉（3～8%）：離星點遠、大尺度的要補回去，星點照樣拿掉
    from apu_astro.studio.tools import ai as tai
    n = 400
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[:n, :n].astype(np.float32)
    galaxy = 20.0 + 300.0 * np.exp(-0.5 * (((yy - 120) / 60.0) ** 2 + ((xx - 200) / 120.0) ** 2))
    stars = sum(_moffat(n, cy, cx, p) for cy, cx, p in [(300, 80, 800), (330, 300, 2000), (60, 60, 500), (250, 200, 400)])
    band = 4.0 * np.exp(-0.5 * ((yy - 200) / 25.0) ** 2) * np.exp(-0.5 * ((xx - 200) / 90.0) ** 2)
    truth = (galaxy + rng.normal(0, 1, (n, n))).astype(np.float32)
    x = np.stack([truth + stars] * 3).astype(np.float32)
    y = np.stack([truth - band] * 3).astype(np.float32)                 # 星點拿掉了，光帶也被扣
    out = tai.guard_diffuse(x, y)
    b = band > 3.0
    assert float((out - truth[None])[:, b].mean()) > -1.0                 # 沒補的話 −3.5
    for cy, cx, _p in [(330, 300, 2000), (60, 60, 500)]:                  # 星點沒有被補回
        near = np.hypot(yy - cy, xx - cx) < 6
        assert float((out - y)[:, near].mean()) < 0.5


@pytest.mark.parametrize("sat", [None, 450.0])
def test_guard_diffuse_keeps_bright_star_halo_removed(sat):
    # 亮星的星暈拿掉的量延伸到 3 倍星核半徑以外（LBN576：等效半徑 23 px 的星 75 px 才降到 0.2σ）：不能當大尺度補回。
    # 飽和星（平頂）也是星（M31 一顆 480σ 飽和的星以前整顆被補回）
    from apu_astro.studio.tools import ai as tai
    n = 300
    rng = np.random.default_rng(4)
    star = _moffat(n, 150, 150, 8000.0, alpha=4.0, beta=1.6)
    if sat is not None:
        star = np.minimum(star, sat)
    truth = (5.0 + rng.normal(0, 1, (n, n))).astype(np.float32)
    x = np.stack([truth + star] * 3).astype(np.float32)
    y = np.stack([truth] * 3).astype(np.float32)
    out = tai.guard_diffuse(x, y)
    yy, xx = np.mgrid[:n, :n]
    assert float(np.abs(out - y)[:, np.hypot(yy - 150, xx - 150) < 120].max()) < 0.3


@pytest.mark.parametrize("factor", [2, 4])
def test_star_split_ai_small_stars_are_removed(factor):
    # 快速預覽（縮小 2～4 倍）上星點只剩 1～2 px：AI 去星先放大再給模型（沒放大時實拍漏掉 27～40% 的星點像素）
    from apu_astro.studio.tools import ai as tai
    from apu_astro.studio.tools import State
    if not tai.available_starless():
        pytest.skip("沒有 AI 去星模型")
    img, pts = _moffat_field(3.5, n=120)
    truth = np.random.default_rng(7).normal(0, 1, img.shape).astype(np.float32)
    small = tai._block_mean(img, factor)
    sig = float(np.std(tai._block_mean(truth, factor)))
    planes = np.stack([small] * 3).astype(np.float32) * 0.0005 + 0.02
    tool = get("star_split")
    ctx = Ctx(float(factor))
    out = tool.run(State(layers={"main": planes}, phase={"main": "linear"}), tool.defaults() | {"ai": True},
                   "main", None, ctx)
    assert ctx.view["starless_zoom"] == 2
    sl = (out.layers["starless"].mean(axis=0) - 0.02) / 0.0005
    ref = tai._block_mean(truth, factor)
    yy, xx = np.mgrid[0:sl.shape[0], 0:sl.shape[1]]
    res = np.array([float((sl - ref)[np.hypot(yy - cy / factor, xx - cx / factor) < 6 / factor + 1].mean()) / sig
                    for cy, cx, f in pts if f >= 40])
    assert np.mean(np.abs(res) > 1.5) <= 0.15


def test_local_background_follows_smooth_sky_and_ignores_stars():
    # AI 去星的輸入先扣掉局部背景（訓練跟推論同一個函式）：跟著梯度與大尺度起伏走，星點與亮星的星暈不會把它撐高
    # （撐高多少跟星落在格子的哪裡有關，模型猜不到 → 亮星的位置挖成暗圓盤）
    from apu_astro.studio.skybg import local_background
    rng = np.random.default_rng(3)
    h, w = 500, 700
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sky = 30 * xx / w + 5 * np.sin(yy / 200.0)
    img = sky + rng.normal(0, 1, (h, w)).astype(np.float32)
    for _ in range(300):
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        img += 10 ** rng.uniform(1, 3) * (1 + ((yy - cy) ** 2 + (xx - cx) ** 2) / 2.0 ** 2) ** -2.5
    bg = local_background(np.stack([img, img * 0.5]).astype(np.float32))
    assert bg.shape == (2, h, w) and bg.dtype == np.float32
    err = (bg[0] - sky)[40:-40, 40:-40]
    assert abs(float(np.median(err))) < 0.2
    assert float(np.percentile(np.abs(err), 95)) < 0.8
    assert np.allclose(bg[1], bg[0] * 0.5, atol=1e-4)
    # 很亮、星暈很大的星（Moffat β 1.7，30 px 處 4σ、60 px 處 0.4σ，像 LBN576 最亮的星）放在格子的不同位置：
    # 抬高得少、而且跟位置幾乎無關（舊的 3×3 中位數：抬高 2.0～2.3σ）
    raise_ = []
    for oy, ox in ((250, 350), (266, 366), (258, 342)):
        star = 18000 * (1 + ((yy - oy) ** 2 + (xx - ox) ** 2) / 2.5 ** 2) ** -1.7
        b = local_background((img + star)[None].astype(np.float32))[0]
        raise_.append(float(b[oy, ox] - bg[0][oy, ox]))
    assert max(raise_) < 0.8 and max(raise_) - min(raise_) < 0.2


@pytest.mark.parametrize("scale", [1.0, 4.0])
def test_star_split_at_quick_resolution_keeps_most_of_the_sky(scale):
    # 快速預覽（一個像素＝完整尺寸 4 px）：曾經外擴次數算成 0（scipy 的 0 次＝擴到填滿）整張被當成星，
    # 尖銳度門檻又讓所有的星不及格
    img = _star_field(h=480, w=640, seed=3)
    out, ctx = _star_split(img, scale)
    stars = out.layers["stars"].mean(axis=0)
    assert ctx.view["stars_found"] >= 20
    assert (stars > 0).mean() < 0.4
    # 星的位置在無星圖上不再是亮點
    sl = out.layers["starless"].mean(axis=0)
    assert float(np.percentile(sl, 99.9)) < float(np.percentile(img.mean(axis=0), 99.9)) * 0.5


def test_detect_stars_splits_close_pairs():
    # 門檻低了以後靠很近的兩顆星連成一條，find_stars 當成星雲纖維整塊丟掉（LBN576 一顆 300σ 的星留在無星圖上）；
    # mask 也要一塊一顆，recenter_stars 才會真的重新定位、拆開
    from scipy import ndimage

    from apu_astro.studio.tools import stars as tstars
    h, w = 200, 200
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    L = np.full((h, w), 0.02, np.float32)
    for cy, cx in ((60, 60), (60, 65.5), (60, 71), (140, 140)):     # 三顆一串＋一顆單獨的
        L += 0.2 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 1.3 ** 2))
    L += np.random.default_rng(0).normal(0, 0.0005, L.shape).astype(np.float32)
    st = tstars.detect_stars(L, 5.0)
    assert ndimage.label(st.mask)[1] == len(st.y)
    st = tstars.recenter_stars(L, st, 1.0)
    for cy, cx in ((60, 60), (60, 65.5), (60, 71), (140, 140)):
        assert float(np.min(np.hypot(st.y - cy, st.x - cx))) < 1.0


@pytest.mark.parametrize("nebula", [0.0, 0.001])
def test_star_split_removes_wings(nebula):
    # 星點模型：星核挖掉補、外圍扣模型。星的位置（8 px 內）要跟真正的背景差不到 1σ，而且洞不能大。
    # 以前整顆挖掉：範圍小（亮星只到 6 px），邊上還有星光、洞整個偏亮（平坦背景中位數 +0.28σ、6% 超過 1σ）；
    # 範圍大的話密集星場一半被補平
    rng = np.random.default_rng(5)
    h, w = 400, 400
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    noise = 0.0005
    bg = 0.02 + nebula * np.sin(xx / 20.0) * np.cos(yy / 27.0)        # 星雲的紋路
    img = bg + rng.normal(0, noise, (h, w)).astype(np.float32)
    truth = img.copy()
    pos = []
    for _ in range(160):
        cy, cx = rng.uniform(20, h - 20), rng.uniform(20, w - 20)
        f = noise * 10 ** rng.uniform(np.log10(8), np.log10(1500))
        img += f * (1 + ((yy - cy) ** 2 + (xx - cx) ** 2) / 2.2 ** 2) ** -2.5      # Moffat：外圍比高斯寬
        pos.append((cy, cx, f))
    out, ctx = _star_split(np.stack([img] * 3).astype(np.float32), 1.0)
    sl = out.layers["starless"].mean(axis=0)
    assert np.asarray(ctx.view["holes"]).mean() < 0.2
    res = np.array([float((sl - truth)[np.hypot(yy - cy, xx - cx) < 8].mean()) / noise
                    for cy, cx, f in pos if f >= 20 * noise])        # 暗星在找星門檻邊緣，不算
    assert np.mean(np.abs(res) > 1) <= (0.03 if nebula == 0 else 0.1)
    if nebula == 0:
        assert abs(float(np.median(res))) < 0.2


def test_harmonic_fill_has_no_dark_centre():
    # 大洞中間不能比邊界暗（以前的補法中間用遠處平均，亮星的星暈補完一圈暗盤＋亮環）
    from apu_astro.studio import backend
    h, w = 400, 400
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(yy - 200, xx - 200)
    img = (0.1 + 0.05 * 60 / np.maximum(r, 60))[None].astype(np.float32)
    mask = r < 80
    out = backend.harmonic_fill(img, mask)
    edge = float(img[0][(r > 80) & (r < 82)].mean())
    assert abs(float(out[0, 200, 200]) - edge) < 0.003
    assert np.array_equal(out[0][~mask], img[0][~mask])


def test_flat_tops_finds_saturated_star_below_global_max():
    # 飽和星停在 0.5，別處有更亮的 0.9：還是要認得出平頂（LBN576 預覽區的亮星因此沒被去掉）
    from apu_astro.studio.tools import stars as tstars
    h, w = 200, 200
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    L = 0.02 + np.minimum(2.0 * np.exp(-((yy - 60) ** 2 + (xx - 60) ** 2) / (2 * 4.0 ** 2)), 0.5)
    L += 0.9 * np.exp(-((yy - 150) ** 2 + (xx - 150) ** 2) / (2 * 1.2 ** 2))
    L += np.random.default_rng(0).normal(0, 0.001, L.shape)
    hp = (L - tstars._background(L)).astype(np.float32)
    flat = tstars.flat_tops(hp, 1.0)
    assert flat[60, 60] and not flat[150, 150]


def _sparse_field(h=300, w=420, seed=5) -> np.ndarray:
    """只算部分像素的加速（0.3.0）要跟整張算逐位元相同：幾顆平頂飽和星（含貼邊、靠很近的一對）＋一顆大的核心。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = rng.normal(0.05, 0.004, (3, h, w)).astype(np.float32)
    for cy, cx, r in ((40, 60, 2.5), (0, 200, 3.0), (150, 417, 2.0), (220, 100, 3.0), (224, 108, 3.0), (150, 250, 14.0)):
        prof = 3.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))
        for c, k in enumerate((0.9, 1.0, 1.2)):
            img[c] = np.maximum(img[c], np.minimum(rng.uniform(0.93, 0.97), prof * k))
    return img


def test_saturation_mask_matches_full_filter():
    from scipy import ndimage

    from apu_astro.studio import psf
    img = _sparse_field()
    tops = [float(c.max()) for c in img]
    ref = np.zeros(img.shape[1:], bool)
    for c, top in zip(img, tops):
        ref |= (c >= 0.88 * top) & (ndimage.minimum_filter(c, size=3) >= 0.85 * top)
    ref = ndimage.binary_dilation(ref, iterations=1)
    assert ref.any() and np.array_equal(psf.saturation_mask(img, tops=tops), ref)


def test_color_cal_saturated_boxes_match_whole_image():
    from apu_astro.studio import psf
    from apu_astro.studio.tools import color as tcolor
    img = _sparse_field()
    tops = [float(c.max()) for c in img]
    sky = [float(np.median(c)) for c in img]
    near = psf.saturation_mask(img, tops=tops)
    assert tcolor._saturated_boxes(near) is not None              # 這張要走分框的路
    for scale in (1.0, 3.0):
        out = tcolor._apply_gains(img, (0.93, 1.0, 1.11), sky, tops, scale, near)
        g = np.asarray((0.93, 1.0, 1.11), np.float32)[:, None, None]
        s3 = np.asarray(sky, np.float32)[:, None, None]
        whole = tcolor._saturated_blend(((img - s3) * g + s3).astype(np.float32), s3, near, scale)
        assert np.array_equal(out, whole)


def test_local_extreme_matches_filters_at_edges():
    from scipy import ndimage

    from apu_astro.studio.tools import stars as tstars
    a = np.random.default_rng(1).normal(0, 1, (40, 57)).astype(np.float32)
    ys, xs = np.mgrid[0:40, 0:57]
    ys, xs = ys.ravel(), xs.ravel()
    for size in (3, 7, 13):
        assert np.array_equal(tstars._local_extreme(a, ys, xs, size, np.fmax), ndimage.maximum_filter(a, size).ravel())
        assert np.array_equal(tstars._local_extreme(a, ys, xs, size, np.fmin), ndimage.minimum_filter(a, size).ravel())


def test_flat_tops_sparse_matches_full_filter():
    from scipy import ndimage

    from apu_astro.studio.tools import stars as tstars
    img = _sparse_field()
    L = img.mean(axis=0)
    hp = (L - tstars._background(L)).astype(np.float32)
    for scale in (1.0, 3.0):
        sample = hp[:: max(1, hp.shape[0] // 512), :: max(1, hp.shape[1] // 512)]
        sigma = 1.4826 * float(np.median(np.abs(sample - np.median(sample)))) + 1e-12
        size = max(2 * int(np.ceil(6.0 / scale)) + 1, 3)
        top = ndimage.maximum_filter(hp, size=size)
        low = ndimage.minimum_filter(hp, size=3)
        ref = (hp >= 0.90 * top) & (low >= 0.85 * top) & (top > 50 * sigma)
        assert ref.any() and np.array_equal(tstars.flat_tops(hp, scale), ref)


def test_harmonic_fill_holes_only_matches_whole_image():
    # CPU 的 Jacobi 只算洞裡（沒有 NVIDIA 顯示卡時），跟整張算逐位元相同
    from apu_astro.studio import backend
    rng = np.random.default_rng(2)
    u = rng.normal(0.1, 0.01, (61, 83)).astype(np.float32)
    v = rng.normal(0.1, 0.01, (61, 83)).astype(np.float32)
    known = rng.uniform(0, 1, u.shape) > 0.1
    known[0, :5] = False                     # 洞貼邊
    ref = u
    for _ in range(30):
        ref = np.where(known, v, backend._avg4(np, ref))
    assert np.array_equal(backend._jacobi_holes(u, v, known, 30), ref)


def test_row_parallel_tools_match_whole_image():
    # 調色、拉伸、合成星點分條平行算（ops.map_rows），跟整張一次算只能差浮點捨入。
    # Windows（OpenBLAS）逐位元相同；macOS（CI 的 Apple 晶片、Intel 都是）不是：numpy 在 macOS 用 Accelerate，
    # 矩陣乘法（OKLab 轉換的 tensordot）的捨入跟矩陣大小有關（2026-12-04 0.3.1 的 CI）。
    # 容許 1e-5（16-bit 的一階是 1.5e-5）：分條時統計量算錯、列對錯這種錯會差好幾個數量級。
    img = np.clip(_star_field(h=203, w=150) * 3, 0, 1).astype(np.float32)
    out = {}
    old_chunk = ops.ROW_CHUNK
    for rows in (10_000, 16):
        ops.ROW_CHUNK = rows
        try:
            g = get("color_grade")
            p = dict(g.defaults(), vibrance=0.3, palette="sho_gold", sel_on=True, mid_a=0.3, mid_h=40, scnr=0.4)
            s = get("stretch")
            out[rows] = {
                "grade": g.apply(img, p, Ctx(scale=1.0, layer="starless"), False),
                "stretch": s.apply(img * 0.1, dict(s.defaults(), method="arcsinh"), Ctx(scale=1.0, layer="stars"), True),
            }
        finally:
            ops.ROW_CHUNK = old_chunk
    for k in ("grade", "stretch"):
        assert out[16][k].shape == out[10_000][k].shape
        diff = float(np.abs(out[16][k] - out[10_000][k]).max())
        assert diff <= 1e-5, f"{k}：分條跟整張差 {diff:.3g}"


def test_deconvolution_does_not_dig_dark_rings():
    # 反摺積不准讓星點旁邊比局部背景暗 1σ 以上（暗環在 AI 降噪後很明顯，去星時變成暗洞）
    img = _elliptical_field(cov=((2.5, 0.0), (0.0, 2.5)))
    src = ch.Source([Path("synthetic.fits")], image=img)
    c = ch.Chain()
    c.set_source(src)
    c.steps = [ch.new_step("deconv")]
    out = c.evaluate(0, "full").state.layers["main"].mean(axis=0)
    L = img.mean(axis=0)
    sky, sig = ops.robust_stats(L)
    assert float(out.min()) >= min(float(L.min()), sky - 1.5 * sig)


def _fine(a):
    d = (a[:, 1:] - a[:, :-1]).ravel()
    return float(np.median(np.abs(d - np.median(d))) * 1.4826 / np.sqrt(2))


def test_guard_texture_refills_smooth_disc_without_bias():
    # 2026-12-09：模型拿掉亮星的地方輸出一塊沒有噪聲的平滑圓盤（細噪聲只剩周圍的 13～40%），拉伸後像補過的痕跡
    from apu_astro.studio.tools import ai as tai
    n = 400
    rng = np.random.default_rng(5)
    sky = rng.normal(0, 1, (3, n, n)).astype(np.float32)
    star = _moffat(n, 200, 200, 3000.0, alpha=4.0)
    x = sky + star[None]
    yy, xx = np.mgrid[:n, :n]
    disc = (yy - 200) ** 2 + (xx - 200) ** 2 <= 18 ** 2
    y = sky.copy()
    y[:, disc] = 0.0                              # 模型的「平均猜測」：沒有紋理
    out = tai.guard_texture(x, y)
    inner = (yy - 200) ** 2 + (xx - 200) ** 2 <= 12 ** 2
    ring = ((yy - 200) ** 2 + (xx - 200) ** 2 >= 40 ** 2) & ((yy - 200) ** 2 + (xx - 200) ** 2 <= 80 ** 2)
    L, Ly = out.mean(0), y.mean(0)
    box = (slice(188, 213), slice(188, 213))
    assert _fine(Ly[box]) < 0.05
    ratio = _fine(L[box]) / _fine(L[ring.nonzero()[0].min():ring.nonzero()[0].max(), 100:300])
    assert 0.75 < ratio < 1.3
    assert abs(float(L[inner].mean())) < 0.15                # 加的是紋理，不改亮度
    assert np.array_equal(out[:, ~ndimage_dilate(disc, 30)], y[:, ~ndimage_dilate(disc, 30)])


def test_guard_texture_leaves_noisy_areas_alone():
    # 模型拿掉了但那裡本來就有噪聲（比≈1）：幾乎不加
    from apu_astro.studio.tools import ai as tai
    n = 300
    rng = np.random.default_rng(6)
    sky = rng.normal(0, 1, (3, n, n)).astype(np.float32)
    star = _moffat(n, 150, 150, 200.0, alpha=3.0)
    out = tai.guard_texture(sky + star[None], sky)
    d = (out - sky).mean(0)
    assert float(np.sqrt(np.mean(d[140:161, 140:161] ** 2))) < 0.35


def ndimage_dilate(m, r):
    from scipy import ndimage
    return ndimage.binary_dilation(m, iterations=r)


def test_restore_faint_gives_back_removed_star_light_only():
    # 2026-12-09：AI 降噪把暗星的光拿走一部分（實拍最暗一成 p10 0.57～0.72）；restore_faint 照星點形狀還回去，不還噪聲
    from apu_astro.studio.tools import ai as tai
    n = 300
    rng = np.random.default_rng(8)
    sky = rng.normal(0, 1, (n, n)).astype(np.float32)
    pts = [(60 + 45 * i, 60 + 45 * j) for i in range(5) for j in range(5)]
    star = sum(_moffat(n, cy, cx, 8.0, alpha=1.6, beta=3.0) for cy, cx in pts)
    x = sky + star
    y = (star * 0.5).astype(np.float32)           # 「AI」：噪聲全拿掉，星光拿掉一半
    out, k = tai.restore_faint([x], [y])
    assert k >= 20
    flux = lambda a: sum(float(a[cy - 4:cy + 5, cx - 4:cx + 5].sum()) for cy, cx in pts)
    assert flux(y) / flux(star) < 0.55
    assert 0.85 < flux(out[0]) / flux(star) < 1.15
    far = np.ones((n, n), bool)
    for cy, cx in pts:
        far[cy - 10:cy + 11, cx - 10:cx + 11] = False
    # 離星遠的地方：只有少數被當成星的噪聲尖峰（4σ 門檻，實拍 M81 假的約 6%）還回一小團，沒有把噪聲整片加回來
    assert float((np.abs(out[0] - y)[far] > 0.3).mean()) < 0.005


def test_keep_grain_evens_out_the_scales():
    # 2026-12-09：AI 降噪細顆粒剩 18%、8 px 的斑剩 64～68%（油畫感）；keep_grain 把 1～4 px 那幾層的修正量打折，每層剩約 t
    from apu_astro.studio.tools import ai as tai
    from apu_astro.studio import ops as sops
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, (400, 400)).astype(np.float32)
    y = sops.blur(x, 2.0)                              # 「AI」：細的幾乎全拿掉、粗的留著
    rem = lambda o: [float(np.sqrt(np.mean(l[40:-40, 40:-40] ** 2) / np.mean(lx[40:-40, 40:-40] ** 2)))
                     for l, lx in zip(tai._grain_layers(o, 1.0), tai._grain_layers(x, 1.0))]
    before = rem(y)
    assert before[0] < 0.1 and before[3] > 0.5
    gains = tai.grain_gains([x], [y], 0.3)
    assert gains[0] < 1 and gains[1] < 1
    out = tai.keep_grain([x], [y], gains)[0]
    after = rem(out)
    for j in range(tai.GRAIN_LAYERS):
        if gains[j] < 1:
            assert 0.2 < after[j] < 0.4, (j, after)
        else:                                          # 本來就剩超過 t 的層不動
            assert abs(after[j] - before[j]) < 0.08, (j, after)   # 高斯 DoG 的層有一點重疊
    assert abs(after[3] - before[3]) < 0.05           # 8 px 以上不動
    assert tai.keep_grain([x], [y], [1.0, 1.0, 1.0])[0] is y   # t 0／量到不用打折：原封不動


def test_ai_denoise_grain_uses_full_resolution_gains_on_preview(monkeypatch):
    # 保留細顆粒每層的倍數在完整解析度量（有去斑、色彩降噪），快速層讀它的，不自己量
    from apu_astro.studio.tools import ai as tai
    from apu_astro.studio.tools import Ctx
    if not tai.available():
        pytest.skip("沒有 AI 模型")
    rng = np.random.default_rng(4)
    img = (0.1 + 0.01 * rng.normal(0, 1, (3, 128, 128))).astype(np.float32)
    params = {"amount": 0.85, "mottle": True, "chroma": True, "faint": False, "grain": 0.3}
    key = ("grain", "main", 0.3, 0.85, True, True, False, "full")
    seen = []
    real = tai.keep_grain
    monkeypatch.setattr(tai, "keep_grain", lambda f, o, g, s=1.0: (seen.append(list(g)), real(f, o, g, s))[1])
    monkeypatch.setattr(tai, "grain_gains", lambda *a, **k: pytest.fail("快速層不該自己量"))
    ctx = Ctx(4.0)
    ctx.stats_read = ({key: [0.5, 0.6, 0.9]},)
    get("ai_denoise").apply(img, params, ctx, True)
    assert seen == [[0.5, 0.6, 0.9]]


def test_star_mask_is_found_on_each_layer():
    """一步做兩層（整張）、範圍選「星點」：各層各找各的星。以前星點層沿用無星圖找到的（沒有星），等於這一步沒做。"""
    from apu_astro.studio.tools import State, get
    stars = np.clip(_star_field(color=False) * 2, 0, 1)
    flat = np.full_like(stars, 0.2) + np.random.default_rng(1).normal(0, 0.001, stars.shape).astype(np.float32)
    state = State({"starless": flat, "stars": stars}, {"starless": "nonlinear", "stars": "nonlinear"})
    tool = get("curves")
    params = tool.defaults()
    params["curves"] = {**params["curves"], "master": [[0, 0], [0.3, 0.6], [1, 1]]}
    mask = {**masks.default_mask(), "mode": "stars", "feather": 0}
    both = tool.run(state, params, "main", mask, Ctx(1.0))
    alone = tool.run(state, params, "stars", mask, Ctx(1.0))
    np.testing.assert_array_equal(both.layers["stars"], alone.layers["stars"])
    assert np.abs(both.layers["stars"] - stars).max() > 0.05               # 星點真的調亮了


@pytest.mark.parametrize("params", [{"box": [37, 21, 290, 230]}, {"flip_h": True}, {"turns": 1},
                                    {"box": [37, 21, 290, 230], "flip_v": True, "turns": 3}])
def test_gradient_coverage_follows_the_crop(params):
    """疊圖覆蓋不足的地方不取樣：裁切、翻轉、旋轉過，覆蓋範圍要跟著變。以前直接拉成裁切後的大小，
    避開的是別的地方、該避開的反而拿去算。"""
    from apu_astro.studio.tools import geometry as tg
    img, good = _star_field(), np.ones((240, 320), bool)
    good[:60, :110] = False
    img[:, ~good] += 0.02                                                  # 覆蓋不足的那塊亮度不對
    done, canvas = [], (240, 320)
    for op in tg.plan(params, canvas, None):
        done.append((op, canvas))
        canvas = tg.canvas_after(op, canvas)

    def run(image, coverage, steps):
        c = ch.Chain()
        c.set_source(ch.Source([Path("synthetic.fits")], image=np.ascontiguousarray(image), coverage_mask=coverage))
        c.steps = steps
        return c.evaluate(len(steps) - 1, "full").state.layers["main"]

    got = run(img, good, [ch.new_step("geometry", **params), ch.new_step("gradient", cell=24)])
    moved = np.stack([tg.frame_apply(done, p) for p in img])
    want = run(moved, np.ascontiguousarray(tg.frame_apply(done, good)), [ch.new_step("gradient", cell=24)])
    np.testing.assert_allclose(got, want, atol=1e-7)
