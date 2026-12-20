"""多張單色合成：自訂通道顏色、LRGB、舊組合不變、專案檔格式。"""

import json

import numpy as np
import pytest
from apu_processing import api as papi
from astropy.io import fits

from apu_astro.studio import chain as ch
from apu_astro.studio import compose as mix

H, W = 192, 256


def _field(seed=0, n=120, shift=(0.0, 0.0), size=(H, W)):
    """星場＋一塊星雲（沒有噪聲的「真實」亮度）。噪聲、天空要量得準（σ₈）的測試用大一點的 size：
    192×256 時星雲佔掉大半張，σ₈ 量到的是星雲的起伏。"""
    rng = np.random.default_rng(seed)
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = 40 * np.exp(-((yy - 96) ** 2 + (xx - 128) ** 2) / (2 * 30 ** 2))
    ys = rng.uniform(8, h - 8, n)
    xs = rng.uniform(8, w - 8, n)
    amp = rng.uniform(20, 300, n)
    for y, x, a in zip(ys, xs, amp):
        img += a * np.exp(-((yy - y - shift[0]) ** 2 + (xx - x - shift[1]) ** 2) / (2 * 1.4 ** 2))
    return img.astype(np.float32)


def _noisy(truth, scale, sigma, sky, seed):
    rng = np.random.default_rng(seed)
    return (truth * scale + sky + rng.normal(0, sigma, truth.shape)).astype(np.float32)


def test_legacy_presets_match_processing():
    t = _field()
    planes = [_noisy(t, s, 1.0 + i, 100 + 10 * i, i) for i, s in enumerate((1.0, 0.4, 0.2))]
    names = ["a", "b", "c"]
    m = mix.Mixer(planes, names)
    comp = papi.Composer(planes, names)
    for preset in ("HOO", "SHO", "RGB"):
        settings = papi.ComposeSettings.for_preset(preset, [])
        for i in range(len(settings.channels)):
            settings = settings.with_source(i, i).with_strength(i, 1.0 + 0.25 * i)
        d = {"preset": preset, "channels": [[c.role, c.source, c.strength] for c in settings.channels]}
        assert np.array_equal(m.compose(d), comp.compose(settings))
        assert mix.is_legacy(mix.normalize(d))


def test_old_project_compose_reads_with_preset_colours():
    d = mix.normalize({"preset": "HOO", "channels": [["Ha", 0, 1.0], ["OIII", 1, 1.5]]})
    assert d["channels"][1][3] == [0.0, 1.0, 1.0]
    assert mix.is_legacy(d)
    assert mix.to_legacy(d) == {"preset": "HOO", "channels": [["Ha", 0, 1.0], ["OIII", 1, 1.5]]}


def test_custom_colour_keeps_hue():
    """只有一個來源的色版不能被拉滿：Ha 選橘色，Ha 亮的地方 G 是 R 的一半。"""
    t = _field()
    planes = [_noisy(t, 1.0, 0.5, 100, 1), _noisy(t * 0, 1.0, 0.5, 100, 2)]
    m = mix.Mixer(planes, ["ha", "o"])
    d = {"preset": "custom", "channels": [["Ha", 0, 1.0, [1.0, 0.5, 0.0]], ["OIII", 1, 1.0, [0.0, 0.0, 1.0]]]}
    out = m.compose(d)
    bright = t > 30
    r = out[0][bright] - np.median(out[0])
    g = out[1][bright] - np.median(out[1])
    assert np.median(g / r) == pytest.approx(0.5, abs=0.03)
    assert mix.classify(mix.normalize(d)) == mix.CUSTOM
    assert mix.narrowband(d) == "NB"


def test_classify_and_narrowband():
    d = mix.for_preset("LRGB", ["L", "R", "G", "B"])
    assert [c[1] for c in d["channels"]] == [0, 1, 2, 3]
    assert mix.classify(d) == "LRGB"
    assert mix.narrowband(d) is None
    assert mix.recommended(["Lum", "Red", "Green", "Blue"])["preset"] == "LRGB"
    assert mix.recommended(["Ha", "OIII"])["preset"] == "HOO"
    hao = {"preset": "custom", "channels": [["Ha", 0, 1, [1, 0, 0]], ["R", 1, 1, [1, 0, 0]],
                                            ["G", 2, 1, [0, 1, 0]], ["B", 3, 1, [0, 0, 1]]]}
    assert mix.narrowband(hao) is None          # HaRGB：顏色是真的，要校色


def test_lrgb_lowers_luminance_noise_and_keeps_colour():
    t = _field(3, n=300, size=(512, 640))
    colour = (1.0, 0.7, 0.4)
    L = _noisy(t, 1.0, 1.0, 200, 10)
    rgb = [_noisy(t, 0.3 * c, 1.0, 50, 11 + k) for k, c in enumerate(colour)]
    planes = [L] + rgb
    m = mix.Mixer(planes, ["L", "R", "G", "B"])
    with_l = m.compose(mix.for_preset("LRGB", ["L", "R", "G", "B"]))
    no_l = m.compose(mix.normalize({"preset": "custom", "channels": [["L", 0, 0.0, [1, 1, 1]],
                                                                     ["R", 1, 1, [1, 0, 0]],
                                                                     ["G", 2, 1, [0, 1, 0]],
                                                                     ["B", 3, 1, [0, 0, 1]]]}))
    sky = t < 0.05

    def noise(img):
        y = img.mean(axis=0)
        return float(np.std(y[sky]))

    def signal(img):
        y = img.mean(axis=0)
        return float(np.median(y[t > 20]) - np.median(y[sky]))

    # 訊噪比：L 的訊號是 RGB 的 3 倍多、噪聲一樣 → 合成後亮度訊噪比至少好 2 倍
    # （理想的反變異數組合是 2.3 倍）
    assert signal(with_l) / noise(with_l) > 2 * signal(no_l) / noise(no_l)
    # 換亮度不改顏色：星雲上（扣天空）各色版比例跟只用 RGB 的一樣。
    # （跟「真實」比例不一樣是正常的：各色版先噪聲對齊，顏色要靠之後的校色）
    # 只看離星點遠的星雲：色彩模糊 1 px 會把星點的顏色推到外圍，區域切在星點外圍的話平均會差
    nebula = _field(3, n=0, size=t.shape)
    neb = (nebula > 15) & (t - nebula < 1e-3)

    def ratios(img):          # 平均（線性）：中位數在混合分布上不能相加
        c = [float(np.mean(img[k][neb]) - np.mean(img[k][sky])) for k in range(3)]
        return c[1] / c[0], c[2] / c[0]

    for x, y in zip(ratios(with_l), ratios(no_l)):
        assert x == pytest.approx(y, rel=0.05)


def test_luminance_scale():
    t = _field(4)
    rng = np.random.default_rng(0)
    L = t * 3 + rng.normal(0, 1, t.shape).astype(np.float32)
    Y = t + rng.normal(0, 1, t.shape).astype(np.float32)
    assert mix.luminance_scale(L, Y, 1.0, 1.0) == pytest.approx(3.0, rel=0.05)


def test_binned_rgb_is_upsampled():
    big = np.ones((100, 160), np.float32)
    small = np.ones((50, 80), np.float32)
    out = mix.same_size([big, small], ["L", "R"])
    assert out[1].shape == (100, 160)
    with pytest.raises(ValueError):
        mix.same_size([big, np.ones((50, 60), np.float32)], ["L", "R"])


def test_custom_aligns_planes():
    """自訂合成先把各張對齊：第二張偏 1.5 px，合成後星點位置一樣。"""
    a = _noisy(_field(5, 400, size=(512, 640)), 1.0, 0.5, 100, 1)
    b = _noisy(_field(5, 400, shift=(1.5, -1.0), size=(512, 640)), 1.0, 0.5, 100, 2)
    m = mix.Mixer([a, b], ["a", "b"])
    out = m.compose({"preset": "custom", "channels": [["R", 0, 1, [1, 0, 0]], ["G", 1, 1, [0, 1, 0]]]})
    assert m.shifts.get(1, 0) > 1.0
    # 合成後兩個色版的相關峰值在原點（FFT 互相關）
    f0 = np.fft.rfft2(out[0] - out[0].mean())
    f1 = np.fft.rfft2(out[1] - out[1].mean())
    cc = np.fft.irfft2(f0 * np.conj(f1), out[0].shape)
    y, x = np.unravel_index(np.argmax(cc), cc.shape)
    assert y in (0, cc.shape[0] - 1) or y == 1
    assert x in (0, cc.shape[1] - 1) or x == 1


def test_project_format(tmp_path):
    t = _field()
    paths = []
    for i, name in enumerate(("L", "R", "G", "B")):
        p = tmp_path / f"{name}.fits"
        papi.save_fits(p, _noisy(t, 1.0, 1.0, 100, i), fits.Header({"FILTER": name}))
        paths.append(p)
    src = ch.open_source(paths[1:])
    c = ch.Chain()
    c.source = src
    assert c.to_dict()["format"] == ch.PROJECT_FORMAT            # RGB：舊格式
    src2 = ch.open_source(paths, mix.for_preset("LRGB", ["L", "R", "G", "B"]))
    c.source = src2
    d = c.to_dict()
    assert d["format"] == ch.PROJECT_FORMAT_COMPOSE
    f = tmp_path / "p.apuastro"
    f.write_text(json.dumps(d), encoding="utf-8")
    source, _steps, _meta = ch.load_project(f)
    assert mix.classify(mix.normalize(source["compose"])) == "LRGB"



def test_studio_channel_table(app, window, tmp_path):
    """後製頁：開 LRGB 四張 → 預設認成 LRGB；把 R 改成 Hα、換顏色 → 自訂；換回 RGB 組合 → 走舊算法。"""
    from conftest import pump
    t = _field(6, n=300, size=(256, 320))
    paths = []
    for i, name in enumerate(("L", "R", "G", "B")):
        p = tmp_path / f"{name}.fits"
        papi.save_fits(p, _noisy(t, 1.0 if name == "L" else 0.3, 1.0, 100, i), fits.Header({"FILTER": name}))
        paths.append(p)
    window.step.set("process")
    page = window.page("process")
    page.open_paths(paths)
    pump(app, 30, lambda: page.chain.source is not None and not page.loading)
    src = page.chain.source
    assert src.compose["preset"] == "LRGB" and src.narrowband is None
    pump(app, 60, lambda: page._job is None)
    page._compose_file(1, role="Ha")
    pump(app, 30, lambda: src.compose["preset"] == mix.CUSTOM and page._job is None)
    page._compose_file(1, colour=(1.0, 0.5, 0.0))
    pump(app, 30, lambda: src.compose["channels"][1][3] == [1.0, 0.5, 0.0])
    page._compose_file(0, role=None)                 # 不用 L、R 改回紅 → RGB
    page._compose_file(1, role="R")
    pump(app, 30, lambda: src.compose["preset"] == "RGB" and page._job is None)
    assert mix.is_legacy(src.compose)
    page.close_page()
    assert page.wait_idle(0)
