"""天球座標跟著畫面變（studio/wcs.py）：讀檔的上下翻、bin2 放大、裁切、翻轉、轉 90°。
檢查的方法：做一張「每個像素寫著原本在哪裡」的圖，照真的步驟轉，再看新標頭把同一顆星放在哪個像素。"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from apu_astro.studio import chain as ch
from apu_astro.studio import export, wcs
from apu_astro.studio import compose as mix
from apu_astro.studio.tools import geometry as tg

H, W = 60, 90


def _header(**extra) -> fits.Header:
    """TAN-SIP，畸變故意放大（角落差好幾個像素），錯了就看得出來。"""
    h = fits.Header()
    h["OBJECT"] = "M 42"
    h["CTYPE1"], h["CTYPE2"] = "RA---TAN-SIP", "DEC--TAN-SIP"
    h["CRVAL1"], h["CRVAL2"], h["CRPIX1"], h["CRPIX2"] = 83.8, -5.4, 40.25, 22.5
    h["CD1_1"], h["CD1_2"], h["CD2_1"], h["CD2_2"] = -2.4e-4, 3.2e-4, -3.1e-4, -2.3e-4
    h["A_ORDER"], h["B_ORDER"] = 2, 3
    h["A_2_0"], h["A_1_1"], h["A_0_2"] = 1.1e-3, -4e-4, 7e-4
    h["B_2_0"], h["B_1_1"], h["B_0_2"], h["B_0_3"], h["B_2_1"] = -6e-4, 9e-4, 5e-4, 1.3e-5, -8e-6
    for k, v in extra.items():
        h[k] = v
    return h


def _sky(h: fits.Header, x, y) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.array(WCS(h, naxis=2).all_pix2world(x, y, 1))


def _where(shape: tuple[int, int] = (H, W)) -> tuple[np.ndarray, np.ndarray]:
    """每個像素寫著自己的 FITS 座標（從 1 開始）。"""
    yy, xx = np.mgrid[1:shape[0] + 1, 1:shape[1] + 1].astype(float)
    return xx, yy


def _same_sky(old: fits.Header, new: fits.Header, xs: np.ndarray, ys: np.ndarray) -> None:
    """xs、ys：轉過的「原本在哪裡」圖。新標頭在每個像素的天球位置要跟原本那個像素的一樣。"""
    x, y = _where(xs.shape)
    np.testing.assert_allclose(_sky(new, x, y), _sky(old, xs, ys), atol=1e-9)


OPS = {
    "crop": {"box": [7, 5, 71, 48]}, "flip_h": {"flip_h": True}, "flip_v": {"flip_v": True}, "turn1": {"turns": 1},
    "turn2": {"turns": 2}, "turn3": {"turns": 3},
    "all": {"box": [7, 5, 71, 48], "flip_h": True, "turns": 1}, "both": {"box": [3, 9, 80, 50], "flip_v": True, "turns": 3},
}


@pytest.mark.parametrize("name", OPS)
def test_wcs_follows_crop_flip_and_rotation(name):
    done, canvas = [], (H, W)
    for op in tg.plan(OPS[name], canvas, None):
        done.append((op, canvas))
        canvas = tg.canvas_after(op, canvas)
    xs, ys = (tg.frame_apply(done, a) for a in _where())
    assert xs.shape == canvas
    h = _header()
    new = wcs.follow(h, done)
    _same_sky(h, new, xs, ys)
    assert new["OBJECT"] == "M 42" and h["CRPIX1"] == 40.25                # 原本的標頭沒被改到


@pytest.mark.parametrize("path,order,flipped", [("a.fits", None, True), ("a.fit", "BOTTOM-UP", True),
                                                ("a.fits", "TOP-DOWN", False), ("a.xisf", "TOP-DOWN", True)])
def test_wcs_matches_the_rows_in_memory(path, order, flipped):
    """讀進來第 0 列在最上面：FITS 沒寫 ROWORDER 的上下翻過；PixInsight 的關鍵字一律從最下面數（不管 ROWORDER）。"""
    h = _header(**({"ROWORDER": order} if order else {}))
    xs, ys = _where()
    _same_sky(h, wcs.from_file(h, path, (H, W), (H, W)), xs, ys[::-1] if flipped else ys)


def test_wcs_scaled_when_binned_frames_are_enlarged():
    """bin2 的 RGB 配 L：第一張放大過，座標要跟著放大（用真的放大程式檢查）。"""
    h = _header(ROWORDER="TOP-DOWN")
    big = (H * 2, W * 2)
    xs, ys = (mix.resize(a.astype(np.float32), big).astype(float) for a in _where())
    new = wcs.from_file(h, "a.fits", (H, W), big)
    inner = (slice(4, -4), slice(4, -4))                                   # 最外圈放大時是延伸的，不是真的位置
    x, y = _where(big)
    np.testing.assert_allclose(_sky(new, x[inner], y[inner]), _sky(h, xs[inner], ys[inner]), atol=1e-7)


@pytest.mark.parametrize("old", [{"CDELT1": -3.9e-4, "CDELT2": 4.1e-4, "CROTA2": 31.0},
                                 {"CDELT1": -3.9e-4, "CDELT2": 4.1e-4, "PC1_1": 0.8, "PC1_2": -0.6, "PC2_1": 0.6, "PC2_2": 0.8}])
def test_older_scale_keywords(old):
    h = wcs.strip(_header())
    h["CTYPE1"], h["CTYPE2"] = "RA---TAN", "DEC--TAN"
    h["CRVAL1"], h["CRVAL2"], h["CRPIX1"], h["CRPIX2"] = 83.8, -5.4, 40.25, 22.5
    for k, v in old.items():
        h[k] = v
    done = [(("rot",), (H, W))]
    new = wcs.follow(h, done)
    _same_sky(h, new, *(tg.frame_apply(done, a) for a in _where()))
    assert "CD1_1" in new and not any(k in new for k in old)               # 只留一種寫法，不會互相矛盾


def test_wcs_dropped_when_it_cannot_be_moved():
    for bad in ({"CPDIS1": "LOOKUP"}, {"CRPIX1": "?"}, {"CD1_1": 0.0, "CD1_2": 0.0}):
        new = wcs.follow(_header(**bad), [(("flip_h",), (H, W))])
        assert new["OBJECT"] == "M 42" and not any(wcs.KEYS.match(k) for k in new), bad
    assert not any(wcs.KEYS.match(k) for k in wcs.follow(_header(), None))     # 不知道裁到哪裡
    plain = fits.Header({"OBJECT": "M 42"})
    assert wcs.follow(plain, [(("flip_h",), (H, W))]) == plain                 # 沒有座標的不受影響


def test_second_solution_and_pixinsight_poles_are_cleaned():
    h = _header(CRPIX1A=1.0, CRPIX2A=2.0, CD1_1A=1e-4, PV1_1=0, PV1_2=0)
    new = wcs.follow(h, [])
    assert not any(k in new for k in ("CRPIX1A", "CRPIX2A", "CD1_1A", "PV1_1", "PV1_2"))
    _same_sky(_header(), new, *_where())


@pytest.mark.parametrize("order", [None, "TOP-DOWN"])
def test_exported_fits_points_at_the_same_star(tmp_path, order):
    """從頭到尾：FITS 裡一顆星、標頭說它在哪裡 → 裁切、翻轉、旋轉後匯出，新標頭還是指著那顆星。"""
    rng = np.random.default_rng(3)
    img = rng.normal(0.1, 0.001, (240, 320)).astype(np.float32)
    star = (150, 211)                                                      # 檔案裡的列、欄
    img[star] = 0.9
    h = _header(CRPIX1=160.0, CRPIX2=120.0, **({"ROWORDER": order} if order else {}))
    for k in [k for k in h if wcs.SIP.match(k)]:
        h[k] = h[k] / 50
    path = tmp_path / "m.fits"
    fits.PrimaryHDU(img, header=h).writeto(path)
    ra, dec = _sky(h, star[1] + 1.0, star[0] + 1.0)
    c = ch.Chain()
    c.set_source(ch.open_source([path]))
    c.steps = [ch.new_step("geometry", box=[20, 30, 300, 200], flip_h=True, turns=1)]
    r = c.evaluate_export()
    out = tmp_path / "out.fits"
    export.save(ch.display_of(r.state), out, export.ExportOptions(), c.export_header(), r.state.layers["main"])
    with fits.open(out) as f:
        data, new = f[0].data, f[0].header
    assert data.shape == (280, 170) and new["ROWORDER"] == "TOP-DOWN"
    y, x = np.unravel_index(int(data.argmax()), data.shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = WCS(new, naxis=2).all_world2pix(ra, dec, 1)
    np.testing.assert_allclose(got, (x + 1, y + 1), atol=1e-3)
