"""雙峰 Ha／OIII 線性分離（studio/dualband.py）：合成資料只驗證程式正確，數字的意義要靠實拍驗證。"""

from __future__ import annotations

import numpy as np
import pytest

from apu_astro.studio import dualband as db

# 測試用的 QE（虛構，接近常見彩色 CMOS 的樣子：G、B 在 656 nm 還有一點響應，R 在 500 nm 也有）
QE = {"Ha": [0.80, 0.10, 0.04], "OIII": [0.06, 0.72, 0.46], "Hb": [0.03, 0.55, 0.62]}


def _scene(h=192, w=256, seed=3, stars=40, leak=0.0, noise=0.0, resp=None):
    """(3, H, W) 雙峰彩色、真實 Ha、真實 OIII。左邊一塊只有 Ha（純 Ha 區），OIII 是另一片不同形狀的雲。
    星點：理想窄通帶下的連續光＝兩欄的組合；leak＞0 時另外加一份寬頻漏光（不在兩欄的平面內）。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    ha = 0.3 * np.exp(-(((xx - 70) / 45) ** 2 + ((yy - 90) / 60) ** 2))
    ha += 0.1 * np.exp(-(((xx - 180) / 40) ** 2 + ((yy - 110) / 50) ** 2))
    ha *= 1 + 0.3 * np.sin(xx / 7) * np.cos(yy / 9)                 # 細結構（高通指標用）
    o3 = 0.12 * np.exp(-(((xx - 185) / 35) ** 2 + ((yy - 100) / 45) ** 2))
    o3 *= 1 + 0.3 * np.cos(xx / 5 + yy / 11)
    m = db.response(QE).matrix if resp is None else resp
    img = m[:, 0, None, None] * ha[None] + m[:, 1, None, None] * o3[None] + 0.02
    sy, sx = rng.uniform(5, h - 5, stars), rng.uniform(5, w - 5, stars)
    amp = 10 ** rng.uniform(-1.5, 0, stars)
    for y, x, a in zip(sy, sx, amp):
        g = a * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.2 ** 2))
        cont = 0.6 * m[:, 0] + 0.4 * m[:, 1]                          # 窄通帶的連續光：在平面內
        img = img + cont[:, None, None] * g[None]
        if leak:
            img = img + leak * np.array([0.25, 0.25, 0.5])[:, None, None] * g[None]
    if noise:
        img = img + rng.normal(0, noise, img.shape)
    return img.astype(np.float32), ha.astype(np.float32), o3.astype(np.float32), (sy, sx, amp)


def test_unmix_recovers_lines_without_noise():
    img, ha, o3, _ = _scene(stars=0)
    r = db.response(QE)
    h, o, res = db.unmix(img - (r.matrix @ [0, 0])[:, None, None], r)
    sky_h, sky_o = db.solver(r.matrix)[0] @ np.full(3, 0.02)
    assert np.allclose(h - sky_h, ha, atol=1e-5)
    assert np.allclose(o - sky_o, o3, atol=1e-5)
    assert np.abs(res - res.mean()).max() < 1e-5


def test_naive_has_crosstalk_unmix_removes_it():
    img, ha, o3, _ = _scene(stars=0)
    r = db.response(QE)
    g = db.naive_gain(r)
    assert g[1, 0] > 0.05 * g[1, 1]            # 簡單擷取：Ha 漏進 OIII
    pure = (o3 < 1e-4) & (ha > 0.1)            # 純 Ha 區
    _nh, no = db.naive(img)
    _h, o, _res = db.unmix(img, r)
    sky_o = db.solver(r.matrix)[0][1] @ np.full(3, 0.02)
    naive_sky_o = db.naive_response()[1] @ np.full(3, 0.02)
    assert np.median(no[pure] - naive_sky_o) > 0.01            # Ha 的結構留在 OIII 裡
    assert abs(np.median(o[pure] - sky_o)) < 1e-5


def test_weighted_unmix_is_unbiased():
    img, ha, o3, _ = _scene(stars=0, noise=0.004)
    r = db.response(QE)
    sig = [0.004, 0.003, 0.004]
    h, o, _ = db.unmix(img, r, sig)
    a = db.solver(r.matrix, sig)[0]
    sky = a @ np.full(3, 0.02)
    assert abs(float(np.mean(h - sky[0] - ha))) < 3e-4
    assert abs(float(np.mean(o - sky[1] - o3))) < 3e-4


def test_residual_ignores_narrowband_continuum_flags_broadband_leak():
    """(a) 窄通帶的連續光（星點）在兩欄張成的平面內，殘差圖不該標出來；(b) 寬頻漏光要標出來。"""
    r = db.response(QE)
    sig = [0.002] * 3
    clean, _, _, (sy, sx, amp) = _scene(stars=30, noise=0.002)
    leaky, *_ = _scene(stars=30, noise=0.002, leak=0.3)
    bright = amp > 0.3
    at = (np.round(sy[bright]).astype(int), np.round(sx[bright]).astype(int))
    _, _, res_c = db.unmix(clean, r, sig)
    _, _, res_l = db.unmix(leaky, r, sig)
    base = np.median(res_c)
    assert np.abs(res_c[at] - base).max() < 5            # 只有噪聲（σ 單位，1 自由度）
    assert np.median(np.abs(res_l[at] - base)) > 20


def test_fit_response_recovers_directions_with_background():
    img, ha, o3, _ = _scene(stars=0, noise=0.001)
    h, w = ha.shape
    yy, xx = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    img = img + (0.03 * xx + 0.02 * yy ** 2)[None] * np.array([1.0, 0.8, 1.2])[:, None, None]   # 各色版不同的梯度
    # 真實圖兩邊的絕對亮度不同（不同相機、曝光）
    truth = np.column_stack([3.0 * ha.ravel(), 0.5 * o3.ravel()])
    u, v = xx.ravel() - 0.5, yy.ravel() - 0.5
    extra = np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])
    coef, info = db.fit_response(img.reshape(3, -1).T, truth, extra)
    got = db.Response(coef).directions()
    want = db.response(QE).directions()
    assert np.abs(got - want).max() < 2e-3
    assert info["n"] > 0.9 * h * w


def test_cone_edge_finds_ha_direction():
    img, ha, o3, _ = _scene(stars=0, noise=0.0005)
    sky = 0.02
    sub = (img - sky).reshape(3, -1).T
    lum = sub.sum(axis=1)
    sel = lum > 0.08
    out = db.cone_edge(sub[sel])
    want = db.response(QE).directions()[:, 0]
    assert out["ok"] and np.abs(out["ha_dir"] - want).max() < 0.01


def test_structure_mode_ignores_background_offsets():
    """局部結構的方向：各色版不同的偏移與梯度都不影響（cone_edge 要先扣乾淨背景）。"""
    img, ha, o3, _ = _scene(h=384, w=512, stars=0, noise=0.0005)
    h, w = ha.shape
    yy, xx = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    img = img + np.array([0.01, -0.004, 0.02])[:, None, None] + (0.03 * xx)[None] * np.array([1.0, 0.5, 2.0])[:, None, None]
    k = 4
    b = img.reshape(3, h // k, k, w // k, k).mean(axis=(2, 4))
    hp = b - np.stack([db._box(c, 3) for c in b])
    vec = hp.reshape(3, -1).T
    mag = np.linalg.norm(vec, axis=1)
    out = db.structure_mode(vec[mag > np.quantile(mag, 0.5)])
    want = db.response(QE).directions()[:, 0]
    assert out["ok"] and np.abs(out["ha_dir"] - want).max() < 0.01
    n_true = db.solver(db.response(QE).matrix)[1]
    assert abs(abs(out["normal"] @ n_true) - 1) < 1e-3


@pytest.mark.parametrize("error, sign", [(1.25, -1), (0.6, +1)])
def test_crosstalk_metrics_detect_in_plane_errors(error, sign):
    """殘差圖看不到的平面內誤差：G/B 的 Ha 串擾高估 → 純 Ha 區 OIII 負（下包絡）；低估 → OIII 留著 Ha 的結構。"""
    img, ha, o3, _ = _scene(h=384, w=512, stars=0, noise=0.001)
    true = db.response(QE)
    wrong_qe = dict(QE, Ha=[QE["Ha"][0], QE["Ha"][1] * error, QE["Ha"][2] * error])
    sky = 0.02
    good = db.crosstalk_metrics(*db.unmix(img - sky, true)[:2], snr_min=20)
    bad = db.crosstalk_metrics(*db.unmix(img - sky, db.response(wrong_qe))[:2], snr_min=20)
    assert abs(good["env_slope"]) < 0.01
    if sign < 0:
        assert bad["env_slope"] < good["env_slope"] - 0.02
    else:
        assert bad["hp_slope"] > good["hp_slope"] + 0.01
    # 背景偏移不影響下包絡斜率
    off = db.crosstalk_metrics(*db.unmix(img - sky + np.array([0.01, 0.0, -0.01])[:, None, None], true)[:2], snr_min=20)
    assert abs(off["env_slope"] - good["env_slope"]) < 2e-3


def test_tri_band_ties_hbeta_to_halpha():
    r = db.response(QE, tri_band=True)
    want = np.asarray(QE["Ha"]) + db.HB_HA_PHOTON * np.asarray(QE["Hb"])
    assert np.allclose(r.matrix[:, 0], want)
    assert abs(db.HB_HA_PHOTON - (1 / 2.86) * (486.13 / 656.28)) < 2e-4        # 能量比換成光子比
    with pytest.raises(ValueError):
        db.response({"Ha": QE["Ha"], "OIII": QE["OIII"]}, tri_band=True)


def test_t_only_scales_columns():
    a = db.response(QE)
    b = db.response(QE, t={"Ha": 0.9, "OIII": 0.6})
    assert np.allclose(a.directions(), b.directions())
    assert np.allclose(b.matrix[:, 1], 0.6 * a.matrix[:, 1])
    c = db.from_directions(b.directions()[:, 0], b.directions()[:, 1], scale_like=b)
    assert np.allclose(c.matrix, b.matrix)


def test_measured_noise_gain():
    img, *_ = _scene(stars=0, noise=0.003)
    r = db.response(QE)
    h, o, _ = db.unmix(img, r)
    nh, no = db.naive(img)
    g = db.naive_gain(r)
    sky = np.zeros(img.shape[1:], bool)
    sky[:, 140:] = True
    gh = db.measured_noise_gain(h, nh, 1.0, g[0, 0], sky)
    go = db.measured_noise_gain(o, no, 1.0, g[1, 1], sky)
    assert 0.8 < gh < 2.0 and 0.8 < go < 2.0


def test_sensor_table_loads():
    assert isinstance(db.load_sensors(), dict)


# ---------------------------------------------------------------------- Ha 與 OIII 細結構有物理相關時


def _correlated_scene(rho: float, pure_cut: int = 150, seed: int = 0, h: int = 768, w: int = 1024, noise=0.0008):
    """OIII 的細結構跟 Ha 的相關係數 ρ（電離前緣、殼層）；左邊 pure_cut px 是純 Ha（約 15% 面積）。"""
    from scipy import ndimage
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(float)

    def tex():
        t = ndimage.gaussian_filter(rng.normal(0, 1, (h, w)), 4)
        return t / t.std()
    th, ti = tex(), tex()
    to = rho * th + np.sqrt(1 - rho ** 2) * ti
    ha = 0.25 * np.exp(-(((xx - 400) / 300) ** 2 + ((yy - 380) / 260) ** 2)) * np.clip(1 + 0.35 * th, 0.05, None)
    o3 = (0.10 * np.exp(-(((xx - 500) / 320) ** 2 + ((yy - 400) / 200) ** 2)) * (xx > pure_cut)
          * np.clip(1 + 0.35 * to, 0.05, None))
    m = db.response(QE).matrix
    img = m[:, 0, None, None] * ha + m[:, 1, None, None] * o3 + 0.02 + rng.normal(0, noise, (3, h, w))
    return img.astype(np.float32), ha, o3


def _hp_bins(img, k=4, r=7):
    from scipy import ndimage
    c, h, w = img.shape
    b = img[:, :h // k * k, :w // k * k].reshape(c, h // k, k, w // k, k).mean((2, 4))
    hp = b - np.stack([ndimage.uniform_filter(x, r) for x in b])
    noise = np.sqrt(sum((1.4826 * np.median(np.abs(np.diff(x, axis=1))) / np.sqrt(2) / k) ** 2 for x in img))
    return hp, noise


@pytest.fixture(scope="module")
def rho_table():
    out = {}
    want = db.response(QE).directions()[:, 0]
    for rho in (0.0, 0.3, 0.6, 0.9):
        img, ha, o3 = _correlated_scene(rho)
        hp, noise = _hp_bins(img)
        v = hp.reshape(3, -1).T
        mode = db.structure_mode(v[np.linalg.norm(v, axis=1) > 6 * noise])
        tail = db.structure_tail(hp, noise)
        m = db.crosstalk_metrics(*db.unmix(img - 0.02, db.response(QE))[:2], snr_min=20)
        out[rho] = {"mode": float(np.abs(mode["ha_dir"] - want).max()),
                    "tail": float(np.abs(tail["ha_dir"] - want).max()),
                    "hp_slope": m["hp_slope"], "hp_corr": m["hp_corr"], "env_slope": m["env_slope"]}
    print("\nρ    峰值法偏差  分區法偏差  高通斜率  高通相關  下包絡斜率（矩陣正確、純 Ha 約 15%）")
    for rho, r in out.items():
        print(f"{rho:.1f}  {r['mode']:.4f}      {r['tail']:.4f}      {r['hp_slope']:+.3f}    {r['hp_corr']:+.3f}    "
              f"{r['env_slope']:+.3f}")
    return out


def test_self_calibration_robust_to_correlated_structure(rho_table):
    """取峰值的 structure_mode 在 ρ 大時跑到混合方向；分區、只用一維的塊、取 R 端那團的 structure_tail 不會。"""
    for rho, r in rho_table.items():
        assert r["tail"] < 0.01, rho
    assert rho_table[0.9]["mode"] > 0.05            # 峰值法的盲點（留著當紀錄：改方法的原因）


def test_metrics_nonzero_with_correct_matrix(rho_table):
    """矩陣完全正確時：高通相關隨 ρ 變大（不是 0，只有跟單色答案比才有意義）；純 Ha 只在部分亮度時
    下包絡斜率是正的（正斜率不能直接當成「低估」）。"""
    slopes = [rho_table[r]["hp_slope"] for r in (0.0, 0.3, 0.6, 0.9)]
    assert abs(slopes[0]) < 0.03 and all(b > a for a, b in zip(slopes, slopes[1:]))
    assert all(rho_table[r]["env_slope"] > 0.05 for r in rho_table)
