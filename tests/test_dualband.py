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


# ---------------------------------------------------------------------- 自我校準 (c)：合成星雲
# 調整用（選門檻時看過）：高斯紋理、純 Ha 15%、ρ 0～0.9、種子 0。
# 留出（定版 strong 10、oned 2.0 之後才跑，種子 201～203）：紋理功率譜 k^-2.2／k^-3、殼層 OIII、殘留梯度、2 倍噪聲。

TRUE_HA = db.response(QE).directions()[:, 0]


def _tex(rng, h, w, beta=None):
    from scipy import ndimage
    if beta is None:
        t = ndimage.gaussian_filter(rng.normal(0, 1, (h, w)), 4)
    else:
        k = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None])
        k[0, 0] = 1
        f = np.fft.fft2(rng.normal(0, 1, (h, w))) * k ** (-beta / 2)
        f[0, 0] = 0
        t = ndimage.gaussian_filter(np.real(np.fft.ifft2(f)), 1.0)
    return t / t.std()


def _nebula(rho=0.6, pure_cut=150, seed=0, beta=None, shell=False, o_floor=0.0, h=768, w=1024):
    """(Ha, OIII)。OIII 細結構跟 Ha 的相關 ρ；左邊 pure_cut px 是純 Ha；shell：OIII 內殼、Ha 外殼；o_floor：OIII/Ha 最低值。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    th, ti = _tex(rng, h, w, beta), _tex(rng, h, w, beta)
    to = rho * th + np.sqrt(1 - rho ** 2) * ti
    if shell:
        r = np.hypot(xx - 560, yy - 384)
        ha = 0.25 * np.exp(-0.5 * ((r - 300) / 45) ** 2) + 0.05 * np.exp(-(r / 400) ** 2)
        o3 = 0.12 * np.exp(-0.5 * ((r - 240) / 40) ** 2) * (xx > pure_cut)
    else:
        ha = 0.25 * np.exp(-(((xx - 400) / 300) ** 2 + ((yy - 380) / 260) ** 2))
        o3 = 0.10 * np.exp(-(((xx - 500) / 320) ** 2 + ((yy - 400) / 200) ** 2)) * (xx > pure_cut)
    ha = ha * np.clip(1 + 0.35 * th, 0.05, None)
    o3 = o3 * np.clip(1 + 0.35 * to, 0.05, None)
    if o_floor:
        o3 = np.maximum(o3, o_floor * ha)
    return ha, o3


def _master(ha, o3, noise=0.0008, gradient=0.0, seed=1):
    rng = np.random.default_rng(seed)
    h, w = ha.shape
    yy, xx = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    m = db.response(QE).matrix
    img = m[:, 0, None, None] * ha + m[:, 1, None, None] * o3 + 0.02
    if gradient:
        img = img + gradient * np.array([1.0, 0.6, 1.4])[:, None, None] * (xx + 0.5 * yy ** 2)[None]
    return (img + rng.normal(0, noise, img.shape)).astype(np.float32)


def _self_cal(img, valid=None):
    st = db.structure_tail(db.highpass_bins(img, valid))
    return (float(np.abs(st["ha_dir"] - TRUE_HA).max()) if st.get("ok") else float("nan")), st


@pytest.fixture(scope="module")
def rho_table():
    out = {}
    for rho in (0.0, 0.3, 0.6, 0.9):
        img = _master(*_nebula(rho))
        hp = db.highpass_bins(img)
        st = db.structure_tail(hp)
        v = hp.reshape(3, -1).T
        v = v[np.isfinite(v).all(axis=1)]
        mode = db.structure_mode(v[np.linalg.norm(v, axis=1) > 6 * np.sqrt(3) * st["noise"]])
        m = db.crosstalk_metrics(*db.unmix(img - 0.02, db.response(QE))[:2], snr_min=20)
        out[rho] = {"mode": float(np.abs(mode["ha_dir"] - TRUE_HA).max()),
                    "tail": float(np.abs(st["ha_dir"] - TRUE_HA).max()),
                    "hp_slope": m["hp_slope"], "env_slope": m["env_slope"]}
    return out


def test_self_calibration_robust_to_correlated_structure(rho_table):
    for rho, r in rho_table.items():
        assert r["tail"] < 0.01, rho
    assert rho_table[0.9]["mode"] > 0.05            # 峰值法的盲點（改方法的原因）


def test_metrics_nonzero_with_correct_matrix(rho_table):
    """矩陣正確時：高通斜率隨 ρ 變大；純 Ha 只在部分亮度時下包絡斜率是正的。"""
    slopes = [rho_table[r]["hp_slope"] for r in (0.0, 0.3, 0.6, 0.9)]
    assert abs(slopes[0]) < 0.03 and all(b > a for a, b in zip(slopes, slopes[1:]))
    assert all(rho_table[r]["env_slope"] > 0.05 for r in rho_table)


HOLDOUT = [(dict(beta=2.2), {}), (dict(beta=3.0), {}), (dict(shell=True, pure_cut=300), {}),
           ({}, dict(gradient=0.05)), ({}, dict(noise=0.0016)),
           (dict(shell=True, beta=3.0, pure_cut=300), dict(noise=0.0016, gradient=0.05))]


def test_self_calibration_holdout():
    """留出（定版後才跑）：中位數 < 0.005；最大值照實測（非 CFA 0.0136）訂，是現況不是目標。"""
    devs = np.array([_self_cal(_master(*_nebula(seed=s, **kw), seed=s, **ex))[0]
                     for s in (201, 202, 203) for kw, ex in HOLDOUT])
    assert np.isfinite(devs).all() and np.median(devs) < 0.005 and devs.max() < 0.02


def test_no_pure_ha_is_biased_and_falls_back_to_curve():
    """沒有純 Ha（OIII/Ha ≥ 0.05）：自我校準往 OIII 偏、看不出來 → 有 QE 曲線一定用曲線。"""
    d, st = _self_cal(_master(*_nebula(0.6, pure_cut=-1, o_floor=0.05)))
    assert st["ok"] and d > 0.01 and st["ha_dir"][0] < TRUE_HA[0]
    chosen, why = db.choose_ha_direction(st, db.response(QE))
    assert np.allclose(chosen, TRUE_HA) and why.startswith("QE 曲線")
    assert "未驗證" in db.choose_ha_direction(st, None)[1]
    assert db.choose_ha_direction({"ok": False, "reason": "x"}, None)[0] is None


def test_combine_targets_reports_distribution_only():
    """偏差兩個方向都有，跨目標不自動取值，只給分布。"""
    res = [{"ok": True, "ha_dir": np.array([0.83, 0.11, 0.06])}, {"ok": True, "ha_dir": np.array([0.851, 0.106, 0.043])},
           {"ok": False}, {"ok": True, "ha_dir": np.array([0.845, 0.108, 0.047])}]
    out = db.combine_targets(res)
    assert out["n"] == 3 and out["index"] == [0, 1, 3] and "ha_dir" not in out
    assert abs(out["r_min"] - 0.83) < 1e-12 and abs(out["r_max"] - 0.851) < 1e-12 and abs(out["r_median"] - 0.845) < 1e-12
    assert db.combine_targets([{"ok": False}])["ok"] is False


def _cfa_master(ha, o3, fwhm=(2.86, 2.6, 2.6), lateral=(0.3, 0.0, -0.2), n_stars=400, noise=0.0008, seed=3):
    """彩色相機：各色版的 PSF（R 寬 10%）與橫向色差 → RGGB 馬賽克 → 加噪聲 → Photons 的 bilinear
    （v0.4.1 與 halow-gpu 分支的 bilinear 一樣）→ Studio 開檔的 align_channels（三次內插）。回傳 (影像, 星點以外)。"""
    from apu_photons import debayer
    from scipy import ndimage

    from apu_astro.studio import psf as spsf
    rng = np.random.default_rng(seed)
    h, w = ha.shape
    m = db.response(QE).matrix
    sy, sx = rng.uniform(10, h - 10, n_stars), rng.uniform(10, w - 10, n_stars)
    amp = 10 ** rng.uniform(-1.3, 0.0, n_stars)
    cont = 0.6 * m[:, 0] + 0.4 * m[:, 1]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = h / 2, w / 2
    rad = np.maximum(np.hypot(yy - cy, xx - cx), 1)
    srad = np.maximum(np.hypot(sy - cy, sx - cx), 1)
    planes = []
    for c in range(3):
        k = lateral[c] * rad / np.hypot(cy, cx)
        img = ndimage.map_coordinates((m[c, 0] * ha + m[c, 1] * o3).astype(np.float32),
                                      [yy - (yy - cy) / rad * k, xx - (xx - cx) / rad * k], order=3, mode="nearest")
        star = np.zeros((h, w), np.float32)
        sk = lateral[c] * srad / np.hypot(cy, cx)
        for y, x, a in zip(sy + (sy - cy) / srad * sk, sx + (sx - cx) / srad * sk, amp):
            y0, x0 = int(y) - 12, int(x) - 12
            star[y0:y0 + 25, x0:x0 + 25] += a * cont[c] * np.exp(
                -((yy[y0:y0 + 25, x0:x0 + 25] - y) ** 2 + (xx[y0:y0 + 25, x0:x0 + 25] - x) ** 2)
                / (2 * (fwhm[c] / 2.3548) ** 2))
        planes.append(ndimage.gaussian_filter(img, fwhm[c] / 2.3548) + star + 0.02)
    planes = np.stack(planes)
    cfa = np.empty((h, w), np.float32)
    cfa[0::2, 0::2] = planes[0, 0::2, 0::2]
    cfa[0::2, 1::2] = planes[1, 0::2, 1::2]
    cfa[1::2, 0::2] = planes[1, 1::2, 0::2]
    cfa[1::2, 1::2] = planes[2, 1::2, 1::2]
    cfa = cfa + rng.normal(0, 2 * noise, cfa.shape).astype(np.float32)
    out, _info = spsf.align_channels(debayer.bilinear(cfa, "RGGB"))
    mask = np.zeros((h, w), bool)
    for y, x, a in zip(sy, sx, amp):
        r = int(4 * max(fwhm) * (1 + 0.5 * np.log10(a / 0.05 + 1)))
        mask[max(0, int(y) - r):int(y) + r + 1, max(0, int(x) - r):int(x) + r + 1] = True
    return out.astype(np.float32), ~mask


@pytest.mark.parametrize("rho", [0.0, 0.6, 0.9])
def test_self_calibration_cfa(rho):
    """彩色相機（RGGB＋bilinear＋R 的 PSF 寬 10%＋align_channels）、高斯紋理、純 Ha 15%：偏差 < 0.01。
    已知弱點不在這裡測：CFA 下陡的紋理（k^-3）留出時偏到 0.058 或沒有結果（見 structure_tail 的說明）。"""
    img, valid = _cfa_master(*_nebula(rho, seed=11))
    d, _st = _self_cal(img, valid)
    assert d < 0.01, d


# ---------------------------------------------------------------------- 公式版（實驗步驟用）


def test_leak_from_response_and_formula_removes_ha():
    """k 由矩陣算；用正確的 k，純 Ha 區的 OIII 回到天空，有 OIII 的地方留下 OIII。"""
    r = db.response(QE)
    k = db.leak_from_response(r)
    assert abs(k - (2 * QE["Ha"][1] + QE["Ha"][2]) / 3 / QE["Ha"][0]) < 1e-12
    img, ha, o3, _ = _scene(stars=0)
    sky = 0.02
    h, o = db.formula_split(img, k, sky_r=sky)
    o_sky = (2 * sky + sky) / 3
    pure = (o3 < 1e-4) & (ha > 0.1)
    m = r.matrix
    expect = ((2 * m[1, 1] + m[2, 1]) / 3 - k * m[0, 1]) * o3        # 留下的只有真的 OIII（R 裡的 OIII 沒扣）
    assert np.abs(o[pure] - o_sky - expect[pure]).max() < 1e-5      # 純 Ha 區：Ha 扣乾淨
    _h0, o_naive = db.formula_split(img, 0.0)
    assert np.median(o_naive[pure] - o_sky) > 0.01                  # 不扣的話 Ha 留在 OIII 裡
    assert np.allclose(h, img[0])


def test_dualband_step_in_chain():
    """實驗步驟：不在預設流程；加進去之後輸出 HOO（G＝B＝OIII）、只看 OIII／Ha。"""
    from pathlib import Path

    from apu_astro.studio import chain as ch
    img, ha, o3, _ = _scene(stars=0)
    src = ch.Source([Path("synthetic.fits")], image=img.astype(np.float32))
    assert "dualband" not in [s.kind for s in ch.default_steps(True)]
    for output in ("hoo", "oiii", "ha"):
        c = ch.Chain()
        c.set_source(src)
        c.steps = [ch.new_step("dualband", output=output)]
        out = c.evaluate(0, "full").state.layers["main"]
        assert out.shape == img.shape
        if output == "hoo":
            assert np.allclose(out[1], out[2]) and np.allclose(out[0], img[0])
        else:
            assert np.allclose(out[0], out[1]) and np.allclose(out[1], out[2])
