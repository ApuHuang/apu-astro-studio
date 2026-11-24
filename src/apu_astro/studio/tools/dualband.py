"""雙峰分離（實驗）：彩色相機＋雙峰濾鏡（Ha＋OIII）的 master → HOO。

預設流程不用（選單「拉伸前」裡才有）。公式在 studio/dualband.py 的 formula_split：
Ha ＝ R；OIII ＝ (2G＋B)/3 − k·(R − 天空)。k（扣除 Ha 漏光）預設 0.23（ASI183MC＋ALP-T 的粗估），
可以切到「只看 OIII」用眼睛調：只有 Ha 的細絲在 OIII 裡剛好消失、又沒有變黑，就對了。
要放在流程最前面（三色對齊在開檔時已經做過；去光梯度的「相除」之前）。
"""

from __future__ import annotations

import numpy as np

from .. import dualband as db
from . import T, Ctx, Tool, choice, register, slider


class DualBandSplit(Tool):
    kind = "dualband"
    cost = "cheap"
    title = T("雙峰分離（實驗）", "Dual-band split (experimental)")
    help = T("彩色相機加雙峰濾鏡（Ha＋OIII）時，把 Ha、OIII 分開再組成 HOO。綠、藍像素在 Ha 的波長也有一點響應，"
             "OIII 裡會混到 Ha：「扣除 Ha 漏光」調到只有 Ha 的細絲在 OIII 裡剛好消失、又沒有變黑。"
             "放在流程最前面；之後不要再做校色。",
             "For a colour camera with a dual-band (Ha + OIII) filter: separates Ha and OIII and builds HOO. "
             "Green and blue pixels respond a little at Ha, so OIII picks up some Ha: raise “Remove Ha leak” until "
             "Ha-only filaments just vanish from OIII without turning dark. Put this first; skip colour calibration.")
    phase = "linear"
    icon = "color"
    maskable = False
    auto_layer = "main"

    def defaults(self) -> dict:
        return {"leak": db.DEFAULT_LEAK, "output": "hoo"}

    def controls(self) -> list[dict]:
        return [
            slider("leak", T("扣除 Ha 漏光", "Remove Ha leak"), 0, 0.6, 0.01, "{:.2f}",
                   help=T("OIII ＝ (2G＋B)/3 − 這個值 ×（R − 天空）。0＝不扣（舊的做法）。",
                          "OIII = (2G+B)/3 − this × (R − sky). 0 = no correction (the old way).")),
            choice("output", T("輸出", "Output"), [("hoo", T("HOO", "HOO")),
                                                  ("oiii", T("只看 OIII（調漏光用）", "OIII only (for tuning)")),
                                                  ("ha", T("只看 Ha", "Ha only"))]),
        ]

    def apply(self, img: np.ndarray, params: dict, ctx: Ctx, linear: bool) -> np.ndarray:
        if img.shape[0] < 3:
            return img
        whole = ctx.whole(img)
        sky_r = ctx.stat(("dualband_sky", ctx.layer), lambda: float(np.median(whole[0][::4, ::4])))
        ha, o3 = db.formula_split(img, float(params.get("leak", db.DEFAULT_LEAK)), float(sky_r))
        out = params.get("output", "hoo")
        if out == "oiii":
            return np.stack([o3, o3, o3])
        if out == "ha":
            return np.stack([ha, ha, ha])
        return np.stack([ha, o3, o3])


register(DualBandSplit())
