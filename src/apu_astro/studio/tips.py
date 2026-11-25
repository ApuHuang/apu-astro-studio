"""右側選項的滑鼠停留說明：這個選項做什麼、調太多或太少會有什麼反效果（給新手看）。

鍵＝(工具 kind, 控制項 key；沒有 key 的用控制項種類，例如 wheels)；介面在控制項沒有自己的 help 時用這裡的（tips.get）。
寫法：先一句效果，再一句「反效果／注意」。不提其他軟體。
"""

from __future__ import annotations

from .tools import T

TIPS: dict[tuple[str, str], T] = {
    # ------------------------------------------------------------------ 裁切與旋轉
    ("geometry", "auto_edges"): T(
        "找出四邊疊圖時對不齊、覆蓋不足的那幾排（顏色或亮度怪、或是 0）並裁掉。\n"
        "注意：邊緣本來就有很亮的星雲時偶爾會多裁一點；不滿意就關掉，自己畫裁切框。",
        "Finds rows/columns along the edges that are misaligned or poorly covered and crops them.\n"
        "Note: may crop a little extra when bright nebulosity reaches the edge; turn off and draw a box instead."),
    ("geometry", "box"): T(
        "在畫面上拖曳畫出要留下的範圍。\n注意：裁切放在最前面，去光梯度才不會被邊緣的怪像素帶偏。",
        "Drag on the image to choose what to keep.\nNote: crop first so bad edge pixels don't skew gradient removal."),
    ("geometry", "turns"): T("每格逆時針轉 90°，不會損失畫質。", "Rotates 90° counter-clockwise per step, lossless."),
    ("geometry", "flip_h"): T("左右鏡像。有些相機或望遠鏡（例如裝了對角鏡）拍出來是反的。",
                              "Mirror left–right; some setups record a mirrored image."),
    ("geometry", "flip_v"): T("上下鏡像。", "Mirror top–bottom."),
    # ------------------------------------------------------------------ 去光梯度
    ("gradient", "view"): T(
        "切換看結果、取樣位置（紅色＝當成星雲沒取樣）、背景模型、扣掉的部分。\n"
        "看「扣掉的」：如果看得出星雲的形狀，表示星雲也被當成光害扣掉了。",
        "Switch between result, sample cells (red = treated as nebula), the model and what was removed.\n"
        "If nebula shapes show up in “Removed”, nebula is being subtracted."),
    ("gradient", "method"): T(
        "多項式：單純的光害（一個方向慢慢變亮）最穩。彈性曲面：不規則、多方向的光害。\n"
        "反效果：彈性曲面太自由時會把大片暗淡星雲當成光害扣掉，背景出現一塊塊的暗斑。",
        "Polynomial: steady for simple one-direction gradients. Flexible: follows irregular light pollution.\n"
        "Side effect: too flexible a surface can eat large faint nebulae and leave dark blotches."),
    ("gradient", "degree"): T(
        "背景面可以彎幾次。1～2：單純的斜坡；3～4：有暗角或中間亮的。\n反效果：太高會跟著星雲彎，扣掉星雲。",
        "How many bends the model may have. 1–2 for a simple slope, 3–4 with vignetting.\n"
        "Side effect: too high follows the nebula and subtracts it."),
    ("gradient", "smooth"): T(
        "彈性曲面有多平滑。數字大比較平、比較安全。\n反效果：太小會貼著每個取樣格起伏，背景出現斑駁、星雲被吃掉。",
        "How smooth the flexible surface is; higher is flatter and safer.\n"
        "Side effect: too low follows every cell, leaving blotchy sky and eating nebula."),
    ("gradient", "protect"): T(
        "比背景面亮多少就不當成天空。數字小＝排除得多，保護暗淡星雲。\n反效果：太小會取不到樣，光害去不乾淨；太大會把星雲當天空扣掉。",
        "How much brighter than the model a cell may be and still count as sky. Lower protects faint nebula.\n"
        "Side effect: too low leaves too few samples; too high subtracts nebula."),
    ("gradient", "cell"): T(
        "每個取樣格多大。星場密、星雲小的時候用小格；整片星雲時用大格。\n反效果：太小會被星點和星雲干擾；太大跟不上變化快的光害。",
        "Size of each sample cell. Smaller for dense star fields, larger for frames full of nebula.\n"
        "Side effect: too small gets fooled by stars and nebula; too large misses fast-changing gradients."),
    ("gradient", "mode"): T(
        "相減：光害、月光（加在畫面上的光）。相除：暗角（沒有平場或平場不好）。\n反效果：選錯的話顏色會偏，亮處或暗處不平。",
        "Subtract for light pollution / moonlight (added light). Divide for vignetting (missing or poor flats).\n"
        "Side effect: the wrong one shifts colours and leaves bright or dark areas uneven."),
    ("gradient", "exclude"): T(
        "把星雲、星系、亮星周圍塗掉，這些地方不拿來量光害。右鍵拖曳擦掉。\n注意：塗太多會沒有地方取樣。",
        "Paint over nebulae, galaxies and bright-star halos so they aren't sampled. Right-drag erases.\n"
        "Note: painting too much leaves nothing to sample."),
    ("gradient", "brush"): T("筆刷的直徑（完整解析度的像素）。", "Brush diameter in full-resolution pixels."),
    # ------------------------------------------------------------------ 校色
    ("color_cal", "neutralize"): T(
        "讓天空背景三色一樣（灰色），去掉光害造成的偏色。\n反效果：整張都是星雲、找不到真正的天空時，會把星雲的顏色當偏色修掉。",
        "Makes the sky background neutral grey, removing colour casts from light pollution.\n"
        "Side effect: on frames full of nebula with no real sky, it may remove the nebula's colour."),
    ("color_cal", "balance"): T(
        "依星點顏色：用很多顆星的平均顏色校正，大部分情況夠用。\n"
        "色軌（實驗）：綠↔洋紅的偏色改用星排成的直線量，不受星雲、星場平均顏色影響；藍↔黃仍照星點顏色。\n"
        "不做：保留相機原本的顏色。雙峰／窄帶濾鏡通常不做（沒有標準答案）。",
        "From star colours: uses the average colour of many stars; fine in most cases.\n"
        "Stellar locus (experimental): measures the green–magenta cast from the line stars form, unaffected by "
        "nebulae; blue–yellow still from star colours.\nNone: keep the camera's colours. Usually off for "
        "dual-band / narrowband filters."),
    ("color_cal", "strength"): T(
        "100%＝完全照量到的倍率修；調低保留一點相機原本的顏色。\n注意：調低時星點顏色會跟著偏。",
        "100% applies the measured gains fully; lower keeps some of the camera's colour.\n"
        "Note: lower values leave star colours off as well."),
    # ------------------------------------------------------------------ 反摺積
    ("deconv", "iterations"): T(
        "還原星點與細節的次數，越多越銳利。\n反效果：太多會讓噪聲變尖、亮星周圍出現暗環或亮環。",
        "How many restoration passes; more is sharper.\n"
        "Side effect: too many sharpens noise and adds dark or bright rings around stars."),
    ("deconv", "psf"): T(
        "星點核心的大小（半高寬）。0＝從畫面裡的星自動量（分區、含橢圓），通常用自動就好。\n"
        "反效果：設太大會過度銳化，星點周圍出現暗環；太小幾乎沒效果。",
        "Star core FWHM. 0 measures it from the image per zone (including elongation); auto is usually best.\n"
        "Side effect: too large over-sharpens with dark rings; too small does little."),
    ("deconv", "round"): T(
        "用量到的橢圓形狀還原，追蹤、像差、傾斜造成的長星會變圓。\n注意：太亮的星不做（會振鈴）；關掉的話只用圓形的模糊。",
        "Restores with the measured elliptical shape so elongated stars become round.\n"
        "Note: very bright stars are skipped (they would ring); off uses a round blur only."),
    ("deconv", "stars"): T("星點要做多少。調低可以避免星點變得太小、太硬。",
                           "How much to apply on stars; lower keeps stars from getting too small and hard."),
    ("deconv", "nebula"): T("星雲、星系要做多少。\n反效果：太高時暗淡的星雲會出現顆粒感。",
                            "How much to apply on nebulae and galaxies.\nSide effect: too high makes faint nebula grainy."),
    ("deconv", "guard"): T(
        "訊號弱（接近背景）的地方少做，噪聲才不會被變尖。\n反效果：太高的話暗淡的星雲幾乎沒有銳化。",
        "Applies less where the signal is near the background so noise isn't sharpened.\n"
        "Side effect: too high leaves faint nebulae unsharpened."),
    ("deconv", "protect"): T(
        "很亮、飽和的星不做反摺積（它們最容易出現暗環、甜甜圈）。\n通常保持打開。",
        "Skips very bright and saturated stars, which are the most prone to dark rings.\nUsually leave it on."),
    # ------------------------------------------------------------------ AI 降噪
    ("ai_denoise", "amount"): T(
        "100%＝完全用 AI 的結果；保留一點原圖會有比較自然的顆粒。\n反效果：太高時背景過度平滑、像塑膠，最暗的星可能被抹掉一些。",
        "100% uses the AI result fully; keeping some of the original looks more natural.\n"
        "Side effect: too high looks plastic and may remove some of the faintest stars."),
    ("ai_denoise", "mottle"): T(
        "縮小一半再跑一次 AI，去掉一塊塊的大顆噪聲（斑駁）。只在完整解析度做。\n反效果：可能把很淡的大片星雲結構抹平一點；出圖時間多一些。",
        "Runs the AI again at half size to remove blotchy large-scale noise. Full resolution only.\n"
        "Side effect: may flatten very faint large structures slightly; export takes longer."),
    ("ai_denoise", "chroma"): T(
        "背景的彩色小點（綠點、紅點）抹平，亮度細節不動。只在完整解析度做。\n反效果：很小的彩色結構（例如小的發射星雲結）顏色會變淡。",
        "Smooths coloured speckles in the background without touching luminance detail. Full resolution only.\n"
        "Side effect: very small colourful structures may lose some colour."),
    # ------------------------------------------------------------------ 雙峰分離
    ("dualband", "leak"): T(
        "OIII 色版裡要扣掉多少 Ha 漏過來的光。切到「只看 OIII」調到只有 Ha 的細絲剛好消失。\n"
        "反效果：太多會出現黑洞或負值（變黑的區塊）；太少 OIII 圖裡還看得到 Ha 的形狀。",
        "How much leaked Ha to subtract from OIII. Switch to “OIII only” and raise until Ha-only filaments vanish.\n"
        "Side effect: too much leaves black holes; too little leaves Ha shapes in the OIII image."),
    ("dualband", "output"): T(
        "HOO：Ha 給紅色、OIII 給綠和藍（一般的雙峰配色）。只看 OIII／只看 Ha：調漏光或檢查用。",
        "HOO: Ha to red, OIII to green and blue (the usual dual-band palette). OIII / Ha only: for tuning or checking."),
    # ------------------------------------------------------------------ 去星
    ("star_split", "threshold"): T(
        "多亮才算星（噪聲的幾倍）。數字小會抓到更暗的星。\n反效果：太小會把星雲的亮點、細絲當成星挖掉；太大暗星留在無星圖上。",
        "How bright (in noise units) a star must be. Lower finds fainter stars.\n"
        "Side effect: too low removes nebula knots and filaments; too high leaves faint stars behind."),
    ("star_split", "grow"): T(
        "挖掉的範圍再往外擴多少。無星圖上留下星暈、一圈殘影時調大。\n反效果：太大的話密集星場裡被補平的面積變多，星雲細節變糊。",
        "How far to extend each star's removal area. Increase if halos or rings remain.\n"
        "Side effect: too large flattens more of dense star fields and blurs nebula detail."),
    ("star_split", "ai_fill"): T(
        "用周圍的樣子補星點的洞；關掉用平滑的內插。沒有 AI 模型時自動用內插。",
        "Fills star holes from their surroundings; off uses smooth interpolation (also used without the AI model)."),
    ("star_split", "texture"): T(
        "補過的洞裡加上跟周圍一樣的噪聲顆粒，拉伸後才不會看到一個個光滑的圓點。\n通常保持打開。",
        "Adds noise grain matching the surroundings into filled holes so they don't show as smooth dots after "
        "stretching.\nUsually leave it on."),
    ("star_split", "fringes"): T(
        "亮星一邊紅一邊青、外圍一圈紅（色差、大氣色散）時，把每顆星的顏色在小範圍內平均。\n反效果：雙星或很靠近的不同色星，顏色會混在一起。",
        "Evens out red/cyan fringes on bright stars (chromatic aberration, dispersion) while keeping each star's "
        "colour.\nSide effect: close pairs of different colours may blend."),
    ("star_split", "spikes"): T(
        "每顆亮星量出星暈大小和繞射芒長度，一起去掉（沒有繞射芒時自動略過）。\n反效果：亮星剛好在星雲上時，周圍一圈星雲可能被補平。",
        "Measures and removes bright stars' halos and diffraction spikes too (skipped when there are none).\n"
        "Side effect: around bright stars sitting on nebula, a ring of nebula may be flattened."),
    # ------------------------------------------------------------------ 降噪
    ("denoise", "amount"): T(
        "降噪多強。依畫面量到的噪聲自動決定門檻，強的結構幾乎不受影響。\n反效果：太強時暗淡的星雲和小星會被抹平，畫面像水彩。",
        "Overall strength; thresholds follow the measured noise so strong structure is mostly untouched.\n"
        "Side effect: too strong smears faint nebula and small stars into a watercolour look."),
    ("denoise", "luminance"): T(
        "亮度顆粒要去多少（相對於自動量到的）。\n反效果：太高細節變糊；太低顆粒留著。",
        "How much luminance grain to remove, relative to the measured noise.\n"
        "Side effect: too high blurs detail; too low leaves grain."),
    ("denoise", "chroma"): T(
        "彩色雜點要去多少。彩色雜點比顆粒難看，可以比亮度調高一點。\n反效果：太高時小星、小星雲結的顏色會變淡。",
        "How much colour speckle to remove; can usually go higher than luminance.\n"
        "Side effect: too high fades the colour of small stars and knots."),
    # ------------------------------------------------------------------ 拉伸
    ("stretch", "method"): T(
        "自動：照畫面的噪聲和背景自動決定，通常最好看。GHS：可以細調哪個亮度範圍拉開。\n"
        "保色：三色等比例拉伸，星點和星雲顏色比較飽和。STF：快速、比較硬的拉伸。",
        "Auto: decided from the noise and background, usually the best start. GHS: fine control over which "
        "brightness range gets contrast.\nColour-preserving: stretches channels together for richer colour. "
        "STF: a quick, harder stretch."),
    ("stretch", "strength"): T(
        "拉多深。數字大暗淡的星雲更明顯。\n反效果：太深時背景噪聲、去光梯度的殘留也一起變明顯。",
        "How deep to stretch; higher reveals more faint nebula.\n"
        "Side effect: too deep also reveals background noise and gradient residue."),
    ("stretch", "background"): T(
        "拉伸後天空背景的亮度。\n反效果：太亮畫面灰灰的、噪聲明顯；太暗暗淡的星雲會掉進黑色裡。",
        "Brightness of the sky after stretching.\n"
        "Side effect: too bright looks washed out and noisy; too dark hides faint nebula."),
    ("stretch", "bg_color"): T(
        "背景保留多少原本的顏色。0＝背景完全中性灰；100%＝保留（例如整片的紅色氫氣）。\n反效果：太高時去光梯度沒去乾淨的偏色也會留下來。",
        "How much colour the background keeps. 0 = neutral grey; 100% keeps it (e.g. widespread red hydrogen).\n"
        "Side effect: too high also keeps leftover colour casts from gradients."),
    ("stretch", "linked"): T(
        "三色用同一條曲線拉伸，顏色比例不變。關掉的話三色分開拉，偏色會被拉掉，但顏色也會變淡、變怪。",
        "Stretches all channels with one curve so colour ratios stay. Off stretches each channel separately, "
        "removing casts but often fading or shifting colours."),
    ("stretch", "ghs_d"): T("拉伸的總量。數字大越亮。\n反效果：太大時亮的核心會過曝。",
                            "Total stretch; higher is brighter.\nSide effect: too high clips bright cores."),
    ("stretch", "ghs_b"): T(
        "數字大：對稱點附近集中拉開、其他地方較少；數字小：整體比較平均。\n反效果：太大時亮部和暗部的層次變少。",
        "Higher concentrates contrast around the symmetry point; lower spreads it out.\n"
        "Side effect: too high flattens shadows and highlights."),
    ("stretch", "ghs_sp_auto"): T("把對比集中的位置放在背景的亮度（通常最合適）。",
                                  "Puts the contrast focus at the background level (usually best)."),
    ("stretch", "ghs_sp"): T("對比集中在哪個亮度。通常放在背景稍微上面一點。",
                             "Which brightness gets the most contrast; usually just above the background."),
    ("stretch", "ghs_lp"): T("這個亮度以下幾乎不拉，保護暗部（背景噪聲不被拉亮）。\n反效果：太高暗淡星雲也不拉了。",
                             "Below this level barely stretches, protecting the background.\n"
                             "Side effect: too high also leaves faint nebula dark."),
    ("stretch", "ghs_hp"): T("這個亮度以上幾乎不拉，保護亮的核心不過曝。\n反效果：太低亮部變得平平的。",
                             "Above this level barely stretches, protecting bright cores.\n"
                             "Side effect: too low makes highlights flat."),
    ("stretch", "ghs_color"): T("各色版：三色分開套曲線（顏色會變淡）。保色：三色等比例，顏色比較濃。",
                                "Per channel: curve on each channel (colours fade). Preserve: channels together, "
                                "richer colour."),
    ("stretch", "beta"): T("保色拉伸的量，數字大越亮。\n反效果：太大時亮星和核心顏色會過飽和、過曝。",
                           "Amount of colour-preserving stretch; higher is brighter.\n"
                           "Side effect: too high oversaturates and clips bright stars and cores."),
    ("stretch", "stf_target"): T("拉伸後背景的目標亮度。\n反效果：太高畫面灰、噪聲明顯。",
                                 "Target background brightness.\nSide effect: too high looks grey and noisy."),
    # ------------------------------------------------------------------ 調色
    ("color_grade", "wheels"): T(
        "分別調暗部、中間調、亮部的色調：拖中間的點往某個顏色偏，外圈調深淺。\n反效果：暗部加色很容易讓背景噪聲變成彩色。",
        "Tint shadows, midtones and highlights separately: drag toward a hue.\n"
        "Side effect: tinting shadows easily colours the background noise."),
    ("color_grade", "vibrance"): T(
        "只加強原本不飽和的顏色，已經很鮮豔的地方不太變（比飽和度自然）。\n反效果：太高時淡淡的背景色斑也會被加強。",
        "Boosts muted colours more than vivid ones (more natural than saturation).\n"
        "Side effect: too high also boosts faint background blotches."),
    ("color_grade", "saturation"): T(
        "所有顏色一起加強或減弱。\n反效果：太高星點顏色怪、背景噪聲變成彩色雜點。",
        "Boosts or reduces all colours equally.\nSide effect: too high gives odd star colours and colourful noise."),
    ("color_grade", "protect"): T(
        "暗的背景少加飽和，避免背景噪聲變成彩色雜點。\n反效果：太高時暗淡星雲也不太加飽和。",
        "Adds less saturation in the dark sky so noise doesn't turn into colour speckles.\n"
        "Side effect: too high also mutes faint nebula."),
    ("color_grade", "palette"): T(
        "窄帶合成（SHO、HOO）常用的配色，例如把綠色轉成金色。寬頻（一般彩色相機）不要用。",
        "Common narrowband palettes, e.g. turning green into gold. Don't use on broadband images."),
    ("color_grade", "scnr"): T(
        "去掉多出來的綠色（天體幾乎沒有綠色的）。\n反效果：太高時 OIII 的青綠色也會被吃掉、整體偏紫。",
        "Removes excess green (almost nothing in space is green).\n"
        "Side effect: too high also removes teal OIII and turns things magenta."),
    ("color_grade", "sel_on"): T("只調整某一種顏色（例如只讓藍色反射星雲更藍）。",
                                 "Adjust only one colour range (e.g. make blue reflection nebula bluer)."),
    ("color_grade", "sel_hue"): T("要調整的顏色（色相角度）。可以用滴管在畫面上點。",
                                  "The hue to adjust; use the eyedropper to pick it from the image."),
    ("color_grade", "sel_width"): T("影響的色相範圍。\n反效果：太寬會影響到旁邊的顏色。",
                                    "How wide a hue range is affected.\nSide effect: too wide spills into neighbouring colours."),
    ("color_grade", "sel_shift"): T("把這個顏色往別的色相轉。", "Rotates the selected colour toward another hue."),
    ("color_grade", "sel_sat"): T("這個顏色的飽和度。", "Saturation of the selected colour."),
    ("color_grade", "sel_light"): T("這個顏色變亮或變暗。\n反效果：太多會在邊界出現不自然的亮暗。",
                                    "Lightens or darkens the selected colour.\nSide effect: too much leaves harsh edges."),
    ("curves", "curves"): T(
        "拖曳曲線上的點：往上變亮、往下變暗；S 形增加對比。\n反效果：太陡的地方噪聲變明顯，太平的地方層次不見。",
        "Drag points up to brighten, down to darken; an S-curve adds contrast.\n"
        "Side effect: steep parts reveal noise; flat parts lose detail."),
    # ------------------------------------------------------------------ 銳化與局部對比
    ("sharpen", "detail"): T(
        "加強 1～2 px 的細結構（星雲的細絲）。\n反效果：太高背景噪聲變尖、亮星周圍有暗邊。",
        "Enhances 1–2 px fine structure such as filaments.\nSide effect: too high sharpens noise and darkens star edges."),
    ("sharpen", "structure"): T(
        "加強 4～16 px 的星雲層次（立體感）。\n反效果：太高亮暗交界出現光暈、畫面像 HDR 照片。",
        "Enhances 4–16 px nebula structure (depth).\nSide effect: too high adds halos at edges and an over-processed look."),
    ("sharpen", "hdr"): T(
        "壓住太亮的核心（例如獵戶座、仙女座中心），讓裡面的層次看得到。\n反效果：太高核心變灰、對比太平。",
        "Compresses very bright cores (e.g. M42, M31) so their detail shows.\nSide effect: too high makes cores grey and flat."),
    ("sharpen", "threshold"): T(
        "比噪聲小幾倍的起伏不加強，避免把噪聲銳化。\n反效果：太高的話暗處的細節也不加強。",
        "Variations smaller than this many noise sigmas aren't enhanced, so noise isn't sharpened.\n"
        "Side effect: too high leaves faint detail unsharpened."),
    ("sharpen", "protect_stars"): T(
        "星點不加強，避免星點變硬、周圍出現暗環。通常保持打開。",
        "Leaves stars alone so they don't harden or get dark rings. Usually leave it on."),
    # ------------------------------------------------------------------ 合成星點
    ("star_merge", "mode"): T(
        "濾色：星點疊在星雲上不會過曝，看起來比較自然。相加：星點比較亮，但亮的星雲上的星可能過曝。",
        "Screen: stars blend without clipping and look natural. Add: brighter stars, but they may clip on bright "
        "nebula."),
    ("star_merge", "brightness"): T("星點放回來的亮度。調低可以讓星雲更突出。",
                                    "Brightness of the stars put back; lower makes the nebula stand out."),
    ("star_merge", "reduce"): T(
        "把星點縮小。\n反效果：太高時星點邊緣不自然，星點下面補過的地方也可能露出來。",
        "Shrinks the stars.\nSide effect: too high gives unnatural edges and may reveal the filled holes underneath."),
    ("star_merge", "saturation"): T("星點的顏色濃淡。\n反效果：太高星點顏色不真實、出現色邊。",
                                    "Colour intensity of stars.\nSide effect: too high looks unreal with colour fringes."),
    ("star_merge", "demagenta"): T(
        "窄帶合成（SHO、HOO）的星點常常偏紫，往中性拉回。\n反效果：寬頻影像上會讓本來偏紫紅的星失去顏色。",
        "Narrowband stars often turn magenta; this pulls them toward neutral.\n"
        "Side effect: on broadband images it drains genuinely reddish-purple stars."),
    # ------------------------------------------------------------------ 作用範圍（遮罩，每一步共用）
    ("mask", "mode"): T(
        "這一步只作用在哪裡：整張、亮部、暗部、某個亮度範圍、星點、某個顏色、或自己畫。\n"
        "上方切到「遮罩」可以看到範圍（紅色）。",
        "Where this step applies: everything, bright or dark areas, a brightness range, stars, a colour, or a "
        "painted area.\nSwitch the view to Mask to see it in red."),
    ("mask", "lo"): T("亮度從多少開始算進範圍（0＝最暗，1＝最亮）。",
                      "Brightness where the area starts (0 = darkest, 1 = brightest)."),
    ("mask", "hi"): T("亮度到多少為止。", "Brightness where the area ends."),
    ("mask", "pick"): T("在畫面上點一下，選那個顏色當範圍。", "Click the image to use that colour as the area."),
    ("mask", "hue"): T("範圍的顏色（色相角度）。", "Hue of the area."),
    ("mask", "width"): T("包含多寬的色相。\n反效果：太寬會連旁邊的顏色一起選進來。",
                         "How wide a hue range is included.\nSide effect: too wide picks up neighbouring colours."),
    ("mask", "brush"): T("在畫面上塗出範圍，右鍵拖曳擦掉。", "Paint the area on the image; right-drag erases."),
    ("mask", "feather"): T(
        "範圍的邊緣柔化多少，效果才不會在邊界突然斷掉。\n反效果：太大的話範圍外面也會被影響一點。",
        "How much to soften the area's edge so the effect fades in.\nSide effect: too much spills outside the area."),
    ("mask", "invert"): T("反過來：作用在範圍以外的地方。", "Apply outside the area instead."),
}


def get(kind: str, key: str) -> T | None:
    return TIPS.get((kind, key))
