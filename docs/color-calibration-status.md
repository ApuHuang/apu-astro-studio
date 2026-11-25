# 校色升級：雙峰分離與寬頻色軌（現況，2026-11-24）

合成資料這條線到此收尾，下一階段是實拍驗證。程式在 `feat/dualband-unmix` 分支，**都還沒接進 Studio 的流程**。

## 雙峰 Ha／OIII 線性分離（`src/apu_astro/studio/dualband.py`）

| 方法 | 做什麼 | 適用條件 | 已知偏差（合成） |
|---|---|---|---|
| `unmix`（3×2 加權最小平方） | 響應矩陣 M＝Q·diag(t) 分出 Ha、OIII，殘差圖 1 個自由度 | 矩陣對；t（每條線的整體通量）不可靠時只扣串擾、不管 Ha:OIII 比例 | 矩陣正確時無偏；噪聲放大 0.96～1.01 倍 |
| 殘差圖 | 標出不在兩欄平面上的訊號 | 窄通帶下星點不會被標出；寬頻漏光、解馬賽克假色、各色 PSF 不同會被標出 | 看不到平面內的矩陣誤差（串擾誤差就在平面內） |
| 下包絡斜率 | Ha 分亮度組，看 OIII p05 的斜率 | **負斜率可信**＝G/B 的 Ha 串擾高估。正斜率要每個亮度組都有純 Ha 才代表低估 | 矩陣正確、純 Ha 15% 時也有 +0.13～+0.33 |
| 高通結構相關 | 高通後 OIII 對 Ha 的斜率 | **只在有單色標準答案時有意義**（跟答案比） | 矩陣正確時隨 Ha／OIII 細結構相關 ρ 變大：ρ＝0.3／0.6／0.9 為 +0.11／+0.21／+0.31 |
| (b) `fit_response` | 用單色 Ha、OIII master 當答案反推實測矩陣 | 兩邊對齊（相似變換＋畸變）、星點大小一致、只用高面亮度發射區、背景 3 階 | 合成：欄內比例誤差 ≤0.001。連續光、[NII] 會讓欄的大小偏（[NII] 不影響欄內比例） |
| (c) `structure_tail`（自我校準 Ha 欄） | 分塊 SVD，用一維的塊、R 端聚成一團的那群 | 畫面裡要有純 Ha 的區域；**只當檢查** | 留出 35 個：中位數 0.002～0.003；**兩個方向都有**（最大 −0.058：CFA＋陡紋理；+0.037：CFA＋全部不利因素）；非 CFA 系統性偏 R。沒有純 Ha 區時偏 0.012～0.045，**看不出來** |
| `choose_ha_direction` | 選 Ha 欄方向 | 實測矩陣 ＞ QE 曲線 ＞ 自我校準（標成未驗證） | — |
| `combine_targets` | 跨目標累積 (c) | **只報告分布，不自動取值**（偏差兩邊都有，取極值會選到離群） | — |

其他：
- `structure_mode`（取方向分布的峰值）與 `cone_edge`（錐的邊緣）只當對照。峰值法在 ρ≥0.6、純 Ha 15% 時偏 0.17～0.22；錐的邊緣要先把背景扣乾淨。
- 開檔順序（之後接進 Studio 時）：讀檔 → `psf.align_channels` → 雙峰分離 → 步驟鏈。讀檔時唯一的相除是整張除同一個數（不改三色比例）。去光梯度的「相除」在步驟鏈裡。
- **接進 Studio 的條件**：實拍驗證通過之前不接；要接就做成預設關閉的實驗開關。驗證通過後整個模組（只依賴 numpy、JSON）搬到 Photons，取代 `_write_dual_band` 的簡單擷取，Studio 與 Photons 才會得到同一份 Ha／OIII。
- 感光元件 QE 表 `src/apu_astro/assets/dualband_sensors.json` 還是空的（等相機、濾鏡型號）。

### 待實拍驗證

工具：`tools/validate_dualband.py --dual <雙峰彩色 master> --ha <單色 Ha> --oiii <單色 OIII> [--qe ...|--sensor ...] [--continuum <連續光濾鏡 master>]`

1. (a) 分離後的 OIII／Ha 對單色答案的殘差，比 Photons 簡單擷取好多少
2. (b) 實測矩陣的欄內比例 vs QE 曲線
3. (c) 自我校準 vs (b)：實拍資料的偏差方向與大小（合成兩邊都有）
4. 實測噪聲放大（天空區）
5. 連續光：沒有連續光濾鏡的 master 時量不到星雲裡的佔比（寬頻 RGB 跟 Ha、OIII 共線，不能用）；星點估的帶寬比只給靈敏度
6. Ha 殘差裡的 [NII] 結構（兩邊濾鏡帶寬不同時）——不是串擾

## 寬頻恆星色軌白平衡（`src/apu_astro/studio/locus.py`）

- 孔徑測光（半徑依三色最大 FWHM、局部背景環、排除飽和／邊緣／低 SNR）、curve of growth、色軌總最小平方擬合＋bootstrap
- 色偏軸（垂直色軌）每張自己量；色溫軸（沿色軌）要外部基準 `along_ref`
- 合成：色偏軸誤差 <0.01 mag（含 R 的 FWHM 大 15%、梯度＋通道偏移、紅化）；黑體色軌偏離直線 0.0001 mag、紅化夾角 0.81°（假設的穿透帶）
- **基準要用同一套篩選（SNR、飽和）的星累積**：篩選本身偏某些顏色，用全部星的中位數差 0.034 mag
- Processing 的 R/G 1.07、B/G 1.00 是**混合樣本**（多套器材、含 X-Trans），只能當參考值
- 待做：實拍驗證、`ColorCalibration` 加 `locus` 模式（第 2 階段）、濾鏡設定檔與經驗累積、匯出 FITS 的 APUWB* 關鍵字；
  Photons 要補 RA／DEC、AIRMASS、SATLEVEL、Fuji 的 WBGAINR／B（交接清單在本機）

## 環境

`tools/deps.py`：Studio 的 `.venv` 裝 `packaging/constraints.txt` 寫的組件標籤版（`pin`），不跟著組件工作目錄的分支走；
`editable` 退回。合成測試裡的 CFA 用 Photons 的 `debayer.bilinear`（v0.4.1）。
