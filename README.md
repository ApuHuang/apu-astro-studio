# APU Astro

挑片 → 疊圖 → 後製，一套做完的天文攝影軟體（Windows、macOS）。

挑片、疊圖用 [APU Pick](https://github.com/ApuHuang/apu-pick)、[APU Photons](https://github.com/ApuHuang/apu-photons) 的核心；
後製是自己的「**後製工作室**」，每一步都能回頭改，只借用 [APU Processing](https://github.com/ApuHuang/apu-processing) 的部分演算法。給買不起付費軟體、插件的人：免費、順手、預設就好看。

## 特色

**一條龍**

- 挑片做完按「**送去疊圖**」，保留的片直接加進疊圖，不用先搬檔；疊圖做完按「**送去後製**」，
  同一套器材的多個濾鏡直接合成 HOO／SHO／RGB
- 三個步驟也都能單獨用；處理參數跟三個獨立版共用同一份設定

**挑片**

- 量測每張的星點大小、離心率、星點數、背景、訊噪比，依分數自動分保留與淘汰，門檻怎麼調結果即時更新
- 清單右邊看選到的那一張：**預覽**（點一下看 1:1）、**資訊**（拍攝資料、分數怎麼算出來、跟同組比）、
  **直方圖**（拉伸前後、分色或亮度）、**像場**（九宮格或四邊形：看感光元件有沒有傾斜、有沒有場曲）
- 按停止時量好的片會留著，之後「量測新檔案」只補沒量過的；拍攝中可以開「監看資料夾」，新片進來自動量
- **整理檔案**：混了多台相機、濾鏡、曝光的資料夾，依勾選的參數搬進子資料夾，可以復原

**疊圖**

- light 與 dark、flat、bias 一起加入，自動分類、配對、校正、對齊、整合；有 NVIDIA 顯示卡時用 GPU
- 抑制亮星旁的暗環、選用的畸變修正（廣角鏡頭、合併不同器材）、Drizzle、多個濾鏡與多晚
- 快取用了多少空間看得到，可以一鍵清除

**後製工作室**

- **圖層清單，畫面一律顯示成品**：步驟由上往下排成圖層，眼睛開關、隨時回頭修改，只重算受影響的圖層；
  拖滑桿時先看正在調的那一層，放手後換回成品
- **兩個預設集**：「標準」是 裁切 → 去光梯度 → 校色 → 去星 → 無星圖與星點分開拉伸 → 調色 → 合成星點（開新影像用它，調起來快）；
  「阿噗流程」再加上反摺積、AI 降噪（去星後只做無星圖）、銳化、降噪。調好的流程可以存成自己的預設集
- **先看快速預覽，停手後換完整解析度**；框一塊「預覽區」，幾秒就用完整解析度看到那一塊的成品
- **去光梯度**：看得到扣掉了什麼（殘差圖），星雲用筆刷排除，平滑或彈性的背景模型
- **校色與調色**：滴管點選中性色、三色輪、自然飽和度、窄帶色盤（哈伯色調等）
- **反摺積**：量出畫面各區的星點形狀再修，星點變圓、亮星不會出現甜甜圈
- **AI 降噪**：用作者自己拍的資料訓練，**沒有使用任何付費軟體的輸出**。背景乾淨、不留一顆顆的點和色斑，暗星保留下來
- **去星、分開拉伸、合成星點**：無星圖可以單獨拉伸，補過的地方帶有這張圖自己的噪聲紋理，強拉伸也看不出補痕，
  星雲的纖維會保留；星點和星雲各自拉伸再合回去，縮星後露出來的地方也不會有一個個圓斑。
  去星不使用任何人的無星圖或付費軟體的輸出
- **遮罩**：亮部、暗部、亮度範圍、星點、顏色、手畫，可以羽化、反轉，套在任何一步
- 讀 XISF（WBPP 的 master，含壓縮格式）、FITS、TIFF；存 PNG／JPEG（附 sRGB 色彩描述）、16-bit TIFF、
  線性浮點 FITS（可以再拿去別的軟體處理），可以加浮水印
- 專案檔（`.apuastro`）存下整條步驟鏈，下次打開接著改
- 介面可以切換繁體中文 / English

## 下載

到 [Releases 頁面](../../releases/latest) 下載，不用另外安裝 Python：

- Windows 10 / 11（64 位元）：`APUAstro-版本-win64.zip`
- Mac（Apple 晶片，M1 以後）：`APUAstro-版本-macos-arm64.zip`
- Mac（Intel）：`APUAstro-版本-macos-x86_64.zip`

**Windows**：在 zip 上按右鍵 →「全部解壓縮」，雙擊 `APUAstro.exe`。出現「Windows 已保護您的電腦」時，按「其他資訊」→「仍要執行」
（程式沒有購買數位簽章）。

有 NVIDIA 顯示卡時疊圖與後製會用它加速，GPU 需要的檔案程式都帶了，不用另外安裝 CUDA，電腦上裝的 CUDA 版本也不影響；
AI 降噪可以用任何支援 DirectX 12 的顯示卡。沒有獨立顯示卡也能用，只是比較慢。

**Mac**：解壓縮後把 `APUAstro.app` 拖到「應用程式」。程式沒有購買 Apple 的開發者簽章，第一次打開會被擋下來：
到「系統設定 → 隱私權與安全性」，往下找到 APUAstro 那一行按「強制打開」。
Mac 版沒有顯示卡加速（疊圖、後製、AI 降噪都用 CPU），功能一樣、速度比有 NVIDIA 顯示卡的 Windows 慢。

有新版本時，視窗左上角版號旁邊會出現「↓ 新版」，按一下用瀏覽器下載。程式只會連到 GitHub 查版本、一天最多一次，
不會自己下載或更新；不想檢查的話，在版號上按右鍵，取消「開啟時檢查新版本」。

程式遇到沒預期到的錯誤時會跳出訊息，並把詳細內容記在 `error.log`（Windows：`%APPDATA%\APU Astro\error.log`），
回報問題時請附上這個檔案。

## 使用方式

- 左邊三個步驟：**挑片 › 疊圖 › 後製**（Alt+1／2／3 切換）
- 檔案或資料夾可以直接拖進視窗，交給目前這一步
- 後製：開檔後自動用建議流程處理；左邊選步驟、右邊調參數，停手後自動更新
- 「對照」：左邊原圖、右邊成品，拖曳中間的線比較；游標停在影像上，右下角顯示那個像素的線性值
- 滑桿右邊的數字點一下可以直接輸入；挑片清單 K 強制保留、X 強制淘汰、A 改回自動
- 快捷鍵：Ctrl+O 開啟／加入、Ctrl+S 存檔（後製）、Ctrl+0 符合視窗、Ctrl+1 100%

## 關於 AI 降噪

模型是用作者自己拍的照片訓練的（Noise2Noise）：同一個目標的 sub 分成幾組各自疊圖，同一片天空、不同的噪聲，
互相當答案，不需要「乾淨的標準答案」；再加上從實拍資料取出的真實噪聲，讓模型學到實際的噪聲質感。
不使用任何付費軟體（例如 BlurXTerminator、StarXTerminator、NoiseXTerminator）的輸出當訓練目標。
訓練與檢查的工具在 `tools/ai/`。

## 開發

```
python -m venv .venv
.venv\Scripts\python -m pip install PySide6 pyqtgraph pytest pyinstaller matplotlib onnxruntime-directml lz4 zstandard
.venv\Scripts\python -m pip install -e ..\astro-light-selector -e "..\ApuPhotonsUtility[gpu]" -e "..\APU Processing"
.venv\Scripts\python -m pip install -e . --no-deps
.venv\Scripts\python -m apu_astro          # 執行
.venv\Scripts\python -m pytest -q          # 測試
.venv\Scripts\python packaging\build_exe.py  # 打包試用 → dist\APUAstro-<版本>-win64.zip（發布用的在 GitHub 上打包，見下面）
```

需要 APU Pick、APU Photons、APU Processing 三個 repo 放在同一層，用 editable 安裝，各自切到
`packaging/constraints.txt` 寫的版本（`apu-pick==…` 那三行；打包前會檢查，版本不一樣就停下來）。
換過分支或版本後要重新 `pip install -e`，pip 記的版號才會更新。
也可以用 `.venv\Scripts\python tools\deps.py pin` 照 `constraints.txt` 從三個 repo 的標籤安裝（不跟著工作目錄的分支變）；
打包的冒煙測試會從 Photons repo 取出安裝那個版本的測試產生器。
matplotlib 只是打包時要有（astropy 的打包規則會載入它的繪圖模組），不會包進程式。

推到 master 和每個 PR 都會在 GitHub 上跑測試（Windows、macOS）。打包與測試用的套件版本鎖在
`packaging/constraints.txt`（`pip install -c packaging/constraints.txt ...`）；三個組件在雲端從 GitHub 的
`v<版本>` 標籤安裝，標籤也是從這個檔讀的，換版本只改這裡。

**打包與發布**：Windows 版、Mac 版都在 GitHub 上打包（`windows.yml`、`macos.yml`）：從標籤安裝三個組件、跑測試、打包，再把打包好的
程式實際跑一次。到 Actions 頁面選 Windows build 或 macOS build，按 Run workflow（或用 `gh workflow run windows.yml`）：

- `release` 填標籤（例如 `v0.6.1`）：打包那個標籤，zip 加到那個 Release。標籤和 Release 要先建好，Release 先存成草稿
- `release` 留空：打包選的那個分支，zip 在那次執行頁面最下面的 Artifacts，拿來試用

GitHub 的 Windows 主機沒有 NVIDIA 顯示卡，打包後的測試只跑得到 CPU。**草稿公開之前，要在有 NVIDIA 顯示卡的電腦上補跑一次**：
下載 Windows 的 zip、解壓縮，在 `APUAstro.exe` 那個資料夾開 PowerShell 執行下面幾行。`D:\light` 換成自己的資料夾：
放 10 張左右的 light，再加同一組的 dark（放在同一層，不要放子資料夾），才測得到用顯示卡建 master dark。
每個檔案都會量星點，量不到就算失敗；dark 的熱點太少時會卡在這裡，那就只放 light。

```powershell
$out = New-Item -ItemType Directory "$env:TEMP\apu-smoke-$(Get-Random)"
$env:CUPY_CACHE_DIR = "$out\kernels"    # 全新的資料夾：顯示卡的程式才會重新編譯，不沿用以前編好的
$env:CUDA_PATH = ''                     # 這行和下一行把電腦上裝的 CUDA 藏起來，只用程式自己帶的
$env:PATH = ($env:PATH -split ';' | Where-Object { $_ -notlike '*CUDA*' }) -join ';'
Start-Process -Wait .\APUAstro.exe "--smoke-test `"D:\light`" `"$out\smoke.txt`" --expect-gpu"
Get-Content "$out\smoke.txt" -Encoding UTF8
```

結果要以 `ok` 開頭，而且有 `gpu:frames=張數`。出現 `gpu=none(…)` 就是沒有用到顯示卡，括號裡是原因。
有放 dark 的話，再確認 `$out\smoke_gpu` 裡的 .log 有「master dark …: 整合 N 張」。疊好的圖和其他輸出都在 `$out`，看完可以整個刪掉。

**契約測試**（`tests/contract`）：整合版用到的每個 Pick、Photons、Processing 函式，各用固定的小輸入跑一次跟快照比
（拉伸後的 8-bit 值差 ≤ 1，線性值相對誤差 ≤ 1e-5），組件行為一變就失敗。確定改變是要的之後更新快照：
`set APU_UPDATE_SNAPSHOTS=1` 再跑 `pytest tests/contract`。整合版只透過 `apu_processing.api` 使用 Processing。

**組件發新版時自動開 PR**：Pick、Photons、Processing 打 `v*.*.*` 標籤時，它們的 `notify-studio.yml` 通知這個 repo，
`bump-component.yml` 開 PR 改 `constraints.txt` 並跑測試。Processing 每次 push 也會用新版跑一次這裡的契約測試
（`studio-contract.yml`，不需要 token）。通知要一個 token：

- 在 GitHub 的 Settings → Developer settings → Fine-grained tokens 產生一個 token：Repository access 只選
  `ApuHuang/apu-astro-studio`，Permissions 只開 **Contents：Read and write**（送 repository_dispatch 需要的就是這個）
- 存成 `apu-pick`、`apu-photons`、`apu-processing` 三個 repo 的 Actions secret，名稱 `STUDIO_DISPATCH_TOKEN`
- **這個 token 會過期**（fine-grained token 最長一年）。過期後組件打標籤時通知那一步會失敗（標籤、Release 不受影響），
  不會自動開 PR：到同一個頁面重新產生，三個 repo 的 secret 都要更新。可以在 token 的到期日前在行事曆記一下

## 授權

MIT License
