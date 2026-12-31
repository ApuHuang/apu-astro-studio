"""整合版自己的介面文字：繁體中文（預設）與英文。

各步驟原本就有的文字（按鈕、分組、說明）直接用各套件的 tr()，用詞跟獨立版一模一樣；
這裡只放整合版新增的文字（步驟名稱、交棒按鈕、外殼）。換語言時四個套件一起換。
"""

from __future__ import annotations

from astro_light_selector import i18n as pick_i18n
from apu_photons import i18n as photons_i18n
from apu_processing.api import i18n as processing_i18n

APP_NAME = "APU Astro"
APP_SUBTITLE = "Astrophotography Processing Utility"
LANGUAGES = {"zh": "繁體中文", "en": "English"}
DEFAULT_LANGUAGE = "zh"
_language = DEFAULT_LANGUAGE


def set_language(lang: str) -> None:
    """整合版與三個套件一起換語言。"""
    global _language
    if lang not in LANGUAGES:
        raise ValueError(f"unsupported language: {lang}")
    _language = lang
    for module in (pick_i18n, photons_i18n, processing_i18n):
        module.set_language(lang)


def get_language() -> str:
    return _language


class T(str):
    """寫在程式裡的雙語文字 T(中文, 英文)：str(T) 依目前語言。"""

    def __new__(cls, zh: str, en: str):
        obj = super().__new__(cls, zh)
        obj.zh, obj.en = zh, en
        return obj

    def __str__(self) -> str:
        return self.zh if get_language() == "zh" else self.en

    def text(self) -> str:
        return str(self)


def listed(items) -> str:
    """幾個名稱排在一起：中文用頓號，英文用逗號。"""
    return str(T("、", ", ")).join(items)


def bracket(text: str) -> str:
    """接在名稱後面的括號：中文全形；英文半形，前面空一格。"""
    return str(T(f"（{text}）", f" ({text})"))


def tr(key: str, **kw: object) -> str:
    text = _CATALOG[_language].get(key)
    if text is None:
        text = _CATALOG[DEFAULT_LANGUAGE][key]
    return text.format(**kw) if kw else text


_ZH = {
    "step.pick": "挑片",
    "step.stack": "疊圖",
    "step.process": "後製",
    "step.pick.help": "挑片：量測每張 light 的星點與背景，自動挑出要保留的片（APU Pick）",
    "step.stack.help": "疊圖：校正、對齊、整合（APU Photons）",
    "step.process.help": "後製：去光梯度、校色、降噪、縮星、拉伸與合成（APU Processing）",
    "rail.files": "{n} 個檔案",
    "rail.masters": "{n} 個 master",
    "rail.busy": "{p}%",
    "lang.zh": "繁中",
    "lang.en": "EN",
    "btn.send_stack": "送去疊圖",
    "btn.send_stack.n": "送去疊圖（{n} 張）",
    "btn.send_stack.help": "把保留的片加進疊圖（不用先搬檔）；校正檔（dark、flat…）請在疊圖那一步加入",
    "btn.send_process": "送去後製",
    "btn.send_process.help": "把這次疊好的 master 交給後製；同一套器材的多個濾鏡會直接進合成",
    "sent.stack": "已加入 {n} 張保留的片到疊圖",
    "sent.process": "已開啟疊圖結果：{name}",
    "send.nothing": "還沒有保留的片。",
    "busy.wait": "{step}還在進行，先按「停止」或等它做完。",
    "busy.language": "{step}還在進行，等它做完再換語言。",
    "recipe.note": "這次用的是紀錄裡的設定，不會存成預設：\n{name}",
    "recipe.restore": "恢復我的設定",
    "recipe.keep": "以後都用這組",
    "recipe.keep.help": "把紀錄裡的處理設定存成預設，之後每次疊圖都用這組",
    "recipe.reading": "正在讀疊圖紀錄、核對檔案：{name}",
    "close.confirm": "{steps}還在進行，確定要關閉嗎？",
    "close.sep": "、",
    "no_project": "尚未開啟",
    "update.badge": "↓ 新版 v{version}",
    "update.help": "有新版本 {version}（目前是 {current}）。按一下用瀏覽器下載：{file}\n"
                   "只會連到 GitHub 查版本，一天最多一次。",
    "update.page": "下載頁面",
    "update.check": "開啟時檢查新版本",
    "update.releases": "打開下載頁面",
    "about.menu": "關於 APU Astro…",
    "about.title": "關於",
    "about.components": "內含的組件：",
    "version.help": "按右鍵：設定要不要檢查新版本、打開下載頁面",
    "err.unexpected": "發生沒預期到的錯誤：\n{error}\n\n詳細內容記在：\n{log}\n回報問題時請附上這個檔案。",
    "err.no_log": "（紀錄檔寫不進去）",
    "err.settings": "設定檔壞了、讀不出來，這次先用預設的設定。\n\n原本的檔案改名留著：\n{file}",
    "view.compare": "對照",
    "view.compare.help": "左邊原圖、右邊目前結果，拖曳中間的線比較",
    "compare.left": "原圖",
    "compare.right": "成品",
    "pick.welcome.title": "挑片",
    "pick.welcome.sub": "量測星點、背景與追蹤，自動挑出要保留的 light frame",
    "pick.welcome.hint": "按右上角「開啟」，選擇放 light frames 的資料夾",
    "pick.welcome.ready": "按右上角「量測」開始",
    "pick.welcome.measuring": "量測中，完成後會在這裡顯示結果",
    "stack.welcome.sub": "把 light 與 dark、flat、bias 一起加入，自動分類、配對、疊圖",
    "process.welcome.sub": "開一張疊好的影像，或疊圖紀錄（.recipe.json）合成多個濾鏡",
    "drop.hint": "也可以把檔案或資料夾拖進視窗",
    "zoom.fit": "符合視窗",
    "zoom.status": "縮放 {z}%",
    "pixel.value": "x {x}, y {y}  ·  {values}",
    "error.title": "發生錯誤",
    "slider.edit_hint": "點一下可以直接輸入數字",
    "info.tooltip": "說明",
    "btn.yes": "是",
    "btn.no": "否",
    "btn.ok": "確定",
    "btn.cancel": "取消",
    "btn.details": "顯示詳細",
    "btn.details.hide": "收起詳細",
    "pick.total_exposure": "保留片總曝光",
    "pick.keys.hint": "鍵盤：K 保留　X 淘汰　A 自動",
    "pick.closeup": "放大 ×2（點縮圖換位置）",
    "stack.empty.hint": "加入 light 與 dark、flat、bias 開始（Ctrl+O），或在挑片按「送去疊圖」",
}

_EN = {
    "step.pick": "Pick",
    "step.stack": "Stack",
    "step.process": "Process",
    "step.pick.help": "Pick: measure stars and background in every light frame and keep the good ones (APU Pick)",
    "step.stack.help": "Stack: calibrate, register and integrate (APU Photons)",
    "step.process.help": "Process: gradient removal, colour, noise, stars, stretch and channel combination "
                         "(APU Processing)",
    "rail.files": "{n} files",
    "rail.masters": "{n} masters",
    "rail.busy": "{p}%",
    "lang.zh": "繁中",
    "lang.en": "EN",
    "btn.send_stack": "Send to Stack",
    "btn.send_stack.n": "Send to Stack ({n})",
    "btn.send_stack.help": "Add the kept frames to stacking (no need to move files first); add darks, flats and "
                           "biases in the Stack step",
    "btn.send_process": "Send to Process",
    "btn.send_process.help": "Open this stack's masters for processing; filters from the same optics go straight "
                             "to channel combination",
    "sent.stack": "Added {n} kept frames to stacking",
    "sent.process": "Opened the stack result: {name}",
    "send.nothing": "No kept frames yet.",
    "busy.wait": "{step} is still running. Press Stop or wait for it to finish.",
    "busy.language": "{step} is still running. You can switch the language when it has finished.",
    "recipe.note": "Using the settings from this record. They won't become your defaults:\n{name}",
    "recipe.restore": "Restore My Settings",
    "recipe.keep": "Keep as Defaults",
    "recipe.keep.help": "Save the settings from this record as your defaults for every stack from now on",
    "recipe.reading": "Reading the stack record and checking files: {name}",
    "close.confirm": "{steps} still running. Close anyway?",
    "close.sep": ", ",
    "no_project": "Nothing open",
    "update.badge": "↓ New v{version}",
    "update.help": "Version {version} is available (you have {current}). Click to download it in your browser: {file}\n"
                   "Only GitHub is contacted, at most once a day.",
    "update.page": "download page",
    "update.check": "Check for New Versions at Startup",
    "update.releases": "Open the Download Page",
    "about.menu": "About APU Astro…",
    "about.title": "About",
    "about.components": "Included components:",
    "version.help": "Right-click to turn the new-version check on or off, or open the download page",
    "err.unexpected": "An unexpected error occurred:\n{error}\n\nDetails were saved to:\n{log}\n"
                      "Please attach this file when reporting the problem.",
    "err.no_log": "(the log file could not be written)",
    "err.settings": "The settings file is damaged and couldn't be read, so the defaults are used.\n\n"
                    "The old file was kept as:\n{file}",
    "view.compare": "Compare",
    "view.compare.help": "Original on the left, current result on the right; drag the line to compare",
    "compare.left": "Original",
    "compare.right": "Result",
    "pick.welcome.title": "Pick",
    "pick.welcome.sub": "Measure stars, background and tracking, and keep the best light frames",
    "pick.welcome.hint": "Click “Open” at the top right to choose a folder of light frames",
    "pick.welcome.ready": "Click “Measure” at the top right to start",
    "pick.welcome.measuring": "Measuring… results appear here when done",
    "stack.welcome.sub": "Add lights together with darks, flats and biases; they're sorted, matched and stacked",
    "process.welcome.sub": "Open a stacked image, or a stack record (.recipe.json) to combine filters",
    "drop.hint": "You can also drop files or folders onto the window",
    "zoom.fit": "Fit",
    "zoom.status": "Zoom {z}%",
    "pixel.value": "x {x}, y {y}  ·  {values}",
    "error.title": "Something went wrong",
    "slider.edit_hint": "Click to type a value",
    "info.tooltip": "Details",
    "btn.yes": "Yes",
    "btn.no": "No",
    "btn.ok": "OK",
    "btn.cancel": "Cancel",
    "btn.details": "Show details",
    "btn.details.hide": "Hide details",
    "pick.total_exposure": "Kept Exposure",
    "pick.keys.hint": "Keys: K keep · X reject · A auto",
    "pick.closeup": "Close-up ×2 (click the thumbnail to move)",
    "stack.empty.hint": "Add lights with darks, flats and biases to begin (Ctrl+O), or use Send to Stack in Pick",
}

_CATALOG = {"zh": _ZH, "en": _EN}
