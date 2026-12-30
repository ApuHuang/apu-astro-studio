"""啟動：python -m apu_astro [檔案或資料夾...]，或打包好的 APUAstro.exe。"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    # 打包成沒有主控台的 exe 時 stdout / stderr 是 None，有人 print 就會當掉
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    from . import errorlog
    errorlog.install(_show_error)       # 最先裝：開視窗的過程出錯也留得下紀錄（以前視窗開好才裝，只會覺得開不起來）
    try:
        return _run(argv)
    except Exception:  # noqa: BLE001
        sys.excepthook(*sys.exc_info())
        return 1


def _show_error(message: str, log: Path | None) -> None:
    from PySide6.QtWidgets import QApplication
    if QApplication.instance() is None:
        return
    from .i18n import tr
    from .ui.widgets import error
    where = str(log) if log else tr("err.no_log")
    error(QApplication.activeWindow(), tr("err.unexpected", error=message[-800:], log=where))


def _run(argv: list[str]) -> int:
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("APU Astro")
    app.setOrganizationName("APU")
    try:
        app.styleHints().setColorScheme(Qt.ColorScheme.Dark)
    except AttributeError:
        pass

    from . import settings
    from .i18n import LANGUAGES, set_language, tr
    from .theme import apply_theme
    from .ui.widgets import warn
    from .window import MainWindow

    st = settings.load_settings()
    if st.get("language") in LANGUAGES:
        set_language(st["language"])
    apply_theme(app)
    win = MainWindow([a for a in argv if not a.startswith("-")])

    screen = app.primaryScreen().availableGeometry()
    w, h = st.get("geometry") or (1440, 920)
    win.resize(min(int(w), screen.width() - 40), min(int(h), screen.height() - 60))
    if st.get("maximized"):
        win.showMaximized()
    else:
        win.show()
    if settings.broken:
        QTimer.singleShot(300, lambda: warn(win, tr("err.settings", file="\n".join(map(str, settings.broken)))))
    QTimer.singleShot(1500, win.check_for_updates)
    return app.exec()


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    sys.exit(main())
