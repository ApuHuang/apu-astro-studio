"""可觀察的值：取代 Tk 的 StringVar／DoubleVar／BooleanVar。

頁面的狀態放在 Var 裡、元件綁上去；換語言時整個介面重建，Var（狀態）留著，新元件再綁上去就好。
元件被刪掉時（owner 的 destroyed）自動解除訂閱。
"""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Any

import shiboken6
from PySide6.QtCore import QObject


class Var:
    def __init__(self, value: Any = None):
        self._value = value
        self._subs: list[tuple[Callable[[Any], None], Callable[[], QObject | None] | None]] = []   # (cb, owner)

    def get(self) -> Any:
        return self._value

    def set(self, value: Any) -> None:
        if value == self._value and type(value) is type(self._value):
            return
        self._value = value
        for cb, owner in list(self._subs):
            try:
                cb(value)
            except RuntimeError as exc:
                # 重建介面的空檔：用到的元件已經刪掉了（PySide 的 RuntimeError）。owner 還在的話只是它裡面某個小元件
                # 換過，下次還要通知它（0.6.0 以前任何 RuntimeError 都取消訂閱，出一次錯那個元件就永遠不再更新）
                if "already deleted" not in str(exc):
                    raise
                if owner is not None and (owner() is None or not shiboken6.isValid(owner())):
                    self._discard(cb)

    def subscribe(self, cb: Callable[[Any], None], owner: QObject | None = None) -> Callable[[], None]:
        """value 改了就呼叫 cb(value)。owner 被刪掉時自動取消。回傳取消訂閱的函式。"""
        self._subs.append((cb, None if owner is None else weakref.ref(owner)))

        def unsubscribe(*_args: object) -> None:
            self._discard(cb)

        if owner is not None:
            owner.destroyed.connect(unsubscribe)
        return unsubscribe

    def _discard(self, cb: Callable[[Any], None]) -> None:
        for i, (known, _owner) in enumerate(self._subs):
            if known == cb:
                del self._subs[i]
                return
