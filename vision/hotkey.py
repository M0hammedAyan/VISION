"""Windows Ctrl+Alt+S hotkey listener for VISION's global kill switch."""

from __future__ import annotations

import ctypes
import os
from ctypes import wintypes
from threading import Event, Thread
from typing import Callable

from vision.control import KillSwitch

HOTKEY_ID = 0x564953
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
VK_S = 0x53
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
PM_NOREMOVE = 0x0000


class KillHotkeyListener:
    """Register Ctrl+Alt+S and signal the kill switch from a listener thread."""

    def __init__(
        self,
        kill_switch: KillSwitch,
        on_trigger: Callable[[str], None] | None = None,
    ) -> None:
        self.kill_switch = kill_switch
        self.on_trigger = on_trigger or (lambda _message: None)
        self._ready = Event()
        self._thread: Thread | None = None
        self._thread_id: int | None = None
        self._error: OSError | None = None

    def start(self) -> None:
        if os.name != "nt":
            raise RuntimeError("The VISION kill hotkey is available only on Windows.")
        if self._thread is not None:
            raise RuntimeError("The VISION kill hotkey listener is already running.")
        self._thread = Thread(target=self._listen, name="vision-kill-hotkey", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=5):
            raise RuntimeError("The VISION kill hotkey listener did not initialize.")
        if self._error is not None:
            raise RuntimeError("Could not register Ctrl+Alt+S for VISION.") from self._error

    def stop(self) -> None:
        if self._thread is None:
            return
        if self._thread_id is not None:
            ctypes.windll.user32.PostThreadMessageW(
                self._thread_id,
                WM_QUIT,
                0,
                0,
            )
        self._thread.join(timeout=2)
        if self._thread.is_alive():
            raise RuntimeError("The VISION kill hotkey listener did not stop.")
        self._thread = None
        self._thread_id = None

    def trigger(self) -> None:
        """Handle the registered key independently for deterministic tests."""
        active = self.kill_switch.stop("user_text", trigger="hotkey")
        if active is not None:
            self.on_trigger(self.kill_switch.stop_response(active))

    def _listen(self) -> None:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        message = wintypes.MSG()
        user32.PeekMessageW(ctypes.byref(message), None, 0, 0, PM_NOREMOVE)
        self._thread_id = int(kernel32.GetCurrentThreadId())
        try:
            if not user32.RegisterHotKey(
                None,
                HOTKEY_ID,
                MOD_CONTROL | MOD_ALT,
                VK_S,
            ):
                self._error = ctypes.WinError()
                return
            self._ready.set()
            while True:
                status = user32.GetMessageW(ctypes.byref(message), None, 0, 0)
                if status == -1:
                    self._error = ctypes.WinError()
                    return
                if status == 0:
                    return
                if message.message == WM_HOTKEY:
                    self.trigger()
        finally:
            user32.UnregisterHotKey(None, HOTKEY_ID)
            self._ready.set()
