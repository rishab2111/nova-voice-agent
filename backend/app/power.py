"""Keep Windows from slowing NOVA down in the background."""

import logging
import sys

log = logging.getLogger(__name__)

_PROCESS_POWER_THROTTLING = 4  # PROCESS_INFORMATION_CLASS
_EXECUTION_SPEED = 0x1


def disable_background_throttling() -> bool:
    """Opt this process out of Windows' efficiency mode (EcoQoS).

    On battery, Windows 11 moves programs without a visible window onto slow,
    low-power cores. NOVA's backend is one, and it made speech synthesis about
    4x slower. Returns False where this doesn't apply or isn't supported.
    """
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class PowerThrottlingState(ctypes.Structure):
        _fields_ = [
            ("Version", wintypes.ULONG),
            ("ControlMask", wintypes.ULONG),
            ("StateMask", wintypes.ULONG),
        ]

    try:
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetProcessInformation.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        # Control execution speed ourselves (mask set) and never throttle it (state clear).
        state = PowerThrottlingState(1, _EXECUTION_SPEED, 0)
        ok = kernel32.SetProcessInformation(
            kernel32.GetCurrentProcess(),
            _PROCESS_POWER_THROTTLING,
            ctypes.byref(state),
            ctypes.sizeof(state),
        )
    except (AttributeError, OSError):  # Windows older than 10 1709
        return False
    if not ok:
        log.info("could not opt out of Windows power throttling")
    return bool(ok)
