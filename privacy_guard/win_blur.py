"""Windows-only: switch a window's background to a live blur (acrylic / blur-behind) using the DWM API.

Everything behind the window is blurred in real time by Windows itself, so the blur follows whatever is on
screen - no screenshots. Works on Windows 10 (1803+) and Windows 11. On other systems it simply returns False.
"""
import ctypes
import sys
from ctypes import Structure, c_int, c_size_t, c_uint, c_void_p

ACCENT_ENABLE_BLURBEHIND = 3
ACCENT_ENABLE_ACRYLICBLURBEHIND = 4
WCA_ACCENT_POLICY = 19

STYLES = {
    "acrylic": ACCENT_ENABLE_ACRYLICBLURBEHIND,   # stronger, frosted-glass look (recommended)
    "blur": ACCENT_ENABLE_BLURBEHIND,             # classic blur-behind
}


class AccentPolicy(Structure):
    _fields_ = [("AccentState", c_int),
                ("AccentFlags", c_int),
                ("GradientColor", c_uint),     # 0xAABBGGRR
                ("AnimationId", c_int)]


class WindowCompositionAttribData(Structure):
    _fields_ = [("Attribute", c_int),
                ("Data", c_void_p),
                ("SizeOfData", c_size_t)]


def accent_state(style: str) -> int:
    if style not in STYLES:
        raise ValueError(f"live_blur_style must be one of {sorted(STYLES)}, got {style!r}")
    return STYLES[style]


def gradient_color(rgb, alpha: int) -> int:
    """Pack a tint into the 0xAABBGGRR integer Windows expects. alpha: 1..255 (0 would make it fully clear)."""
    r, g, b = (int(v) & 0xFF for v in rgb)
    a = max(1, min(255, int(alpha)))
    return (a << 24) | (b << 16) | (g << 8) | r


def enable_blur(hwnd: int, style: str = "acrylic", tint_rgb=(15, 15, 25), tint_alpha: int = 160) -> bool:
    """Turn on the live blur for a native window handle. Returns True only if Windows accepted it."""
    state = accent_state(style)                    # validate even off-Windows
    if sys.platform != "win32":
        return False
    try:
        set_attr = ctypes.windll.user32.SetWindowCompositionAttribute
        set_attr.argtypes = [c_void_p, ctypes.POINTER(WindowCompositionAttribData)]
        set_attr.restype = c_int
        accent = AccentPolicy(state, 2, gradient_color(tint_rgb, tint_alpha), 0)
        data = WindowCompositionAttribData(WCA_ACCENT_POLICY,
                                           ctypes.cast(ctypes.pointer(accent), c_void_p),
                                           ctypes.sizeof(accent))
        return bool(set_attr(c_void_p(int(hwnd)), ctypes.byref(data)))
    except (AttributeError, OSError):
        return False
