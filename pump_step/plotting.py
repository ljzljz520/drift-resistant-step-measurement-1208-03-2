"""matplotlib 中文字体注册：优先使用工程内置 Noto Sans SC。"""

from __future__ import annotations

import os

_FONT_DIR = "/workspace/.fonts"
_FONT_FILE = os.path.join(_FONT_DIR, "NotoSansSC-Regular.otf")
_FAMILY = "Noto Sans SC"


def configure_fonts() -> str:
    from matplotlib import font_manager, rcParams

    if os.path.exists(_FONT_FILE):
        font_manager.fontManager.addfont(_FONT_FILE)
        rcParams["font.family"] = _FAMILY
    rcParams["axes.unicode_minus"] = False
    return rcParams["font.family"]
