"""Local, read-only language selection for human-readable reports."""

from __future__ import annotations

import locale
import os
from pathlib import Path

LANGUAGES = ("auto", "en", "zh")

# Deliberately narrow named-zone defaults. A UTC offset or abbreviation like
# CST is ambiguous. Multilingual zones (including Singapore) use the UI locale.
_ZH = {
    "asia/shanghai",
    "asia/chongqing",
    "asia/chungking",
    "asia/harbin",
    "asia/urumqi",
    "asia/kashgar",
    "asia/hong_kong",
    "asia/macau",
    "asia/macao",
    "asia/taipei",
    "prc",
    "roc",
    "hongkong",
    "china standard time",
    "taipei standard time",
}
_EN = {
    "america/new_york",
    "america/chicago",
    "america/denver",
    "america/los_angeles",
    "america/phoenix",
    "america/anchorage",
    "pacific/honolulu",
    "europe/london",
    "europe/dublin",
    "australia/sydney",
    "australia/melbourne",
    "australia/brisbane",
    "australia/perth",
    "australia/adelaide",
    "pacific/auckland",
    "eastern standard time",
    "central standard time",
    "mountain standard time",
    "pacific standard time",
    "gmt standard time",
    "aus eastern standard time",
    "new zealand standard time",
}


def _system_zone() -> str:
    if zone := os.environ.get("TZ"):
        return zone
    if os.name == "nt":
        try:
            import winreg

            key = r"SYSTEM\CurrentControlSet\Control\TimeZoneInformation"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
                return winreg.QueryValueEx(handle, "TimeZoneKeyName")[0].rstrip("\0")
        except (ImportError, OSError, AttributeError):
            return ""
    try:
        target = str(Path("/etc/localtime").resolve())
        if "/zoneinfo/" in target:
            return target
        with Path("/etc/timezone").open(encoding="utf-8") as stream:
            return stream.readline(128)
    except (OSError, RuntimeError, UnicodeError):
        return ""


def _user_language() -> str | None:
    if os.name == "nt":
        try:
            import ctypes

            lang_id = ctypes.windll.kernel32.GetUserDefaultUILanguage()
            if name := locale.windows_locale.get(lang_id):
                return name
        except (ImportError, OSError, AttributeError):
            pass
    for key in ("LANGUAGE", "LC_ALL", "LC_MESSAGES", "LANG"):
        if value := os.environ.get(key):
            return value.split(":", 1)[0]
    try:
        return locale.getlocale()[0]
    except (locale.Error, ValueError):
        return None


def resolve_language(lang: str = "auto") -> str:
    """Return a concrete report language without changing process locale or time zone."""
    if lang not in LANGUAGES:
        raise ValueError("lang must be 'auto', 'en' or 'zh'")
    if lang != "auto":
        return lang
    zone = _system_zone().strip().lstrip(":").casefold().rsplit("zoneinfo/", 1)[-1]
    if zone in _ZH:
        return "zh"
    if zone in _EN:
        return "en"
    ui = (_user_language() or "").strip().casefold()
    tag = ui.split(".", 1)[0].split("@", 1)[0].replace("_", "-").split("-", 1)[0]
    return "zh" if tag in ("zh", "yue", "chinese") or tag.startswith("chinese (") else "en"
