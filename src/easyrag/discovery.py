"""Bounded local library hints. Validate every candidate before presenting a choice."""
from itertools import islice
import json
import os
from pathlib import Path
import re
import sys
from typing import Literal

from .managers import CITAVI
from .sources import attachment_under, local_path


DiscoveryApp = Literal["zotero", "endnote", "citavi", "mendeley", "mendeley_desktop",
                       "mendeley_files", "obsidian", "logseq", "notion"]


def _zotero_pref_paths(folder):
    pattern = re.compile(r'^\s*user_pref\("extensions\.zotero\.(dataDir|baseAttachmentPath)",\s*("(?:[^"\\]|\\.)*")\s*\);', re.M)
    try:
        profiles = sorted(islice(local_path(folder / "Profiles").iterdir(), 64))
    except (OSError, ValueError):
        return
    for profile in profiles:
        try:
            prefs = local_path(profile / "prefs.js")
            if prefs.stat().st_size > 8 * 1024 * 1024:
                continue
            values = {key: Path(json.loads(value)) for key, value in pattern.findall(
                prefs.read_text(encoding="utf-8-sig")
            )}
        except (OSError, ValueError):
            continue
        if "dataDir" in values:
            yield values["dataDir"] / "zotero.sqlite", values.get("baseAttachmentPath")


# Only enumerate names in a small number of likely locations. Never walk the home tree.
_MAX_ENTRIES = 2048
_MAX_CHILDREN = 128
APP_NAMES = {
    "zotero": "Zotero", "endnote": "EndNote", "citavi": "Citavi",
    "mendeley": "Mendeley Desktop", "mendeley_files": "Mendeley Reference Manager",
    "obsidian": "Obsidian", "logseq": "Logseq", "notion": "Notion",
}


def requested_kinds(app):
    if app is None:
        return set(APP_NAMES)
    if app == "mendeley":
        return {"mendeley", "mendeley_files"}
    return {"mendeley" if app == "mendeley_desktop" else app}


def _entries(folder):
    """Don't use glob: even enumerating children of a junction would cross the boundary."""
    try:
        directory = local_path(folder)
        if directory == Path(directory.anchor):
            return
        with os.scandir(directory) as entries:
            for entry in islice(entries, _MAX_ENTRIES):
                if not entry.name.startswith((".", "~$")):
                    yield entry
    except (OSError, ValueError):
        return


def _children(folder):
    count = 0
    for entry in _entries(folder):
        try:
            if entry.is_dir(follow_symlinks=False):
                yield Path(entry.path)
                count += 1
                if count >= _MAX_CHILDREN:
                    break
        except OSError:
            continue


def _local_windows_profile(home):
    if os.name != "nt":
        return False
    import ctypes
    profile = ctypes.create_unicode_buffer(260)
    # CSIDL_PROFILE + DONT_VERIFY. Never mix a supplied/test home with the logged-in registry.
    return (ctypes.windll.shell32.SHGetFolderPathW(None, 0x4028, None, 0, profile) == 0
            and Path(profile.value) == home)


def _registry_strings(key, *, name=None):
    """Read only app-specific paths. Never run shortcuts or shell commands."""
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as opened:
            if name is not None:
                value, kind = winreg.QueryValueEx(opened, name)
                if kind in (winreg.REG_SZ, winreg.REG_EXPAND_SZ):
                    yield os.path.expandvars(value)
                return
            for i in range(min(winreg.QueryInfoKey(opened)[1], 64)):
                _, value, kind = winreg.EnumValue(opened, i)
                if kind == winreg.REG_SZ:
                    yield value
                elif kind == winreg.REG_MULTI_SZ:
                    yield from value[:64]
    except OSError:
        return


def _recent_databases(wanted):
    # Recent entries are hints, never authorization. Ignore URLs, command lines and stale paths.
    keys = {"endnote": (r"Software\ISI ResearchSoft\EndNote", r"Software\Clarivate\EndNote"),
            "citavi": (r"Software\Swiss Academic Software\Citavi",)}
    for kind in sorted(wanted & keys.keys()):
        extensions = {".enl"} if kind == "endnote" else CITAVI
        for key in keys[kind]:
            for recent in ("Recent File List", "Recent Libraries", "Recent Projects", "FileMRU"):
                for value in _registry_strings(key + "\\" + recent):
                    path = Path(value.strip().strip('"'))
                    if path.is_absolute() and path.suffix.casefold() in extensions:
                        yield kind, path, None


def _project_files(folder, wanted):
    for entry in _entries(folder):
        name = entry.name.casefold()
        if "endnote" in wanted and name.endswith(".enl"):
            yield "endnote", Path(entry.path), None
        elif "citavi" in wanted and name.endswith(tuple(CITAVI)):
            yield "citavi", Path(entry.path), None


def _document_candidates(docs, wanted):
    files = wanted & {"endnote", "citavi"}
    notes = wanted & {"logseq", "obsidian"}
    if not (files or notes):
        return
    if files:
        yield from _project_files(docs, files)
    for folder in _children(docs):
        if folder.name.casefold().endswith(".data"):
            continue
        if files:
            yield from _project_files(folder, files)
        if "logseq" in notes and attachment_under(folder, "logseq/config.edn"):
            yield "logseq", folder, None
        if "obsidian" in notes and attachment_under(folder, ".obsidian"):
            yield "obsidian", folder, None
        if "citavi" in files and re.fullmatch(r"Citavi(?:\s*\d+)?", folder.name, re.I):
            for project in _children(folder / "Projects"):
                yield from _project_files(project, {"citavi"})


def _has_local_pdf(folder):
    # Only verify a local file exists. Discovery never opens a PDF.
    for entry in _entries(folder):
        if entry.name.casefold().endswith(".pdf"):
            path = attachment_under(folder, entry.name)
            if path and path.is_file():
                return True
    return False


def _profile_candidates(home, config, local, wanted):
    if "zotero" in wanted:
        for folder in (config / "Zotero/Zotero", config / "Zotero", home / ".zotero/zotero"):
            for path, linked in _zotero_pref_paths(folder):
                yield "zotero", path, linked
        yield "zotero", home / "Zotero/zotero.sqlite", None
    if "notion" in wanted:
        yield "notion", config / "Notion/notion.db", None
    if "obsidian" in wanted:
        try:
            settings = local_path(config / "obsidian/obsidian.json")
            if settings.stat().st_size <= 4 * 1024 * 1024:
                values = json.loads(settings.read_bytes()).get("vaults", {})
                for item in islice(values.values(), 256):
                    if isinstance(item, dict) and isinstance(item.get("path"), str):
                        yield "obsidian", Path(item["path"]), None
        except (OSError, ValueError, AttributeError, RecursionError):
            pass
    if "logseq" in wanted:
        yield "logseq", home / "logseq", None
    for base in dict.fromkeys((local, config)):
        if "mendeley_files" in wanted:
            folder = base / "Mendeley Reference Manager/userfiles"
            if _has_local_pdf(folder) or any(_has_local_pdf(child) for child in _children(folder)):
                yield "mendeley_files", folder, None
        if "mendeley" in wanted:
            for entry in _entries(base / "Mendeley Ltd/Mendeley Desktop"):
                if entry.name.lower().endswith(".sqlite"):
                    yield "mendeley", Path(entry.path), None


def candidates(home, config, app=None):
    supplied = home is not None or config is not None
    home = home or Path.home()
    native = not supplied and _local_windows_profile(home)
    if config is None:
        default = home / ("AppData/Roaming" if os.name == "nt" else
                          "Library/Application Support" if sys.platform == "darwin" else ".config")
        config = default if supplied else Path(os.environ.get("APPDATA") or os.environ.get("XDG_CONFIG_HOME") or default)
    local = home / "AppData/Local"
    if native:
        local = Path(os.environ.get("LOCALAPPDATA") or local)
    wanted = requested_kinds(app)
    yield from _profile_candidates(home, config, local, wanted)
    if not wanted.intersection({"endnote", "citavi", "obsidian", "logseq"}):
        return
    documents = [home / "Documents"]
    if native:
        shell = r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders"
        documents.extend(Path(v) for v in _registry_strings(shell, name="Personal") if Path(v).is_absolute())
        yield from _recent_databases(wanted)
    for folder in dict.fromkeys(documents):
        yield from _document_candidates(folder, wanted)
    if wanted.intersection({"endnote", "citavi"}):
        yield from _project_files(home / "Desktop", wanted)


def registered_without_libraries(app, found):
    """Report product registrations separately. An app is never a selectable source."""
    if not _local_windows_profile(Path.home()):
        return []
    import winreg
    executables = {"endnote": "EndNote.exe", "citavi": "Citavi.exe",
                   "mendeley": "MendeleyDesktop.exe", "mendeley_files": "Mendeley Reference Manager.exe",
                   "obsidian": "Obsidian.exe", "logseq": "Logseq.exe", "zotero": "zotero.exe", "notion": "Notion.exe"}
    names = []
    for kind in sorted(requested_kinds(app) - found):
        key = r"Software\Microsoft\Windows\CurrentVersion\App Paths" + "\\" + executables[kind]
        for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            try:
                with winreg.OpenKey(hive, key):
                    names.append(APP_NAMES[kind])
                break
            except OSError:
                continue
    return names
