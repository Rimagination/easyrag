"""Signed, opt-in updates for the Windows managed installation.

The trusted release key must be embedded by the maintainer before release. An
empty key disables networking and installation; never trust a key from a feed.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import urllib.request
from urllib.parse import urlsplit
from zipfile import ZipFile

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from . import __version__

# Populate only from an independently verified maintainer public key at release.
TRUSTED_KEY_B64 = ""
REPO = "https://github.com/Rimagination/easyrag/releases"
FEED = REPO + "/latest/download/updates.json"
ALLOWED_HOSTS = {"github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com"}
MAX_PACKAGE = 128 * 1024 * 1024
MAX_EXPANDED = 256 * 1024 * 1024
VERSION = re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\Z")


def offline():
    return any(os.getenv(key, "").lower() in {"1", "true", "yes"} for key in ("EASYRAG_OFFLINE", "UV_OFFLINE"))


class LockBusy(OSError):
    pass


def version(value):
    if not isinstance(value, str) or not VERSION.fullmatch(value):
        raise ValueError("Invalid update version")
    return tuple(map(int, value.split(".")))


def verify_manifest(raw, signature, public_key, current=__version__, now=None, *, allow_current=False):
    if len(raw) > 65536 or len(signature) > 512:
        raise ValueError("Update metadata too large")
    try:
        key = Ed25519PublicKey.from_public_bytes(base64.b64decode(public_key, validate=True))
        key.verify(base64.b64decode(signature, validate=True), raw)
    except (ValueError, InvalidSignature) as exc:
        raise ValueError("Update signature verification failed") from exc
    data = json.loads(raw)
    if set(data) != {"version", "sha256", "size", "url", "expires", "index_schema", "data_compatible"}:
        raise ValueError("Unexpected update metadata")
    v = data["version"]
    if version(v) < version(current) or (not allow_current and version(v) == version(current)):
        raise ValueError("Update is not newer than the installed version")
    if not isinstance(data["size"], int) or isinstance(data["size"], bool) or not 0 < data["size"] <= MAX_PACKAGE:
        raise ValueError("Invalid update size")
    if not isinstance(data["sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", data["sha256"]):
        raise ValueError("Invalid update digest")
    if data["url"] != f"{REPO}/download/v{v}/EasyRAG-{v}-win-x64.zip":
        raise ValueError("Unexpected update origin")
    try:
        expiry = datetime.fromisoformat(data["expires"].replace("Z", "+00:00"))
        if expiry.tzinfo is None or expiry <= (now or datetime.now(timezone.utc)):
            raise ValueError("Update metadata expired")
    except (AttributeError, TypeError) as exc:
        raise ValueError("Invalid update expiry") from exc
    from .index import SCHEMA_VERSION
    if data["data_compatible"] is not True or type(data["index_schema"]) is not int or data["index_schema"] != SCHEMA_VERSION:
        raise ValueError("Index schema change requires a manual upgrade")
    return data


class _Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _check_url(url):
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname not in ALLOWED_HOSTS or parts.username or parts.password:
        raise ValueError("Untrusted update download URL")
    if parts.port not in (None, 443):
        raise ValueError("Untrusted update port")


def fetch(url, limit):
    _check_url(url)
    request = urllib.request.Request(url, headers={"User-Agent": "EasyRAG-updater/1", "Accept-Encoding": "identity"})
    with urllib.request.build_opener(_Redirect()).open(request, timeout=30) as response:
        _check_url(response.geturl())
        length = response.headers.get("Content-Length")
        if length and int(length) > limit:
            raise ValueError("Update download too large")
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Update download too large")
    return data


def unpack(data, metadata, destination):
    if len(data) != metadata["size"] or hashlib.sha256(data).hexdigest() != metadata["sha256"]:
        raise ValueError("Update package digest or size mismatch")
    import io
    with ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        if len(entries) > 1000 or sum(i.file_size for i in entries) > MAX_EXPANDED:
            raise ValueError("Update archive exceeds limits")
        seen = set()
        for item in entries:
            name = item.filename
            path = PurePosixPath(name)
            parts = path.parts
            reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                        *(f"LPT{i}" for i in range(1, 10))}
            normalized = str(path) + ("/" if item.is_dir() else "")
            if (not parts or normalized != name or path.is_absolute() or "\\" in name or ":" in name or
                    any(p in {".", ".."} or p.endswith((" ", ".")) for p in parts) or
                    any(p.split(".")[0].upper() in reserved for p in parts) or
                    name.casefold() in seen or stat.S_ISLNK(item.external_attr >> 16)):
                raise ValueError("Unsafe update archive entry")
            seen.add(name.casefold())
            target = destination.joinpath(*parts)
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(item) as source, target.open("xb") as out:
                    shutil.copyfileobj(source, out, 1024 * 1024)
        if not (destination / "Install.ps1").is_file() or not (destination / "manifest.json").is_file():
            raise ValueError("Incomplete update package")
        if json.loads((destination / "manifest.json").read_bytes()).get("version") != metadata["version"]:
            raise ValueError("Update package version does not match signed metadata")


def root():
    if sys.platform != "win32" or not os.environ.get("LOCALAPPDATA"):
        raise ValueError("Managed automatic updates require Windows")
    return Path(os.environ["LOCALAPPDATA"]) / "EasyRAG-Plugin"


@contextmanager
def locked(path, *, blocking=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    file = path.open("a+b")
    if file.tell() == 0:
        file.write(b"0"); file.flush()
    file.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            while True:
                try:
                    msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if not blocking:
                        raise LockBusy("Update lock is held")
                    time.sleep(0.1)
        else:
            import fcntl
            try:
                fcntl.flock(file, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
            except BlockingIOError as exc:
                raise LockBusy("Update lock is held") from exc
        yield file
    finally:
        file.close()


@contextmanager
def session_lease(base=None):
    """Register a live managed MCP process while excluding a commit in progress."""
    base = base or root()
    lease = base / "updates" / "sessions" / f"{os.getpid()}-{os.urandom(8).hex()}.lock"
    with locked(base / "updates" / "gate.lock"):
        context = locked(lease)
        context.__enter__()
    try:
        yield
    finally:
        context.__exit__(None, None, None)
        lease.unlink(missing_ok=True)


def _idle(base):
    for path in (base / "updates" / "sessions").glob("*.lock"):
        try:
            with locked(path, blocking=False):
                pass
        except OSError:
            return False
    return True


def _state(base, obj):
    directory = base / "updates"
    directory.mkdir(parents=True, exist_ok=True)
    temp = directory / f"state-{os.getpid()}.tmp"
    obj = {**obj, "updated_at": time.time()}
    temp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf8")
    os.replace(temp, directory / "state.json")


def configure(action, base=None, *, key=TRUSTED_KEY_B64):
    base = base or root()
    directory = base / "updates"
    if action == "status":
        result = {"mode": "off", "signing_configured": bool(key)}
        for name in ("config", "state"):
            try:
                result.update(json.loads((directory / f"{name}.json").read_text(encoding="utf8")))
            except FileNotFoundError:
                pass
        return result
    if action not in {"auto", "off"}:
        raise ValueError("Unknown update setting")
    if action == "auto" and not key:
        raise ValueError("Automatic updates require a configured trusted release key")
    if not (base / "marketplace" / ".easyrag-managed").is_file():
        raise ValueError("This installation is not managed by EasyRAG")
    directory.mkdir(parents=True, exist_ok=True)
    temp = directory / f"config-{os.getpid()}.tmp"
    temp.write_text(json.dumps({"mode": action}), encoding="utf8")
    os.replace(temp, directory / "config.json")
    return {"mode": action, "signing_configured": bool(key)}


def check(base=None, *, key=TRUSTED_KEY_B64, get=fetch):
    base = base or root()
    if offline():
        raise ValueError("Software update checks are disabled in offline mode")
    if not key:
        raise ValueError("Automatic updates are unavailable until a release signing key is configured")
    if not (base / "marketplace" / ".easyrag-managed").is_file():
        raise ValueError("This installation is not managed by EasyRAG")
    current = (base / "marketplace" / ".easyrag-managed").read_text(encoding="utf8").strip()
    data = get(FEED, 65536)
    sig = get(FEED + ".sig", 512)
    return verify_manifest(data, sig, key, current=current, allow_current=True)


def run(base=None, *, key=TRUSTED_KEY_B64, get=fetch, install=None, wait_seconds=1200, require_auto=False):
    base = base or root()
    if not key:
        raise ValueError("Automatic updates are unavailable until a release signing key is configured")
    with locked(base / "updates" / "worker.lock", blocking=False):
        _state(base, {"status": "checking"})
        info = check(base, key=key, get=get)
        current = (base / "marketplace" / ".easyrag-managed").read_text(encoding="utf8").strip()
        if version(info["version"]) == version(current):
            _state(base, {"status": "up_to_date", "version": current})
            return info
        _state(base, {"status": "downloading", "version": info["version"]})
        package = get(info["url"], info["size"])
        with tempfile.TemporaryDirectory(prefix="stage-", dir=base / "updates") as tmp:
            stage = Path(tmp)
            unpack(package, info, stage)
            _state(base, {"status": "waiting_for_idle", "version": info["version"]})
            deadline = time.monotonic() + wait_seconds
            while True:
                with locked(base / "updates" / "gate.lock"):
                    if _idle(base):
                        if require_auto:
                            config = json.loads((base / "updates" / "config.json").read_text(encoding="utf8"))
                            if config.get("mode") != "auto":
                                _state(base, {"status": "cancelled", "version": info["version"]})
                                return info
                        _state(base, {"status": "installing", "version": info["version"]})
                        if install is None:
                            cmd = ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                                   "-File", str(stage / "Install.ps1"), "-AcceptInstall", "-AutoUpgrade"]
                            subprocess.run(cmd, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                        else:
                            install(stage)
                        _state(base, {"status": "installed", "version": info["version"], "restart_required": True})
                        return info
                if time.monotonic() >= deadline:
                    raise TimeoutError("Existing EasyRAG sessions are still active")
                time.sleep(min(10, max(0, deadline - time.monotonic())))


def background():
    try:
        if offline():
            return
        base = root()
        config = json.loads((base / "updates" / "config.json").read_text(encoding="utf8"))
        if config.get("mode") != "auto" or not TRUSTED_KEY_B64:
            return
        try:
            state = json.loads((base / "updates" / "state.json").read_text(encoding="utf8"))
            if state.get("status") in {"up_to_date", "installed"} and time.time() - state.get("updated_at", 0) < 21600:
                return
        except (OSError, ValueError, TypeError):
            pass
        run(base, require_auto=True)
    except LockBusy:
        return
    except (OSError, ValueError, TimeoutError, subprocess.SubprocessError) as exc:
        try:
            _state(root(), {"status": "failed", "error": str(exc)[:300]})
        except (OSError, ValueError):
            pass


def start_background():
    if sys.platform != "win32" or not TRUSTED_KEY_B64:
        return
    try:
        subprocess.Popen([sys.executable, "-I", "-m", "easyrag.updater"], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS)
    except OSError:
        pass


def smoke(home):
    """Start a candidate MCP server against disposable data and list its tools."""
    import asyncio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def run_smoke():
        env = {**os.environ, "EASYRAG_OFFLINE": "1", "HF_HUB_OFFLINE": "1", "UV_OFFLINE": "1",
               "EASYRAG_UPDATE_HEALTH": "1"}
        params = StdioServerParameters(command=sys.executable,
                 args=["-I", "-m", "easyrag.cli", "--home", str(home), "mcp"], env=env)
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                if not any(tool.name == "easyrag_search" for tool in tools.tools):
                    raise RuntimeError("MCP search tool unavailable")
    asyncio.run(asyncio.wait_for(run_smoke(), timeout=90))
    print(__version__)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--smoke":
        smoke(Path(sys.argv[2]))
    else:
        background()
