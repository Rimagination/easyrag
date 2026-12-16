"""Run local Qwen GGUF models with llama.cpp on CPU or a verified Vulkan device."""

import atexit
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from secrets import token_urlsafe
import shutil
import socket
import subprocess
from sysconfig import get_platform
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener, urlopen
from zipfile import ZipFile

from .semantic import BackendUnavailable, _NoRedirect

MODEL = "Qwen3-Embedding-0.6B-Q8_0.gguf"
MODEL_REPO = "Qwen/Qwen3-Embedding-0.6B-GGUF"
MODEL_REVISION = "370f27d7550e0def9b39c1f16d3fbaa13aa67728"
MODEL_SHA = "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439"
MODEL_SIZE = 639150592
RUNTIME_TAG = "b13146"
RUNTIME_ZIP = f"llama-{RUNTIME_TAG}-bin-win-cpu-x64.zip"
RUNTIME_SHA = "8664888616ebdfbccf2c0bc0f41506631c36eaff766e220deaf40a5d8a28cdc8"
RUNTIME_SIZE = 25679655
_START = Lock()
_PROCESSES = {}


@lru_cache(maxsize=8)
def _digest(path, size, modified):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_digest(path):
    stat = path.stat()
    return _digest(path, stat.st_size, stat.st_mtime_ns)


def _model_is_cached(path):
    return path.is_file() and path.stat().st_size == MODEL_SIZE and model_digest(path) == MODEL_SHA


def encoder_cache():
    cache_home = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    local_appdata = Path(os.getenv("LOCALAPPDATA") or cache_home)
    return Path(os.getenv("EASYRAG_ENCODER_CACHE") or local_appdata / "EasyRAG" / "encoder").expanduser().resolve()


def runtime_executable():
    return encoder_cache() / f"llama-{RUNTIME_TAG}" / "llama-server.exe"


def vulkan_executable():
    return encoder_cache() / f"llama-{RUNTIME_TAG}-vulkan" / "llama-server.exe"


def standard_models():
    return os.getenv("EASYRAG_STANDARD_MODELS") == "1"


def hub_cache():
    cache_home = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    hf_home = Path(os.getenv("HF_HOME") or cache_home / "huggingface").expanduser()
    return Path(os.getenv("HF_HUB_CACHE") or hf_home / "hub").expanduser()


def native_assets():
    """Resolve project-neutral model and runtime caches without downloading anything."""
    cache = encoder_cache()
    repo = hub_cache() / "models--Qwen--Qwen3-Embedding-0.6B-GGUF"
    cached = cache / MODEL
    candidates = [cached, repo / "blobs" / MODEL_SHA, repo / "snapshots" / MODEL_REVISION / MODEL]
    if local_path := os.getenv("EASYRAG_QWEN_GGUF"):
        candidates.insert(0, Path(local_path).expanduser())
    for directory in (os.getenv("EASYRAG_OLLAMA_MODELS"), os.getenv("OLLAMA_MODELS"), Path.home()/".ollama"/"models"):
        if directory:
            candidates.append(Path(directory).expanduser() / "blobs" / f"sha256-{MODEL_SHA}")
    model = next((path.resolve() for path in candidates if _model_is_cached(path)), cached)
    return model, vulkan_executable() if standard_models() else runtime_executable()


def native_supported():
    return get_platform() == "win-amd64"


def _download(url, destination, sha256, size):
    digest = hashlib.sha256()
    received = 0
    try:
        with urlopen(url, timeout=30) as response, destination.open("wb") as stream:
            while chunk := response.read(1024 * 1024):
                received += len(chunk)
                if received > size:
                    raise BackendUnavailable("The encoder download exceeded its expected size.")
                digest.update(chunk)
                stream.write(chunk)
    except (URLError, TimeoutError) as error:
        raise BackendUnavailable(f"Could not download the local encoder: {error}") from error
    if received != size or digest.hexdigest() != sha256:
        raise BackendUnavailable("The encoder download failed checksum verification.")


def install_runtime(executable, archive_name, digest, size, *, offline=False):
    cache = executable.parent.parent
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as temporary:
        staging = Path(temporary)
        if not executable.is_file():
            archive = cache / archive_name
            if not archive.is_file() or archive.stat().st_size != size or model_digest(archive) != digest:
                if offline:
                    raise BackendUnavailable(f"离线缺少已校验的 {archive_name}，请联网安装。")
                archive = staging / archive_name
                _download(f"https://github.com/ggml-org/llama.cpp/releases/download/{RUNTIME_TAG}/{archive_name}",
                          archive, digest, size)
            runtime = staging / "runtime"
            runtime.mkdir()
            with ZipFile(archive) as package:
                for entry in package.infolist():
                    filename = Path(entry.filename).name
                    if filename == "llama-server.exe" or filename.lower().endswith(".dll"):
                        with package.open(entry) as source, (runtime / filename).open("xb") as target:
                            shutil.copyfileobj(source, target)
            if not (runtime / executable.name).is_file():
                raise BackendUnavailable("The verified runtime lacks llama-server.exe.")
            try:
                runtime.rename(executable.parent)
            except OSError:
                if not executable.is_file():
                    raise


def provision(model, executable):
    install_runtime(executable, RUNTIME_ZIP, RUNTIME_SHA, RUNTIME_SIZE)
    if not _model_is_cached(model):
        with TemporaryDirectory(dir=executable.parent.parent) as staging_dir:
            weights = Path(staging_dir) / MODEL
            _download(f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{MODEL}",
                      weights, MODEL_SHA, MODEL_SIZE)
            try:
                weights.replace(model)
            except OSError:
                if not _model_is_cached(model):
                    raise


def _request(port, token, path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    request = Request(f"http://127.0.0.1:{port}{path}", data=data,
                      headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    with opener.open(request, timeout=120 if payload is not None else 1) as response:
        return json.load(response)


def _stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _start(executable, model, completion=False, gpu_layers=0, ranking=False):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    token = token_urlsafe(24)
    settings = {key: value for key, value in os.environ.items() if not key.startswith("LLAMA_ARG_")}
    settings["LLAMA_API_KEY"] = token
    args = [str(executable), "--model", str(model), "--host", "127.0.0.1", "--port", str(port),
            "--ctx-size", "4096", "--parallel", "1", "--n-gpu-layers", str(gpu_layers), "--no-webui"]
    if gpu_layers and (device := os.getenv("EASYRAG_VULKAN_DEVICE") or os.getenv("EASYRAG_COACH_DEVICE")):
        args += ["--device", device]
    if ranking:
        args += ["--reranking", "--batch-size", "4096", "--ubatch-size", "4096", "--threads", "4"]
    elif completion:
        args += ["--threads", "4"]
    else:
        args += ["--embedding", "--pooling", "last", "--batch-size", "4096", "--ubatch-size", "4096"]
    process = subprocess.Popen(
        args,
        env=settings, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    try:
        until = monotonic() + 30
        while process.poll() is None and monotonic() < until:
            try:
                if _request(port, token, "/health").get("status") == "ok":
                    return process, port, token
            except (URLError, TimeoutError, ValueError):
                sleep(0.2)
        raise BackendUnavailable("The local llama.cpp model could not start.")
    except BaseException:
        _stop(process)
        raise


@atexit.register
def _close():
    for process, _, _ in _PROCESSES.values():
        _stop(process)


def local_server(executable, model, signature, *, completion=False, gpu_layers=0, ranking=False):
    key = executable, model, signature, completion, gpu_layers, ranking
    with _START:
        if key not in _PROCESSES or _PROCESSES[key][0].poll() is not None:
            _PROCESSES[key] = _start(executable, model, completion, gpu_layers, ranking)
        _, port, token = _PROCESSES[key]
    return port, token


def research_server(model, signature, *, ranking=False):
    executable = runtime_executable()
    vulkan = vulkan_executable()
    mode = {"ranking": True} if ranking else {"completion": True}
    if vulkan.is_file():
        try:
            return local_server(vulkan, model, signature, gpu_layers=99, **mode)
        except (BackendUnavailable, OSError):
            if standard_models() or not executable.is_file():
                raise
    if ranking and standard_models():
        raise BackendUnavailable("The verified Vulkan runtime is missing. Repair the standard components.")
    if not executable.is_file():
        raise BackendUnavailable("The local llama.cpp runtime is unavailable.")
    return local_server(executable, model, signature, **mode)


def encode(executable, model, signature, texts):
    try:
        layers = 99 if executable == vulkan_executable() and standard_models() else 0
        port, token = local_server(executable, model, signature, gpu_layers=layers)
        result = _request(port, token, "/v1/embeddings", {"input": texts})
        data = sorted(result["data"], key=lambda item: item["index"])
        if [item["index"] for item in data] != list(range(len(texts))):
            raise ValueError("Embeddings do not correspond to the supplied inputs")
        vectors = [item["embedding"] for item in data]
        if any(len(vector) != 1024 for vector in vectors):
            raise ValueError("Unexpected Qwen embedding dimensions")
        return vectors
    except (OSError, URLError, ValueError, KeyError, TypeError) as error:
        raise BackendUnavailable(f"The local encoder could not embed the text: {error}") from error
