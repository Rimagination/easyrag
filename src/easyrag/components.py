"""Windows standard component setup. Invoked only by the installer, never by a search."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from . import local_encoder as encoder, paddle_table, research

RANK_REPO = "ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF"
RANK_REVISION = "a02f48bb4f057028298c21fa033da2b30d7742d5"
PADDLE_REPO = "PaddlePaddle/PaddleOCR-VL-1.8"
PADDLE_REVISION = "104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5"
# The native Transformers implementation does not need the model repository's Python files.
PADDLE_FILES = {
    "added_tokens.json": (25435, "d6c4f5455c5a5f4fe27fc12fcb48e1823829ace3cf43c64fd9f08199e0c91a73"),
    "chat_template.jinja": (1474, "2f27812dab7f333e471884e0c803d807f11953d5453140dfb1aaba234f872bc8"),
    "config.json": (2155, "7dc0128ff592e66934f0894d894fef61a960a9446995801ff98c895b77c0c7f3"),
    "generation_config.json": (133, "f688e88f7f102d267e2d4b774b521f019f92ad279ad4b9cfbf7d1fd9f6abd28c"),
    "model.safetensors": (1917255968, "f81de9c1db9fa5efcc0e7b330ae139303293706c071bbaeea2b0e8cd21c66b61"),
    "preprocessor_config.json": (641, "111872ab1e8bb7fd040ac5087bfced7ab8f011f02139b088cba294964c3b1d0e"),
    "processor_config.json": (137, "1568858960a9760c54431dae693a6152e601ff55cdf6d2eab97a4a99958faea0"),
    "special_tokens_map.json": (1152, "215bf3a1b155fafe3497f8790bedf280af92d29c2f0286c2f87a5c78baff8f7c"),
    "tokenizer.json": (11189060, "c8a215a59183d0d0781adc33bacd3ce6162716f7fd568fb30234a74d69803a7d"),
    "tokenizer.model": (1614363, "34ef7db83df785924fb83d7b887b6e822a031c56e15cff40aaf9b982988180df"),
    "tokenizer_config.json": (186948, "60a639c9e6933f4b4f14fa53a57bc15eb3d14ea6909637577582c27975d37c23"),
}
VULKAN_ZIP = f"llama-{encoder.RUNTIME_TAG}-bin-win-vulkan-x64.zip"
VULKAN_SIZE = 38788427
VULKAN_SHA = "58b409381586c749e74fca92e13223056a1723180e15600c27fc421a69b32257"
# SHA-256 over sorted (filename, SHA-256 hex) pairs of llama-server.exe and its DLLs.
RUNTIME_FILES_SHA = "8d2aca1819835ed8f170f3e3280c37ab62dbd10b0cb1bd69dbd873327ebf8869"
VISION_DIR = "vision-py311-cu130-2.13.0-tf5.27.1"
WHEELS = "https://download.pytorch.org/whl/cu130/"
VISION = (
    WHEELS + "torch-2.13.0%2Bcu130-cp311-cp311-win_amd64.whl"
    "#sha256=45e97bd9bc0416f4f4190b5098c55119a389fa5a7c8bbf2639f08f1d04e0a0dc",
    WHEELS + "torchvision-0.28.0%2Bcu130-cp311-cp311-win_amd64.whl"
    "#sha256=0c6921bb5e3e58d926f80ff894739c8b9b0e72fed59a062e19c934f13dfd53ea",
    "transformers==5.27.1", "pillow==12.2.0", "sentencepiece==0.2.1",
)


@dataclass(frozen=True)
class GPU:
    name: str
    uuid: str
    memory: int


def select_gpu(output):
    # NVIDIA reports slightly less than nominal VRAM on some Windows laptops.
    candidates = []
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        try:
            name, uuid, memory, capability, driver = row
            if (name.startswith("NVIDIA ") and uuid.startswith("GPU-") and int(memory) >= 3900
                    and float(capability) >= 7.5 and int(driver.split(".")[0]) >= 580):
                candidates.append(GPU(name, uuid, int(memory)))
        except ValueError:
            continue
    return max(candidates, key=lambda gpu: gpu.memory, default=None)


def detect_gpu():
    smi = Path(os.environ["SystemRoot"]) / "System32" / "nvidia-smi.exe"
    if not smi.is_file():
        smi = Path(os.environ["ProgramFiles"]) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe"
    if not smi.is_file():
        return None
    result = subprocess.run([str(smi), "--query-gpu=name,uuid,memory.total,compute_cap,driver_version",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
    if result.returncode:
        raise RuntimeError("显卡驱动检测失败。请检查 NVIDIA 驱动后重试。")
    return select_gpu(result.stdout)


def vulkan_device(executable, gpu):
    # Vulkan and CUDA device ordinals differ, especially on dual-GPU laptops.
    listing = subprocess.run([str(executable), "--list-devices"], capture_output=True, timeout=25, check=True)
    for line in (listing.stdout + b"\n" + listing.stderr).decode("utf8", "replace").splitlines():
        if match := re.fullmatch(r"\s*(Vulkan\d+):\s+" + re.escape(gpu.name) + r"\s+\(.*", line):
            return match[1]
    raise RuntimeError(f"Vulkan 未列出 {gpu.name}，请更新显卡驱动后重试。")


def verify_runtime(executable):
    files = [f for f in executable.parent.iterdir() if f.suffix.lower() == ".dll" or f == executable]
    manifest = "".join(f.name + _sha256(f) for f in sorted(files, key=lambda f: f.name))
    if hashlib.sha256(manifest.encode()).hexdigest() != RUNTIME_FILES_SHA:
        raise ValueError(f"Vulkan 运行库校验失败，请检查 {executable.parent}")


def _sha256(path):
    # The installer must not reuse an inference-time hash keyed by size and mtime.
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _matches(path, size, digest):
    return path.is_file() and path.stat().st_size == size and _sha256(path) == digest


def _asset(path, repo, revision, size, digest, offline):
    if _matches(path, size, digest):
        return
    if path.exists():
        raise ValueError(f"校验失败，已保留原文件。请检查 {path}")
    if offline:
        raise RuntimeError(f"离线缺少 {path.name}，请允许安装器联网补齐。")
    print(f"正在获取 {path.name}（{size / 1e6:.1f} MB）", flush=True)
    path.parent.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(path.parent).free < size:
        raise OSError(f"空间不足，{path.name} 需要 {size / 1e6:.1f} MB。")
    with TemporaryDirectory(dir=path.parent) as work:
        temp = Path(work) / path.name
        encoder._download(f"https://huggingface.co/{repo}/resolve/{revision}/{path.name}", temp, digest, size)
        temp.rename(path)


def _snapshot(repo, revision):
    return encoder.hub_cache() / ("models--" + repo.replace("/", "--")) / "snapshots" / revision


def _ranker(cache):
    snapshot = _snapshot(RANK_REPO, RANK_REVISION)
    candidates = [cache / research.RERANKER_MODEL, snapshot / research.RERANKER_MODEL,
                  snapshot.parent.parent / "blobs" / research.RERANKER_SHA]
    if configured := os.getenv("EASYRAG_RERANK_GGUF"):
        candidates.insert(0, Path(configured).expanduser())
    return next((p.resolve() for p in candidates if _matches(p, research.RERANKER_SIZE, research.RERANKER_SHA)),
                None)


def _vision_python(cache, uv, offline):
    # A dedicated, versioned environment can be reused by multiple plugin releases.
    root = cache / VISION_DIR
    python = root / "Scripts" / "python.exe"
    if python.is_file() and (root / ".ready").is_file():
        return python
    if offline:
        raise RuntimeError("离线缺少视觉环境。请提供已配置的 table-reader.json 或联网安装。")
    print("准备独立视觉环境，首次需下载约 2 GB 的 PyTorch 和其他依赖。", flush=True)
    if not python.is_file():
        subprocess.run([uv, "venv", "--no-config", "--python", sys.executable, str(root)], check=True)
    subprocess.run([uv, "pip", "install", "--no-config", "--python", str(python), "--only-binary", ":all:",
                    "--index-url", "https://pypi.org/simple", *VISION], check=True)
    return python


def _paddle(cache, uv, offline):
    existing = paddle_table.settings()
    if existing:
        folder = Path(existing["model"])
        for name, spec in PADDLE_FILES.items():
            if not _matches(folder / name, *spec):
                raise ValueError(f"本机表格配置与标准版本不符，请检查 {folder / name}。原设置已保留。")
        return existing
    snap = _snapshot(PADDLE_REPO, PADDLE_REVISION)
    folder = snap if all(_matches(snap / key, *spec) for key, spec in PADDLE_FILES.items()) else cache / "PaddleOCR-VL-1.8"
    if folder != snap:
        for name, spec in PADDLE_FILES.items():
            _asset(folder / name, PADDLE_REPO, PADDLE_REVISION, *spec, offline)
    python = _vision_python(cache, uv, offline)
    return dict(model=str(folder.resolve()), python=str(python), engine=paddle_table.ENGINE, auto=True)


def _check(env, config):
    """Exercise all three local backends before enabling the plugin. No library access."""
    from io import BytesIO
    from PIL import Image, ImageDraw

    os.environ.update(env)
    exe = encoder.vulkan_executable()
    try:
        vec = encoder.encode(exe, Path(env["EASYRAG_QWEN_GGUF"]), encoder.MODEL_SHA, ["local document"])
        print(f"Qwen3-Embedding 已生成 {len(vec[0])} 维向量。", flush=True)
        scores = research.rerank_scores("soil moisture", ["soil moisture monitoring", "urban transport"])
        print(f"Qwen3-Reranker 已对 {len(scores)} 条候选打分。", flush=True)
    finally:
        encoder._close()
    image = Image.new("RGB", (240, 112), "white")
    draw = ImageDraw.Draw(image)
    for x in (4, 120, 235):
        draw.line((x, 4, x, 107), fill="black", width=2)
    for y in (4, 56, 107):
        draw.line((4, y, 235, y), fill="black", width=2)
    for i, value in enumerate(("A", "B", "12", "34")):
        draw.text((46 + 116 * (i % 2), 16 + 52 * (i // 2)), value, fill="black", font_size=23)
    data = BytesIO()
    image.save(data, format="PNG")
    with TemporaryDirectory() as tmp:
        result = paddle_table._run(config, Path(tmp), [data.getvalue()])[0]
    paddle_table.decode(result["otsl"])
    print("PaddleOCR-VL 已完成离线表格识别。", flush=True)


def install(uv, offline):
    gpu = detect_gpu()
    if gpu is None:
        print("未检测到符合当前 CUDA 环境要求的独显。继续安装基础功能，保留 CPU 语义检索入口。")
        return {}
    print(f"检测到 {gpu.name}（{gpu.memory} MiB），核对本机三项标准组件。", flush=True)
    cache = encoder.encoder_cache()
    cache.mkdir(parents=True, exist_ok=True)
    exe = encoder.vulkan_executable()
    if not exe.is_file():
        encoder.install_runtime(exe, VULKAN_ZIP, VULKAN_SHA, VULKAN_SIZE, offline=offline)
    verify_runtime(exe)
    device = vulkan_device(exe, gpu)
    embedder, _ = encoder.native_assets()
    _asset(embedder, encoder.MODEL_REPO, encoder.MODEL_REVISION, encoder.MODEL_SIZE, encoder.MODEL_SHA, offline)
    ranker = _ranker(cache)
    if ranker is None:
        ranker = cache / research.RERANKER_MODEL
        _asset(ranker, RANK_REPO, RANK_REVISION, research.RERANKER_SIZE, research.RERANKER_SHA, offline)
    config = _paddle(cache, uv, offline)
    env = dict(EASYRAG_STANDARD_MODELS="1", EASYRAG_ENCODER_CACHE=str(cache),
               EASYRAG_QWEN_GGUF=str(embedder), EASYRAG_RERANK_GGUF=str(ranker),
               EASYRAG_VULKAN_DEVICE=device, EASYRAG_PADDLE_GPU=gpu.uuid,
               EASYRAG_PADDLE_MODEL=config["model"], EASYRAG_PADDLE_PYTHON=config["python"])
    if config.get("libraries"):
        env["EASYRAG_PADDLE_LIBRARIES"] = config["libraries"]
    print(f"在 {device} 和对应的 CUDA 设备上自检，首次加载需要一些时间。", flush=True)
    _check(env, config)
    runtime = cache / VISION_DIR
    if Path(config["python"]) == runtime / "Scripts" / "python.exe":
        (runtime / ".ready").touch()
    return env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--uv", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    try:
        env = install(args.uv, args.offline)
        with args.output.open("x", encoding="utf8") as stream:
            json.dump(env, stream)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        print(f"标准组件未就绪。{error}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
