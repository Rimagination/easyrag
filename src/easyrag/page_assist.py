"""Optional offline workers. Only the server chooses the executable and PDF."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock

DOCLING_START = 3001
_LOCK = Lock()


def analyze(home, doc, page, engine):
    if engine not in {"docling", "rapidocr"}:
        raise ValueError("Unsupported page reader")
    exe = os.environ.get(f"EASYRAG_{engine.upper()}_PYTHON")
    if not exe or not Path(exe).is_file():
        raise ValueError(f"{engine} offline worker unavailable")
    key = doc["file_sha256"]
    path = Path(doc["path"])
    if path.suffix.lower() != ".pdf" or not key or len(key) != 64 or not all(c in "0123456789abcdef" for c in key):
        raise ValueError("Expected an indexed PDF")
    root = Path(os.environ.get("EASYRAG_AUX_HOME") or Path(home) / "page-assist")
    directory = root / engine / key
    directory.mkdir(parents=True, exist_ok=True)
    cached = directory / f"{page}-v1.json"
    with _LOCK:
        if not cached.is_file():
            with TemporaryDirectory(dir=directory) as tmp:
                result = Path(tmp) / "result.json"
                env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TEMP=tmp, TMP=tmp,
                           PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
                env.pop("PYTHONPATH", None)
                try:
                    proc = subprocess.run([exe, "-I", str(Path(__file__).resolve()), engine, str(path.resolve()),
                                           str(page), str(result)], cwd=tmp, stdin=subprocess.DEVNULL,
                                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env,
                                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=180)
                except subprocess.TimeoutExpired as error:
                    raise ValueError(f"{engine} timed out") from error
                if proc.returncode or not result.is_file():
                    raise ValueError(f"{engine} could not read this page: " +
                                     proc.stderr.decode("utf8", "replace").strip().split("\n")[-1][:230])
                with path.open("rb") as file:
                    if hashlib.file_digest(file, "sha256").hexdigest() != key:
                        raise ValueError("Original PDF changed during analysis")
                os.replace(result, cached)
        return json.loads(cached.read_bytes())


def _docling(path, page):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import AcceleratorOptions, PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from importlib.metadata import version

    options = PdfPipelineOptions(do_ocr=False, do_table_structure=True,
                                 accelerator_options=AcceleratorOptions(num_threads=3, device="cpu"))
    options.table_structure_options.mode = TableFormerMode.ACCURATE
    parser = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    obj = parser.convert(path, page_range=(page, page)).document.export_to_dict()
    size = obj["pages"][str(page)]["size"]
    tables = []
    for table in obj.get("tables", []):
        if not any(p["page_no"] == page for p in table["prov"]):
            continue
        tables.append(dict(source="docling", cells=table["data"]["table_cells"],
                           page_size=[size["width"], size["height"]],
                           table_id=DOCLING_START + len(tables)))
    return dict(tables=tables, engine="docling", version=version("docling"), physical_page=page)


def _rapid(path, page):
    from importlib.metadata import version
    import numpy as np
    import pymupdf
    from rapidocr_onnxruntime import RapidOCR

    with pymupdf.open(path) as doc:
        pg = doc[page - 1]
        scale = min(3, 3600 / max(pg.rect.width, pg.rect.height))
        pix = pg.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        words, _ = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)(image[:, :, ::-1].copy())
        spans = []
        for poly, text, confidence in words or []:
            x, y = zip(*poly)
            bounds = [min(x)/scale, min(y)/scale, max(x)/scale, max(y)/scale]
            if pg.rotation:
                bounds = list(pymupdf.Rect(bounds) * pg.derotation_matrix)
            spans.append(dict(text=text, confidence=float(confidence), bbox=bounds))
    return dict(engine="rapidocr", version=version("rapidocr_onnxruntime"), physical_page=page,
                status="unverified", spans=spans, bbox_unit="pdf-point", bbox_origin="top-left")


def _load_paddle(request):
    if request.get("libraries"):
        sys.path.insert(0, request["libraries"])
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise ValueError("This PaddleOCR-VL worker needs a CUDA device")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    options = {"local_files_only": True, "trust_remote_code": False}
    proc = transformers.AutoProcessor.from_pretrained(request["model"], **options)
    net = transformers.AutoModelForImageTextToText.from_pretrained(
        request["model"], dtype=dtype, use_kernels=False, **options).to("cuda").eval()
    return proc, net, dtype


def _paddle_worker(directory, loaded=None):
    """Run only in the configured external interpreter, with rendered table crops."""
    from time import monotonic

    request = json.loads((directory / "request.json").read_bytes())
    proc, net, dtype = loaded or _load_paddle(request)
    import torch
    import transformers
    from PIL import Image

    size = {"shortest_edge": proc.image_processor.size["shortest_edge"], "longest_edge": 1280*28*28}
    with torch.inference_mode():
        for i in range(request["count"]):
            start = monotonic()
            with Image.open(directory / f"{i}.png") as f:
                image = f.convert("RGB")
            prompt = [{"role": "user", "content": [
                {"type": "image", "image": image}, {"type": "text", "text": "Table Recognition:"}]}]
            inputs = proc.apply_chat_template(
                prompt, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                processor_kwargs={"images_kwargs": {"size": size}}).to("cuda")
            for key, value in inputs.items():
                if torch.is_floating_point(value):
                    inputs[key] = value.to(dtype)
            output = net.generate(**inputs, max_new_tokens=3072, do_sample=False, use_cache=True)
            ids = output[0, inputs["input_ids"].shape[1]:].tolist()
            if ids[-1:] == [proc.tokenizer.eos_token_id]:
                ids.pop()
            elif len(ids) >= 3072:
                raise ValueError("Table output truncated. Select a smaller table region.")
            result = dict(otsl=proc.decode(ids), seconds=round(monotonic()-start, 2),
                          tokens=len(ids), transformers=transformers.__version__)
            (directory / f"{i}.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
    return proc, net, dtype


def _serve_paddle():
    # The private pipe carries only temporary directories chosen by EasyRAG.
    # A parent disconnect closes stdin, including after an unclean MCP exit.
    pipe, sys.stdout = sys.stdout, sys.stderr
    loaded = None
    for line in sys.stdin:
        try:
            loaded = _paddle_worker(Path(json.loads(line)), loaded)
        except Exception as exc:
            print(json.dumps({"error": str(exc)[:180]}), file=pipe, flush=True)
            return
        print('{"ok":true}', file=pipe, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "paddleocr_vl":
        if sys.argv[2:] == ["serve"]:
            _serve_paddle()
        else:
            _paddle_worker(Path.cwd())
        sys.exit(0)
    _, name, pdf, number, output = sys.argv
    report = {"docling": _docling, "rapidocr": _rapid}[name](Path(pdf), int(number))
    Path(output).write_text(json.dumps(report, ensure_ascii=False), encoding="utf8")

