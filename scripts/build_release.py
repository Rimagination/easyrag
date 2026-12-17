"""Build and verify a private Codex marketplace installer. Never package the working dist/."""
import argparse
import hashlib
import json
import re
import stat
import tempfile
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
MARKET = "marketplace/.agents/plugins/marketplace.json"
PLUGIN = "marketplace/plugins/easyrag/"
FIXED = (
    "pyproject.toml", "uv.lock", ".python-version", ".codex-plugin/plugin.json",
    ".mcp.json", "skills/easyrag/SKILL.md", "scripts/install_workspace_autostart.ps1",
    "scripts/workspace_startup.pyw",
    *("src/easyrag/workspace_ui/" + p for p in
      ("index.html", "workspace.css", "workspace.js", "evidence.css", "evidence.js", "open.js")),
)
LAUNCHER = ("Install.cmd", "Install.ps1", "ReadMe.html", "Diagnostics.cmd")
RISK = re.compile(
    r"(?i)(?:\b[a-z]:[\\/]|file:/{2,3}[a-z]:|/Users/[^/\s]+/|/home/[^/\s]+/"
    r"|-----BEGIN [\w ]*PRIVATE KEY-----|(?:sk-|ghp_|github_pat_)[a-zA-Z0-9_-]{24,}"
    r"|https?://[^\s/@]{1,80}:[^\s/@]+@|Bearer\s+[a-z0-9._-]{30,})"
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(root, name):
    path = root / name
    if not path.is_file() or path.resolve() != path or path.stat().st_size > 2_000_000:
        raise ValueError(f"Expected a regular package file: {name}")
    return path.read_bytes()


def inspect(name, data):
    text = data.decode("utf-8-sig")
    if "\x00" in text or RISK.search(text):
        raise ValueError(f"Unexpected local path, credential or binary in {name}")
    if name.endswith(".json"):
        json.loads(text)


def payload(root=ROOT):
    modules = (ROOT / "scripts/release_modules.txt").read_text("utf8").splitlines()
    if any(not re.fullmatch("[a-z_][a-z_0-9]*", m) for m in modules):
        raise ValueError("Invalid module list")
    meta = json.loads(read(root, ".codex-plugin/plugin.json"))
    version = meta["version"]
    if not re.fullmatch(r"\d+\.\d+\.\d+", version) or meta["name"] != "easyrag":
        raise ValueError("Unexpected plugin identity")
    if tuple(map(int, version.split("."))) < (0, 2, 0):
        modules = [m for m in modules if m not in {"numeric_evidence", "sections", "page_coverage",
                                                  "printed_outline", "body_outline"}]
    if version in {f"0.1.{n}" for n in range(87, 106)}:
        modules.remove("knowledge_table")
    if version in {f"0.1.{n}" for n in range(87, 105)}:
        modules.remove("knowledge_zh")
    if version in {f"0.1.{n}" for n in range(87, 103)}:
        modules.remove("evidence_state")
    if version in {f"0.1.{n}" for n in range(87, 100)}:
        modules = [m for m in modules if m not in {"figures", "knowledge", "knowledge_model", "knowledge_sync"}]
    if version in {f"0.1.{n}" for n in range(87, 99)}:
        modules = [m for m in modules if m not in {"components", "paddle_table", "table_alignment", "table_jobs"}]
    if version in {f"0.1.{n}" for n in range(87, 97)}:
        modules.remove("discovery")
    if version in {f"0.1.{n}" for n in range(87, 93)}:
        modules = [m for m in modules if m != "managers"]
    if version == "0.1.87":
        modules = [m for m in modules if m not in {"sharing", "lifecycle", "diagnostics"}]
    actual = {p.stem for p in (root / "src/easyrag").glob("*.py")}
    if actual != set(modules):
        raise ValueError(f"Review module allowlist: {actual ^ set(modules)}")
    files = {PLUGIN + k: read(root, k) for k in [*FIXED, *(f"src/easyrag/{m}.py" for m in modules)]}
    skill_ui = "skills/easyrag/agents/openai.yaml"
    if (root / skill_ui).is_file():
        files[PLUGIN + skill_ui] = read(root, skill_ui)
    project = tomllib.loads(files[PLUGIN + "pyproject.toml"].decode())
    if version != "0.1.87":
        if (project["project"].get("license") != "MIT" or meta.get("license") != "MIT"
                or b"Copyright (c) 2026 EasyRAG contributors" not in read(root, "LICENSE")):
            raise ValueError("Missing or inconsistent MIT license")
        for notice in ("LICENSE", "THIRD_PARTY.md"):
            files[notice] = files[PLUGIN + notice] = read(root, notice)
    else:
        for notice in ("LICENSE", "THIRD_PARTY.md"):
            files[notice] = read(ROOT, notice)
    lock = tomllib.loads(files[PLUGIN + "uv.lock"].decode())
    if (project["project"]["version"] != version
            or f'__version__ = "{version}"' not in files[PLUGIN + "src/easyrag/__init__.py"].decode()
            or [p["version"] for p in lock["package"] if p["name"] == "easyrag"] != [version]):
        raise ValueError("Inconsistent versions")
    expected = {"command": "uv", "cwd": ".", "startup_timeout_sec": 120,
                "args": ["run", "--locked", "--no-editable", "easyrag", "mcp"]}
    if "paddle_table" in modules:
        expected["tool_timeout_sec"] = 600
    if json.loads(files[PLUGIN + ".mcp.json"]) != {"mcpServers": {"easyrag": expected}}:
        raise ValueError("Only the unconfigured portable manifest may ship")
    market = json.loads(read(root, ".agents/plugins/marketplace.json"))
    if (market["name"] != "easyrag-local" or len(market["plugins"]) != 1
            or market["plugins"][0]["name"] != "easyrag"):
        raise ValueError("Unexpected marketplace")
    market["plugins"][0]["source"] = {"source": "local", "path": "./plugins/easyrag"}
    files[MARKET] = json.dumps(market, indent=2).encode()
    for k in LAUNCHER:
        files[k] = read(ROOT, "scripts/windows/" + k).replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    for name, data in files.items():
        inspect(name, data)
    files["manifest.json"] = json.dumps(
        {"version": version, "sha256": {k: sha(v) for k, v in files.items()}},
        sort_keys=True, indent=2,
    ).encode()
    return version, files


def verify(target, expected):
    with ZipFile(target) as archive:
        if sorted(archive.namelist()) != sorted(expected):
            raise ValueError("Archive has missing, duplicate or unexpected files")
        for info in archive.infolist():
            name = info.filename
            if info.file_size != len(expected[name]) or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"Unexpected size or type for {name}")
            data = archive.read(info)
            if sha(data) != sha(expected[name]):
                raise ValueError(f"Mismatch in {name}")
            inspect(name, data)


def build(dest, root=ROOT):
    version, files = payload(root)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / f"EasyRAG-{version}-win-x64.zip"
    with tempfile.TemporaryDirectory(dir=dest) as work:
        temp = Path(work) / target.name
        with ZipFile(temp, "w") as out:
            for name in sorted(files):
                out.writestr(ZipInfo(name), files[name], compress_type=ZIP_DEFLATED, compresslevel=9)
        verify(temp, files)
        if target.exists() and target.read_bytes() != temp.read_bytes():
            raise FileExistsError("Different build exists. Choose a new output directory or version.")
        if not target.exists():
            temp.rename(target)
    digest = sha(target.read_bytes())
    target.with_suffix(".zip.sha256").write_text(f"{digest}  {target.name}\n", encoding="ascii", newline="\n")
    return {"package": target.name, "files": len(files), "bytes": target.stat().st_size, "sha256": digest}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        verify(args.verify, payload(args.source.resolve())[1])
        print("Validated against source.")
    else:
        print(json.dumps(build(args.dest.resolve(), args.source.resolve()), indent=2))
