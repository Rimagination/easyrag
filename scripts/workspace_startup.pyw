"""Run the installed viewer without opening a terminal or browser."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import msvcrt


folder = Path(__file__).resolve().parent


def regression(config, environment, log):
    if not config.get("regression_node"):
        return
    cases = folder / "regression-cases.json"
    script = folder / "check_workspace_citations.mjs"
    report = folder / "regression-result.json"
    fingerprint = hashlib.sha256(cases.read_bytes() + b"\0" + script.read_bytes()).hexdigest()
    version = config["version"]
    try:
        previous = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        previous = {}
    if (isinstance(previous, dict) and previous.get("status") == "passed" and previous.get("version") == version
            and previous.get("fingerprint") == fingerprint):
        return
    try:
        subprocess.run([config["regression_node"], str(script),
                        f"http://127.0.0.1:{config['port']}", version, str(cases), str(report), fingerprint],
                       env=environment, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                       creationflags=subprocess.CREATE_NO_WINDOW, timeout=180)
    except (OSError, TypeError, subprocess.TimeoutExpired) as error:
        report.write_text(json.dumps({"status": "failed", "version": version, "fingerprint": fingerprint,
                                      "error": str(error)}, ensure_ascii=False, indent=2), encoding="utf-8")


def supervise(log):
    try:
        config = json.loads((folder / "viewer.json").read_text(encoding="utf-8-sig"))
        environment = {**os.environ, **config["environment"]}
        index = Path(environment["EASYRAG_HOME"]) / "index.sqlite"
        delay = 1
        while True:
            # An external library can still be locked at sign-in. Never create a shadow index.
            if not index.is_file():
                time.sleep(3)
                continue
            print("Viewer startup:", datetime.now(timezone.utc).isoformat(), file=log, flush=True)
            started = time.monotonic()
            with subprocess.Popen([config["python"], "-I", "-X", "utf8", "-m", "easyrag.cli", "workspace", "--no-open", "--reader",
                                   "--port", str(config["port"])], env=environment, stdin=subprocess.DEVNULL,
                                  stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW) as viewer:
                try:
                    regression(config, environment, log)
                except (OSError, ValueError, KeyError) as error:
                    print("Citation regression:", error, file=log, flush=True)
                if viewer.wait() == 0:
                    return
                print("Viewer exited:", viewer.returncode, file=log, flush=True)
            delay = 1 if time.monotonic() - started > 30 else min(60, delay * 2)
            time.sleep(delay)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(error, file=log)


with (folder / "supervisor.lock").open("a+b") as lock:
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        raise SystemExit(0)
    with (folder / "viewer.log").open("a", encoding="utf-8") as log:
        supervise(log)
