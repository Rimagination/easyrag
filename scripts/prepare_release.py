"""Prepare a verified Windows release on main. Only workflow_dispatch omits --previous."""
import argparse
import json
import os
import re
import subprocess
from pathlib import Path

from scripts.build_release import ROOT, build

VERSION = r"[0-9]+\.[0-9]+\.[0-9]+"


def should_publish(version, previous, tags):
    def parts(value):
        if not re.fullmatch(VERSION, value):
            raise ValueError(f"Invalid version: {value}")
        return tuple(map(int, value.split(".")))

    current = parts(version)
    if previous is not None and current <= parts(previous):
        return False
    return all(current > parts(tag[1:]) for tag in tags if re.fullmatch("v" + VERSION, tag))


def notes_for(version, changelog):
    entries = re.split(r"^## +", changelog, flags=re.MULTILINE)[1:]
    matches = [e.partition("\n")[2].strip() for e in entries
               if re.match(re.escape(version) + r"(?=\s|$)", e)]
    if len(matches) != 1 or not matches[0]:
        raise ValueError(f"Expected one non-empty CHANGELOG entry for {version}")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    previous = json.loads(args.previous.read_bytes())["version"] if args.previous else None
    version = json.loads((ROOT / ".codex-plugin/plugin.json").read_bytes())["version"]
    tags = subprocess.check_output(["git", "tag", "--list", "v*"], cwd=ROOT, text=True).splitlines()
    if not should_publish(version, previous, tags):
        print(f"No new release for {version}.")
        return

    notes = notes_for(version, (ROOT / "CHANGELOG.md").read_text("utf-8"))
    dest = ROOT / "dist" / f"release-{version}"
    result = build(dest)
    package = result["package"]
    (dest / "notes.md").write_text(
        f"### Windows x64\n\n下载 **{package}** 和同名的 `.sha256` 文件，核对后解压，打开 `ReadMe.html`。\n\n"
        f"SHA-256 · `{result['sha256']}`\n\n### 更新内容\n\n{notes}\n",
        encoding="utf-8",
    )
    print(json.dumps(result))
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            print(f"version={version}", file=output)


if __name__ == "__main__":
    main()
