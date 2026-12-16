"""Release and archive-boundary regressions, with no writes to the working marketplace."""
import io
import shutil
import stat
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile, ZipInfo

from easyrag.note_exports import _ArchiveBudget, _zip_tree
from scripts import build_release as release


def packed(name, data, link=False):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        item = ZipInfo(name)
        if link:
            item.external_attr = stat.S_IFLNK << 16
        archive.writestr(item, data)
    return buffer.getvalue()


class TestRelease(unittest.TestCase):
    def test_deterministic_allowlist_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp).resolve()
            source = work / "src-copy"
            _, files = release.payload()
            for key, data in files.items():
                if key.startswith(release.PLUGIN):
                    dst = source / key.removeprefix(release.PLUGIN)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(data)
            market = source / ".agents/plugins/marketplace.json"
            market.parent.mkdir(parents=True)
            shutil.copyfile(release.ROOT / ".agents/plugins/marketplace.json", market)
            for key in ("dist/marketplace/plugins/easyrag/leftover.txt", ".local/index.sqlite",
                        "src/easyrag/private.pdf", "src/easyrag/workspace_ui/extra.js"):
                dest = source / key
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_text("must not ship")
            a = release.build(work / "a", source)
            b = release.build(work / "b")
            self.assertEqual(a, b)
            target = work / "a" / a["package"]
            with ZipFile(target, "a") as archive:
                archive.writestr("private.txt", "test")
            with self.assertRaisesRegex(ValueError, "unexpected"):
                release.verify(target, files)
            module = source / "src/easyrag/unknown.py"
            module.write_text("test")
            with self.assertRaisesRegex(ValueError, "allowlist"):
                release.payload(source)

    def test_private_path_or_secret_blocks_build(self):
        for text in (b"C:/Users/example", rb"D:\private\test", b"https://user:pass@example.org",
                     b"sk-" + b"X" * 48, b"-----BEGIN RSA PRIVATE KEY-----"):
            with self.assertRaises(ValueError):
                release.inspect("file.py", text)

    def test_export_limits_follow_nested_zip(self):
        nested = packed("paper.pdf", b"012345")
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            for data in (packed("../paper.pdf", b""), packed("CON.pdf", b""),
                         packed("link.pdf", b"abc", link=True), packed("Export.zip", nested)):
                with self.assertRaises(ValueError):
                    _zip_tree(io.BytesIO(data), dest, budget=_ArchiveBudget(2, len(nested) + 5))
            self.assertFalse(list(dest.iterdir()))


class TestReleasePlan(unittest.TestCase):
    def test_version_trigger_and_backfill(self):
        from scripts.prepare_release import should_publish

        self.assertTrue(should_publish("0.1.100", "0.1.99", ["v0.1.99"]))
        self.assertTrue(should_publish("0.1.99", None, []))
        self.assertFalse(should_publish("0.1.99", "0.1.99", []))
        self.assertFalse(should_publish("0.1.98", "0.1.99", []))
        self.assertFalse(should_publish("0.1.99", None, ["v0.1.99"]))
        self.assertFalse(should_publish("0.1.99", None, ["v0.1.100"]))

    def test_release_notes_are_version_specific(self):
        from scripts.prepare_release import notes_for

        log = "# History\n## 0.1.100 · 2026-12-16\n\n- New\n\n## 0.1.10\n- Older\n"
        self.assertEqual(notes_for("0.1.100", log), "- New")
        self.assertEqual(notes_for("0.1.10", log), "- Older")
        for invalid in ("", "## 0.1.100\n", log + log):
            with self.assertRaises(ValueError):
                notes_for("0.1.100", invalid)
