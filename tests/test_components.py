"""Offline fixtures for the Windows standard installation and device selection."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from easyrag import components as c, local_encoder, paddle_table


class ComponentsTest(unittest.TestCase):
    def setUp(self):
        self.cache = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, EASYRAG_CONFIG_HOME=str(self.cache),
                                     EASYRAG_ENCODER_CACHE=str(self.cache)))

    def test_gpu_policy_and_separate_vulkan_device_order(self):
        name = "NVIDIA GeForce RTX 4070 Laptop GPU"
        row = f"{name}, GPU-xyz, 8188, 8.9, 591.59"
        gpu = c.select_gpu("NVIDIA T4, GPU-a, 4096, 7.5, 581.0\n" + row)
        self.assertEqual(gpu.name, name)
        with patch("subprocess.run") as run:
            run.return_value.stdout = ("Vulkan0: AMD Radeon 780M (16278 MiB)\n"
                                       f"  Vulkan1: {name} (7948 MiB, 7180 MiB free)\n").encode()
            run.return_value.stderr = b""
            self.assertEqual(c.vulkan_device("llama-server", gpu), "Vulkan1")
            run.return_value.stdout = b"Vulkan0: AMD Radeon (16278 MiB)\n"
            with self.assertRaises(RuntimeError):
                c.vulkan_device("llama-server", gpu)
        for info in ("", "N/A", row.replace("8188", "2048"), row.replace("8.9", "6.1"),
                     row.replace("591.59", "570.00")):
            self.assertIsNone(c.select_gpu(info))

    def test_no_compatible_gpu_does_not_fetch_or_modify_models(self):
        with patch.object(c, "detect_gpu", return_value=None), patch.object(local_encoder, "_download") as dl, \
                patch("subprocess.run") as child:
            self.assertEqual(c.install("uv", False), {})
            dl.assert_not_called()
            child.assert_not_called()
            self.assertEqual(list(self.cache.iterdir()), [])

    def test_missing_runtime_never_uses_network_offline(self):
        with patch.object(c, "detect_gpu", return_value=c.GPU("NVIDIA Test", "GPU-test", 8192)), \
                patch.object(local_encoder, "_download") as dl:
            with self.assertRaisesRegex(RuntimeError, "离线"):
                c.install("uv", True)
            dl.assert_not_called()

    def test_offline_missing_and_tampered_files_are_never_overwritten(self):
        path = self.cache / "fixture.gguf"
        signature = hashlib.sha256(b"test").hexdigest()
        with patch.object(local_encoder, "_download") as dl:
            with self.assertRaises(RuntimeError):
                c._asset(path, "repo", "rev", 4, signature, True)
            path.write_bytes(b"test")
            c._asset(path, "repo", "rev", 4, signature, False)
            before = path.stat()
            path.write_bytes(b"evil")
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            with self.assertRaises(ValueError):
                c._asset(path, "repo", "rev", 4, signature, False)
            self.assertEqual(path.read_bytes(), b"evil")
            dl.assert_not_called()

    def test_installer_enables_all_three_only_after_successful_self_test(self):
        gpu = c.GPU("NVIDIA Test", "GPU-test", 8192)
        exe = local_encoder.vulkan_executable()
        exe.parent.mkdir()
        exe.touch()
        config = dict(engine=paddle_table.ENGINE, python=str(self.cache/"python.exe"),
                      model=str(self.cache/"PaddleOCR-VL-1.8"), auto=True)
        with patch.object(c, "detect_gpu", return_value=gpu), patch.object(c, "verify_runtime"), \
                patch.object(c, "vulkan_device", return_value="Vulkan1"), \
                patch.object(local_encoder, "native_assets", return_value=(self.cache/local_encoder.MODEL, exe)), \
                patch.object(c, "_asset") as asset, patch.object(c, "_paddle", return_value=config), \
                patch.object(c, "_check") as check:
            env = c.install("uv", True)
            check.assert_called_once_with(env, config)
            self.assertEqual(asset.call_count, 2)
            self.assertEqual(env["EASYRAG_PADDLE_GPU"], gpu.uuid)
            self.assertTrue(env["EASYRAG_RERANK_GGUF"].endswith(c.research.RERANKER_MODEL))
            self.assertTrue(env["EASYRAG_QWEN_GGUF"].endswith(local_encoder.MODEL))
            with patch.dict(os.environ, env):
                self.assertEqual(paddle_table.settings()["model"], config["model"])
                self.assertTrue(paddle_table.settings()["auto"])
                (self.cache/"table-reader.json").write_text(json.dumps(dict(config, auto=False)))
                self.assertFalse(paddle_table.settings()["auto"])
            check.side_effect = RuntimeError("GPU error")
            with self.assertRaisesRegex(RuntimeError, "GPU error"):
                c.install("uv", True)

    def test_tampered_cached_runtime_is_not_executed(self):
        exe = local_encoder.vulkan_executable()
        exe.parent.mkdir()
        exe.write_bytes(b"unverified")
        with patch.object(c, "detect_gpu", return_value=c.GPU("NVIDIA Test", "GPU-test", 8192)), \
                patch("subprocess.run") as run:
            with self.assertRaisesRegex(ValueError, "Vulkan"):
                c.install("uv", True)
            run.assert_not_called()
