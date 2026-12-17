"""Signed update boundaries and isolated data preservation."""
import base64
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from zipfile import ZipFile

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from easyrag import updater
from easyrag.index import SCHEMA_VERSION


def archive(entries=None):
    out = io.BytesIO()
    with ZipFile(out, 'w') as z:
        for name, content in (entries or {'Install.ps1': b'test', 'manifest.json': b'{"version":"1.0.1"}'}).items():
            z.writestr(name, content)
    return out.getvalue()


class Updates(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name) / 'managed'
        (self.base / 'marketplace').mkdir(parents=True)
        (self.base / 'marketplace' / '.easyrag-managed').write_text('1.0.0')
        self.library = Path(self.tmp.name) / 'research'
        self.library.mkdir()
        (self.library / 'index.sqlite').write_bytes(b'original index and vector data')
        (self.library / 'paper.pdf').write_bytes(b'original paper')
        self.private = Ed25519PrivateKey.generate()
        self.public = base64.b64encode(self.private.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw)).decode()

    def payload(self, data=None, **changes):
        data = data or archive()
        meta = {'version': '1.0.1', 'sha256': hashlib.sha256(data).hexdigest(), 'size': len(data),
                'url': updater.REPO + '/download/v1.0.1/EasyRAG-1.0.1-win-x64.zip',
                'expires': (datetime.now(timezone.utc) + timedelta(days=5)).isoformat(),
                'index_schema': SCHEMA_VERSION, 'data_compatible': True}
        meta.update(changes)
        raw = json.dumps(meta, sort_keys=True).encode()
        return data, raw, base64.b64encode(self.private.sign(raw)), meta

    def fetch(self, data, raw, sig):
        def get(url, limit):
            result = raw if url == updater.FEED else sig if url == updater.FEED + '.sig' else data
            self.assertLessEqual(len(result), limit)
            return result
        return get

    def test_signed_install_and_failed_install_leave_library_unchanged(self):
        data, raw, sig, meta = self.payload()
        before = {p.name: p.read_bytes() for p in self.library.iterdir()}
        seen = []
        result = updater.run(self.base, key=self.public, get=self.fetch(data, raw, sig),
                             install=lambda path: seen.append((path / 'Install.ps1').read_bytes()))
        self.assertEqual(result['version'], '1.0.1')
        self.assertEqual(seen, [b'test'])
        self.assertEqual(json.loads((self.base / 'updates/state.json').read_text())['status'], 'installed')
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.library.iterdir()})
        with self.assertRaisesRegex(RuntimeError, 'failed'):
            updater.run(self.base, key=self.public, get=self.fetch(data, raw, sig),
                        install=mock.Mock(side_effect=RuntimeError('failed')))
        self.assertEqual((self.base / 'marketplace/.easyrag-managed').read_text(), '1.0.0')
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.library.iterdir()})

    def test_signature_and_replay_and_schema_fail_closed(self):
        data, raw, sig, _ = self.payload()
        with self.assertRaisesRegex(ValueError, 'signature'):
            updater.verify_manifest(raw + b' ', sig, self.public, current='1.0.0')
        for changed in ({'version':'0.9.9'}, {'index_schema': SCHEMA_VERSION + 1}, {'data_compatible':False},
                        {'url':'https://evil.example/package'},
                        {'expires':'2000-01-01T00:00:00+00:00'}):
            _, candidate, signature, _ = self.payload(**changed)
            with self.assertRaises(ValueError):
                updater.verify_manifest(candidate, signature, self.public, current='1.0.0')
        with self.assertRaisesRegex(ValueError, 'release signing key'):
            updater.run(self.base, key='', get=mock.Mock())

    def test_zip_traversal_and_corruption_fail_before_install(self):
        for name in ('../paper.pdf', 'folder/../../paper.pdf', 'C:/a', 'CON.txt'):
            data, raw, sig, _ = self.payload(archive({'Install.ps1':b'a','manifest.json':b'{}',name:b'x'}))
            callback = mock.Mock()
            with self.assertRaisesRegex(ValueError, 'Unsafe'):
                updater.run(self.base, key=self.public, get=self.fetch(data, raw, sig), install=callback)
            callback.assert_not_called()
        data, raw, sig, _ = self.payload()
        with self.assertRaisesRegex(ValueError, 'digest'):
            updater.run(self.base, key=self.public, get=self.fetch(bytes([data[0] ^ 1]) + data[1:], raw, sig), install=mock.Mock())

    def test_opt_in_requires_trusted_key(self):
        self.assertEqual(updater.configure('status', self.base, key='')['mode'], 'off')
        with self.assertRaises(ValueError):
            updater.configure('auto', self.base, key='')
        updater.configure('auto', self.base, key=self.public)
        self.assertEqual(updater.configure('status', self.base, key=self.public)['mode'], 'auto')
        updater.configure('off', self.base, key=self.public)
        self.assertEqual(updater.configure('status', self.base, key=self.public)['mode'], 'off')

    def test_offline_mode_never_requests_update(self):
        get = mock.Mock()
        with mock.patch.dict('os.environ', {'EASYRAG_OFFLINE': '1'}):
            with self.assertRaisesRegex(ValueError, 'offline'):
                updater.check(self.base, key=self.public, get=get)
        get.assert_not_called()

    def test_active_process_blocks_install_until_it_exits(self):
        data, raw, sig, _ = self.payload()
        code = ('import sys; from pathlib import Path; from easyrag.updater import session_lease; '
                'c=session_lease(Path(sys.argv[1])); c.__enter__(); print("ready",flush=True); '
                'sys.stdin.readline(); c.__exit__(None,None,None)')
        proc = subprocess.Popen([sys.executable, '-c', code, str(self.base)], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            self.assertEqual(proc.stdout.readline().strip(), 'ready')
            callback = mock.Mock()
            with self.assertRaises(TimeoutError):
                updater.run(self.base, key=self.public, get=self.fetch(data, raw, sig), install=callback, wait_seconds=0)
            callback.assert_not_called()
        finally:
            proc.stdin.write('\n'); proc.stdin.flush()
            proc.communicate(timeout=10)
        self.assertEqual(proc.returncode, 0)
        updater.run(self.base, key=self.public, get=self.fetch(data, raw, sig), install=callback)
        callback.assert_called_once()

    def test_disabled_during_wait_cancels_install(self):
        data, raw, sig, _ = self.payload()
        updater.configure('off', self.base, key=self.public)
        callback = mock.Mock()
        updater.run(self.base, key=self.public, get=self.fetch(data, raw, sig), install=callback, require_auto=True)
        callback.assert_not_called()
        self.assertEqual(json.loads((self.base / 'updates/state.json').read_text())['status'], 'cancelled')

    def test_release_signer_matches_embedded_public_key(self):
        from scripts.sign_update import sign
        data = archive()
        package = Path(self.tmp.name) / 'EasyRAG-1.0.1-win-x64.zip'
        package.write_bytes(data)
        private = base64.b64encode(self.private.private_bytes(serialization.Encoding.Raw,
                   serialization.PrivateFormat.Raw, serialization.NoEncryption())).decode()
        sign(package.parent, '1.0.1', private, self.public, SCHEMA_VERSION)
        raw=(package.parent/'updates.json').read_bytes()
        sig=(package.parent/'updates.json.sig').read_bytes()
        self.assertEqual(updater.verify_manifest(raw, sig, self.public, current='1.0.0')['sha256'],
                         hashlib.sha256(data).hexdigest())
        with self.assertRaisesRegex(ValueError, 'does not match'):
            sign(package.parent, '1.0.1', private, base64.b64encode(b'0'*32).decode(), SCHEMA_VERSION)

    def test_candidate_mcp_smoke_uses_disposable_home(self):
        result = subprocess.run([sys.executable, '-I', '-m', 'easyrag.updater', '--smoke',
                                 str(Path(self.tmp.name) / 'smoke-home')],
                                capture_output=True, text=True, timeout=100)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), updater.__version__)
        self.assertEqual((self.library / 'index.sqlite').read_bytes(), b'original index and vector data')

    def test_incompatible_release_does_not_produce_auto_update_metadata(self):
        from scripts import sign_update
        with mock.patch('easyrag.updater.TRUSTED_KEY_B64', self.public), \
             mock.patch.object(sys, 'argv', ['sign_update', self.tmp.name, '1.0.1']), \
             mock.patch.dict('os.environ', {'EASYRAG_UPDATE_DATA_COMPATIBLE': 'false'}):
            sign_update.main()
            self.assertFalse((Path(self.tmp.name)/'updates.json').exists())
            (Path(self.tmp.name)/'updates.json').write_text('stale')
            with self.assertRaisesRegex(RuntimeError, 'Stale update metadata'):
                sign_update.main()


if __name__ == '__main__':
    unittest.main()
