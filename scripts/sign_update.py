"""Sign one release feed using an externally supplied Ed25519 private key."""
import base64
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def sign(dest: Path, version: str, private_b64: str, expected_public: str, schema: int):
    from easyrag.updater import REPO, version as parse_version

    parse_version(version)
    private = Ed25519PrivateKey.from_private_bytes(base64.b64decode(private_b64, validate=True))
    public = base64.b64encode(private.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw)).decode("ascii")
    if not expected_public or public != expected_public:
        raise ValueError("Release key does not match the embedded trusted key")
    name = f"EasyRAG-{version}-win-x64.zip"
    package = dest / name
    raw = package.read_bytes()
    metadata = {"version": version, "sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw),
                "url": f"{REPO}/download/v{version}/{name}",
                "expires": (datetime.now(timezone.utc) + timedelta(days=180)).isoformat(),
                "index_schema": schema, "data_compatible": True}
    payload = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    (dest / "updates.json").write_bytes(payload)
    (dest / "updates.json.sig").write_bytes(base64.b64encode(private.sign(payload)))


def main():
    import sys
    from easyrag.index import SCHEMA_VERSION
    from easyrag.updater import TRUSTED_KEY_B64

    dest, version = Path(sys.argv[1]), sys.argv[2]
    def skip(reason):
        if any((dest / name).exists() for name in ("updates.json", "updates.json.sig")):
            raise RuntimeError("Stale update metadata exists; use a clean release directory")
        print(reason)

    if TRUSTED_KEY_B64:
        if os.environ.get("EASYRAG_UPDATE_DATA_COMPATIBLE") != "true":
            skip("Data compatibility not confirmed; automatic update metadata will not be published.")
            return
        key = os.environ.get("EASYRAG_UPDATE_SIGNING_KEY")
        if not key:
            raise RuntimeError("Trusted update key is configured but the release signing secret is missing")
        sign(dest, version, key, TRUSTED_KEY_B64, SCHEMA_VERSION)
    else:
        skip("No trusted release key configured; automatic update assets are not published.")


if __name__ == "__main__":
    main()
