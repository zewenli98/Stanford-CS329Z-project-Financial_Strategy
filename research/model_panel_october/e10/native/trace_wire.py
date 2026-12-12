"""Store exact paid HTTP body bytes locally. HTTP headers and credentials are never copied."""

import gzip
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

from prepare_inputs import LOCAL


def record(root: Path, kind: str, wire: bytes):
    prefix = {"research": b"native-sdk-wire-v1\0", "manager": b"paired-portfolio-tools-v1\0"}[kind]
    digest = hashlib.sha256(prefix + wire).hexdigest()
    path = root / (digest + ".json.gz")
    if not path.is_file():
        root.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=root, delete=False) as tmp:
            tmp.write(gzip.compress(wire, compresslevel=5, mtime=0))
        os.replace(tmp.name, path)
    return digest


@contextmanager
def capture(module, kind, suffix):
    original = module.httpx

    class BodyRecorder:
        def __getattr__(self, name):
            return getattr(original, name)

        def post(self, endpoint, **kwargs):
            if endpoint != module.ENDPOINT:
                raise RuntimeError("Unexpected destination for the November recorder")
            wire = kwargs["content"]
            assert isinstance(wire, bytes)
            parsed = json.loads(wire)
            assert (
                parsed["provider"]["only"] == ["openai"]
                and parsed["provider"]["allow_fallbacks"] is False
            )
            record(LOCAL / "sent" / kind / suffix, kind, wire)
            return original.post(endpoint, **kwargs)

    with patch.object(module, "httpx", BodyRecorder()):
        yield
