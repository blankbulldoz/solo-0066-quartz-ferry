"""Write deterministic release bundles to disk as executable artifacts."""
import os
from pathlib import Path

from quartzferry.storage.encoding import encode


class ReleaseFiles:
    """Content-addressed JSON release files under ``<state>/releases/<target>/``."""

    def __init__(self, root):
        self.root = Path(root)

    def write(self, release_id, target, release):
        directory = self.root / target
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f'{release_id}.json'
        payload = encode(release).encode('utf-8')
        temporary = path.with_name(f'.{release_id}.tmp')
        temporary.write_bytes(payload)
        os.replace(temporary, path)
        return path

    def path(self, release_id, target=None):
        if target:
            candidate = self.root / target / f'{release_id}.json'
            if candidate.exists():
                return candidate
        matches = sorted(self.root.glob(f'*/{release_id}.json'))
        if not matches:
            raise FileNotFoundError(f'发布件文件不存在：{release_id}')
        return matches[0]
