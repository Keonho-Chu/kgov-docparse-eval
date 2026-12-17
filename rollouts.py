"""Codex session logs (rollouts), plain or compressed.

Codex 0.164 compresses older rollouts in place to rollout-*.jsonl.zst (seen 2026-11-11), so the audits read both forms.
zstd decoding uses the `zstandard` module when it is installed and Node's built-in zlib (Node >= 22.15) otherwise.
"""
import shutil
import subprocess
from pathlib import Path

NODE = shutil.which("node") or str(Path.home() / ".local/bin/node")
UNZSTD = "process.stdout.write(require('zlib').zstdDecompressSync(require('fs').readFileSync(process.argv[1])))"


def find(root: Path, pattern: str) -> list[Path]:
    """Rollouts under root matching a pattern written for the .jsonl name, plain or compressed."""
    return sorted(set(root.glob(pattern)) | set(root.glob(pattern + ".zst")))


def name(path: Path) -> str:
    """The rollout's .jsonl file name, also for a compressed file."""
    return path.name[:-4] if path.name.endswith(".zst") else path.name


def read_text(path: Path) -> str:
    if path.suffix != ".zst":
        return path.read_text(encoding="utf-8", errors="replace")
    try:
        import zstandard
    except ImportError:
        data = subprocess.run([NODE, "-e", UNZSTD, str(path)], capture_output=True, check=True).stdout
    else:
        with path.open("rb") as fh, zstandard.ZstdDecompressor().stream_reader(fh) as r:
            data = r.read()
    return data.decode("utf-8", errors="replace")
