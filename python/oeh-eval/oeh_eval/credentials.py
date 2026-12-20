"""Credential-shaped strings in evaluation records, reported by file, line and kind, never by value.

A harness that calls a hosted model holds an API key, and everything an attempt records is sealed, hashed and shared:
tables and pulled records go into Git, archives leave the pod. None of it may hold a credential. The patterns are
the key formats of the services an OEH evaluation touches, long enough that ordinary text does not match them.

    python -m oeh_eval.credentials <file or directory>...     # exit 1 and a list when something is found
"""

from __future__ import annotations

from pathlib import Path
import re
import sys
from typing import Iterable

PATTERNS = (
    ("Anthropic API key", re.compile(rb"sk-ant-[A-Za-z0-9_-]{20,}")),
    ("OpenAI API key", re.compile(rb"sk-(?!ant-)(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{32,}")),
    ("GitHub token", re.compile(rb"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{50,}")),
    ("Hugging Face token", re.compile(rb"hf_[A-Za-z0-9]{34,}")),
    ("AWS access key id", re.compile(rb"(?:AKIA|ASIA)[0-9A-Z]{16}")),
    ("RunPod API key", re.compile(rb"rpa_[A-Za-z0-9]{30,}")),
    ("bearer credential", re.compile(rb"(?i)authorization[\"']?\s*[:=]\s*[\"']?bearer\s+[A-Za-z0-9._~+/=-]{20,}")),
    ("private key block", re.compile(rb"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----")),
)
# Media and arrays hold no text a key could be written into; model weights are not evidence.
SKIP_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".avi", ".npz", ".npy", ".pt", ".pth",
                           ".safetensors", ".bin", ".h5", ".hdf5", ".usd", ".usdz"})
MAX_BYTES = 256 << 20


def _files(paths: Iterable[Path]) -> Iterable[Path]:
    for root in paths:
        root = Path(root)
        if root.is_file():
            yield root
        elif root.is_dir():
            yield from sorted(path for path in root.rglob("*") if path.is_file() and not path.is_symlink())


def scan(paths: Iterable[Path]) -> list[str]:
    """``<path>:<line> <kind>`` for every credential-shaped string in the text files under ``paths``."""
    findings = []
    for path in _files(paths):
        if path.suffix.lower() in SKIP_SUFFIXES:
            continue
        try:
            if path.stat().st_size > MAX_BYTES:
                findings.append(f"{path}: larger than {MAX_BYTES >> 20} MiB, not scanned; check it by hand")
                continue
            data = path.read_bytes()
        except OSError as exc:
            findings.append(f"{path}: unreadable ({type(exc).__name__}); check it by hand")
            continue
        if b"\0" in data[:8192]:  # binary
            continue
        for kind, pattern in PATTERNS:
            for match in pattern.finditer(data):
                line = data.count(b"\n", 0, match.start()) + 1  # outside the f-string: Python < 3.12
                findings.append(f"{path}:{line} {kind}")
    return findings


def refuse(paths: Iterable[Path], what: str) -> None:
    """Raise ValueError naming every finding, so records holding a credential are never turned into shared output."""
    findings = scan(paths)
    if findings:
        raise ValueError(f"{what}: credential-shaped strings in the evaluation records ({len(findings)}; values not "
                         "shown). Rotate the credential, then remove it from the records before sharing any of them:\n"
                         + "\n".join(findings))


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print(__doc__.strip().splitlines()[-1].strip(), file=sys.stderr)
        return 2
    findings = scan(Path(arg) for arg in args)
    for finding in findings:
        print(finding)
    print(f"credential scan: {len(findings)} finding(s) in {', '.join(args)}", file=sys.stderr)
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
