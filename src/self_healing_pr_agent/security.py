"""Deterministic guards: paths, protected files, secrets, diff size, untrusted-data wrapping."""

import html
import re
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

from self_healing_pr_agent.config import get_settings


class SecurityError(ValueError):
    """Raised when an input violates a security invariant."""


PROTECTED_DIRS: frozenset[str] = frozenset({".git", ".github"})
PROTECTED_NAMES: frozenset[str] = frozenset({"claude.md", "security.py", "mcp_server.py"})
SECRET_PATTERNS: dict[str, re.Pattern[str]] = {
    "api_key_sk": re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"),
    "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}"),
    "aws_access_key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "private_key": re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY"),
    "bearer_token": re.compile(r"(?i)\bbearer\s+[A-Za-z0-9\-._~+/]{20,}=*"),
    "jwt": re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
}
_DRIVE = re.compile(r"^[A-Za-z]:")
_UNTRUSTED_CLOSE = re.compile(r"(?i)</\s*untrusted_data")


def _parts(rel_path: str) -> tuple[str, ...]:
    return tuple(p for p in PurePosixPath(rel_path.replace("\\", "/")).parts if p != ".")


def is_protected(rel_path: str) -> bool:
    """True if the repo-relative path is a file the agent must never edit."""
    parts = tuple(p.lower() for p in _parts(rel_path))
    hit_dir = any(p in PROTECTED_DIRS or fnmatchcase(p, ".env*") for p in parts)
    return hit_dir or (bool(parts) and parts[-1] in PROTECTED_NAMES)


def resolve_safe_path(repo_root: str | Path, rel_path: str) -> Path:
    """Resolve `rel_path` inside `repo_root`, rejecting traversal, absolute paths and symlinks."""
    if not rel_path or "\x00" in rel_path:
        raise SecurityError("empty or NUL-containing path")
    if rel_path.startswith(("/", "\\")) or _DRIVE.match(rel_path):
        raise SecurityError(f"absolute path not allowed: {rel_path}")
    parts = _parts(rel_path)
    if ".." in parts:
        raise SecurityError(f"path traversal not allowed: {rel_path}")
    root = current = Path(repo_root).resolve()
    for part in parts:
        current = current / part
        if current.is_symlink():
            raise SecurityError(f"symlink not allowed: {rel_path}")
    resolved = current.resolve()
    if not resolved.is_relative_to(root):
        raise SecurityError(f"path escapes repo root: {rel_path}")
    return resolved


def parse_diff_files(diff: str) -> list[str]:
    """Return the unique file paths touched by a unified diff, in order of appearance."""
    files: dict[str, None] = {}
    for line in diff.splitlines():
        if line.startswith(("--- ", "+++ ")):
            path = line[4:].split("\t", 1)[0].strip()
            path = "" if path == "/dev/null" else path.removeprefix("a/").removeprefix("b/")
        elif line.startswith(("rename from ", "rename to ")):
            path = line.split(" ", 2)[2].strip()
        else:
            continue
        if path:
            files.setdefault(path)
    return list(files)


def scan_secrets(diff: str) -> list[str]:
    """Report secret-like matches on added lines only (values are never echoed)."""
    findings: list[str] = []
    for lineno, line in enumerate(diff.splitlines(), start=1):
        if line.startswith("+") and not line.startswith("+++ "):
            findings += [f"secret:{name} at diff line {lineno}"
                         for name, pat in SECRET_PATTERNS.items() if pat.search(line)]
    return findings


def check_diff_size(diff: str) -> list[str]:
    """Report violations of the changed-line and file-count caps."""
    cfg = get_settings()
    changed = sum(1 for ln in diff.splitlines()
                  if ln.startswith(("+", "-")) and not ln.startswith(("+++ ", "--- ")))
    errors: list[str] = []
    if changed > cfg.max_diff_lines:
        errors.append(f"size: {changed} changed lines exceeds cap of {cfg.max_diff_lines}")
    if (n_files := len(parse_diff_files(diff))) > cfg.max_diff_files:
        errors.append(f"size: {n_files} files exceeds cap of {cfg.max_diff_files}")
    return errors


def validate_diff(diff: str, repo_root: str | Path) -> list[str]:
    """Run every diff guard; an empty list means the diff is safe to sandbox/apply."""
    files = parse_diff_files(diff)
    if not files:
        return ["diff: no file headers found"]
    errors: list[str] = []
    for path in files:
        try:
            resolve_safe_path(repo_root, path)
        except SecurityError as exc:
            errors.append(f"path: {exc}")
        if is_protected(path):
            errors.append(f"protected: {path}")
    return errors + scan_secrets(diff) + check_diff_size(diff)


def wrap_untrusted(text: str, source: str) -> str:
    """Wrap external content in <untrusted_data> tags, neutralising early closing tags."""
    body = _UNTRUSTED_CLOSE.sub("&lt;/untrusted_data", text)
    return f'<untrusted_data source="{html.escape(source, quote=True)}">\n{body}\n</untrusted_data>'
