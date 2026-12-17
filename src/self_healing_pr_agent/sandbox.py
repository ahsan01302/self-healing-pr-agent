"""Ephemeral git worktree + network-isolated Docker test runner."""

import shutil
import subprocess
import tempfile
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

import docker
from docker.errors import DockerException
from requests.exceptions import RequestException

from .config import Settings, get_settings
from .security import validate_diff

WORKDIR = "/work"
TIMEOUT_EXIT = 124
INFRA_EXIT = -1
GIT_TIMEOUT_S = 60
# The rootfs is read-only: point every tool cache at the writable /tmp tmpfs.
_ENV = {"HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1", "npm_config_cache": "/tmp/npm",
        "GOCACHE": "/tmp/go-cache", "GOFLAGS": "-mod=mod"}


@dataclass(frozen=True, slots=True)
class SandboxResult:
    passed: bool
    exit_code: int
    output_tail: str
    duration_s: float


def detect_test_command(root: Path) -> tuple[str, list[str]] | None:
    """Return (language, argv) for the repository's test runner, or None."""
    if any((root / name).exists() for name in ("pyproject.toml", "pytest.ini", "tests")):
        return "python", ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    if (root / "package.json").is_file():
        return "node", ["npm", "test"]
    if (root / "go.mod").is_file():
        return "go", ["go", "test", "./..."]
    return None


def _git(cwd: Path, *args: str, stdin: str | None = None) -> subprocess.CompletedProcess[bytes]:
    # Bytes, not text: text-mode stdin would rewrite LF as CRLF on Windows and corrupt the patch.
    data = stdin.encode() if stdin is not None else None
    return subprocess.run(["git", *args], cwd=cwd, input=data, capture_output=True,
                          timeout=GIT_TIMEOUT_S, check=False)


def _result(code: int, output: str, start: float, s: Settings) -> SandboxResult:
    tail = output[-s.test_output_tail_chars:]
    return SandboxResult(code == 0, code, tail, round(time.monotonic() - start, 3))


def _run_container(wt: Path, image: str, cmd: list[str], s: Settings) -> tuple[int, str]:
    """Run `cmd` in a locked-down container with the worktree mounted at /work."""
    try:
        client = docker.from_env()
    except DockerException as exc:
        return INFRA_EXIT, f"docker unavailable: {exc}"
    container = None
    try:
        container = client.containers.run(
            image, cmd, detach=True, working_dir=WORKDIR, environment=_ENV,
            volumes={str(wt): {"bind": WORKDIR, "mode": "rw"}},
            network_mode="none", read_only=True, tmpfs={"/tmp": ""}, cap_drop=["ALL"],
            security_opt=["no-new-privileges"], mem_limit=s.sandbox_mem_limit,
            pids_limit=s.sandbox_pids_limit)
        try:
            code = int(container.wait(timeout=s.sandbox_timeout_s)["StatusCode"])
        except RequestException:
            with suppress(DockerException):
                container.kill()
            code = TIMEOUT_EXIT
        out = container.logs(stdout=True, stderr=True).decode(errors="replace")
        if code == TIMEOUT_EXIT:
            out += f"\n[sandbox] killed after {s.sandbox_timeout_s}s timeout"
        return code, out
    except DockerException as exc:
        return INFRA_EXIT, f"docker error: {type(exc).__name__}: {exc}"
    finally:
        if container is not None:
            with suppress(DockerException):
                container.remove(force=True)


def run_sandbox(repo_root: str | Path, diff: str, settings: Settings | None = None) -> SandboxResult:
    """Validate `diff`, apply it to a throwaway worktree of HEAD and run the tests in Docker."""
    s = settings or get_settings()
    root = Path(repo_root).resolve()
    start = time.monotonic()
    if violations := validate_diff(diff, root):
        return _result(INFRA_EXIT, "diff rejected: " + "; ".join(violations), start, s)
    tmp = Path(tempfile.mkdtemp(prefix="shpa-wt-"))
    wt = tmp / "wt"
    added = False
    try:
        proc = _git(root, "worktree", "add", "--detach", str(wt), "HEAD")
        if proc.returncode:
            return _result(INFRA_EXIT, "git worktree add failed: " + proc.stderr.decode(errors="replace"), start, s)
        added = True
        for args in (("apply", "--check", "-"), ("apply", "-")):
            proc = _git(wt, *args, stdin=diff)
            if proc.returncode:
                return _result(INFRA_EXIT, "git apply failed: " + proc.stderr.decode(errors="replace"), start, s)
        if (detected := detect_test_command(wt)) is None:
            return _result(INFRA_EXIT, "no test runner detected (pytest / npm test / go test)", start, s)
        lang, cmd = detected
        code, out = _run_container(wt, s.sandbox_images[lang], cmd, s)
        return _result(code, out, start, s)
    finally:
        if added:
            _git(root, "worktree", "remove", "--force", str(wt))
        _git(root, "worktree", "prune")
        shutil.rmtree(tmp, ignore_errors=True)
