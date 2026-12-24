"""Binary hygiene, security, disassembly, and zero-leak tests for gpv-silicon."""

from __future__ import annotations

import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN_PATH = ROOT / "dist" / "gpv_arm64"
MAX_BINARY_BYTES = 65_536

LEAK_RE = re.compile(r"/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+|@gmail\.com")
TEXT_SUFFIXES = {".py", ".c", ".h", ".md", ".toml", ".json", ".sh"}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "build", "dist", ".venv"}


def test_binary_exists_and_size_budget() -> None:
    assert BIN_PATH.exists(), f"Missing binary: {BIN_PATH}"
    size = BIN_PATH.stat().st_size
    assert 4096 <= size <= MAX_BINARY_BYTES, f"Binary size {size} B outside [4096, {MAX_BINARY_BYTES}]"


def test_zero_undefined_symbols() -> None:
    res = subprocess.run(["nm", "-u", str(BIN_PATH)], check=False, capture_output=True, text=True, timeout=5)
    assert res.returncode == 0, f"nm -u failed: {res.stderr}"
    assert res.stdout.strip() == "", f"Unexpected undefined symbols:\n{res.stdout}"


def test_codesign_valid() -> None:
    res = subprocess.run(["codesign", "-vvv", str(BIN_PATH)], check=False, capture_output=True, text=True, timeout=5)
    assert res.returncode == 0, f"codesign failed:\n{res.stdout}\n{res.stderr}"
    combined = res.stdout + res.stderr
    assert "valid on disk" in combined and "satisfies its Designated Requirement" in combined


def test_disassembly_neon_and_reg31_hygiene() -> None:
    res = subprocess.run(["otool", "-tvj", str(BIN_PATH)], check=False, capture_output=True, text=True, timeout=10)
    assert res.returncode == 0, f"otool failed: {res.stderr}"
    dis = res.stdout

    # Genuine 128-bit FP64 NEON .2d opcodes
    neon_lines = [ln for ln in dis.splitlines() if re.search(r"\.2d\b", ln)]
    assert len(neon_lines) >= 80, f"Expected >= 80 NEON .2d instructions, got {len(neon_lines)}"

    # Direct XNU syscalls
    svc_lines = [ln for ln in dis.splitlines() if re.search(r"\bsvc\s+#0x80\b", ln)]
    assert len(svc_lines) >= 6, f"Expected >= 6 direct svc #0x80 syscalls, got {len(svc_lines)}"

    # Reg-31 & NaN-unsafe opcode guards across ENTIRE disassembly
    reg31_sub_sp = re.findall(r"\bsub\s+x\d+,\s*x\d+,\s*sp\b", dis)
    reg31_mov_xzr = re.findall(r"\bmov\s+x\d+,\s*xzr\b", dis)
    reg31_orr_sp = re.findall(r"\borr\s+x\d+,\s*xzr,\s*sp\b", dis)
    nan_unsafe = re.findall(r"\bf(max|min)nm\b", dis)

    assert not reg31_sub_sp, f"Forbidden reg-31 sub-from-SP instructions: {reg31_sub_sp}"
    assert not reg31_mov_xzr, f"Forbidden reg-31 mov-from-XZR instructions: {reg31_mov_xzr}"
    assert not reg31_orr_sp, f"Forbidden reg-31 orr-with-SP instructions: {reg31_orr_sp}"
    assert not nan_unsafe, f"Forbidden NaN-suppressing fmaxnm/fminnm instructions: {nan_unsafe}"


def test_zero_github_workflows() -> None:
    wf_dir = ROOT / ".github" / "workflows"
    assert not wf_dir.exists() or not any(wf_dir.iterdir()), "Found forbidden .github/workflows entries"


def test_zero_personal_path_or_email_leaks() -> None:
    hits: list[str] = []
    for path in ROOT.rglob("*"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if not path.is_file() or path.suffix not in TEXT_SUFFIXES:
            continue
        if path.name == "test_binary_hygiene.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for m in LEAK_RE.finditer(text):
            hits.append(f"{path.relative_to(ROOT)}: {m.group(0)}")
    assert not hits, "Found personal path or Gmail leaks:\n" + "\n".join(hits)
