"""Binary hygiene, security, full disassembly reg-31 audit, and zero-leak tests."""

from __future__ import annotations

import hashlib
import pathlib
import re
import struct
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.arm64 import SP, XZR, Arm64Asm
from silicon.build_gpv import build_gpv_binary

BIN_PATH = ROOT / "dist" / "gpv_arm64"
MAX_BINARY_BYTES = 65_536
IS_DARWIN = sys.platform == "darwin"

LEAK_RE = re.compile(
    r"/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+|[A-Za-z]:\\Users\\[A-Za-z0-9_.-]+|@(?:gmail|yahoo|hotmail|outlook|icloud)\.com"
)
TEXT_SUFFIXES = {".py", ".c", ".h", ".md", ".toml", ".json", ".sh", ".csv", ".txt", ".yml", ".yaml", ".cfg", ".ini", ".Rd", ".R"}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "build", "dist", ".venv"}

# Only explicitly allowed stack-pointer uses in the entire disassembly
ALLOWED_SP_LINE_RE = re.compile(
    r"^\s*[0-9a-f]+\s+[0-9a-f]{8}\s+("
    r"(?:sub|add)\s+sp,\s*sp,\s*#0x[0-9a-f]+"
    r"|mov\s+x\d+,\s*sp"
    r"|add\s+x\d+,\s*sp,\s*#0x[0-9a-f]+"
    r"|(?:stp|ldp|str|ldr)\s+[a-z0-9]+(?:\s*,\s*[a-z0-9]+)?,\s*\[sp(?:,\s*#-?0x[0-9a-f]+)?\](?:!|,\s*#0x[0-9a-f]+)?"
    r")\s*$"
)


def test_binary_exists_and_size_budget() -> None:
    assert BIN_PATH.exists(), f"Missing binary: {BIN_PATH}"
    size = BIN_PATH.stat().st_size
    assert 4096 <= size <= MAX_BINARY_BYTES, f"Binary size {size} B outside [4096, {MAX_BINARY_BYTES}]"


def test_binary_macho_structure_and_deterministic_rebuild(tmp_path: pathlib.Path) -> None:
    """Cross-platform verification: Mach-O header, deterministic rebuild, and Pass-1 odd-M*odd-B sizing."""
    live = BIN_PATH.read_bytes()
    magic, cputype, _, filetype = struct.unpack_from("<IIII", live, 0)
    assert magic == 0xFEEDFACF, f"Expected MH_MAGIC_64, got {hex(magic)}"
    assert cputype == 0x0100000C, f"Expected CPU_TYPE_ARM64, got {hex(cputype)}"
    assert filetype == 2, f"Expected MH_EXECUTE, got {filetype}"

    rebuilt_path = tmp_path / "gpv_arm64"
    meta = build_gpv_binary(rebuilt_path)
    rebuilt = rebuilt_path.read_bytes()
    assert hashlib.sha256(live).hexdigest() == meta["sha256"]
    assert live == rebuilt, "dist/gpv_arm64 is stale relative to silicon/build_gpv.py"

    # Verify Pass-1 v_boot/f_boot emits two separate align16(M*B*8) additions into x28
    code = live[0x1000 : 0x1000 + int(meta["code_bytes"])]
    words = [struct.unpack_from("<I", code, i)[0] for i in range(0, len(code), 4)]
    pass1_vb_fb = [0x9B1A7F2A, 0xD37DF14A, 0x91003D4A, 0x928001EE, 0x8A0E014A, 0x8B0A039C, 0x8B0A039C]
    hits = [i for i in range(len(words) - len(pass1_vb_fb) + 1) if words[i : i + len(pass1_vb_fb)] == pass1_vb_fb]
    assert len(hits) == 1, f"Expected exact 2x align16(M*B*8) Pass-1 sequence once, got {hits}"
    assert sum(1 for w in words if w == 0xD4001001) == 35


def test_arm64_mov_rejects_sp_xzr_aliasing() -> None:
    """Arm64Asm.mov must reject reg 31 (SP/XZR alias); mov_sp handles explicit SP moves."""
    asm = Arm64Asm()
    with pytest.raises(ValueError, match="Register 31"):
        asm.mov(0, XZR)
    with pytest.raises(ValueError, match="Register 31"):
        asm.mov(SP, 0)
    with pytest.raises(ValueError, match="mov_sp"):
        asm.mov_sp(0, 1)

    asm.mov(1, 2)
    asm.mov_sp(19, SP)
    assert asm.words == [0xAA0203E1, 0x910003F3]


@pytest.mark.skipif(not IS_DARWIN, reason="requires macOS Mach-O nm toolchain")
def test_zero_undefined_symbols() -> None:
    res = subprocess.run(["nm", "-u", str(BIN_PATH)], check=False, capture_output=True, text=True, timeout=5)
    assert res.returncode == 0, f"nm -u failed: {res.stderr}"
    assert res.stdout.strip() == "", f"Unexpected undefined symbols:\n{res.stdout}"


@pytest.mark.skipif(not IS_DARWIN, reason="requires macOS codesign toolchain")
def test_codesign_valid() -> None:
    res = subprocess.run(["codesign", "-vvv", str(BIN_PATH)], check=False, capture_output=True, text=True, timeout=5)
    assert res.returncode == 0, f"codesign failed:\n{res.stdout}\n{res.stderr}"
    combined = res.stdout + res.stderr
    assert "valid on disk" in combined and "satisfies its Designated Requirement" in combined


@pytest.mark.skipif(not IS_DARWIN, reason="requires macOS otool disassembler")
def test_disassembly_neon_and_full_reg31_audit() -> None:
    res = subprocess.run(["otool", "-tvj", str(BIN_PATH)], check=False, capture_output=True, text=True, timeout=10)
    assert res.returncode == 0, f"otool failed: {res.stderr}"
    dis = res.stdout
    lines = dis.splitlines()

    instr_lines = [ln for ln in lines if re.match(r"^[0-9a-f]{16}\s+[0-9a-f]{8}\s+", ln)]
    assert len(instr_lines) >= 1500, f"Unexpectedly few instructions decoded: {len(instr_lines)}"

    # Genuine 128-bit FP64 NEON .2d opcodes
    neon_lines = [ln for ln in instr_lines if re.search(r"\.2d\b", ln)]
    assert len(neon_lines) >= 80, f"Expected >= 80 NEON .2d instructions, got {len(neon_lines)}"

    # Direct XNU syscalls
    svc_lines = [ln for ln in instr_lines if re.search(r"\bsvc\s+#0x80\b", ln)]
    assert len(svc_lines) >= 6, f"Expected >= 6 direct svc #0x80 syscalls, got {len(svc_lines)}"

    # Full instruction-by-instruction audit:
    # 1. Zero NaN-suppressing fmaxnm / fminnm
    # 2. Zero external stubs or indirect jump/call instructions (blr / br)
    # 3. Zero forbidden XZR/SP reg-31 confusions; every `sp` reference must match explicit stack-frame whitelist
    bad_sp: list[str] = []
    bad_reg31: list[str] = []
    bad_nan: list[str] = []
    bad_ext: list[str] = []

    for ln in instr_lines:
        if re.search(r"\bf(?:max|min)nm\b", ln):
            bad_nan.append(ln)
        if re.search(r"\b(?:blr|br)\b|symbol stub|__stubs", ln):
            bad_ext.append(ln)
        if re.search(r"\bmov\s+x\d+,\s*xzr\b|\borr\s+x\d+,\s*xzr,\s*sp\b|\bsub\s+x\d+,\s*x\d+,\s*sp\b", ln):
            bad_reg31.append(ln)
        if re.search(r"\bsp\b", ln) and not ALLOWED_SP_LINE_RE.match(ln):
            bad_sp.append(ln)

    assert not bad_nan, "Forbidden NaN-suppressing fmaxnm/fminnm instructions:\n" + "\n".join(bad_nan)
    assert not bad_ext, "Forbidden indirect/stub call instructions:\n" + "\n".join(bad_ext)
    assert not bad_reg31, "Forbidden reg-31 XZR/SP instructions:\n" + "\n".join(bad_reg31)
    assert not bad_sp, "Unexpected non-whitelisted SP instruction(s) in disassembly:\n" + "\n".join(bad_sp)


def test_zero_github_workflows() -> None:
    wf_dir = ROOT / ".github" / "workflows"
    assert not wf_dir.exists() or not any(wf_dir.iterdir()), "Found forbidden .github/workflows entries"


def test_zero_personal_path_or_email_leaks() -> None:
    hits: list[str] = []
    for path in ROOT.rglob("*"):
        rel = path.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if not path.is_file() or path.suffix not in TEXT_SUFFIXES:
            continue
        if path.name == "test_binary_hygiene.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for m in LEAK_RE.finditer(text):
            hits.append(f"{rel}: {m.group(0)}")
    assert not hits, "Found personal path or email leaks:\n" + "\n".join(hits)
