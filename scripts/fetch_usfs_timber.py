#!/usr/bin/env python3
"""Fetch, parse, and verify the canonical USFS Timber Auctions dataset (CRAN qdfauction).

Primary Source:
  Lu, J. and Perrigne, I. (2008). "Estimating risk aversion from ascending and
  sealed-bid auctions: the case of timber auction data." Journal of Applied
  Econometrics, 23(7), 871-896. DOI: 10.1002/jae.1032
  JAE Data Archive DOI: 10.15456/jae.2022319.0720356598

Homogenised sealed-bid matrices distributed in CRAN package `qdfauction` (v0.3.0):
  https://raw.githubusercontent.com/cran/qdfauction/master/data/timber.rda
  - n2: 107 auctions x 2 bidders = 214 homogenised per-unit bids ($/unit)
  - n3: 108 auctions x 3 bidders = 324 homogenised per-unit bids ($/unit)

Methodology citations:
  - Guerre, E., Perrigne, I., and Vuong, Q. (2000). "Optimal Nonparametric Estimation
    of First-Price Auctions." Econometrica, 68(3), 525-574.
  - Haile, P. A., Hong, H., and Shum, M. (2003). "Nonparametric Tests for Common Values
    in First-Price Sealed-Bid Auctions." Cowles Foundation Discussion Paper 1445.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import lzma
import pathlib
import struct
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_RDA = DATA_DIR / "timber_raw.rda"
MANIFEST_PATH = DATA_DIR / "manifest.json"
SOURCE_URL = "https://raw.githubusercontent.com/cran/qdfauction/master/data/timber.rda"
SOURCE_DOC_URL = "https://raw.githubusercontent.com/cran/qdfauction/master/man/timber.Rd"

# Pinned primary-source SHA-256 digests (enforced on fetch unless --update-manifest is explicitly passed)
PINNED_RAW_RDA_SHA256 = "c2f7dff414402a61a751d0fa4365562ce849dde4d1ab1952c4753d6793d38598"
PINNED_RAW_RDA_BYTES = 4212


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_rdx3_timber(rda_bytes: bytes) -> dict[str, tuple[int, int, list[str], list[list[float]]]]:
    """Pure-Python RDX3 XDR parser for qdfauction's xz-compressed timber.rda."""
    data = lzma.decompress(rda_bytes)
    if data[:7] != b"RDX3\nX\n":
        raise ValueError(f"Unexpected RData header: {data[:7]!r}")

    pos = 7
    _ver, _wr_ver, _rd_ver, enc_len = struct.unpack(">IIII", data[pos : pos + 16])
    pos += 16 + enc_len
    symtab: list[object] = []

    def read_u32() -> int:
        nonlocal pos
        v = struct.unpack(">I", data[pos : pos + 4])[0]
        pos += 4
        return v

    def read_i32() -> int:
        nonlocal pos
        v = struct.unpack(">i", data[pos : pos + 4])[0]
        pos += 4
        return v

    def read_obj() -> object:
        nonlocal pos
        flags = read_u32()
        sexp = flags & 0xFF
        has_attr = bool((flags >> 9) & 1)
        has_tag = bool((flags >> 10) & 1)
        if sexp == 254:  # NILVALUE_SXP
            return None
        if sexp == 255:  # REFSXP
            idx = (flags >> 8) - 1
            return symtab[idx]
        if sexp == 1:  # SYMSXP
            name = read_obj()
            symtab.append(name)
            return name
        if sexp == 9:  # CHARSXP
            n = read_i32()
            s = data[pos : pos + n].decode("utf-8")
            pos += n
            return s
        if sexp == 2:  # LISTSXP
            attr = read_obj() if has_attr else None
            tag = read_obj() if has_tag else None
            car = read_obj()
            cdr = read_obj()
            return ("LIST", tag, car, cdr, attr)
        if sexp == 19:  # VECSXP
            n = read_i32()
            elems = [read_obj() for _ in range(n)]
            attr = read_obj() if has_attr else None
            return ("VEC", elems, attr)
        if sexp == 14:  # REALSXP
            n = read_i32()
            vals = struct.unpack(f">{n}d", data[pos : pos + 8 * n])
            pos += 8 * n
            attr = read_obj() if has_attr else None
            return ("REAL", vals, attr)
        if sexp == 13:  # INTSXP
            n = read_i32()
            vals = struct.unpack(f">{n}i", data[pos : pos + 4 * n])
            pos += 4 * n
            attr = read_obj() if has_attr else None
            return ("INT", vals, attr)
        if sexp == 16:  # STRSXP
            n = read_i32()
            vals = [read_obj() for _ in range(n)]
            attr = read_obj() if has_attr else None
            return ("STR", vals, attr)
        raise ValueError(f"Unsupported RDX3 SEXP type {sexp} at byte {pos}")

    def attr_dict(node: object) -> dict[str, object]:
        out: dict[str, object] = {}
        cur = node
        while isinstance(cur, tuple) and cur[0] == "LIST":
            _, tag, car, cdr, _ = cur
            if isinstance(tag, str):
                out[tag] = car
            cur = cdr
        return out

    root = read_obj()
    if pos != len(data):
        raise ValueError(f"Trailing bytes in RDX3 stream: {pos} != {len(data)}")

    assert isinstance(root, tuple) and root[0] == "LIST" and root[1] == "timber"
    timber_vec = root[2]
    assert isinstance(timber_vec, tuple) and timber_vec[0] == "VEC"
    elems = timber_vec[1]
    t_attrs = attr_dict(timber_vec[2])
    names_node = t_attrs["names"]
    assert isinstance(names_node, tuple) and names_node[0] == "STR"
    names: list[str] = names_node[1]

    result: dict[str, tuple[int, int, list[str], list[list[float]]]] = {}
    for name, el in zip(names, elems):
        assert isinstance(el, tuple) and el[0] == "REAL"
        vals: tuple[float, ...] = el[1]
        m_attrs = attr_dict(el[2])
        dim_node = m_attrs["dim"]
        assert isinstance(dim_node, tuple) and dim_node[0] == "INT"
        nrows, ncols = dim_node[1]
        assert len(vals) == nrows * ncols
        dimnames_node = m_attrs["dimnames"]
        assert isinstance(dimnames_node, tuple) and dimnames_node[0] == "VEC"
        col_node = dimnames_node[1][1]
        assert isinstance(col_node, tuple) and col_node[0] == "STR"
        colnames: list[str] = col_node[1]
        # R stores matrices in column-major order
        rows = [[vals[c * nrows + r] for c in range(ncols)] for r in range(nrows)]
        result[name] = (nrows, ncols, colnames, rows)

    return result


def write_csv(path: pathlib.Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for row in rows:
            w.writerow(row)


def verify_manifest() -> int:
    if not MANIFEST_PATH.exists():
        print(f"ERROR: manifest missing: {MANIFEST_PATH}", file=sys.stderr)
        return 1
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    if not files:
        print("ERROR: manifest contains no pinned files", file=sys.stderr)
        return 1
    ok = True
    for rel, meta in files.items():
        fpath = ROOT / rel
        if not fpath.exists():
            print(f"FAIL missing: {rel}", file=sys.stderr)
            ok = False
            continue
        actual_sha = sha256_file(fpath)
        actual_bytes = fpath.stat().st_size
        if actual_sha != meta["sha256"]:
            print(f"FAIL sha256 mismatch: {rel}: got {actual_sha}, expected {meta['sha256']}", file=sys.stderr)
            ok = False
        elif actual_bytes != meta["bytes"]:
            print(f"FAIL size mismatch: {rel}: got {actual_bytes}, expected {meta['bytes']}", file=sys.stderr)
            ok = False
        else:
            print(f"PASS {rel} ({actual_bytes} B, sha256={actual_sha[:16]}...)")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch or verify USFS Timber Auctions dataset.")
    parser.add_argument("--verify-only", action="store_true", help="Read-only SHA-256 verification against manifest.")
    parser.add_argument("--force-download", action="store_true", help="Re-download raw timber.rda from CRAN mirror.")
    parser.add_argument(
        "--update-manifest",
        action="store_true",
        help="Explicitly regenerate data/manifest.json (otherwise pinned manifest hashes are strictly enforced).",
    )
    args = parser.parse_args()

    if args.verify_only:
        return verify_manifest()

    # Load pinned hashes before mutating anything unless --update-manifest is requested
    expected_raw_sha = PINNED_RAW_RDA_SHA256
    expected_raw_bytes = PINNED_RAW_RDA_BYTES
    if MANIFEST_PATH.exists() and not args.update_manifest:
        existing_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        raw_meta = existing_manifest.get("files", {}).get("data/timber_raw.rda")
        if raw_meta:
            expected_raw_sha = raw_meta["sha256"]
            expected_raw_bytes = int(raw_meta["bytes"])

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if args.force_download or not RAW_RDA.exists():
        tmp_rda = DATA_DIR / "timber_raw.rda.download"
        print(f"Downloading {SOURCE_URL} -> {tmp_rda}")
        urllib.request.urlretrieve(SOURCE_URL, tmp_rda)
        got_sha = sha256_file(tmp_rda)
        got_bytes = tmp_rda.stat().st_size
        if not args.update_manifest and (got_sha != expected_raw_sha or got_bytes != expected_raw_bytes):
            tmp_rda.unlink(missing_ok=True)
            print(
                f"ERROR: downloaded timber.rda failed pinned digest check! "
                f"got sha256={got_sha} ({got_bytes} B), expected {expected_raw_sha} ({expected_raw_bytes} B). "
                f"Refusing to overwrite pinned dataset (pass --update-manifest only after manual provenance review).",
                file=sys.stderr,
            )
            return 1
        tmp_rda.replace(RAW_RDA)
    elif not args.update_manifest:
        got_sha = sha256_file(RAW_RDA)
        got_bytes = RAW_RDA.stat().st_size
        if got_sha != expected_raw_sha or got_bytes != expected_raw_bytes:
            print(
                f"ERROR: local {RAW_RDA} failed pinned digest check! "
                f"got sha256={got_sha} ({got_bytes} B), expected {expected_raw_sha} ({expected_raw_bytes} B).",
                file=sys.stderr,
            )
            return 1

    parsed = parse_rdx3_timber(RAW_RDA.read_bytes())
    n2_rows_n, n2_cols_n, n2_cols, n2_rows = parsed["n2"]
    n3_rows_n, n3_cols_n, n3_cols, n3_rows = parsed["n3"]
    assert (n2_rows_n, n2_cols_n) == (107, 2), f"Unexpected n2 shape: {(n2_rows_n, n2_cols_n)}"
    assert (n3_rows_n, n3_cols_n) == (108, 3), f"Unexpected n3 shape: {(n3_rows_n, n3_cols_n)}"

    n2_csv = DATA_DIR / "usfs_timber_n2.csv"
    n3_csv = DATA_DIR / "usfs_timber_n3.csv"
    all_csv = DATA_DIR / "usfs_timber_all.csv"

    write_csv(
        n2_csv,
        ["auction_id", "n_bidders", *n2_cols],
        [[idx + 1, 2, *(f"{v:.6f}" for v in row)] for idx, row in enumerate(n2_rows)],
    )
    write_csv(
        n3_csv,
        ["auction_id", "n_bidders", *n3_cols],
        [[idx + 1, 3, *(f"{v:.6f}" for v in row)] for idx, row in enumerate(n3_rows)],
    )

    long_rows: list[list[object]] = []
    for stratum_name, n_bidders, rows in [("n2", 2, n2_rows), ("n3", 3, n3_rows)]:
        for a_idx, row in enumerate(rows, start=1):
            for b_idx, val in enumerate(row, start=1):
                long_rows.append([stratum_name, a_idx, n_bidders, b_idx, f"{val:.6f}"])
    write_csv(all_csv, ["stratum", "auction_id", "n_bidders", "bidder_idx", "bid_usd_per_unit"], long_rows)

    n2_flat = [v for row in n2_rows for v in row]
    n3_flat = [v for row in n3_rows for v in row]

    manifest = {
        "dataset": "USFS Timber First-Price Sealed-Bid Auctions (Homogenised Per-Unit Bids)",
        "source_url": SOURCE_URL,
        "source_documentation_url": SOURCE_DOC_URL,
        "cran_package": "qdfauction 0.3.0",
        "primary_citations": [
            "Lu, J. and Perrigne, I. (2008). Estimating risk aversion from ascending and sealed-bid auctions: the case of timber auction data. Journal of Applied Econometrics, 23(7), 871-896. DOI: 10.1002/jae.1032",
            "JAE Data Archive DOI: 10.15456/jae.2022319.0720356598",
            "Guerre, E., Perrigne, I., and Vuong, Q. (2000). Optimal Nonparametric Estimation of First-Price Auctions. Econometrica, 68(3), 525-574.",
            "Haile, P. A., Hong, H., and Shum, M. (2003). Nonparametric Tests for Common Values in First-Price Sealed-Bid Auctions. Cowles Foundation Discussion Paper 1445.",
        ],
        "units": "Homogenised USD per unit of timber (rescaled to average lot appraisal and volume within each bidder-count stratum)",
        "strata": {
            "n2": {
                "n_auctions": n2_rows_n,
                "n_bidders": n2_cols_n,
                "n_bids": len(n2_flat),
                "min_bid": min(n2_flat),
                "max_bid": max(n2_flat),
                "mean_bid": round(sum(n2_flat) / len(n2_flat), 6),
            },
            "n3": {
                "n_auctions": n3_rows_n,
                "n_bidders": n3_cols_n,
                "n_bids": len(n3_flat),
                "min_bid": min(n3_flat),
                "max_bid": max(n3_flat),
                "mean_bid": round(sum(n3_flat) / len(n3_flat), 6),
            },
        },
        "total_auctions": n2_rows_n + n3_rows_n,
        "total_bids": len(n2_flat) + len(n3_flat),
        "files": {
            "data/timber_raw.rda": {
                "bytes": RAW_RDA.stat().st_size,
                "sha256": sha256_file(RAW_RDA),
            },
            "data/usfs_timber_n2.csv": {
                "bytes": n2_csv.stat().st_size,
                "sha256": sha256_file(n2_csv),
            },
            "data/usfs_timber_n3.csv": {
                "bytes": n3_csv.stat().st_size,
                "sha256": sha256_file(n3_csv),
            },
            "data/usfs_timber_all.csv": {
                "bytes": all_csv.stat().st_size,
                "sha256": sha256_file(all_csv),
            },
        },
    }
    if args.update_manifest or not MANIFEST_PATH.exists():
        with MANIFEST_PATH.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(manifest, f, indent=2)
            f.write("\n")
        print(f"Wrote manifest {MANIFEST_PATH}")
    else:
        print(f"Enforcing existing pinned manifest {MANIFEST_PATH} (pass --update-manifest to rewrite)")
    return verify_manifest()


if __name__ == "__main__":
    raise SystemExit(main())
