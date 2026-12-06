#!/usr/bin/env python3
"""Build and clean-room verify a pure-source Overleaf .zip bundle for RiftServe."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from collections import defaultdict, deque
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = "dist/riftserve_overleaf.zip"
REQUIRED_ROOT_FILES = ("main.tex", "usenix-2020-09.sty", "ref.bib")

MAX_BODY_PAGES = 12
MAX_TOTAL_PAGES = 14

FIXED_ZIP_DATE = (2026, 1, 1, 0, 0, 0)
SAFE_FILE_EXTERNAL_ATTR = (0o100644 & 0xFFFF) << 16  # -rw-r--r--

_COMMENT_RE = re.compile(r"((?:^|[^\\])(?:\\\\)*)%.*$")
INPUT_RE = re.compile(r"\\(?:input|include)\s*\{([^}]+)\}")
INCLUDEGRAPHICS_RE = re.compile(
    r"\\includegraphics\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}",
    re.DOTALL,
)

ALLOWED_EXTENSIONS = frozenset({".tex", ".bib", ".sty", ".pdf"})
ALLOWED_TEXT_EXTENSIONS = frozenset({".tex", ".bib", ".sty"})
FORBIDDEN_EXTENSIONS = frozenset({
    ".aux", ".bbl", ".blg", ".log", ".out",
    ".py", ".pyc", ".pyo",
    ".ttf", ".otf", ".woff", ".woff2",
    ".opju", ".opj", ".vsdx", ".vsd",
    ".csv", ".tsv", ".json", ".yaml", ".yml",
    ".md", ".txt", ".rst",
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".svg",
    ".zip", ".tar", ".gz",
    ".toc", ".lof", ".lot", ".fls", ".fdb_latexmk", ".synctex",
})
FORBIDDEN_EXACT_NAMES = frozenset({
    "main.pdf",
    "Makefile",
    "HOTCRP_ABSTRACT.md",
    "AGENTS.md",
    ".gitignore",
    "generated_metrics.tex",
})
FORBIDDEN_DIR_SEGMENTS = frozenset({
    "generated",
    "scripts",
    "origin_data",
    "qa_pages",
    "dist",
    ".git",
    "__pycache__",
})

ANON_TEXT_RE = re.compile(
    r"/root/|/home/|/Users/|/data/|"
    r"[A-Za-z]:\\Users\\|[A-Za-z]:/Users/|\\\\Users\\\\|\\Users\\|"
    r"github\.com(?:/|\b)|gitlab\.com(?:/|\b)|bitbucket\.org(?:/|\b)|"
    r"\bHEAD:\s*[0-9a-f]{7,}\b|"
    r"ee1c97f|4e96f0e|4ee51d9|d9c2ea5|4a66b7b|bae9841|c6fb8dd|752da9e|"
    r"8401eee|71ec6cf|d5aae61|8c7474a|5c295d7|dc7e023|fa70ed1|19b7d24|"
    r"3abaea5|c3d2ec2|e3b9654",
    re.IGNORECASE,
)

PDF_META_LEAK_RE = re.compile(
    r"/root/|/home/|/Users/|/data/|"
    r"[A-Za-z]:\\Users\\|[A-Za-z]:/Users/|\\\\Users\\\\|\\Users\\|"
    r"Documents and Settings|github\.com|gitlab\.com|bitbucket\.org|"
    r"\bHEAD:\s*[0-9a-f]{7,}\b",
    re.IGNORECASE,
)


class PackageError(RuntimeError):
    """Raised when file collection, safety checks, anonymity scan, or compilation fails."""


def strip_latex_comments(tex: str) -> str:
    """Strip unescaped LaTeX comments (% to EOL) while preserving line count."""
    return "\n".join(_COMMENT_RE.sub(r"\1", line) for line in tex.splitlines())


def normalize_repo_relpath(raw_target: str, *, origin: str) -> str:
    """Normalize a LaTeX-referenced path to a safe repo-relative POSIX path."""
    cleaned = raw_target.strip().replace("\\", "/")
    if not cleaned:
        raise PackageError(f"Empty path referenced in {origin}")
    if cleaned.startswith("/") or re.match(r"^[A-Za-z]:/", cleaned):
        raise PackageError(f"Absolute path '{raw_target}' referenced in {origin} is forbidden")
    pure = PurePosixPath(cleaned)
    if ".." in pure.parts:
        raise PackageError(f"Parent traversal path '{raw_target}' referenced in {origin} is forbidden")
    norm = os.path.normpath(cleaned).replace("\\", "/")
    if norm in ("", ".", "..") or norm.startswith("../") or norm.startswith("/"):
        raise PackageError(f"Unsafe normalized path '{norm}' (from '{raw_target}' in {origin})")
    return norm


def resolve_repo_file(root: Path, rel_posix: str, *, origin: str) -> Path:
    """Resolve rel_posix inside root and verify it exists as a regular file inside root."""
    root_resolved = root.resolve()
    candidate = (root_resolved / rel_posix).resolve()
    try:
        actual_rel = candidate.relative_to(root_resolved).as_posix()
    except ValueError as exc:
        raise PackageError(
            f"Path '{rel_posix}' (from {origin}) escapes repository root ({candidate})"
        ) from exc
    if actual_rel != rel_posix:
        raise PackageError(
            f"Path '{rel_posix}' (from {origin}) resolves unexpectedly to '{actual_rel}'"
        )
    if not candidate.is_file():
        raise PackageError(f"Missing referenced file '{rel_posix}' (referenced by {origin})")
    return candidate


def collect_source_files(root: Path) -> Dict[str, Path]:
    """Collect required root files, transitive \\input .tex files, and \\includegraphics .pdf files."""
    files: Dict[str, Path] = {}

    for req in REQUIRED_ROOT_FILES:
        rel = normalize_repo_relpath(req, origin="required root files")
        files[rel] = resolve_repo_file(root, rel, origin="required root files")

    tex_queue: deque[str] = deque(["main.tex"])
    scanned_tex: set[str] = set()

    while tex_queue:
        tex_rel = tex_queue.popleft()
        if tex_rel in scanned_tex:
            continue
        scanned_tex.add(tex_rel)

        tex_path = files[tex_rel]
        stripped = strip_latex_comments(tex_path.read_text(encoding="utf-8", errors="replace"))

        for m in INPUT_RE.finditer(stripped):
            lineno = stripped[: m.start()].count("\n") + 1
            origin = f"{tex_rel}:{lineno}"
            target = normalize_repo_relpath(m.group(1), origin=origin)
            if PurePosixPath(target).suffix == "":
                target = f"{target}.tex"
            resolved = resolve_repo_file(root, target, origin=origin)
            if target not in files:
                files[target] = resolved
            if PurePosixPath(target).suffix.lower() == ".tex" and target not in scanned_tex:
                tex_queue.append(target)

        for m in INCLUDEGRAPHICS_RE.finditer(stripped):
            lineno = stripped[: m.start()].count("\n") + 1
            origin = f"{tex_rel}:{lineno}"
            target = normalize_repo_relpath(m.group(1), origin=origin)
            suffix = PurePosixPath(target).suffix.lower()
            if suffix == "":
                target = f"{target}.pdf"
            elif suffix != ".pdf":
                raise PackageError(
                    f"Non-PDF figure '{target}' referenced at {origin}; only vector .pdf figures are allowed"
                )
            resolved = resolve_repo_file(root, target, origin=origin)
            files[target] = resolved

    return dict(sorted(files.items()))


def assert_safe_file_list(root: Path, files: Dict[str, Path]) -> None:
    """Enforce hard safety assertions on every file selected for the Overleaf bundle."""
    if not files:
        raise PackageError("No files collected for Overleaf package")

    root_resolved = root.resolve()
    for req in REQUIRED_ROOT_FILES:
        if req not in files:
            raise PackageError(f"Required root file '{req}' missing from collected file list")

    for rel_posix, abs_path in files.items():
        if "\\" in rel_posix or rel_posix.startswith("/") or re.match(r"^[A-Za-z]:/", rel_posix):
            raise PackageError(f"Non-POSIX or absolute path in package list: '{rel_posix}'")
        pure = PurePosixPath(rel_posix)
        if ".." in pure.parts or "." in pure.parts:
            raise PackageError(f"Unnormalized path segment in package list: '{rel_posix}'")
        if os.path.normpath(rel_posix).replace("\\", "/") != rel_posix:
            raise PackageError(f"Path '{rel_posix}' is not canonically normalized")

        resolved = abs_path.resolve()
        try:
            actual_rel = resolved.relative_to(root_resolved).as_posix()
        except ValueError as exc:
            raise PackageError(f"File '{rel_posix}' escapes repository root") from exc
        if actual_rel != rel_posix or not resolved.is_file():
            raise PackageError(f"File '{rel_posix}' is missing or resolves outside expected path")

        if rel_posix in FORBIDDEN_EXACT_NAMES or pure.name in FORBIDDEN_EXACT_NAMES:
            raise PackageError(f"Forbidden file detected in package list: '{rel_posix}'")

        for seg in pure.parts[:-1]:
            if seg in FORBIDDEN_DIR_SEGMENTS:
                raise PackageError(f"Forbidden directory '{seg}/' in package list: '{rel_posix}'")

        ext = pure.suffix.lower()
        if ext in FORBIDDEN_EXTENSIONS:
            raise PackageError(f"Forbidden extension '{ext}' in package list: '{rel_posix}'")
        if ext not in ALLOWED_EXTENSIONS:
            raise PackageError(f"Unexpected extension '{ext}' in package list: '{rel_posix}'")
        if ext == ".pdf" and (len(pure.parts) < 2 or pure.parts[0] != "figure"):
            raise PackageError(
                f"PDF outside figure/ directory is forbidden in Overleaf source bundle: '{rel_posix}'"
            )


def _parse_pdfinfo(pdf_path: Path) -> Dict[str, str]:
    proc = subprocess.run(
        ["pdfinfo", str(pdf_path)],
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        raise PackageError(f"pdfinfo failed for '{pdf_path}': {err}")
    meta: Dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if ":" in line:
            key, _, val = line.partition(":")
            meta[key.strip()] = val.strip()
    return meta


def scan_anonymity(files: Dict[str, Path]) -> List[str]:
    """Scan every packed text file (including comments) and figure PDF metadata for anonymity leaks."""
    leaks: List[str] = []

    for rel_posix, abs_path in files.items():
        ext = PurePosixPath(rel_posix).suffix.lower()
        if ext in ALLOWED_TEXT_EXTENSIONS:
            raw = abs_path.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(raw.splitlines(), 1):
                for m in ANON_TEXT_RE.finditer(line):
                    snippet = line.strip()
                    if len(snippet) > 120:
                        snippet = snippet[:117] + "..."
                    leaks.append(
                        f"[ANON] {rel_posix}:{lineno}: leaked '{m.group(0)}' in '{snippet}'"
                    )
        elif ext == ".pdf":
            meta = _parse_pdfinfo(abs_path)
            author = meta.get("Author", "").strip()
            if author and author.lower() not in ("anonymous", "none"):
                leaks.append(
                    f"[ANON-PDF] {rel_posix}: non-anonymous PDF Author metadata '{author}'"
                )
            for field in ("Title", "Subject", "Keywords", "Creator", "Producer"):
                val = meta.get(field, "").strip()
                if val and PDF_META_LEAK_RE.search(val):
                    leaks.append(
                        f"[ANON-PDF] {rel_posix}: PDF {field} metadata leaks '{val}'"
                    )

    return leaks


def build_deterministic_zip(files: Dict[str, Path], zip_path: Path) -> None:
    """Create a deterministic ZIP archive with sorted POSIX paths at archive root and 0644 perms."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        zip_path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as zf:
        for rel_posix in sorted(files.keys()):
            data = files[rel_posix].read_bytes()
            zi = zipfile.ZipInfo(filename=rel_posix, date_time=FIXED_ZIP_DATE)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.create_system = 3  # Unix
            zi.external_attr = SAFE_FILE_EXTERNAL_ATTR
            zf.writestr(zi, data, compress_type=zipfile.ZIP_DEFLATED)


def _run_compile_step(cmd: List[str], cwd: Path, step_label: str) -> None:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        tail = "\n".join(combined.splitlines()[-35:])
        raise PackageError(
            f"Clean-room compile step '{step_label}' failed (exit {proc.returncode}):\n{tail}"
        )


def verify_overleaf_zip(zip_path: Path, expected_files: Dict[str, Path]) -> Dict[str, Optional[int]]:
    """Extract zip into an isolated temp directory and run full pdflatex+bibtex+2x pdflatex verification."""
    expected_names = sorted(expected_files.keys())

    with tempfile.TemporaryDirectory(prefix="riftserve_overleaf_verify_") as tmpdir_str:
        tmpdir = Path(tmpdir_str).resolve()

        with zipfile.ZipFile(zip_path, "r") as zf:
            bad_member = zf.testzip()
            if bad_member is not None:
                raise PackageError(f"Corrupt ZIP entry detected: '{bad_member}'")
            names = zf.namelist()
            if names != expected_names:
                raise PackageError(
                    f"ZIP contents mismatch: expected {len(expected_names)} files, got {len(names)}"
                )
            if "main.tex" not in names:
                raise PackageError("ZIP archive does not contain 'main.tex' at archive root")

            for member in names:
                pure = PurePosixPath(member)
                if member.startswith("/") or ".." in pure.parts:
                    raise PackageError(f"Unsafe ZIP entry path during extraction: '{member}'")
                dest = (tmpdir / member).resolve()
                dest.relative_to(tmpdir)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(member))

        pdflatex_cmd = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
        _run_compile_step(pdflatex_cmd, tmpdir, "pdflatex pass 1")
        _run_compile_step(["bibtex", "main"], tmpdir, "bibtex")
        _run_compile_step(pdflatex_cmd, tmpdir, "pdflatex pass 2")
        _run_compile_step(pdflatex_cmd, tmpdir, "pdflatex pass 3")

        main_pdf = tmpdir / "main.pdf"
        if not main_pdf.is_file() or main_pdf.stat().st_size == 0:
            raise PackageError("Clean-room compile did not produce a non-empty main.pdf")

        main_log = tmpdir / "main.log"
        if not main_log.is_file():
            raise PackageError("Clean-room compile did not produce main.log")
        log_txt = main_log.read_text(encoding="utf-8", errors="replace")

        log_errors: List[str] = []
        undef = re.findall(r"(?:Reference|Citation) .* undefined|There were undefined references", log_txt)
        overfull_h = re.findall(r"Overfull \\hbox.*", log_txt)
        overfull_v = re.findall(r"Overfull \\vbox.*", log_txt)
        bad_10000 = re.findall(r"Underfull \\[hv]box \(badness 10000\).*", log_txt)
        if undef:
            log_errors.append(f"{len(undef)} undefined reference/citation warning(s): {undef[:5]}")
        if overfull_h:
            log_errors.append(f"{len(overfull_h)} Overfull \\hbox warning(s): {overfull_h[:5]}")
        if overfull_v:
            log_errors.append(f"{len(overfull_v)} Overfull \\vbox warning(s): {overfull_v[:5]}")
        if bad_10000:
            log_errors.append(f"{len(bad_10000)} Underfull badness 10000 warning(s): {bad_10000[:5]}")

        main_blg = tmpdir / "main.blg"
        if main_blg.is_file():
            blg_txt = main_blg.read_text(encoding="utf-8", errors="replace")
            bib_warns = re.findall(r"Warning--.*", blg_txt)
            if bib_warns:
                log_errors.append(f"{len(bib_warns)} BibTeX warning(s): {bib_warns[:5]}")

        if log_errors:
            raise PackageError("Clean-room compile log check failed:\n  - " + "\n  - ".join(log_errors))

        meta = _parse_pdfinfo(main_pdf)
        pages_raw = meta.get("Pages", "").strip()
        if not pages_raw.isdigit():
            raise PackageError(f"Could not parse page count from pdfinfo output: '{pages_raw}'")
        total_pages = int(pages_raw)

        txt_proc = subprocess.run(
            ["pdftotext", str(main_pdf), "-"],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        )
        if txt_proc.returncode != 0:
            err = (txt_proc.stderr or txt_proc.stdout or f"exit code {txt_proc.returncode}").strip()
            raise PackageError(f"pdftotext failed on compiled main.pdf: {err}")

        pages = [p for p in txt_proc.stdout.split("\f") if p.strip()]
        ref_page = next(
            (idx for idx, page_txt in enumerate(pages, 1) if re.search(r"(?m)^References\s*$", page_txt)),
            None,
        )
        body_pages = (ref_page - 1) if ref_page is not None else total_pages

        if total_pages > MAX_TOTAL_PAGES:
            raise PackageError(
                f"Total page count {total_pages} exceeds limit <= {MAX_TOTAL_PAGES}"
            )
        if body_pages > MAX_BODY_PAGES:
            raise PackageError(
                f"Main body page count {body_pages} exceeds OSDI limit <= {MAX_BODY_PAGES} "
                f"(References start: p.{ref_page})"
            )

        return {
            "body_pages": body_pages,
            "total_pages": total_pages,
            "ref_page": ref_page,
        }


def format_size(num_bytes: int) -> str:
    kb = num_bytes / 1024.0
    mb = num_bytes / (1024.0 * 1024.0)
    return f"{kb:.1f} KB ({mb:.2f} MB)"


def print_summary(
    output_path: Path,
    files: Dict[str, Path],
    verify_stats: Optional[Dict[str, Optional[int]]],
) -> None:
    try:
        disp_path = output_path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        disp_path = str(output_path)

    size_bytes = output_path.stat().st_size
    grouped: Dict[str, List[str]] = defaultdict(list)
    for rel_posix in sorted(files.keys()):
        parent = PurePosixPath(rel_posix).parent.as_posix()
        folder = "(root)" if parent == "." else f"{parent}/"
        grouped[folder].append(PurePosixPath(rel_posix).name)

    print(f"Overleaf bundle : {disp_path}")
    print(f"Packed files    : {len(files)} files")
    print(f"Archive size    : {format_size(size_bytes)}")
    print("Contents by folder:")
    for folder in sorted(grouped.keys(), key=lambda f: ("" if f == "(root)" else f)):
        names = grouped[folder]
        print(f"  {folder} ({len(names)}):")
        for name in names:
            print(f"    - {name}")

    if verify_stats is not None:
        print(
            f"\nOVERLEAF CLEAN-ROOM COMPILE PASSED "
            f"({verify_stats['body_pages']} body pages / {verify_stats['total_pages']} total, "
            f"0 errors, 0 Overfull, 0 anon leaks)"
        )
    else:
        print(
            f"\nOVERLEAF PACKAGE CREATED ({len(files)} files, 0 anon leaks; "
            f"clean-room compile skipped via --no-verify)"
        )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and clean-room verify an Overleaf-ready pure-source .zip package."
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"Output .zip path (default: {DEFAULT_OUTPUT}, relative to repo root).",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        default=False,
        help="Skip isolated clean-room pdflatex/bibtex verification.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    out_arg = Path(args.output)
    output_path = out_arg if out_arg.is_absolute() else (ROOT / out_arg)

    try:
        files = collect_source_files(ROOT)
        assert_safe_file_list(ROOT, files)

        leaks = scan_anonymity(files)
        if leaks:
            print(f"FAILED: detected {len(leaks)} double-blind anonymity leak(s):", file=sys.stderr)
            for leak in leaks:
                print(f"  - {leak}", file=sys.stderr)
            return 1

        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_zip = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}")
        try:
            build_deterministic_zip(files, tmp_zip)
            verify_stats: Optional[Dict[str, Optional[int]]] = None
            if not args.no_verify:
                verify_stats = verify_overleaf_zip(tmp_zip, files)
            os.replace(tmp_zip, output_path)
        finally:
            if tmp_zip.exists():
                tmp_zip.unlink()

        print_summary(output_path, files, verify_stats)
        return 0
    except PackageError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
