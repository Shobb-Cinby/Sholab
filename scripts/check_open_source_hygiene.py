#!/usr/bin/env python3
"""Open-source hygiene & anti-leak gate for Colab Model Studio.

Zero third-party dependencies. Verifies that tracked source, config, examples,
static bundles (if present), and documentation contain:
  1. Zero private keys or real credential tokens (HF / Google OAuth / API keys).
  2. Zero leaked maintainer domains, private IPs, internal host tags, or personal IDs
     (matched via salted SHA-256 token digests so the scanner itself stores zero
     sensitive plaintext strings, plus optional ``CMS_HYGIENE_EXTRA_BLOCKLIST``).
  3. Zero ``file:///`` local absolute links in Markdown files.
  4. Strict LF line endings across shell scripts, systemd units, YAML, Colab templates,
     helper scripts, and standalone packages.

Usage:
    uv run --python 3.12 python scripts/check_open_source_hygiene.py
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

_SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tmp",
        "dist",
        "data",
    }
)
_SKIP_FILES = frozenset({"uv.lock", "package-lock.json"})
_TEXT_EXTS = frozenset(
    {
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".mjs",
        ".json",
        ".md",
        ".yml",
        ".yaml",
        ".toml",
        ".sh",
        ".service",
        ".example",
        ".css",
        ".html",
        ".txt",
    }
)

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key_block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("google_oauth_secret", re.compile(r"GOCSPX-[A-Za-z0-9_-]{12,}")),
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z_-]{35}")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("real_studio_api_key", re.compile(r"\bsk-colab-[A-Za-z0-9]{20,}\b")),
)

_HASH_SALT = b"cms-hygiene-v1:"
# Salted SHA-256 digests of forbidden maintainer-specific domains, IPs, Doc IDs, and tags.
# Kept as irreversible digests so this script never publishes personal identifiers itself.
_FORBIDDEN_TOKEN_DIGESTS: frozenset[str] = frozenset(
    {
        "e7175557f95b13d4ba0a80f242daacb133dd97632694cc9884ff0bf21398e075",
        "dfa0f9355b5acf262b04db841c5d00095c41ed431043522d00c87740e971dcf8",
        "588d367fe459d0c35cafcb36d21ac9c899c4e3433d3f9c4bf542b1251de29ac3",
        "7f003b786de77873a63a1838c898d1a0eeeca075f674a034ec9b9bc9fe95ba3a",
        "0fdbc0ea667466af50fedbb094e8646faa138732ab82cb96ebe79a1d8b3f16c4",
        "d637dc375240aa39d3fd5c0702724f35346853bd72d69e59b8fc7a5e21ca1668",
        "4a4a5faef7684f93c3f2352adcf65f6eb96fcaa518b2f6e513ccdd899ee1b35b",
        "72ff75b40bbda397dc896ca0520c0279e7551fcb46dab260cd1563b20045d217",
        "8a9ceb39954ac1a92f9a7cc8df4ce068c27ae6a28ba0cb7a23a6d3a4d8d8f5b7",
        "549846056c0696b768f4ec87cd0b8a61e67d1c247a14a4b964c71299055ff172",
        "99728ce788c65b4e44b8a4cc65d8a36e66772d1e52308de16bfed0a3e2abe748",
        "8abe6459590744a723361f12f9dbbb1e60b968cbabebad483b31d65170b4550f",
        "2412da5494ca6acfe32fcc19b1b6b6d16d49124439cd342ecfdf85d2d019db10",
        "3c30012249da26e26199eaa6337c5320713e95eb09ec6ff64b6bb0a97ac9739a",
        "72d68b081ae9d078169d688c029a1555e2fa1f8de68289866ba98079e5316a0c",
        "7dd6926ab93ae2835a41f948ff42bd22771a2d45315e2a6e9a745de66fbc60fa",
        "07ff8db6f478fe936b3e3c57929e817ba2f8fc1190cd2751f6ee0f48f45a6637",
        "1125600b88d6a272537b0e92927c3542c2782cbabb005c15fc737be043cac5e8",
        "e89b656590efbb48b2c57315ff189559edae8e21eb20408a1e8b64291f4b0923",
        "7c7030585b978da6a0950c7bc960b216e9aeb9520f4b46f7dcb1eaeac5a40a48",
        "1e72eb00c116fa1643be419be7582d83297c1bc24e5a10a667b3f035758b0842",
        "7076060d946aab9a2770f5a7424a268b8fab081603667d56b5170fef7d811788",
    }
)
_FORBIDDEN_CJK_DIGESTS: frozenset[str] = frozenset(
    {
        "2cb2c711e2084835f300ef8bc70417420e33754cddffef15893d4a6320b006a2",
        "4f7c93efde0eb0ae50118f88070d548b27240072b1794c97433271539f8b3432",
        "a5405af340a2e44b68b4258a9a950f28bb9deeb7da772873d3e8064453b580df",
        "4c37af02194295ffa8ef32f139594ecbdd59a28981334784d4443e640126ab07",
    }
)
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")
_UNICODE_ESC_RE = re.compile(r"\\u([0-9a-fA-F]{4})")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_.-]{3,}")
_WORD_RE = re.compile(r"[A-Za-z0-9]+")

_LF_REQUIRED_EXTS = frozenset({".sh", ".service", ".yml", ".yaml"})
_LOCAL_FILE_URI_RE = re.compile(r"file:///")
_LOCKFILE_HOST_PATH_RE = re.compile(r'"[A-Za-z]:/|"/root/|"/home/|"/Users/')
_LOCKFILE_EXTRANEOUS_RE = re.compile(r'"extraneous"\s*:\s*true')


def _digest_token(token: str) -> str:
    return hashlib.sha256(_HASH_SALT + token.lower().encode("utf-8")).hexdigest()


def _extra_blocklist_terms() -> tuple[str, ...]:
    raw = os.environ.get("CMS_HYGIENE_EXTRA_BLOCKLIST", "").strip()
    if not raw:
        return ()
    return tuple(item.strip().lower() for item in raw.split(",") if item.strip())


def _line_has_forbidden_personal_token(line: str, extra_terms: tuple[str, ...]) -> str | None:
    lower_line = line.lower()
    for term in extra_terms:
        if term in lower_line:
            return "extra_blocklist"
    for match in _TOKEN_RE.finditer(lower_line):
        tok = match.group(0).strip("._-")
        if len(tok) < 3:
            continue
        if _digest_token(tok) in _FORBIDDEN_TOKEN_DIGESTS:
            return tok
        if "." in tok:
            parts = [p for p in tok.split(".") if p]
            if len(parts) >= 2:
                root_dom = f"{parts[-2]}.{parts[-1]}"
                if _digest_token(root_dom) in _FORBIDDEN_TOKEN_DIGESTS:
                    return root_dom
        if tok.endswith(".sh") and _digest_token(tok[:-3]) in _FORBIDDEN_TOKEN_DIGESTS:
            return tok
    if "\\u" in lower_line:
        decoded_u = _UNICODE_ESC_RE.sub(lambda m: chr(int(m.group(1), 16)), lower_line).lower()
        for cm in _CJK_RUN_RE.finditer(decoded_u):
            run = cm.group(0)
            for w in (2, 3):
                for pos in range(max(0, len(run) - w + 1)):
                    sub = run[pos : pos + w]
                    if len(run) >= w and _digest_token(sub) in _FORBIDDEN_CJK_DIGESTS:
                        return sub
    words = [m.group(0) for m in _WORD_RE.finditer(lower_line)]
    for word in words:
        if len(word) >= 3 and _digest_token(word) in _FORBIDDEN_TOKEN_DIGESTS:
            return word
    for idx in range(len(words) - 1):
        bigram = f"{words[idx]} {words[idx + 1]}"
        if _digest_token(bigram) in _FORBIDDEN_TOKEN_DIGESTS:
            return bigram
    for cm in _CJK_RUN_RE.finditer(lower_line):
        run = cm.group(0)
        for w in (2, 3):
            for pos in range(max(0, len(run) - w + 1)):
                if len(run) >= w and _digest_token(run[pos : pos + w]) in _FORBIDDEN_CJK_DIGESTS:
                    return run[pos : pos + w]
    return None


def _should_scan(path: Path) -> bool:
    if path.name in _SKIP_FILES:
        return False
    if path.name.startswith(".env") and path.name != ".env.example":
        return False
    if any(part in _SKIP_DIRS for part in path.relative_to(ROOT_DIR).parts):
        return False
    return path.suffix.lower() in _TEXT_EXTS or path.name in {"LICENSE", ".env.example"}


def _needs_strict_lf(path: Path) -> bool:
    rel = path.relative_to(ROOT_DIR)
    if rel.parts and rel.parts[0] in {"colab_templates", "deploy"}:
        return True
    if rel.parts and rel.parts[0] in {"scripts", "packages"} and path.suffix == ".py":
        return True
    return path.suffix.lower() in _LF_REQUIRED_EXTS


def main() -> int:
    errors: list[str] = []
    scanned = 0
    extra_terms = _extra_blocklist_terms()
    for path in sorted(ROOT_DIR.rglob("*")):
        if not path.is_file() or not _should_scan(path):
            continue
        scanned += 1
        rel = path.relative_to(ROOT_DIR)
        raw = path.read_bytes()
        if _needs_strict_lf(path) and b"\r" in raw:
            errors.append(f"[CRLF] {rel}: contains CR/CRLF line endings")
        text = raw.decode("utf-8", errors="replace")
        is_test_file = "tests" in rel.parts
        is_markdown = path.suffix.lower() == ".md"
        for line_no, line in enumerate(text.splitlines(), start=1):
            hit = _line_has_forbidden_personal_token(line, extra_terms)
            if hit is not None:
                errors.append(
                    f"[personal_identifier] {rel}:{line_no}: forbidden identifier '{hit}'"
                )
            if is_markdown and _LOCAL_FILE_URI_RE.search(line):
                errors.append(
                    f"[local_file_uri] {rel}:{line_no}: use relative repo links instead of file:///"
                )
            if not is_test_file:
                for name, pat in _SECRET_PATTERNS:
                    if pat.search(line):
                        errors.append(f"[{name}] {rel}:{line_no}: secret-like token detected")

    for lock_path in sorted(ROOT_DIR.rglob("package-lock.json")):
        if any(part in _SKIP_DIRS for part in lock_path.relative_to(ROOT_DIR).parts):
            continue
        scanned += 1
        rel_lock = lock_path.relative_to(ROOT_DIR)
        lock_text = lock_path.read_text(encoding="utf-8", errors="replace")
        for line_no, line in enumerate(lock_text.splitlines(), start=1):
            if _LOCKFILE_HOST_PATH_RE.search(line):
                errors.append(
                    f"[lockfile_host_path] {rel_lock}:{line_no}: absolute local path in lockfile"
                )
            if _LOCKFILE_EXTRANEOUS_RE.search(line):
                errors.append(
                    f"[lockfile_extraneous] {rel_lock}:{line_no}: extraneous package in lockfile"
                )

    if errors:
        print(f"Open-source hygiene check FAILED ({len(errors)} issue(s) across {scanned} files):")
        for item in errors[:50]:
            print(f"  - {item}")
        return 1
    print(f"Open-source hygiene check PASSED: {scanned} files scanned, 0 leaks, 0 CRLF violations.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
