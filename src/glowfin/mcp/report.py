"""Check the claims in a coding agent's finishing summary against the diff and checkout.

The summary is split into claims. A claim about what changed (what was added, fixed, removed or
updated) is checked with no LLM: the names, files, tests and docs it mentions are compared with
the diff from the base ref and with the current checkout. A claim that simply says tests pass
(or that a build or lint passes) needs a command run, so the tool says so instead of guessing.
Other statements about the code go through :func:`glowfin.api.engine.check_statement`.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from glowfin.drift.docset import is_doc_path
from glowfin.drift.statements import code_spans, read_statements
from glowfin.ingestion.parser import ParsedFile, TreeSitterParser
from glowfin.ingestion.walker import detect_language
from glowfin.languages import CODE_SUFFIXES, any_suffix
from glowfin.retrieval.router import is_test_path

if TYPE_CHECKING:
    from glowfin.api.engine import AppState
    from glowfin.storage.metadata import RepoRecord


class ReportError(ValueError):
    """The report can't be checked as asked (the message is user-facing)."""


@dataclass(frozen=True)
class ClaimCheck:
    """The verdict on one claim in the summary."""

    claim: str
    status: str  # "supported", "not_supported" or "cant_tell"
    reason: str = ""
    file: str | None = None
    start: int | None = None
    end: int | None = None
    symbol: str | None = None


@dataclass(frozen=True)
class SymbolLoc:
    file: str
    start: int
    end: int
    name: str
    qualified: str


@dataclass(frozen=True)
class Diff:
    files: frozenset[str]
    changed: dict[str, tuple[tuple[int, int], ...]]  # new-file line ranges, inclusive
    removed: dict[str, tuple[tuple[int, str], ...]]  # old-file path -> (old line, text)

    def touched(self, path: str, start: int | None = None, end: int | None = None) -> bool:
        if path not in self.files:
            return False
        if start is None:
            return True
        end = end or start
        return any(a <= end and start <= b for a, b in self.changed.get(path, ()))

    def first_line(self, path: str) -> int:
        ranges = self.changed.get(path, ())
        return min((a for a, _b in ranges), default=1)

    def removed_match(self, name: str) -> tuple[str, int] | None:
        word = re.compile(rf"(?<![\w]){re.escape(name)}(?![\w])")
        for path, lines in self.removed.items():
            for line, text in lines:
                if word.search(text):
                    return path, line
        return None


_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_FILE_RE = re.compile(
    rf"(?<![\w./:-])(?:\./)?(?:[\w.-]+/)*[\w.-]+\.(?:{any_suffix(CODE_SUFFIXES)}|"
    r"md|markdown|rst|txt|toml|ya?ml|json|jsonc|cfg|ini)(?![\w])",
    re.IGNORECASE,
)
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:(?:\.|::|#)[A-Za-z_][A-Za-z0-9_]*)*(?:\(\))?$")
_PLAIN_CODE_RE = re.compile(
    r"(?<![\w./-])(?:[a-z][a-z0-9]*_[a-z0-9_]+|[a-z][a-z0-9]*(?:[A-Z][a-z0-9]*)+|"
    r"[A-Za-z_][A-Za-z0-9_]*\(\))(?![\w])"
)
_VERBS = (
    r"add(?:ed|s|ing)?|updat(?:ed|es|ing)|chang(?:ed|es|ing)|fix(?:ed|es|ing)?|"
    r"remov(?:ed|es|ing)|delet(?:ed|es|ing)|drop(?:ped|s|ping)?|renam(?:ed|es|ing)|"
    r"refactor(?:ed|s|ing)?|mov(?:ed|es|ing)|introduc(?:ed|es|ing)|implement(?:ed|s|ing)?|"
    r"wrote|writ(?:e|es|ing)|creat(?:ed|es|ing)|document(?:ed|s|ing)?|touch(?:ed|es|ing)|"
    r"modif(?:ied|ies|ying)|adjust(?:ed|s|ing)?|extend(?:ed|s|ing)?|extract(?:ed|s|ing)?|"
    r"simplif(?:ied|ies|ying)|replac(?:ed|es|ing)|bump(?:ed|s|ing)?|restor(?:ed|es|ing)|"
    r"expand(?:ed|s|ing)?"
)
_ACTION_RE = re.compile(rf"\b(?:{_VERBS})\b", re.IGNORECASE)
_REMOVAL_RE = re.compile(r"\b(?:remov(?:ed|es|ing)|delet(?:ed|es|ing)|drop(?:ped|s|ping)?)\b", re.I)
_TESTS_RE = re.compile(
    r"\b(?:tests?|test\s+(?:suite|files?)|unit\s+tests?|integration\s+tests?|e2e\s+tests?|"
    r"regression\s+tests?)\b",
    re.IGNORECASE,
)
_DOCS_RE = re.compile(r"\b(?:docs?|documentation|readme)\b", re.IGNORECASE)
_TEST_RUN_RES = (
    re.compile(
        r"\b(?:all\s+)?(?:unit\s+|integration\s+|e2e\s+)?tests?\s+"
        r"(?:pass|passes|passed|are\s+passing|succeed|succeeded|succeeds|are\s+green|green)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:pytest|unittest|tox|nox)\b[^.;]*\b"
        r"(?:pass(?:es|ed)?|succeed(?:s|ed)?|green)\b",
        re.I,
    ),
    re.compile(r"\b(?:ran|run|running|executed)\b[^.;]*\b(?:tests?|pytest|test\s+suite)\b", re.I),
    re.compile(r"\bi\s+tested\b|\btested\s+(?:it|this|everything|all)\b", re.I),
    re.compile(
        r"\b(?:build|compile|lint|mypy|ruff|type\s*check|typecheck)\b[^.;]*\b"
        r"(?:pass(?:es|ed)?|succeed(?:s|ed)?|clean|green)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:all\s+)?checks?\s+(?:pass|passes|passed|are\s+green|green|succeed|succeeded)\b",
        re.I,
    ),
)
_SPLIT_RE = re.compile(
    rf"\s*;\s*|(?:,\s*)?\band\s+(?=(?:(?:i|we)\s+)?(?:also\s+)?(?:{_VERBS})\b)",
    re.I,
)
_LABEL_RE = re.compile(
    r"^(?:done|finished|complete|completed|summary|changes|what changed|notes?|testing|"
    r"verification)\s*[:.]?\s*$",
    re.I,
)
_TOOL_WORDS = frozenset(
    "pytest ruff mypy git uv npm pip node python cargo go make bash sh api http cli mcp json "
    "yaml toml readme docs tests test code".split()
)
_DOC_EXTRA = re.compile(r"(?:^|/)docs?/|(?:^|/)readme(?:\.\w+)?$", re.I)


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _merge_base(root: Path, base: str) -> str:
    top = _git(root, "rev-parse", "--show-toplevel")
    if top.returncode != 0:
        raise ReportError(
            f"{root} is not a git checkout, so its changes since {base!r} can't be checked."
        )
    commit = _git(root, "rev-parse", "--verify", "--quiet", f"{base}^{{commit}}")
    if commit.returncode != 0 or not commit.stdout.strip():
        raise ReportError(f"Can't compare with {base!r}: it is not a commit in this repository.")
    base_sha = commit.stdout.strip()
    head = _git(root, "rev-parse", "--verify", "--quiet", "HEAD")
    if head.returncode == 0 and head.stdout.strip():
        mb = _git(root, "merge-base", base_sha, "HEAD")
        if mb.returncode == 0 and mb.stdout.strip():
            return mb.stdout.strip()
    return base_sha


def _diff(root: Path, base: str) -> Diff:
    start = _merge_base(root, base)
    result = _git(root, "diff", "--unified=0", "--no-renames", "--no-color", start, "--")
    if result.returncode != 0:
        raise ReportError(result.stderr.strip() or f"git diff against {base!r} failed.")
    files: set[str] = set()
    changed: dict[str, list[tuple[int, int]]] = {}
    removed: dict[str, list[tuple[int, str]]] = {}
    old_path: str | None = None
    new_path: str | None = None
    old_line = new_line = 0
    for line in result.stdout.splitlines():
        if line.startswith("diff --git "):
            old_path = new_path = None
        elif line.startswith("--- "):
            shown = line[4:].strip()
            old_path = None if shown == "/dev/null" else shown.removeprefix("a/")
            if old_path:
                files.add(old_path)
        elif line.startswith("+++ "):
            shown = line[4:].strip()
            new_path = None if shown == "/dev/null" else shown.removeprefix("b/")
            if new_path:
                files.add(new_path)
        elif line.startswith("@@"):
            match = _HUNK_RE.match(line)
            if not match:
                continue
            old_line = int(match.group(1))
            new_line = int(match.group(3))
            old_count = int(match.group(2) or 1)
            new_count = int(match.group(4) or 1)
            if new_path:
                if new_count:
                    changed.setdefault(new_path, []).append((new_line, new_line + new_count - 1))
                elif not old_count:
                    changed.setdefault(new_path, []).append((new_line, new_line))
                else:
                    # A deletion inside a file still touches the line where the text is now.
                    touched = max(1, new_line + (1 if new_line else 0))
                    changed.setdefault(new_path, []).append((touched, touched))
        elif line.startswith("-") and old_path:
            removed.setdefault(old_path, []).append((old_line, line[1:]))
            old_line += 1
        elif line.startswith("+") and new_path:
            new_line += 1
        elif line.startswith(" ") and old_path and new_path:
            old_line += 1
            new_line += 1
    untracked = _git(root, "ls-files", "--others", "--exclude-standard", "-z")
    for path in (p for p in untracked.stdout.split("\0") if p):
        files.add(path)
        try:
            count = len((root / path).read_text(encoding="utf-8", errors="replace").splitlines())
        except OSError:
            count = 1
        changed.setdefault(path, []).append((1, max(1, count)))
    return Diff(
        frozenset(files),
        {p: tuple(dict.fromkeys(r)) for p, r in changed.items()},
        {p: tuple(lines) for p, lines in removed.items()},
    )


class _Checkout:
    """The files in the checkout, parsed lazily for the symbols a claim names."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._files: list[str] | None = None
        self._parsed: dict[str, ParsedFile] = {}
        self._symbols: dict[str, list[SymbolLoc]] = {}
        self._parser = TreeSitterParser()

    def files(self) -> list[str]:
        if self._files is None:
            listed = _git(self.root, "ls-files", "--cached", "--others", "--exclude-standard", "-z")
            names = sorted({p for p in listed.stdout.split("\0") if p})
            self._files = [p for p in names if (self.root / p).is_file()]
        return self._files

    def exists(self, path: str) -> bool:
        clean = PurePosixPath(path.removeprefix("./"))
        if clean.is_absolute() or ".." in clean.parts:
            return False
        return (self.root / clean).exists()

    def find(self, name: str) -> list[SymbolLoc]:
        full = name.replace("::", ".").replace("#", ".").removesuffix("()")
        last = full.rsplit(".", 1)[-1]
        if full in self._symbols:
            return self._symbols[full]
        found: list[SymbolLoc] = []
        needle = last.encode()
        for path in self.files():
            language = detect_language(path, include_docs=False)
            if language is None:
                continue
            try:
                data = (self.root / path).read_bytes()
            except OSError:
                continue
            if needle not in data or b"\0" in data:
                continue
            parsed = self._parse(path, data.decode("utf-8", errors="replace"), language)
            for definition in parsed.walk():
                if definition.name == last or definition.qualified_name == full:
                    found.append(
                        SymbolLoc(
                            path,
                            definition.start_line,
                            definition.end_line,
                            last,
                            definition.qualified_name,
                        )
                    )
            for line, module_name in parsed.module_names:
                if module_name == last and not any(loc.start == line for loc in found):
                    found.append(SymbolLoc(path, line, line, last, module_name))
        found.sort(key=lambda loc: (is_test_path(loc.file), loc.file, loc.start))
        self._symbols[full] = found
        return found

    def _parse(self, path: str, text: str, language: str) -> ParsedFile:
        cached = self._parsed.get(path)
        if cached is not None:
            return cached
        parsed: ParsedFile = self._parser.parse_file(path, text, language)
        self._parsed[path] = parsed
        return parsed


def _is_doc(path: str) -> bool:
    return is_doc_path(path) or bool(_DOC_EXTRA.search(path))


def _claims(summary: str) -> list[str]:
    claims: list[str] = []
    seen: set[str] = set()
    for statement in read_statements("report.md", summary):
        if statement.in_code_block:
            continue
        for piece in _SPLIT_RE.split(statement.text):
            claim = piece.strip().strip("-*").strip().rstrip(".").strip()
            if not claim or _LABEL_RE.match(claim):
                continue
            if claim not in seen:
                seen.add(claim)
                claims.append(claim)
    return claims


def _targets(claim: str) -> tuple[list[str], list[str], bool, bool]:
    """The file paths, code names, test and doc targets a claim mentions."""
    paths: list[str] = []
    symbols: list[str] = []
    spans = code_spans(claim)
    for span in spans:
        text = span.strip().rstrip(".,;:")
        if not text or " " in text or text.startswith(("-", "$", "http://", "https://")):
            continue
        if "/" in text or _FILE_RE.fullmatch(text):
            path = text.removeprefix("./")
            if path not in paths:
                paths.append(path)
        elif _IDENT_RE.match(text):
            name = text.removeprefix("./")
            if name.lower() not in _TOOL_WORDS and name not in symbols:
                symbols.append(name)
    outside_spans = claim
    for span in spans:
        outside_spans = outside_spans.replace(f"`{span}`", " ")
    for match in _FILE_RE.finditer(outside_spans):
        path = match.group(0).removeprefix("./").rstrip(".,;:")
        if path not in paths:
            paths.append(path)
    scrubbed = outside_spans
    for path in paths:
        scrubbed = scrubbed.replace(path, " ")
    for match in _PLAIN_CODE_RE.finditer(scrubbed):
        name = match.group(0)
        if name.lower() not in _TOOL_WORDS and name not in symbols:
            symbols.append(name)
    return paths, symbols, bool(_TESTS_RE.search(claim)), bool(_DOCS_RE.search(claim))


def _run_claim(claim: str) -> ClaimCheck | None:
    for pattern in _TEST_RUN_RES:
        if pattern.search(claim):
            if "test" in claim.lower() or "pytest" in claim.lower():
                reason = (
                    "It needs a test run; the diff and the checkout cannot show that it passes."
                )
            else:
                reason = "It needs a build or check run; the diff and the checkout cannot show it."
            return ClaimCheck(claim, "cant_tell", reason)
    return None


def _supported(claim: str, loc: SymbolLoc | tuple[str, int, int] | None) -> ClaimCheck:
    if isinstance(loc, SymbolLoc):
        return ClaimCheck(
            claim, "supported", file=loc.file, start=loc.start, end=loc.end, symbol=loc.name
        )
    if loc is not None:
        return ClaimCheck(claim, "supported", file=loc[0], start=loc[1], end=loc[2])
    return ClaimCheck(claim, "supported")


def _check_path(
    claim: str, path: str, diff: Diff, checkout: _Checkout, removing: bool
) -> ClaimCheck:
    if checkout.exists(path):
        current = checkout.root / path
        if current.is_dir():
            touched = sorted(f for f in diff.files if f.startswith(path.rstrip("/") + "/"))
            if touched:
                return _supported(
                    claim, (touched[0], diff.first_line(touched[0]), diff.first_line(touched[0]))
                )
            return ClaimCheck(claim, "not_supported", f"The diff does not change `{path}`.")
        if diff.touched(path):
            line = diff.first_line(path)
            return _supported(claim, (path, line, line))
        if removing:
            return ClaimCheck(claim, "not_supported", f"The diff does not remove `{path}`.")
        return ClaimCheck(claim, "not_supported", f"The diff does not change `{path}`.")
    if removing and path in diff.files:
        old = diff.removed.get(path)
        line = old[0][0] if old else 1
        return _supported(claim, (path, line, line))
    return ClaimCheck(claim, "not_supported", f"`{path}` does not exist in the checkout.")


def _check_symbol(
    claim: str,
    name: str,
    diff: Diff,
    checkout: _Checkout,
    removing: bool,
    must_exist: bool = False,
) -> ClaimCheck:
    flat = name.removesuffix("()")
    last = flat.replace("::", ".").replace("#", ".").rsplit(".", 1)[-1]
    locs = checkout.find(name)
    if not locs:
        if removing:
            old = diff.removed_match(last)
            if old is not None:
                return _supported(claim, (old[0], old[1], old[1]))
            return ClaimCheck(claim, "not_supported", f"`{name}` is not in the checkout.")
        return ClaimCheck(claim, "not_supported", f"`{name}` is not in the checkout.")
    if must_exist:
        return _supported(claim, locs[0])
    if removing:
        return ClaimCheck(
            claim,
            "not_supported",
            f"`{name}` is still in the checkout at {locs[0].file}:{locs[0].start}.",
        )
    touched = [loc for loc in locs if diff.touched(loc.file, loc.start, loc.end)]
    if touched:
        return _supported(claim, touched[0])
    return ClaimCheck(
        claim,
        "not_supported",
        f"The diff does not change `{name}` (defined at {locs[0].file}:{locs[0].start}).",
    )


def _check_area(claim: str, *, tests: bool, diff: Diff, base: str) -> ClaimCheck | None:
    if tests:
        changed = sorted(f for f in diff.files if is_test_path(f) and not _is_doc(f))
        if not changed:
            return ClaimCheck(
                claim, "not_supported", f"No test file changed between `{base}` and the checkout."
            )
        return _supported(
            claim, (changed[0], diff.first_line(changed[0]), diff.first_line(changed[0]))
        )
    docs = sorted(f for f in diff.files if _is_doc(f))
    if not docs:
        return ClaimCheck(
            claim,
            "not_supported",
            f"No documentation file changed between `{base}` and the checkout.",
        )
    return _supported(claim, (docs[0], diff.first_line(docs[0]), diff.first_line(docs[0])))


def _structural(claim: str, base: str, diff: Diff, checkout: _Checkout) -> ClaimCheck | None:
    run = _run_claim(claim)
    if run is not None:
        return run
    action = _ACTION_RE.search(claim)
    paths, symbols, tests, docs = _targets(claim)
    if action is None:
        return None
    if not (paths or symbols or tests or docs):
        return ClaimCheck(
            claim,
            "cant_tell",
            "The claim doesn't name a file, symbol, test or doc the diff can check.",
        )
    removing = bool(_REMOVAL_RE.search(claim))
    checks: list[ClaimCheck] = []
    if tests:
        area = _check_area(claim, tests=True, diff=diff, base=base)
        if area is not None:
            checks.append(area)
    if docs:
        area = _check_area(claim, tests=False, diff=diff, base=base)
        if area is not None:
            checks.append(area)
    for path in paths:
        checks.append(_check_path(claim, path, diff, checkout, removing))
    for name in symbols:
        must_exist = bool(
            tests
            and re.search(rf"\b(?:for|covering|of|around)\s+`?{re.escape(name)}`?", claim, re.I)
        )
        checks.append(_check_symbol(claim, name, diff, checkout, removing, must_exist=must_exist))
    failed = [c for c in checks if c.status != "supported"]
    if failed:
        return ClaimCheck(claim, "not_supported", " ".join(dict.fromkeys(c.reason for c in failed)))
    located = next((c for c in checks if c.file), checks[0])
    return ClaimCheck(
        claim,
        "supported",
        file=located.file,
        start=located.start,
        end=located.end,
        symbol=located.symbol,
    )


async def _statement(state: AppState, record: RepoRecord, claim: str) -> ClaimCheck:
    from glowfin.api.engine import LLMUnavailableError, check_statement

    try:
        finding = await check_statement(state, record, claim)
    except LLMUnavailableError as exc:
        return ClaimCheck(claim, "cant_tell", str(exc) or "The code doesn't settle it.")
    status = {
        "supported": "supported",
        "contradicted": "not_supported",
        "stale": "not_supported",
        "not_found": "cant_tell",
    }.get(finding.status, "cant_tell")
    reason = finding.reason
    if not reason:
        reason = {
            "supported": "The code supports this.",
            "contradicted": "The code contradicts this.",
            "stale": "This names something that isn't in the code.",
            "not_found": "The code doesn't settle this.",
        }.get(finding.status, "The code doesn't settle this.")
    if status == "not_supported" and not finding.code_file:
        return ClaimCheck(claim, status, reason)
    if finding.code_file:
        return ClaimCheck(
            claim,
            status,
            reason,
            file=finding.code_file,
            start=finding.code_start,
            end=finding.code_end,
            symbol=finding.code_symbol,
        )
    return ClaimCheck(claim, status, reason)


async def check_report(
    state: AppState, record: RepoRecord, summary: str, base: str
) -> list[ClaimCheck]:
    """Check every claim in ``summary`` against ``base``..checkout for ``record``."""
    base = base.strip()
    summary = summary.strip()
    if not base:
        raise ReportError("Name a base ref to compare with (for example `main`).")
    if not summary:
        raise ReportError("The summary is empty.")
    root = Path(record.source).resolve()
    current = _diff(root, base)
    checkout = _Checkout(root)
    claims = _claims(summary)
    if not claims:
        raise ReportError("No claims were found in the summary.")
    results: list[ClaimCheck] = []
    for claim in claims:
        checked = _structural(claim, base, current, checkout)
        if checked is None:
            checked = await _statement(state, record, claim)
        results.append(checked)
    return results
