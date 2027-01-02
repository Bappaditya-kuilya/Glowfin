"""Diagrams and code tours through the API and the CLI (fake models and LLM)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import glowfin.config as config_module
from glowfin import cli
from glowfin.cli import _common
from glowfin.server import create_app
from tests.e2e.conftest import FakeLLM, collect_sse, index_demo, make_state
from tests.e2e.test_app_api import client_for

# The demo repo: router.py has handle_route (lines 1-2) calling resolve (lines 5-6).
_TOUR = (
    "### Overview\n`handle_route` returns `resolve` of the `path` [C1:1-2].\n"
    "### C1\n`handle_route` returns `resolve` of the `path` [C1:1-2].\n"
    "### C2\n`resolve` strips the `path` [C2:5-6].\n"
)
_TOUR_WITH_DROPPED = (
    "### Overview\n`handle_route` returns `resolve` of the `path` [C1:1-2].\n"
    "### C1\n`handle_route` returns `resolve` of the `path` [C1:1-2]. "
    "The database caches every password hash [C1:1-2].\n"
    "### C2\n`resolve` strips the `path` [C2:5-6].\n"
)
_TOUR_ALL_UNSUPPORTED = (
    "### Overview\nThe database caches every password hash [C1:1-2].\n"
    "### C1\nThe database caches every password hash [C1:1-2].\n"
    "### C2\nThe database caches every password hash [C2:5-6].\n"
)


def _index_repo(state: Any, tmp_path: Path, name: str, files: dict[str, str]) -> str:
    repo = tmp_path / name
    for path, text in files.items():
        target = repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return state.pipeline.index(repo, name=name).repo_id


@pytest.fixture(autouse=True)
def _no_project_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(config_module, "_TOML_CANDIDATES", (tmp_path / ".glowfin.toml",))
    for var in ("GROQ_API_KEY", "GLOWFIN_LLM_BACKEND", "GLOWFIN_LLM_MODEL", "GLOWFIN_LLM_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)


async def test_call_and_module_diagrams(tmp_path: Path) -> None:
    state = make_state(tmp_path, _TOUR)
    repo_id = index_demo(state, tmp_path)
    demo = tmp_path / "demo"
    subprocess.run(["git", "init", "-q", str(demo)], check=True)
    subprocess.run(
        ["git", "-C", str(demo), "remote", "add", "origin", "https://github.com/o/demo"],
        check=True,
    )
    state.metadata.upsert_repo(repo_id, "demo", str(demo), status="ready", head_sha="abc123")
    async with client_for(create_app(state=state)) as client:
        base = f"/api/repos/{repo_id}/diagram"
        by_name = (await client.get(f"{base}/calls", params={"symbol": "handle_route"})).json()
        by_line = (
            await client.get(f"{base}/calls", params={"file": "router.py", "line": 2})
        ).json()
        assert by_name == by_line
        nodes = {n["name"]: n for n in by_name["nodes"]}
        assert nodes["handle_route"]["role"] == "focus"
        assert nodes["resolve"]["role"] == "callee"
        assert by_name["edges"] == [
            {"source": nodes["handle_route"]["id"], "target": nodes["resolve"]["id"], "count": 1}
        ]
        assert 'href "https://github.com/o/demo/blob/abc123/router.py#L5-L6"' in by_name["mermaid"]

        missing = await client.get(f"{base}/calls", params={"symbol": "nothing"})
        assert missing.status_code == 404 and "nothing" in missing.json()["detail"]
        assert (await client.get(f"{base}/calls")).status_code == 422

        modules = (await client.get(f"{base}/modules")).json()
        assert [n["file"] for n in modules["nodes"]] == ["router.py"]
        assert (await client.get(f"{base}/modules", params={"path": "lib"})).status_code == 404


async def test_tour_streams_progress_then_the_verified_tour(tmp_path: Path) -> None:
    state = make_state(tmp_path, _TOUR)
    repo_id = index_demo(state, tmp_path)
    async with client_for(create_app(state=state)) as client:
        events = await collect_sse(
            client, "POST", f"/api/repos/{repo_id}/tour", json={"topic": "how routing works"}
        )
        kinds = [k for k, _ in events]
        assert kinds[0] == "status" and kinds[-1] == "tour"
        assert "usage" in kinds
        tour = events[-1][1]
        assert [s["symbol"] for s in tour["steps"]] == ["handle_route", "resolve"]
        assert tour["steps"][1]["note"] == "`resolve` strips the `path` [router.py:5-6]."
        assert tour["codetour"]["steps"][0]["file"] == "router.py"
        assert tour["markdown"].startswith("# Tour: how routing works")

        # The same tour again comes from the cache.
        again = await collect_sse(
            client, "POST", f"/api/repos/{repo_id}/tour", json={"topic": "how routing works"}
        )
        usage = next(d for k, d in again if k == "usage")
        assert usage["cached_answer"] is True

        bad = await client.post(f"/api/repos/{repo_id}/tour", json={"topic": "  "})
        assert bad.status_code == 422


async def test_tour_without_an_llm_is_the_reading_path(tmp_path: Path) -> None:
    state = make_state(tmp_path, _TOUR)

    def broken() -> Any:
        raise ValueError("GROQ_API_KEY is not set")

    state.llm_factory = broken
    repo_id = index_demo(state, tmp_path)
    async with client_for(create_app(state=state)) as client:
        events = await collect_sse(
            client, "POST", f"/api/repos/{repo_id}/tour", json={"topic": "routing"}
        )
    notices = [d["message"] for k, d in events if k == "notice"]
    assert notices and "without notes" in notices[0]
    tour = events[-1][1]
    assert not tour["written"] and len(tour["steps"]) == 2
    assert all(s["note"] == "" for s in tour["steps"])


@pytest.fixture
def cli_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, str]:
    state = make_state(tmp_path, _TOUR)
    repo_id = index_demo(state, tmp_path)
    monkeypatch.setattr("glowfin.api.engine.build_state", lambda: state)
    monkeypatch.setattr(_common, "ensure_models", lambda: None)
    monkeypatch.setattr(_common, "preload_models", lambda: None)
    monkeypatch.setenv("GLOWFIN_DATA_DIR", str(tmp_path / "data"))
    config_module.get_config.cache_clear()
    return state, repo_id


def test_cli_diagram(cli_state: tuple[Any, str], tmp_path: Path) -> None:
    _, repo_id = cli_state
    runner = CliRunner()
    result = runner.invoke(cli.app, ["diagram", "handle_route", "-r", repo_id])
    assert result.exit_code == 0, result.output
    assert "handle_route  router.py:1" in result.output
    assert "Calls" in result.output and "resolve  router.py:5" in result.output

    mermaid = runner.invoke(cli.app, ["diagram", "router.py:5", "-r", repo_id, "--mermaid"])
    assert mermaid.output.startswith("flowchart LR")

    out = tmp_path / "flow.md"
    saved = runner.invoke(cli.app, ["diagram", "handle_route", "-r", repo_id, "-o", str(out)])
    assert saved.exit_code == 0, saved.output
    assert "```mermaid\nflowchart LR" in out.read_text()

    data = json.loads(runner.invoke(cli.app, ["diagram", "-r", repo_id, "--json"]).output)
    assert data["kind"] == "modules"

    missing = runner.invoke(cli.app, ["diagram", "nothing", "-r", repo_id])
    assert missing.exit_code == 1 and "No function" in missing.output


@pytest.mark.parametrize("command", ["explain", "diagram"])
@pytest.mark.parametrize("folder", ["", "./", "{repo}/", "{link}/"])
def test_cli_accepts_the_paths_editors_and_shells_give(
    cli_state: tuple[Any, str], tmp_path: Path, command: str, folder: str
) -> None:
    _, repo_id = cli_state
    link = tmp_path / "link"
    if "link" in folder:
        try:
            link.symlink_to(tmp_path / "demo", target_is_directory=True)
        except OSError:
            pytest.skip("symlinks not supported here")
    location = folder.format(repo=tmp_path / "demo", link=link) + "router.py:5"
    result = CliRunner().invoke(cli.app, [command, location, "-r", repo_id])
    assert result.exit_code == 0, result.output
    assert "resolve" in result.output


def test_cli_diagram_prints_the_same_mermaid_it_saves(
    cli_state: tuple[Any, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, repo_id = cli_state
    url = f"https://github.com/acme-corporation/online-shop-backend-service/blob/{'a' * 40}"
    monkeypatch.setattr(
        "glowfin.cli.explore._permalinks",
        lambda record: lambda path, start, end: f"{url}/{path}#L{start}-L{end}",
    )
    out = tmp_path / "flow.mmd"
    command = ["diagram", "handle_route", "-r", repo_id]
    saved = CliRunner().invoke(cli.app, [*command, "-o", str(out)])
    assert saved.exit_code == 0, saved.output
    printed = CliRunner().invoke(cli.app, [*command, "--mermaid"])
    assert printed.exit_code == 0, printed.output
    assert f'href "{url}/router.py#L1-L2"' in printed.stdout
    assert printed.stdout == out.read_text(encoding="utf-8")


def test_cli_tour(cli_state: tuple[Any, str], tmp_path: Path) -> None:
    _, repo_id = cli_state
    runner = CliRunner()
    result = runner.invoke(cli.app, ["tour", "how routing works", "-r", repo_id])
    assert result.exit_code == 0, result.output
    assert "Tour: how routing works" in result.output
    assert "1. handle_route" in result.output and "2. resolve" in result.output
    assert "strips the path [router.py:5-6]." in result.output

    saved = tmp_path / ".tours" / "routing.tour"
    saved.parent.mkdir()
    written = runner.invoke(cli.app, ["tour", "how routing works", "-r", repo_id, "-o", str(saved)])
    assert written.exit_code == 0, written.output
    assert json.loads(saved.read_text())["$schema"] == "https://aka.ms/codetour-schema"

    plain = runner.invoke(cli.app, ["tour", "routing", "-r", repo_id, "--no-llm", "--json"])
    data = json.loads(plain.output)
    assert data["written"] is False and data["usage"] is None

    markdown = tmp_path / "routing.md"
    as_md = runner.invoke(
        cli.app, ["tour", "how routing works", "-r", repo_id, "-o", str(markdown)]
    )
    assert as_md.exit_code == 0, as_md.output
    assert markdown.read_text().startswith("# Tour: how routing works")


_ISSUE = (
    "KeyError when routing an unknown path\n\n"
    "Traceback (most recent call last):\n"
    '  File "/home/me/app/main.py", line 9, in <module>\n'
    '  File "/srv/demo/router.py", line 2, in handle_route\n'
    '  File "/srv/demo/router.py", line 6, in resolve\n'
    "KeyError: 'missing'\n\n"
    "It worked before `pkg/old_router.py` was removed."
)


async def test_issue_maps_a_trace_to_the_code_in_reading_order(tmp_path: Path) -> None:
    state = make_state(tmp_path, _TOUR)
    repo_id = index_demo(state, tmp_path)
    async with client_for(create_app(state=state)) as client:
        response = await client.post(f"/api/repos/{repo_id}/issue", json={"issue": _ISSUE})
        assert response.status_code == 200, response.text
        data = response.json()
        bad = await client.post(f"/api/repos/{repo_id}/issue", json={"issue": ""})
    assert bad.status_code == 422
    assert data["issue"] == {
        "title": "KeyError when routing an unknown path",
        "url": None,
        "number": None,
    }
    assert data["start"] == {"file": "router.py", "start": 5, "symbol": "resolve"}  # innermost
    assert [p["symbol"] for p in data["places"]] == ["handle_route", "resolve"]  # callers first
    assert any("stack trace (router.py:6)" in why for why in data["places"][1]["why"])
    assert data["missing"] == ["pkg/old_router.py"]  # the reporter's own main.py isn't listed
    assert data["markdown"].startswith("# Where to look: KeyError when routing")


def test_cli_issue(cli_state: tuple[Any, str], tmp_path: Path) -> None:
    _, repo_id = cli_state
    runner = CliRunner()
    result = runner.invoke(cli.app, ["issue", "-", "-r", repo_id], input=_ISSUE)
    assert result.exit_code == 0, result.output
    assert "Start with resolve" in result.output and "router.py:5" in result.output

    out = tmp_path / "where.md"
    saved = runner.invoke(cli.app, ["issue", _ISSUE, "-r", repo_id, "-o", str(out)])
    assert saved.exit_code == 0, saved.output
    assert out.read_text().startswith("# Where to look:")

    data = json.loads(runner.invoke(cli.app, ["issue", _ISSUE, "-r", repo_id, "--json"]).output)
    assert data["start"]["symbol"] == "resolve"


async def test_a_projects_terms_are_searched_as_the_names_they_mean(tmp_path: Path) -> None:
    from glowfin.api.engine import retrieve_context

    state = make_state(tmp_path, _TOUR)
    repo_id = index_demo(state, tmp_path)
    (tmp_path / "demo" / ".glowfin.toml").write_text(
        '[glossary]\nRS = "resolve"\nnothing = "NoSuchName"\n'
    )
    context = await retrieve_context(state, repo_id, "what does RS strip?")
    assert [(t.term, t.names) for t in context.terms] == [("RS", ("resolve",))]
    assert "resolve" in context.chunks[0].symbol_name
    # Edited config is read again without re-indexing.
    (tmp_path / "demo" / ".glowfin.toml").write_text('[glossary]\nRS = "handle_route"\n')
    later = await retrieve_context(state, repo_id, "what does RS strip?")
    assert [t.names for t in later.terms] == [("handle_route",)]


async def test_abbreviations_the_code_explains_are_used_without_a_glossary(
    tmp_path: Path,
) -> None:
    from glowfin.api.engine import retrieve_context
    from glowfin.retrieval.glossary import Glossary, Term

    class FromCode(Glossary):  # lists no terms; the code explains RS when asked
        def find(self, text: str) -> list[Term]:
            return [Term("RS", ("resolve",), "code")] if "RS" in text else []

    state = make_state(tmp_path, _TOUR)
    repo_id = index_demo(state, tmp_path)
    state.glossary = lambda repo_id: FromCode([])
    context = await retrieve_context(state, repo_id, "what does RS strip?")
    assert [t.note for t in context.terms] == ["RS means resolve"]


@pytest.mark.parametrize("encoding", ["utf-8", "latin-1", "utf-16"])
def test_cli_issue_reads_piped_text_in_any_encoding(
    cli_state: tuple[Any, str], encoding: str
) -> None:
    _, repo_id = cli_state
    piped = f"café\n{_ISSUE}".encode(encoding)
    result = CliRunner().invoke(cli.app, ["issue", "-", "-r", repo_id], input=piped)
    assert result.exit_code == 0, result.output
    assert "Start with resolve" in result.output


def test_cli_diagram_links_to_the_commit_and_checks_its_input(
    cli_state: tuple[Any, str], tmp_path: Path
) -> None:
    state, repo_id = cli_state
    demo = tmp_path / "demo"
    subprocess.run(["git", "init", "-q", str(demo)], check=True)
    subprocess.run(
        ["git", "-C", str(demo), "remote", "add", "origin", "https://github.com/o/demo"],
        check=True,
    )
    state.metadata.upsert_repo(repo_id, "demo", str(demo), status="ready", head_sha="abc123")
    runner = CliRunner()
    linked = runner.invoke(cli.app, ["diagram", "handle_route", "-r", repo_id, "--mermaid"])
    assert linked.exit_code == 0, linked.output
    assert 'href "https://github.com/o/demo/blob/abc123/router.py#L1-L2"' in linked.output

    bad_suffix = runner.invoke(
        cli.app, ["diagram", "handle_route", "-r", repo_id, "-o", str(tmp_path / "flow.txt")]
    )
    assert bad_suffix.exit_code == 2
    assert "Save diagrams as .md" in bad_suffix.output

    from glowfin.storage.paths import symbols_db_path

    symbols_db_path(tmp_path / "data", repo_id).unlink()
    missing_table = runner.invoke(cli.app, ["diagram", "handle_route", "-r", repo_id])
    assert missing_table.exit_code == 1
    assert "without a symbol table" in missing_table.output


def test_cli_diagram_lists_ambiguous_targets(cli_state: tuple[Any, str], tmp_path: Path) -> None:
    state, _ = cli_state
    repo_id = _index_repo(
        state,
        tmp_path,
        "ambiguous",
        {
            "a.py": "def helper():\n    return 1\n",
            "b.py": "def helper():\n    return 2\n",
        },
    )
    result = CliRunner().invoke(cli.app, ["diagram", "helper", "-r", repo_id])
    assert result.exit_code == 2
    assert "defined in 2 places" in result.output
    assert "a.py:1" in result.output and "b.py:1" in result.output


def test_cli_diagram_prints_the_module_map(cli_state: tuple[Any, str], tmp_path: Path) -> None:
    state, _ = cli_state
    repo_id = _index_repo(
        state,
        tmp_path,
        "modules",
        {
            "main.py": "from lib import helper\n\ndef run():\n    return helper()\n",
            "lib.py": "def helper():\n    return 1\n",
        },
    )
    result = CliRunner().invoke(cli.app, ["diagram", "-r", repo_id])
    assert result.exit_code == 0, result.output
    assert "Module map" in result.output
    assert "main.py" in result.output and "lib.py" in result.output
    assert "uses lib.py" in result.output


def test_cli_diagram_shows_callers_and_shared_callees(
    cli_state: tuple[Any, str], tmp_path: Path
) -> None:
    state, repo_id = cli_state
    runner = CliRunner()
    callers = runner.invoke(cli.app, ["diagram", "resolve", "-r", repo_id])
    assert callers.exit_code == 0, callers.output
    assert "Called by" in callers.output and "handle_route" in callers.output
    assert "It calls nothing else in the index." in callers.output

    diamond_id = _index_repo(
        state,
        tmp_path,
        "diamond",
        {
            "flow.py": (
                "def main():\n"
                "    return a() + a() + b()\n\n"
                "def a():\n"
                "    return shared()\n\n"
                "def b():\n"
                "    return shared()\n\n"
                "def shared():\n"
                "    return 1\n"
            )
        },
    )
    flow = runner.invoke(cli.app, ["diagram", "main", "-r", diamond_id])
    assert flow.exit_code == 0, flow.output
    assert "×2" in flow.output
    assert "(above)" in flow.output


def test_cli_tour_falls_back_with_a_notice_when_the_llm_is_unavailable(
    cli_state: tuple[Any, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    state, repo_id = cli_state

    def broken() -> Any:
        raise ValueError("GROQ_API_KEY is not set")

    monkeypatch.setattr(state, "llm_factory", broken)
    result = CliRunner().invoke(cli.app, ["tour", "routing", "-r", repo_id])
    assert result.exit_code == 0, result.output
    assert "Here is the reading path without notes." in result.output
    assert "1. handle_route" in result.output


def test_cli_tour_reports_dropped_sentences(
    cli_state: tuple[Any, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    state, repo_id = cli_state
    monkeypatch.setattr(state, "llm_factory", lambda: FakeLLM(_TOUR_WITH_DROPPED))
    result = CliRunner().invoke(cli.app, ["tour", "routing", "-r", repo_id])
    assert result.exit_code == 0, result.output
    assert "left out because the code didn't support" in result.output


def test_cli_tour_says_when_no_note_could_be_verified(
    cli_state: tuple[Any, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    state, repo_id = cli_state
    monkeypatch.setattr(state, "llm_factory", lambda: FakeLLM(_TOUR_ALL_UNSUPPORTED))
    result = CliRunner().invoke(cli.app, ["tour", "routing", "-r", repo_id])
    assert result.exit_code == 0, result.output
    assert "No note could be verified against the code." in result.output


def test_cli_tour_shows_a_docstring_summary_without_notes(
    cli_state: tuple[Any, str], tmp_path: Path
) -> None:
    state, _ = cli_state
    repo_id = _index_repo(
        state,
        tmp_path,
        "documented",
        {
            "greet.py": (
                "def greet(name):\n"
                '    """Say hello to a person by name."""\n'
                '    return f"hello {name}"\n'
            )
        },
    )
    result = CliRunner().invoke(
        cli.app, ["tour", "greet a person by name", "-r", repo_id, "--no-llm"]
    )
    assert result.exit_code == 0, result.output
    assert "Say hello to a person by name." in result.output


def test_cli_tour_reports_no_code_and_bad_output(
    cli_state: tuple[Any, str], tmp_path: Path
) -> None:
    state, repo_id = cli_state
    runner = CliRunner()
    bad = runner.invoke(
        cli.app, ["tour", "routing", "-r", repo_id, "-o", str(tmp_path / "tour.txt")]
    )
    assert bad.exit_code == 2
    assert "Save tours as .tour" in bad.output

    docs_id = _index_repo(state, tmp_path, "docs-only", {"README.md": "# Notes\n\nJust prose.\n"})
    text = runner.invoke(cli.app, ["tour", "anything", "-r", docs_id])
    assert text.exit_code == 1
    assert "No code about that was found in this repository." in text.output

    as_json = runner.invoke(cli.app, ["tour", "anything", "-r", docs_id, "--json"])
    assert as_json.exit_code == 1
    payload = json.loads(as_json.stdout)
    assert payload["error"]["message"] == "No code about that was found in this repository."


def test_cli_issue_checks_its_input(
    cli_state: tuple[Any, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, repo_id = cli_state
    runner = CliRunner()
    bad = runner.invoke(
        cli.app, ["issue", _ISSUE, "-r", repo_id, "-o", str(tmp_path / "where.txt")]
    )
    assert bad.exit_code == 2
    assert "Save it as .md" in bad.output

    empty = runner.invoke(cli.app, ["issue", "   ", "-r", repo_id])
    assert empty.exit_code == 2
    assert "The issue is empty." in empty.output

    import glowfin.explore.issues as issues_module
    from glowfin.explore.issues import IssueFetchError

    def fail(_url: str) -> Any:
        raise IssueFetchError("GitHub said: not found")

    monkeypatch.setattr(issues_module, "fetch_issue", fail)
    failed = runner.invoke(cli.app, ["issue", "https://github.com/o/demo/issues/7", "-r", repo_id])
    assert failed.exit_code == 1
    assert "GitHub said: not found" in failed.output

    other_url = runner.invoke(cli.app, ["issue", "https://example.com/page", "-r", repo_id])
    assert other_url.exit_code == 2
    assert "Only GitHub issue and pull request links can be read" in other_url.output


def test_cli_issue_says_when_nothing_matches(cli_state: tuple[Any, str], tmp_path: Path) -> None:
    state, _ = cli_state
    docs_id = _index_repo(state, tmp_path, "docs-only", {"README.md": "# Notes\n\nJust prose.\n"})
    result = CliRunner().invoke(cli.app, ["issue", "The moon is made of cheese", "-r", docs_id])
    assert result.exit_code == 0, result.output
    assert "Nothing in docs-only matches this issue." in result.output


def test_cli_issue_lists_tests_and_related_test_files(
    cli_state: tuple[Any, str], tmp_path: Path
) -> None:
    state, _ = cli_state
    repo_id = _index_repo(
        state,
        tmp_path,
        "tested",
        {
            "router.py": (
                "def handle_route(path):\n"
                "    return resolve(path)\n\n"
                "def resolve(path):\n"
                '    return path.strip("/")\n'
            ),
            "test_router.py": (
                "from router import handle_route\n\n"
                "def test_handle_route():\n"
                '    assert handle_route("x") == "x"\n'
            ),
            "router_test.py": "def test_smoke():\n    assert True\n",
        },
    )
    result = CliRunner().invoke(
        cli.app, ["issue", "handle_route fails on an unknown path", "-r", repo_id]
    )
    assert result.exit_code == 0, result.output
    assert "Tests" in result.output
    assert "test_handle_route" in result.output and "calls handle_route" in result.output
    assert "router_test.py" in result.output and "tests the same file" in result.output
