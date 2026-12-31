"""The skill eval runner: golden-case checks, pass rates, saved results, the CLI and the publish
gate. The model is a stub; the CLI tests reach it over HTTP, as they would a real engine."""

from __future__ import annotations

import asyncio
import json
import shutil
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import psycopg
import pytest
import yaml
from conftest import PgUrls

from adlc.common.config import load_settings
from adlc.common.ids import new_id
from adlc.common.object_store import S3Store
from adlc.control.skill_registry import cli
from adlc.control.skill_registry.evals import (
    EvalError,
    EvalReport,
    EvalSource,
    Expect,
    LiveEvalRunner,
    check,
    dropped_too_far,
    load_cases,
)
from adlc.control.skill_registry.manifest import SkillPackage
from adlc.control.skill_registry.registry import EvalStatus
from adlc.execution.runners.base import GateResult
from adlc.model.adapters.base import FakeAdapter
from adlc.model.tiers import ModelEndpoint

MakePackage = Callable[..., SkillPackage]


def spec(criteria: int = 3, then: str = "status is pending_approval") -> dict[str, Any]:
    return {
        "spec": {
            "title": "Invoice approval",
            "summary": "Invoices over $10,000 need approval",
            "components": ["invoices"],
            "acceptance_criteria": [
                {"id": f"AC-{i}", "given": "an invoice", "when": "submitted", "then": then}
                for i in range(1, criteria + 1)
            ],
        }
    }


GOOD, SHORT = json.dumps(spec()), json.dumps(spec(criteria=1))
VAGUE = json.dumps(spec(then="it works correctly"))


@pytest.fixture
def name() -> str:
    return new_id("skill").replace("_", "-")


@pytest.fixture
def make(root: Path, tmp_path: Path, name: str) -> MakePackage:
    """adlc-spec under a name of its own, with other manifest values or golden cases."""

    def make(cases: dict[str, Any] | None = None, **manifest: Any) -> SkillPackage:
        dest = tmp_path / new_id("pkg")
        shutil.copytree(root / "skills/adlc-spec", dest)
        data = yaml.safe_load((dest / "skill.yaml").read_text()) | {"name": name, **manifest}
        (dest / "skill.yaml").write_text(yaml.safe_dump(data))
        if cases is not None:
            shutil.rmtree(dest / "evals/golden")
            (dest / "evals/golden").mkdir()
            for file, case in cases.items():
                (dest / "evals/golden" / file).write_text(yaml.safe_dump(case))
        return SkillPackage.load(dest)

    return make


# --- golden cases ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expect, problem",
    [
        ({"schema_valid": True}, None),
        ({"min_acceptance_criteria": 3}, None),
        ({"min_acceptance_criteria": 4}, "3 acceptance criteria, expected 4"),
        ({"must_mention": ["APPROVAL", "10,000", ["nope", "invoices"]]}, None),
        ({"must_mention": ["refund"]}, "does not mention 'refund'"),
        ({"must_mention": [["30 days", "30-day"]]}, "does not mention '30 days' or '30-day'"),
        ({"must_mention": ["acceptance_criteria"]}, "does not mention"),  # a key, not a value
        ({"must_not_mention": ["blockchain"]}, None),
        ({"must_not_mention": ["Invoice"]}, "mentions 'Invoice'"),
        ({"max_tokens": 100}, None),
        ({"max_tokens": 99}, "used 100 tokens, limit 99"),
        ({"gates_pass": True}, "criteria_testable"),  # below, only schema_valid ran
    ],
)
def test_checks(make: MakePackage, expect: dict[str, Any], problem: str | None) -> None:
    gates = [GateResult("schema_valid", True, "")]
    problems = check(Expect(**expect), make(), spec(), gates, tokens=100)
    assert len(problems) == (problem is not None)
    if problem:
        assert problem in problems[0]


def test_schema_and_gate_checks(make: MakePackage) -> None:
    pkg = make()
    assert "schema_valid" in check(Expect(schema_valid=True), pkg, {"spec": {}}, [], 0)[0]
    passed = [GateResult(g, True, "") for g in pkg.manifest.gates]
    assert check(Expect(gates_pass=True), pkg, spec(), passed, 0) == []


INPUT = {"requirement": "Approve invoices"}


@pytest.mark.parametrize(
    "file, case, message",
    [
        ("a.yaml", {"input": INPUT, "expect": {"must_mentoin": ["x"]}}, "must_mentoin"),
        ("a.yaml", {"input": INPUT, "expect": {}}, "no checks"),
        ("a.yaml", {"input": INPUT, "expect": {"schema_valid": False}}, "schema_valid"),
        ("a.yaml", {"input": {}, "expect": {"schema_valid": True}}, "missing required input"),
        ("a.yaml", {"input": INPUT | {"x": 1}, "expect": {"schema_valid": True}}, "no input x"),
        ("a.yaml", ["not a mapping"], "not a mapping"),
        ("a.yml", {"input": INPUT, "expect": {"schema_valid": True}}, "not a .yaml file"),
    ],
)
def test_invalid_case_is_refused(make: MakePackage, file: str, case: Any, message: str) -> None:
    with pytest.raises(EvalError, match=message):
        load_cases(make({file: case}))


def test_missing_cases_are_refused(make: MakePackage) -> None:
    for pkg in (make({}), make(evals=None), make(evals="../..")):
        with pytest.raises(EvalError):
            load_cases(pkg)


def test_drop_is_measured_in_points() -> None:
    assert not dropped_too_far(0.8, 0.7)  # exactly 10, though 0.8 - 0.7 > 0.1 in floats
    assert dropped_too_far(0.8, 0.69)
    assert not dropped_too_far(0.5, 1.0)


# --- runner ----------------------------------------------------------------------------------


class MemoryStore:
    def __init__(self) -> None:
        self.saved: list[tuple[EvalReport, EvalSource]] = []

    async def save(self, report: EvalReport, source: EvalSource) -> None:
        self.saved.append((report, source))


@pytest.fixture
def store() -> MemoryStore:
    return MemoryStore()


@pytest.fixture
def runner(store: MemoryStore, hosted_endpoints: list[ModelEndpoint]) -> Callable[..., Any]:
    def runner(*responses: str, fail: str = "", **kwargs: Any) -> tuple[LiveEvalRunner, Any]:
        async def endpoints() -> list[ModelEndpoint]:
            return hosted_endpoints

        adapter = FakeAdapter(list(responses), {fail})
        # One at a time, so the responses go to the samples in order.
        options = {"source": EvalSource.LOCAL, "concurrency": 1, **kwargs}
        return LiveEvalRunner(endpoints, adapter, store, **options), adapter  # type: ignore[arg-type]

    return runner


def test_pass_rate_over_samples(
    make: MakePackage, runner: Callable[..., Any], store: MemoryStore
) -> None:
    live, adapter = runner(GOOD, SHORT, GOOD)
    assert live.run(make()) is EvalStatus.FAILED  # 67% is under the default 90%
    [(report, _)] = store.saved
    [case] = report.cases
    assert (case.name, case.passed, case.samples) == ("001-invoice-approval", 2, 3)
    assert case.failures == ["1 acceptance criteria, expected 3"]
    assert case.tokens_in > 0 and case.tokens_out > 0 and case.credits > 0 and case.latency_ms > 0
    assert report.model == "hosted/coder-medium"
    assert len(adapter.calls) == 3


def test_threshold_comes_from_the_manifest(make: MakePackage, runner: Callable[..., Any]) -> None:
    live, _ = runner(GOOD, SHORT, GOOD)
    assert live.run(make(eval_pass_rate=0.6)) is EvalStatus.PASSED
    with pytest.raises(ValueError):
        make(eval_pass_rate=90)


def test_repairs_count_but_escalation_does_not(
    make: MakePackage, runner: Callable[..., Any], store: MemoryStore
) -> None:
    # The first sample is repaired; the second still fails after two repairs.
    live, adapter = runner(VAGUE, GOOD, VAGUE, VAGUE, VAGUE, GOOD, samples=2)
    live.run(make())
    [case] = store.saved[0][0].cases
    assert (case.passed, case.samples) == (1, 2)
    assert "still failing after repairs: criteria_testable: untestable" in case.failures[0]
    assert len(adapter.calls) == 5
    assert {endpoint for endpoint, _ in adapter.calls} == {"hosted/coder-medium"}


@pytest.mark.parametrize("output", ["not json", "[]", '{"spec": "text"}'])
def test_malformed_output_is_a_failed_sample(
    make: MakePackage, runner: Callable[..., Any], store: MemoryStore, output: str
) -> None:
    live, _ = runner(output)
    assert live.run(make()) is EvalStatus.FAILED
    assert store.saved[0][0].pass_rate == 0


def test_chosen_model(make: MakePackage, runner: Callable[..., Any], store: MemoryStore) -> None:
    for model in ("hosted/small", "hosted/coder-large"):  # below and above the skill's tier
        live, adapter = runner(VAGUE, model=model, samples=1)
        live.run(make())
        assert [endpoint for endpoint, _ in adapter.calls] == [model] * 3
        assert store.saved[-1][0].model == model
    with pytest.raises(EvalError, match="no hosted endpoint hosted/nope"):
        runner(GOOD, model="hosted/nope")[0].run(make())


def test_failing_endpoint_is_not_a_failing_skill(
    make: MakePackage, runner: Callable[..., Any], store: MemoryStore
) -> None:
    live, _ = runner(GOOD, fail="hosted/coder-medium")
    with pytest.raises(EvalError, match="provider error"):
        live.run(make())
    assert store.saved == []


# --- CLI, on Postgres and an HTTP endpoint ---------------------------------------------------


class Engine:
    """A chat-completions server whose replies the test sets."""

    def __init__(self) -> None:
        self.reply = GOOD
        self.replies: list[str] = []  # used first, one per call
        self.status = 200
        self.lock = threading.Lock()
        engine = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                with engine.lock:
                    content = engine.replies.pop(0) if engine.replies else engine.reply
                body = json.dumps(
                    {
                        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": 1000,
                            "completion_tokens": 200,
                            "prompt_tokens_details": {"cached_tokens": 600},
                        },
                    }
                ).encode()
                self.send_response(engine.status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"


@pytest.fixture
def engine() -> Iterator[Engine]:
    engine = Engine()
    thread = threading.Thread(target=engine.server.serve_forever, kwargs={"poll_interval": 0.02})
    thread.start()
    yield engine
    engine.server.shutdown()
    thread.join()
    engine.server.server_close()


@pytest.fixture
def cli_env(pg: PgUrls, engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = {"database_url": pg.app, "self_hosted_base_url": engine.url}
    monkeypatch.setattr(cli, "get_settings", lambda: load_settings(_env_file=None, **settings))


def rows(pg: PgUrls, name: str) -> list[tuple[Any, ...]]:
    with psycopg.connect(pg.app) as conn:
        return conn.execute(
            "SELECT r.source, r.semver, r.model, r.pass_rate, c.name, c.samples, c.passed,"
            " c.tokens_in, c.tokens_cached, c.tokens_out, c.credits::float, c.failures"
            " FROM skill_eval_run r JOIN skill_eval_case c ON c.run_id = r.id"
            " WHERE r.skill = %s ORDER BY r.created_at",
            (name,),
        ).fetchall()


@pytest.mark.db
def test_cli_eval_prints_a_table_and_saves(
    cli_env: None,
    pg: PgUrls,
    make: MakePackage,
    name: str,
    engine: Engine,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = str(make().root)
    assert cli.main(["eval", path]) == 0
    header, case, headline = capsys.readouterr().out.splitlines()
    assert header.split() == [
        "CASE",
        "PASSED",
        "RATE",
        "TOKENS",
        "IN",
        "TOKENS",
        "OUT",
        "CREDITS",
        "LATENCY",
    ]
    # (400 uncached + 600 * 0.1 + 200 * 4) / 1000 credits per sample
    assert case.split()[:6] == ["001-invoice-approval", "3/3", "100%", "1000", "200", "1.260"]
    assert headline == (f"{name}@1.3.0 on hosted/coder-medium: 100.0% passed (needs 90.0%): passed")

    engine.replies = [SHORT]
    assert cli.main(["eval", path]) == 1
    assert "1 acceptance criteria, expected 3" in capsys.readouterr().out
    good, bad = rows(pg, name)
    assert good == ("local", "1.3.0", "hosted/coder-medium", 1.0, "001-invoice-approval",
                    3, 3, 3000, 1800, 600, 3.78, [])  # fmt: skip
    assert bad[5:7] == (3, 2) and bad[-1] == ["1 acceptance criteria, expected 3"]


@pytest.mark.db
def test_nightly_fails_on_a_drop(
    cli_env: None,
    pg: PgUrls,
    make: MakePackage,
    name: str,
    engine: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path, summary = str(make().root), tmp_path / "summary.md"
    nightly = ["eval", "--nightly", "--samples", "10", "--markdown", str(summary), path]

    assert cli.main(nightly) == 0
    assert "no earlier nightly run" in capsys.readouterr().out
    engine.replies = [SHORT]  # 100% -> 90%: exactly 10 points
    assert cli.main(nightly) == 0
    engine.reply = SHORT  # a local run is not a baseline
    assert cli.main(["eval", path]) == 1
    engine.reply, engine.replies = GOOD, [SHORT] * 3  # 90% -> 70%
    assert cli.main(nightly) == 1
    engine.replies = [SHORT] * 3  # still 70%: under the threshold, but no drop
    assert cli.main(nightly) == 0

    text = summary.read_text()
    assert "last nightly run: 90.0%, now 70.0%; FAILED: dropped by more than 10 points" in text
    assert "| 001-invoice-approval | 7/10 | 70% |" in text
    assert [r[0] for r in rows(pg, name)] == ["nightly", "nightly", "local", "nightly", "nightly"]


@pytest.mark.db
def test_one_broken_skill_does_not_hide_the_others(
    cli_env: None,
    pg: PgUrls,
    make: MakePackage,
    name: str,
    engine: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    summary = tmp_path / "summary.md"
    broken, fine = str(make({}).root), str(make().root)
    assert cli.main(["eval", "--nightly", "--markdown", str(summary), broken, fine]) == 1
    assert "no golden cases" in capsys.readouterr().err
    assert "evals did not run" in summary.read_text() and "3/3" in summary.read_text()
    engine.status = 401
    assert cli.main(["eval", "--nightly", fine]) == 1
    assert "401" in capsys.readouterr().err
    assert len(rows(pg, name)) == 1


@pytest.mark.db
@pytest.mark.s3
def test_publishing_outside_dev_needs_the_pass_rate(
    pg: PgUrls,
    s3: S3Store,
    make: MakePackage,
    name: str,
    engine: Engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = load_settings(
        _env_file=None,
        env="staging",
        database_url=pg.app,
        vault_addr="http://unused",
        vault_token="unused",
        object_store_url=s3.endpoint,
        object_store_access_key=s3.access_key,
        object_store_secret_key=s3.secret_key,
        skill_cache_dir=str(tmp_path / "cache"),
        self_hosted_base_url=engine.url,
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    path = str(make().root)
    engine.replies = [SHORT]
    assert cli.main(["publish", path]) == 1
    captured = capsys.readouterr()
    assert "66.7% passed (needs 90.0%): failed" in captured.out
    assert "refusing to publish" in captured.err
    assert cli.main(["publish", path]) == 0
    assert f"published {name}@1.3.0" in capsys.readouterr().out
    assert [r[0] for r in rows(pg, name)] == ["publish", "publish"]


def test_platform_skills_have_valid_cases(root: Path) -> None:
    for skill in (root / "skills").iterdir():
        assert load_cases(SkillPackage.load(skill))


def test_measure_works_inside_a_running_loop(make: MakePackage, runner: Callable[..., Any]) -> None:
    live, _ = runner(GOOD)
    assert asyncio.run(live.measure(make())).pass_rate == 1
