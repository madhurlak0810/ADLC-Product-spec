"""Eval runners: whether a skill is good enough to publish.

`LiveEvalRunner` runs each golden case of a package through the skills engine against a live
endpoint, several times because model output varies, and records the pass rate. A case is a YAML
file in the package's `evals/golden/`:

    input:
      requirement: Finance users need ...      # one entry per input in skill.yaml
    expect:                                    # at least one of:
      schema_valid: true                       # every output matches its schema
      gates_pass: true                         # every gate in skill.yaml ran and passed
      min_acceptance_criteria: 3               # in output["spec"]
      must_mention: [approval, ["30 days", "30-day"]]  # a term, or a list of accepted spellings
      must_not_mention: [blockchain]
      max_tokens: 20000                        # input + output, over all calls and repairs

Mentions are case-insensitive substrings of the output's values (not of its JSON keys). A run in
which the engine gives up (its gates still fail after the repairs) fails whatever `expect` says.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from adlc.common.config import Settings
from adlc.common.events import EventSigner, InMemorySink, ModelCallUsage
from adlc.common.ids import new_id
from adlc.control.basekit.compiler import CompiledBaseKit, compile_basekit, load_basekit
from adlc.control.billing.rating import CreditFormula
from adlc.control.skill_registry.manifest import SkillPackage
from adlc.control.skill_registry.registry import PLATFORM, EvalStatus, SkillRegistryError
from adlc.execution.context_store.store import InMemoryContextStore
from adlc.execution.runners.base import GateResult
from adlc.execution.skills_engine.engine import (
    IN_ENGINE_GATES,
    SkillsEngine,
    StepFailedError,
    StepInput,
)
from adlc.model.adapters.base import OpenAICompatibleAdapter, ProviderAdapter, ProviderError
from adlc.model.autorouter.router import (
    Autorouter,
    NoRouteError,
    RouteRequest,
    StaticPassRates,
    TenantModelPolicy,
)
from adlc.model.gateway.registry import EndpointRegistry, RoutingDataError
from adlc.model.gateway.service import GatewayResult, ModelGateway
from adlc.model.tiers import ModelEndpoint

DEFAULT_SAMPLES = 3
DEFAULT_CONCURRENCY = 4
MAX_DROP_POINTS = 10  # a bigger fall in pass rate since the last nightly run fails the job

# The org profile evals run with. Its style, testing and security settings make every gate a
# skill can inherit known to the engine.
_EVAL_BASE_KIT = """
org: eval-org
language: {primary: typescript, secondary: [python]}
app_context: {domain: business software, users: [operators, finance]}
stack: {frontend: nextjs, backend: nestjs, database: postgres}
standards:
  style: [eslint, prettier]
  testing: {framework: vitest, min_coverage: 70}
  security: [owasp-asvs-l1]
"""


class EvalError(SkillRegistryError):
    """The evals could not be run, so they say nothing about the skill."""


class EvalSource(StrEnum):
    LOCAL = "local"
    PUBLISH = "publish"
    NIGHTLY = "nightly"


# --- golden cases ------------------------------------------------------------------------------

Term = str | int | float


class Expect(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelt check must not pass as no check

    schema_valid: Literal[True] | None = None
    gates_pass: Literal[True] | None = None
    min_acceptance_criteria: int | None = Field(None, ge=1)
    must_mention: list[Term | list[Term]] = []
    must_not_mention: list[Term] = []
    max_tokens: int | None = Field(None, ge=1)

    @model_validator(mode="after")
    def _checks_something(self) -> Expect:
        if not any(getattr(self, name) for name in type(self).model_fields):
            raise ValueError("expect has no checks")
        return self


class GoldenCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    input: dict[str, Any]
    expect: Expect

    def step_text(self) -> str:
        parts = {
            k: v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, indent=2)
            for k, v in self.input.items()
        }
        if len(parts) == 1:
            return next(iter(parts.values()))
        return "\n\n".join(f"## {name}\n\n{value}" for name, value in parts.items())


def load_cases(pkg: SkillPackage) -> list[GoldenCase]:
    """The package's golden cases, by file name. Raises EvalError if there are none, or if one
    is not valid."""
    m = pkg.manifest
    if not m.evals:
        raise EvalError(f"{m.ref}: skill.yaml has no `evals` directory")
    directory = (pkg.root / m.evals).resolve()
    if not directory.is_relative_to(pkg.root.resolve()):
        raise EvalError(f"{m.ref}: evals path {m.evals} escapes the package")
    files = sorted(p for p in directory.glob("*") if p.is_file() and not p.name.startswith("."))
    if not files:
        raise EvalError(f"{m.ref}: no golden cases in {m.evals}")
    return [_load_case(pkg, p) for p in files]


def _load_case(pkg: SkillPackage, path: Path) -> GoldenCase:
    where = f"{pkg.manifest.ref}: golden case {path.name}"
    if path.suffix != ".yaml":
        raise EvalError(f"{where}: not a .yaml file")
    try:
        data = yaml.safe_load(path.read_text())
        if not isinstance(data, dict):
            raise EvalError(f"{where}: not a mapping")
        case = GoldenCase.model_validate({**data, "name": path.stem})
    except (ValidationError, yaml.YAMLError) as e:
        raise EvalError(f"{where}: {e}") from e
    inputs = pkg.manifest.inputs
    if unknown := sorted(set(case.input) - set(inputs)):
        raise EvalError(f"{where}: skill.yaml has no input {', '.join(unknown)}")
    if missing := [n for n, s in inputs.items() if s.required and n not in case.input]:
        raise EvalError(f"{where}: missing required input {', '.join(missing)}")
    if not case.input:
        raise EvalError(f"{where}: no input")
    return case


def check(
    expect: Expect, pkg: SkillPackage, output: dict, gates: list[GateResult], tokens: int
) -> list[str]:
    """What is wrong with one finished run; empty if it meets every expectation."""
    if not isinstance(output, dict):  # possible when skill.yaml has no gates
        return ["the output is not a JSON object"]
    problems: list[str] = []
    if expect.schema_valid:
        result = IN_ENGINE_GATES["schema_valid"](output, pkg)
        if not result.passed:
            problems.append(f"schema_valid: {result.output}")
    if expect.gates_pass:
        # The engine passes over gates that need a sandbox when it has none, as here.
        passed = {g.gate for g in gates if g.passed}
        if not_passed := [g for g in pkg.manifest.gates if g not in passed]:
            problems.append(f"gates_pass: did not run or pass: {', '.join(not_passed)}")
    if expect.min_acceptance_criteria:
        spec = output.get("spec")
        criteria = spec.get("acceptance_criteria") if isinstance(spec, dict) else None
        n = len(criteria) if isinstance(criteria, list) else 0
        if n < expect.min_acceptance_criteria:
            problems.append(f"{n} acceptance criteria, expected {expect.min_acceptance_criteria}")
    said = "\n".join(_values(output)).lower()
    for term in expect.must_mention:
        spellings = term if isinstance(term, list) else [term]
        if not any(str(s).lower() in said for s in spellings):
            problems.append(f"does not mention {' or '.join(repr(str(s)) for s in spellings)}")
    for unwanted in expect.must_not_mention:
        if str(unwanted).lower() in said:
            problems.append(f"mentions {str(unwanted)!r}")
    if expect.max_tokens and tokens > expect.max_tokens:
        problems.append(f"used {tokens} tokens, limit {expect.max_tokens}")
    return problems


def _values(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        for v in value:
            yield from _values(v)
    elif value is not None:
        yield str(value)


# --- results -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Sample:
    problems: list[str]
    tokens_in: int  # includes tokens_cached
    tokens_cached: int
    tokens_out: int
    credits: float
    latency_ms: float


@dataclass(frozen=True)
class CaseResult:
    """One golden case. Tokens and credits are totals over its samples; latency is the mean."""

    name: str
    samples: int
    passed: int
    tokens_in: int
    tokens_cached: int
    tokens_out: int
    credits: float
    latency_ms: float
    failures: list[str] = field(default_factory=list)  # what went wrong, without repeats

    @property
    def pass_rate(self) -> float:
        return self.passed / self.samples

    @classmethod
    def of(cls, name: str, samples: list[_Sample]) -> CaseResult:
        return cls(
            name=name,
            samples=len(samples),
            passed=sum(not s.problems for s in samples),
            tokens_in=sum(s.tokens_in for s in samples),
            tokens_cached=sum(s.tokens_cached for s in samples),
            tokens_out=sum(s.tokens_out for s in samples),
            credits=round(sum(s.credits for s in samples), 6),
            latency_ms=sum(s.latency_ms for s in samples) / len(samples),
            failures=list(dict.fromkeys(p for s in samples for p in s.problems)),
        )


@dataclass(frozen=True)
class EvalReport:
    skill: str
    semver: str
    model: str  # ModelEndpoint.id
    threshold: float
    cases: list[CaseResult]

    @property
    def ref(self) -> str:
        return f"{self.skill}@{self.semver}"

    @property
    def pass_rate(self) -> float:
        """Over every sample of every case."""
        return sum(c.passed for c in self.cases) / sum(c.samples for c in self.cases)

    @property
    def status(self) -> EvalStatus:
        return EvalStatus.PASSED if self.pass_rate >= self.threshold else EvalStatus.FAILED


def dropped_too_far(previous: float, current: float) -> bool:
    # Rounded: 0.8 - 0.7 is slightly more than 0.1 in floating point.
    return round((previous - current) * 100, 6) > MAX_DROP_POINTS


class EvalStore:
    """Eval results in Postgres (skill_eval_run, skill_eval_case)."""

    def __init__(self, sessions: async_sessionmaker[AsyncSession], owner: str = PLATFORM):
        self._sessions = sessions
        self._owner = owner

    async def save(self, report: EvalReport, source: EvalSource) -> None:
        run_id = new_id("eval")
        async with self._sessions() as s, s.begin():
            await s.execute(
                text(
                    "INSERT INTO skill_eval_run"
                    " (id, owner, skill, semver, model, source, threshold, pass_rate)"
                    " VALUES (:id, :owner, :skill, :semver, :model, :source, :threshold, :rate)"
                ),
                {
                    "id": run_id,
                    "owner": self._owner,
                    "skill": report.skill,
                    "semver": report.semver,
                    "model": report.model,
                    "source": source,
                    "threshold": report.threshold,
                    "rate": report.pass_rate,
                },
            )
            await s.execute(
                text(
                    "INSERT INTO skill_eval_case"
                    " (run_id, name, samples, passed, tokens_in, tokens_cached, tokens_out,"
                    "  credits, latency_ms, failures)"
                    " VALUES (:run_id, :name, :samples, :passed, :tokens_in, :tokens_cached,"
                    "         :tokens_out, :credits, :latency_ms, :failures)"
                ),
                [{"run_id": run_id, **vars(c)} for c in report.cases],
            )

    async def last_nightly_pass_rate(self, skill: str) -> float | None:
        """Whatever version and model it ran: a drop caused by changing either one counts."""
        async with self._sessions() as s:
            return (
                await s.execute(
                    text(
                        "SELECT pass_rate FROM skill_eval_run"
                        " WHERE owner = :owner AND skill = :skill AND source = :source"
                        " ORDER BY created_at DESC LIMIT 1"
                    ),
                    {"owner": self._owner, "skill": skill, "source": EvalSource.NIGHTLY},
                )
            ).scalar_one_or_none()


# --- runners -----------------------------------------------------------------------------------


class GoldenCasesPresent:
    """Dev stand-in for LiveEvalRunner: passes if the package ships golden cases.

    Publishing to the local stack (`make seed`) must work without a model, so this checks only
    that the evals the manifest points at exist. Never use it outside dev: it would record evals
    as passed that nobody ran.
    """

    def run(self, pkg: SkillPackage) -> EvalStatus:
        evals = pkg.manifest.evals
        cases = list((pkg.root / evals).glob("*.yaml")) if evals else []
        return EvalStatus.PASSED if cases else EvalStatus.FAILED


class _RecordingGateway(ModelGateway):
    """Remembers the last output, which the engine does not return when it gives up."""

    last_output: str | None = None

    async def call(self, *args: Any, **kwargs: Any) -> GatewayResult:
        result = await super().call(*args, **kwargs)
        self.last_output = result.response.content
        return result


class LiveEvalRunner:
    """Runs a package's golden cases on one hosted endpoint and saves the results.

    The endpoint is `model`, or else the one the autorouter picks for the skill's tier. Repairs
    count as part of a run, as in production, but escalation does not: the result has to say how
    good the skill is on that model. The usage is measured here and never billed.
    """

    def __init__(
        self,
        endpoints: Callable[[], Awaitable[list[ModelEndpoint]]],
        adapter: ProviderAdapter,
        store: EvalStore,
        *,
        source: EvalSource,
        region: str = "us",
        model: str | None = None,
        samples: int = DEFAULT_SAMPLES,
        concurrency: int = DEFAULT_CONCURRENCY,
        on_report: Callable[[EvalReport], None] | None = None,
    ):
        if samples < 1:
            raise ValueError("samples must be at least 1")
        self._endpoints = endpoints
        self._adapter = adapter
        self._store = store
        self._source = source
        self._policy = TenantModelPolicy(["hosted:*"], region, float("inf"))
        self._model = model
        self._samples = samples
        self._concurrency = concurrency
        self._on_report = on_report

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        sessions: async_sessionmaker[AsyncSession],
        *,
        owner: str = PLATFORM,
        **kwargs: Any,
    ) -> LiveEvalRunner:
        """`sessions` must come from an engine without a pool (NullPool), because `run` uses an
        event loop of its own."""
        registry = EndpointRegistry(settings, sessions)
        return cls(
            lambda: registry.for_tenant(owner),
            OpenAICompatibleAdapter(api_key=settings.self_hosted_api_key),
            EvalStore(sessions, owner),
            region=settings.region,
            **kwargs,
        )

    def run(self, pkg: SkillPackage) -> EvalStatus:
        """EvalRunner, for SkillRegistry.publish. Call it from a thread without an event loop."""
        return asyncio.run(self.measure(pkg)).status

    async def measure(self, pkg: SkillPackage) -> EvalReport:
        """Run every case and save the results. Raises EvalError, and saves nothing, if the
        evals could not be run (e.g. the endpoint is down)."""
        cases = load_cases(pkg)
        endpoint = await self._choose_endpoint(pkg)
        basekit = _eval_base_kit()  # also loads the tokenizer, before anything is timed
        # The engine starts at the skill's tier; make that the tier of the endpoint under test.
        m = pkg.manifest
        tier = m.model.model_copy(update={"min_tier": endpoint.tier.label()})
        pinned = replace(pkg, manifest=m.model_copy(update={"model": tier}))

        slots = asyncio.Semaphore(self._concurrency)

        async def sample(case: GoldenCase) -> _Sample:
            async with slots:
                return await self._sample(pinned, basekit, case, endpoint)

        try:
            async with asyncio.TaskGroup() as tasks:
                runs = {
                    c.name: [tasks.create_task(sample(c)) for _ in range(self._samples)]
                    for c in cases
                }
        except ExceptionGroup as group:
            raise group.exceptions[0] from None
        report = EvalReport(
            skill=m.name,
            semver=m.version,
            model=endpoint.id,
            threshold=m.eval_pass_rate,
            cases=[CaseResult.of(n, [t.result() for t in ts]) for n, ts in runs.items()],
        )
        await self._store.save(report, self._source)
        if self._on_report:
            self._on_report(report)
        return report

    async def _choose_endpoint(self, pkg: SkillPackage) -> ModelEndpoint:
        m = pkg.manifest
        try:
            endpoints = [e for e in await self._endpoints() if e.provider == "hosted"]
        except RoutingDataError as e:
            raise EvalError(f"{m.ref}: {e}") from e
        if self._model:
            for endpoint in endpoints:
                if endpoint.id == self._model:
                    return endpoint
            known = ", ".join(sorted(endpoint.id for endpoint in endpoints)) or "none"
            raise EvalError(f"no hosted endpoint {self._model} (there are: {known})")
        request = RouteRequest(
            PLATFORM,
            m.ref,
            m.model.tier,
            m.context.budget_tokens,
            m.model.max_output_tokens,
        )
        try:
            return Autorouter(StaticPassRates()).route(request, self._policy, endpoints).endpoint
        except NoRouteError as e:
            raise EvalError(f"{m.ref}: no endpoint to run evals on: {e}") from e

    async def _sample(
        self,
        pkg: SkillPackage,
        basekit: CompiledBaseKit,
        case: GoldenCase,
        endpoint: ModelEndpoint,
    ) -> _Sample:
        # A sink of its own, so its events are exactly this sample's usage.
        sink, signer = InMemorySink(), EventSigner.from_hex("")
        gateway = _RecordingGateway(
            Autorouter(StaticPassRates()), {endpoint.provider: self._adapter}, sink, signer
        )
        engine = SkillsEngine(gateway, InMemoryContextStore(), sink, signer)
        step = StepInput(PLATFORM, "skill-evals", new_id("step"), case.step_text())
        where = f"{pkg.manifest.ref} on {endpoint.id}, case {case.name}"

        started = time.perf_counter()
        result, crash = None, ""
        try:
            result = await engine.run_step(pkg, basekit, step, self._policy, [endpoint])
        except ProviderError as e:
            raise EvalError(f"{where}: {e}") from e
        except (NoRouteError, StepFailedError) as e:
            # Without an output it never got as far as the gates. With one, it used up its
            # repairs and there is nowhere to escalate to.
            if gateway.last_output is None or gateway.router.breaker.is_open(endpoint.id):
                raise EvalError(f"{where}: {e}") from e
        except (AttributeError, KeyError, TypeError) as e:
            # The gates assume the output's shape; a wrong one fails the step in production too.
            if gateway.last_output is None:
                raise
            crash = f"the engine crashed on the output: {type(e).__name__}: {e}"
        latency_ms = (time.perf_counter() - started) * 1000

        calls = [event for event in sink.events if isinstance(event, ModelCallUsage)]
        tokens_in = sum(c.tokens.in_ for c in calls)
        tokens_out = sum(c.tokens.out for c in calls)
        if result:
            tokens = tokens_in + tokens_out
            problems = check(case.expect, pkg, result.output, result.gate_results, tokens)
        else:
            problems = [crash or _why_step_failed(pkg, gateway.last_output or "")]
        formula = CreditFormula.current()
        return _Sample(
            problems=problems,
            tokens_in=tokens_in,
            tokens_cached=sum(c.tokens.cached for c in calls),
            tokens_out=tokens_out,
            credits=sum(formula.rate_model_call(c) for c in calls),
            latency_ms=latency_ms,
        )


@lru_cache(maxsize=1)
def _eval_base_kit() -> CompiledBaseKit:
    return compile_basekit(load_basekit(_EVAL_BASE_KIT))


def _why_step_failed(pkg: SkillPackage, content: str) -> str:
    prefix = "still failing after repairs"
    try:
        output = json.loads(content)
    except json.JSONDecodeError as e:
        return f"{prefix}: not JSON: {e}"
    results = [IN_ENGINE_GATES[g](output, pkg) for g in pkg.manifest.gates if g in IN_ENGINE_GATES]
    failed = [f"{r.gate}: {r.output[:300]}" for r in results if not r.passed]
    # Otherwise it is a gate that neither the engine nor the Base Kit has.
    return f"{prefix}: {'; '.join(failed) or 'unknown gate in skill.yaml'}"
