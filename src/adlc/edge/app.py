"""API edge. Envoy/Kong handles TLS and coarse rate limits and calls this service as an
external authorizer: auth -> tenant resolution -> quota/budget check before work starts."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from adlc.common.config import get_settings
from adlc.edge.budget import BudgetCaps, BudgetGuard, InMemoryCounter

_settings = get_settings()  # stops start-up with a clear message if config is missing
app = FastAPI(title="ADLC API edge")
guard = BudgetGuard(InMemoryCounter())  # TODO: RedisCounter(settings.redis_url)


class StartRunBody(BaseModel):
    project_id: str
    goal: str


def _resolve_tenant(authorization: str) -> str:
    # TODO: IdentityService.resolve(token) via WorkOS/Auth0/Keycloak
    if not authorization.startswith("Bearer "):
        raise HTTPException(401, "missing bearer token")
    return "t_dev"


def _caps(tenant_id: str) -> BudgetCaps:
    # TODO: read Subscription.included_credits and budget_caps
    return BudgetCaps(tenant_pool=10_000, project_caps={})


@app.post("/v1/runs", status_code=202)
async def start_run(body: StartRunBody, authorization: str = Header("")):
    tenant_id = _resolve_tenant(authorization)
    period = datetime.now(UTC).strftime("%Y-%m")
    decision = guard.check_new_run(tenant_id, body.project_id, period, _caps(tenant_id))
    if not decision.allowed:
        raise HTTPException(402, decision.reason)
    # TODO: temporal client.start_workflow(ADLCRunWorkflow.run, RunInput(...,
    #   budget_credits_left=decision.credits_left))
    return {"status": "accepted", "budget_alert": decision.alert}


@app.get("/healthz")
def healthz():
    return {"ok": True}


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
