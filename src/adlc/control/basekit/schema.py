"""Base Kit: one YAML per org or project. Admins edit it via a form; YAML is the stored form."""

from __future__ import annotations

from pydantic import BaseModel


class Language(BaseModel):
    primary: str
    secondary: list[str] = []


class AppContext(BaseModel):
    domain: str
    users: list[str] = []
    glossary: str | None = None  # kb:// reference, resolved by the context store


class Stack(BaseModel):
    frontend: str | None = None
    backend: str | None = None
    database: str | None = None
    cloud: str | None = None
    ci: str | None = None


class Testing(BaseModel):
    framework: str
    min_coverage: int = 0


class Standards(BaseModel):
    style: list[str] = []
    testing: Testing | None = None
    security: list[str] = []
    conventions: str | None = None


class Policies(BaseModel):
    allowed_models: list[str] = ["hosted:*"]
    data_residency: str = "us"


class BaseKit(BaseModel):
    org: str
    language: Language
    app_context: AppContext
    stack: Stack = Stack()
    standards: Standards = Standards()
    policies: Policies = Policies()
