"""JSON-schema checks on model output (`response_format`).

Every output is checked, also when the engine constrains decoding: a response cut off at
max_tokens is not valid JSON either way.
"""

from __future__ import annotations

import json
from typing import Any

from jsonschema import Draft202012Validator, SchemaError
from jsonschema.exceptions import best_match
from jsonschema.validators import validator_for
from referencing import Registry
from referencing.exceptions import Unresolvable


def requested_schema(response_format: dict[str, Any] | None) -> dict[str, Any] | None:
    """The schema of an OpenAI `response_format`, or None if it does not ask for one.
    Raises ValueError when it asks for one but the schema is missing or invalid."""
    if not response_format or response_format.get("type", "json_schema") != "json_schema":
        return None
    spec = response_format.get("json_schema")
    schema = spec.get("schema") if isinstance(spec, dict) else None
    if not isinstance(schema, dict):
        raise ValueError("response_format.json_schema.schema must be a JSON schema object")  # noqa: TRY004
    try:
        validator_for(schema, Draft202012Validator).check_schema(schema)
    except SchemaError as e:
        raise ValueError(f"invalid JSON schema: {e.message}") from None
    return schema


def schema_error(schema: dict[str, Any] | None, content: str) -> str | None:
    """Why `content` is not JSON matching `schema`, or None if it is (or there is no schema)."""
    if schema is None:
        return None
    try:
        value = json.loads(content)
    except json.JSONDecodeError as e:
        return f"output is not JSON: {e}"
    # An explicit empty registry: by default jsonschema fetches remote $refs over the network,
    # and the schema comes from the caller.
    validator = validator_for(schema, Draft202012Validator)(schema, registry=Registry())
    try:
        error = best_match(validator.iter_errors(value))
    except Unresolvable as e:
        return f"schema has an unresolvable $ref: {e}"
    return f"{error.json_path}: {error.message}"[:500] if error else None
