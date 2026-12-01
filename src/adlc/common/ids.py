import secrets


def new_id(prefix: str) -> str:
    """Prefixed opaque ids, e.g. step_8f2c1a..., t_acme is reserved for fixtures."""
    return f"{prefix}_{secrets.token_hex(8)}"
