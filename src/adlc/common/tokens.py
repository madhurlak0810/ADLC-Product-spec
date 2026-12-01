"""Token counting.

TODO(P0-02): replace the heuristic with the tokenizer of the chosen base coding model.
Budgets are enforced with this function, so it must be the same everywhere.
"""


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    if count_tokens(text) <= max_tokens:
        return text
    return text[: max(0, max_tokens * 4 - 16)] + "\n…[truncated]"
