"""A deterministic, verifiable reward for the chosen response format."""

import re

FORMAT_DESCRIPTION = (
    "After trimming outer whitespace: start with 'Sure, ', use one line, "
    "and include at least three alphabetic words."
)


def format_checks(response: str) -> dict[str, bool]:
    text = response.strip()
    return {
        "prefix": text.startswith("Sure, "),
        "single_line": bool(text) and "\n" not in text and "\r" not in text,
        "has_content": len(re.findall(r"\b[A-Za-z]+\b", text)) >= 3,
    }


def format_reward(response: str) -> float:
    checks = format_checks(response)
    # Partial credit for the first prefix word makes early exploration useful.
    prefix_reward = 0.6 if checks["prefix"] else 0.3 if response.strip().startswith("Sure") else 0.0
    return prefix_reward + 0.2 * checks["single_line"] + 0.2 * checks["has_content"]


def format_passes(response: str) -> bool:
    return all(format_checks(response).values())
