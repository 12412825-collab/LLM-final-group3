"""Remove mathematically dispensable lines from an independently verified numeric trace."""
from collections.abc import Callable


def compact_work(text: str, verify: Callable[[str], bool]) -> str:
    """Keep the final boxed declaration and revalidate the entire proof after each deletion."""
    if not verify(text):
        raise ValueError("The original trace must pass the source-bound verifier")
    lines = text.splitlines()
    for index in range(len(lines) - 1, -1, -1):
        if r"\boxed" in lines[index]:
            continue
        remaining = lines[:index] + lines[index + 1:]
        if verify("\n".join(remaining)):
            lines = remaining
    result = "\n".join(lines)
    if not verify(result):
        raise ValueError("The reduced trace failed final verification")
    return result
