"""Bounded, source-bound deterministic checks; not a general math oracle."""

from .verifiers import verify, make_span, source_hash

__all__ = ["verify", "make_span", "source_hash"]
