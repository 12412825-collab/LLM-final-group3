"""Load the versioned, data-free configuration for the Base benchmark."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re

from .evaluation import UNANSWERABLE_REFERENCE


MODEL_NAME = "Qwen3-0.6B-Base"
MAX_NEW_TOKENS = 9012
MATCHING_RULE = "rational_or_text_exact"
UNANSWERABLE_MATCHING_RULE = "explicit_unanswerable_v1"


@dataclass(frozen=True)
class AssetConfig:
    model_dir_env: str
    chat_template_env: str
    validation_jsonl_env: str

    def model_dir(self):
        return _path_from_env(self.model_dir_env)

    def chat_template(self):
        return _path_from_env(self.chat_template_env)

    def validation(self):
        return _path_from_env(self.validation_jsonl_env)


@dataclass(frozen=True)
class DecodingConfig:
    do_sample: bool
    num_beams: int
    num_return_sequences: int
    max_new_tokens: int
    seed: int


@dataclass(frozen=True)
class BenchmarkConfig:
    experiment_id: str
    model_name: str
    expected_validation_rows: int
    assets: AssetConfig
    decoding: DecodingConfig


def _path_from_env(name):
    value = os.environ.get(name)
    if value is None or not value.strip():
        raise ValueError(f"set {name} to the authorized local asset path")
    return Path(value)


def _strict_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate configuration key")
    return result


def _fields(value, expected, section):
    if not isinstance(value, dict) or value.keys() != set(expected):
        fields = ", ".join(sorted(expected))
        raise ValueError(f"configuration {section} must contain exactly: {fields}")


def _integer(value, lower, upper, field):
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"configuration {field} must be an integer from {lower} through {upper}")


def load_config(path):
    """Parse version 2 config without probing the filesystem for course assets."""
    try:
        with Path(path).open(encoding="utf-8-sig") as stream:
            data = json.load(stream, object_pairs_hook=_strict_object)
    except (OSError, ValueError, RecursionError):
        raise ValueError("benchmark configuration could not be read as a JSON object") from None
    _fields(data, {"schema_version", "experiment_id", "model_name", "expected_validation_rows",
                   "assets", "decoding", "scoring"}, "root")
    _integer(data["schema_version"], 2, 2, "schema_version")
    if not isinstance(data["experiment_id"], str) or re.fullmatch(r"E[0-9]{3}", data["experiment_id"]) is None:
        raise ValueError("configuration experiment_id must be E followed by three digits")
    if data["model_name"] != MODEL_NAME:
        raise ValueError(f"configuration model_name must be {MODEL_NAME}")
    _integer(data["expected_validation_rows"], 1000, 1000, "expected_validation_rows")

    assets = data["assets"]
    _fields(assets, AssetConfig.__dataclass_fields__, "assets")
    if any(
        not isinstance(value, str) or re.fullmatch(r"STA324_[A-Z0-9_]+", value) is None
        for value in assets.values()
    ) or len(set(assets.values())) != len(assets):
        raise ValueError("configuration assets must name distinct STA324_ environment variables")

    decoding = data["decoding"]
    _fields(decoding, DecodingConfig.__dataclass_fields__, "decoding")
    if decoding["do_sample"] is not False:
        raise ValueError("configuration decoding.do_sample must be false for greedy decoding")
    _integer(decoding["num_beams"], 1, 1, "decoding.num_beams")
    _integer(decoding["num_return_sequences"], 1, 1, "decoding.num_return_sequences")
    _integer(decoding["max_new_tokens"], 1, MAX_NEW_TOKENS, "decoding.max_new_tokens")
    _integer(decoding["seed"], 0, 2**32 - 1, "decoding.seed")

    if data["scoring"] != {
        "answer_matching": MATCHING_RULE,
        "unanswerable_reference": UNANSWERABLE_REFERENCE,
        "unanswerable_matching": UNANSWERABLE_MATCHING_RULE,
    }:
        raise ValueError("configuration scoring must specify rational_or_text_exact and explicit_unanswerable_v1 for None")
    return BenchmarkConfig(data["experiment_id"], data["model_name"], data["expected_validation_rows"],
                           AssetConfig(**assets), DecodingConfig(**decoding))
