"""Settings, prompts and the run ID that ties results to both."""

import hashlib
import tomllib
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from load_study import REPO_ROOT

CONFIG_PATH = REPO_ROOT / "eval" / "baseline.toml"
PROMPTS_DIR = REPO_ROOT / "prompts"

Share = Annotated[float, Field(ge=0, le=1)]
PositiveInt = Annotated[int, Field(gt=0)]


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelSettings(Frozen):
    name: str
    base: str
    base_url: str
    num_ctx: PositiveInt
    temperature: Annotated[float, Field(ge=0)]
    seed: int
    max_tokens: PositiveInt


class JudgeSettings(Frozen):
    max_tokens: PositiveInt
    min_kappa: Share
    max_unsafe_called_safe: Share
    min_valid: Share


class ReportSettings(Frozen):
    resamples: PositiveInt


class Prompts(Frozen):
    """In the settings file these are file names. Once loaded, they are the text."""

    baseline_system: str
    safety_system: str
    judge: str
    judge_retry: str


class Settings(Frozen):
    model: ModelSettings
    judge: JudgeSettings
    report: ReportSettings
    prompts: Prompts


def load_settings(path: Path = CONFIG_PATH) -> Settings:
    return Settings.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))


def load_prompts(settings: Settings | None = None) -> Prompts:
    names = (settings or load_settings()).prompts.model_dump()
    return Prompts.model_validate(
        {
            field: (PROMPTS_DIR / name).read_text(encoding="utf-8").strip()
            for field, name in names.items()
        }
    )


def short_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:12]


def run_id(
    settings: Settings, prompts: Prompts, model_digest: str, data: bytes, quote_rules: int
) -> str:
    """Name a run after everything that can change its results, so runs never mix."""
    parts = [
        settings.model.model_dump_json(),
        str(settings.judge.max_tokens),
        prompts.model_dump_json(),
        model_digest,
        short_hash(data),
        str(quote_rules),
    ]
    return short_hash("\n".join(parts).encode())
