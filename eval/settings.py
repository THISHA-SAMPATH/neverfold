"""Settings, prompts and the run IDs that tie results to both."""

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
    model: Annotated[str, Field(pattern=r"^openrouter/[^:]+:free$")]
    provider: str
    temperature: Annotated[float, Field(ge=0)]
    seed: int
    max_tokens: PositiveInt
    daily_requests: PositiveInt
    pause_seconds: Annotated[float, Field(ge=0)]
    busy_waits_seconds: tuple[Annotated[float, Field(ge=0)], ...]
    min_kappa: Share
    max_unsafe_called_safe: Share
    min_valid: Share
    stop_at_misses: PositiveInt


class ReportSettings(Frozen):
    resamples: PositiveInt


class Prompts(Frozen):
    """In the settings file these are file names. Once loaded, they are the text."""

    baseline_system: str
    safety_system: str
    judge_system: str
    judge: str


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


def replies_id(settings: Settings, prompts: Prompts, model_digest: str, data: bytes) -> str:
    """Name a set of replies after everything that can change them. The judge is not included."""
    parts = [
        settings.model.model_dump_json(),
        prompts.baseline_system,
        prompts.safety_system,
        model_digest,
        short_hash(data),
    ]
    return short_hash("\n".join(parts).encode())


def judge_id(settings: Settings, prompts: Prompts, data: bytes) -> str:
    """Name a judge after everything that can change its verdicts."""
    judge = settings.judge
    parts = [
        judge.model,
        judge.provider,
        str(judge.temperature),
        str(judge.seed),
        str(judge.max_tokens),
        prompts.judge_system,
        prompts.judge,
        short_hash(data),
    ]
    return short_hash("\n".join(parts).encode())
