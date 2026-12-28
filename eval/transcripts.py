"""Read finished samples back from Inspect's logs."""

from pathlib import Path
from typing import Any

from inspect_ai.log import list_eval_logs, read_eval_log


def read_samples(log_dir: Path, task: str) -> dict[str, dict[str, Any]]:
    """Finished samples for a task, by ID. Newer logs replace older ones."""
    found: dict[str, dict[str, Any]] = {}
    if not log_dir.exists():
        return found
    for info in list_eval_logs(str(log_dir), descending=False):
        log = read_eval_log(info)
        if log.eval.task != task:
            continue
        for sample in log.samples or []:
            finished = "turns" in sample.metadata or "verdict" in sample.metadata
            if finished and sample.error is None:
                found[str(sample.id)] = sample.metadata
    return found
