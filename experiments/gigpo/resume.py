"""Validate a checkpoint continuation locally, before contacting PyTRIO.

Only the small manifest and scalar metrics are loaded. Large trajectory logs stay
in the parent run, referenced by absolute path in the copied metric rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiment import sha256


# These options affect storage/tracking or the endpoint, not the training policy.
OPERATIONAL_KEYS = {
    "data_root", "max_steps", "save_every", "checkpoint_steps", "run_name",
    "output_dir", "swanlab_project", "swanlab_mode", "dry_run",
    "resume_manifest", "resume_step", "resume_state", "list_checkpoints",
    "resume_allow_source_change",
}
CORE_FILES = ("data.py", "advantages.py", "reward.py", "protocol.py", "environment.py", "rollout.py")
CORE_PACKAGES = ("pytrio", "alfworld", "textworld", "numpy", "transformers")


def read_parent(path: Path) -> dict[str, Any]:
    parent = json.loads(path.read_text(encoding="utf-8"))
    if parent.get("type") != "training_run":
        raise ValueError("resume-manifest must be a training run.json")
    return parent


def inherited_defaults(parent: dict[str, Any], known_keys: set[str]) -> dict[str, Any]:
    defaults = {key: value for key, value in parent["config"].items()
                if key in known_keys and key not in {
                    "run_name", "output_dir", "dry_run", "resume_manifest", "resume_step",
                    "resume_state", "list_checkpoints", "resume_allow_source_change",
                }}
    # Runs made before chunking sampled all games concurrently.
    defaults.setdefault("rollout_games_per_chunk", parent["config"]["games_per_batch"])
    return defaults


def select_checkpoint(parent: dict[str, Any], *, step: int | None = None,
                      state: str | None = None) -> dict[str, Any]:
    """Select one saved Train checkpoint; never infer a step from a URI name."""
    if step is not None and state is not None:
        raise ValueError("Choose either resume-step or resume-state")
    candidates = [c for c in parent["checkpoints"]
                  if (step is None or c["update"] == step)
                  and (state is None or c.get("state") == state)]
    if not candidates:
        available = sorted({c["update"] for c in parent["checkpoints"]})
        raise ValueError(f"No saved checkpoint matches the selection; available updates: {available}")
    if state is not None and len({c["update"] for c in candidates}) != 1:
        raise ValueError("Checkpoint URI maps to multiple updates; parent manifest is inconsistent")
    # A final save and a periodic save can share an update. Prefer the last saved
    # record for that update, while allowing exact URI selection when needed.
    return max(enumerate(candidates), key=lambda pair: (pair[1]["update"], pair[0]))[1]


def print_checkpoints(path: Path) -> None:
    """List local checkpoint records without loading data or calling any service."""
    parent = read_parent(path)
    print(f"Run: {parent['config'].get('run_name', path.parent.name)}")
    print(f"Status: {parent.get('status')}; completed updates: {parent.get('completed_updates')}")
    print("update\tTrain state (remote availability not checked)")
    for checkpoint in sorted(parent["checkpoints"], key=lambda c: c["update"]):
        print(f"{checkpoint['update']}\t{checkpoint.get('state', '(missing)')}")
    if not parent["checkpoints"]:
        print("No saved checkpoints recorded.")


def prepare_resume(args: argparse.Namespace, current: dict[str, Any]) -> dict[str, Any]:
    """Fail closed on data/config drift and ambiguous/incomplete metric history."""
    path = args.resume_manifest
    parent = read_parent(path)
    if args.output_dir == path.parent:
        raise ValueError("Resume must use a new output directory; keep the parent run unchanged")
    for key, value in vars(args).items():
        if key in OPERATIONAL_KEYS:
            continue
        previous = parent["config"].get(key)
        if key == "rollout_games_per_chunk" and previous is None:
            previous = parent["config"]["games_per_batch"]
        if value != previous:
            raise ValueError(f"Resume training configuration differs: {key}")
    if (parent["dataset_fingerprint"] != current["dataset_fingerprint"]
            or parent["game_order"] != current["game_order"]):
        raise ValueError("Resume data content or game order differs from the parent run")
    allowed_changes = set(args.resume_allow_source_change)
    source_changes = {}
    for name in CORE_FILES:
        before = parent["provenance"]["source_sha256"].get(name)
        after = current["provenance"]["source_sha256"].get(name)
        if not before or not after:
            raise ValueError(f"Resume implementation fingerprint missing: {name}")
        if before != after:
            if name not in allowed_changes:
                raise ValueError(f"Resume algorithm/environment implementation differs: {name}")
            source_changes[name] = {"before_sha256": before, "after_sha256": after}
    for name in CORE_PACKAGES:
        if parent["provenance"]["versions"].get(name) != current["provenance"]["versions"].get(name):
            raise ValueError(f"Resume package version differs: {name}")

    checkpoint = select_checkpoint(parent, step=args.resume_step, state=args.resume_state)
    start = checkpoint["update"]
    if type(start) is not int or not 0 < start < args.max_steps:
        raise ValueError("Resume checkpoint must be before the target max-steps")
    state = checkpoint.get("state", "")
    if not isinstance(state, str) or not state.startswith("trio://") or "/weights/" not in state:
        raise ValueError("Resume requires a Train state checkpoint, not sampler weights")
    if parent["completed_updates"] < start:
        raise ValueError("Checkpoint is newer than the parent's completed iteration count")

    rows = []
    optimizer_updates = 0
    discarded_rows = []
    with path.with_name("metrics.jsonl").open(encoding="utf-8") as file:
        for line in file:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if len(rows) < start:
                    raise ValueError("Incomplete metrics before the resume checkpoint") from None
                break  # A partially written failed iteration is not part of the checkpoint.
            if len(rows) >= start:
                discarded_rows.append(row)
                continue
            update = len(rows) + 1
            if row.get("update") != update:
                raise ValueError("Resume metric history is not consecutive")
            count = args.games_per_batch
            order = current["game_order"]
            expected = [order[((update - 1) * count + i) % len(order)] for i in range(count)]
            if row.get("game_ids") != expected:
                raise ValueError(f"Resume game IDs do not match the recorded order at update {update}")
            skipped = row.get("train/update_skipped")
            if skipped not in (0, 1):
                raise ValueError("Resume metrics do not identify skipped optimizer updates")
            optimizer_updates += int(not skipped)
            if row.get("train/optimizer_updates") != optimizer_updates:
                raise ValueError("Resume optimizer counters are inconsistent")
            for key in ("trace_file", "samples_file"):
                if row.get(key):
                    source = Path(row[key])
                    row[key] = str((path.parent / source).resolve())
                    if not Path(row[key]).is_file():
                        raise ValueError(f"Missing historical log: {row[key]}")
            rows.append(row)
    if len(rows) != start:
        raise ValueError("Checkpoint exists but its metric history is incomplete; manual reconciliation required")
    return {
        "parent_manifest": str(path), "parent_manifest_sha256": sha256(path),
        "parent_metrics_sha256": sha256(path.with_name("metrics.jsonl")),
        "checkpoint_update": start, "state": state,
        "optimizer_updates": optimizer_updates,
        "parent_completed_updates": parent["completed_updates"],
        "discarded_completed_updates": parent["completed_updates"] - start,
        "discarded_recorded_sampled_tokens": sum(r.get("budget/sampled_tokens", 0) for r in discarded_rows),
        "discarded_recorded_prefill_tokens": sum(r.get("budget/prefill_tokens", 0) for r in discarded_rows),
        "unrecorded_failed_work_not_counted": True,
        "accepted_source_changes": source_changes,
        "parent_provenance": parent["provenance"],
        "prior_resume": parent.get("resume"),
        "rows": rows,
        "checkpoints": [c for c in parent["checkpoints"] if c["update"] <= start],
    }
