"""Model versions, a promotion rule, and rollback.

How it works
------------
* Every model that goes live is saved as a numbered version under models/registry/versions/.
* models/registry/registry.json says which version is the "champion" (the live model) and
  keeps the earlier champions so we can roll back.
* The files the API loads (models/model.joblib, metrics.json, reference_stats.json) are
  always a copy of the champion. After a promotion or rollback, restart the API.
* A new "challenger" model is promoted only if it beats the champion on the same recent
  requests, which must be newer than anything the champion was trained on. Otherwise it is
  rejected and the champion stays.
* Every decision is written to models/audit_log.jsonl.

Commands:  python -m mlops_engine.registry  init | status | challenge | rollback | log
"""

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from mlops_engine import config
from mlops_engine.data import load_training_data, time_split
from mlops_engine.model_io import (
    ModelLoadError,
    ModelNotFoundError,
    load_json,
    load_model,
    save_json,
    save_model,
)
from mlops_engine.train import _scores, train_model

ARTIFACTS = ("model.joblib", "metrics.json", "reference_stats.json")


class RegistryError(RuntimeError):
    """Something prevented a registry action. The live model is left as it was."""


# ---- small helpers --------------------------------------------------------


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _paths(models_dir: Path) -> tuple[Path, Path, Path]:
    models_dir = Path(models_dir)
    registry = models_dir / "registry"
    return registry / "registry.json", registry / "versions", models_dir / "audit_log.jsonl"


def audit(models_dir: Path, event: dict) -> dict:
    """Append one event to the audit log (this file is never rewritten, only added to)."""
    _, _, log_path = _paths(models_dir)
    record = {"time": _now(), **event}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return record


def read_audit(models_dir: Path, limit: int = 20) -> list[dict]:
    """Most recent audit events, newest first. Damaged lines are skipped."""
    _, _, log_path = _paths(models_dir)
    try:
        lines = log_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    events = []
    for line in reversed(lines):
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
        if len(events) >= limit:
            break
    return events


def _read_state(models_dir: Path) -> dict:
    state_path, _, _ = _paths(models_dir)
    if not state_path.exists():
        raise RegistryError("No registry yet. Run: python -m mlops_engine.registry init")
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RegistryError(f"The registry file is damaged: {exc}") from exc


def _write_state(models_dir: Path, state: dict) -> None:
    state_path, _, _ = _paths(models_dir)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = state_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(temporary, state_path)  # replaced in one step, never half-written


def _version_dir(models_dir: Path, version: str) -> Path:
    return _paths(models_dir)[1] / version


def _copy_to_live(models_dir: Path, version: str) -> None:
    """Make the live files a copy of a saved version. Checks everything exists first."""
    source = _version_dir(models_dir, version)
    missing = [name for name in ARTIFACTS if not (source / name).exists()]
    if missing:
        raise RegistryError(
            f"Version {version} is incomplete (missing {missing}); nothing changed."
        )
    models_dir = Path(models_dir)
    for name in ARTIFACTS:
        temporary = models_dir / f"{name}.tmp"
        shutil.copy2(source / name, temporary)
        os.replace(temporary, models_dir / name)


def _save_version(models_dir: Path, version: str, files: dict[str, Path | dict]) -> None:
    target = _version_dir(models_dir, version)
    target.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        if isinstance(content, dict):
            (target / name).write_text(json.dumps(content, indent=2), encoding="utf-8")
        else:
            shutil.copy2(content, target / name)


def _next_version(state: dict) -> str:
    return f"v{state['next_number']:04d}"


# ---- actions --------------------------------------------------------------


def init(models_dir: Path = config.MODELS_DIR) -> dict:
    """Register the model that is live right now as version v0001 and make it the champion."""
    models_dir = Path(models_dir)
    state_path, _, _ = _paths(models_dir)
    if state_path.exists():
        raise RegistryError("The registry already exists. Use 'status' to see it.")
    live = {name: models_dir / name for name in ARTIFACTS}
    missing = [name for name, path in live.items() if not path.exists()]
    if missing:
        raise RegistryError(f"Train a model first. Missing in {models_dir}: {missing}")

    state = {"champion": "v0001", "previous": [], "next_number": 2, "versions": {}}
    _save_version(models_dir, "v0001", live)
    metrics = load_json(models_dir / "metrics.json")
    state["versions"]["v0001"] = {"registered_at": _now(), "roc_auc": metrics["model"]["roc_auc"]}
    _write_state(models_dir, state)
    audit(models_dir, {"event": "registered", "version": "v0001", "reason": "first model"})
    return state


def status(models_dir: Path = config.MODELS_DIR) -> dict:
    return _read_state(models_dir)


def _comparison_rows(test_df: pd.DataFrame, champion_metrics: dict) -> pd.DataFrame:
    """Only rows newer than the champion's training data, so the champion cannot cheat."""
    window = champion_metrics.get("train_window")
    if not window:
        return test_df
    cutoff = pd.to_datetime(window[1])
    return test_df[test_df["created_date"] > cutoff]


def challenge(
    df: pd.DataFrame,
    models_dir: Path = config.MODELS_DIR,
    params: dict | None = None,
    margin: float = config.PROMOTION_MARGIN,
    min_rows: int = config.MIN_COMPARISON_ROWS,
    dry_run: bool = False,
    slow_threshold_hours: float = config.SLOW_THRESHOLD_HOURS,
    data_source: str = "unknown",
) -> dict:
    """Train a challenger on df, compare it with the champion, promote only if clearly better."""
    models_dir = Path(models_dir)
    state = _read_state(models_dir)
    champion = state["champion"]
    champion_dir = _version_dir(models_dir, champion)
    try:
        champion_model = load_model(champion_dir / "model.joblib")
        champion_metrics = load_json(champion_dir / "metrics.json")
    except (ModelNotFoundError, ModelLoadError) as exc:
        raise RegistryError(f"Cannot load the champion {champion}: {exc}") from exc

    def reject(reason: str, **details) -> dict:
        outcome = {"decision": "rejected", "champion": champion, "reason": reason, **details}
        if not dry_run:
            audit(models_dir, {"event": "rejected", **{k: v for k, v in outcome.items()
                                                       if k != "decision"}})
        return outcome

    try:
        result = train_model(df, params)
    except ValueError as exc:
        return reject(f"challenger could not be trained: {exc}")

    _, test_df = time_split(df)
    fair = _comparison_rows(test_df, champion_metrics)
    if len(fair) < min_rows or fair[config.TARGET_COLUMN].nunique() < 2:
        return reject(
            f"only {len(fair)} comparison rows newer than the champion's training data "
            f"(need {min_rows} with both fast and slow requests)"
        )

    x, y = fair[config.FEATURE_COLUMNS], fair[config.TARGET_COLUMN]
    champion_scores = _scores(y, champion_model.predict(x), champion_model.predict_proba(x)[:, 1])
    challenger_scores = _scores(
        y, result.pipeline.predict(x), result.pipeline.predict_proba(x)[:, 1]
    )
    gain = challenger_scores["roc_auc"] - champion_scores["roc_auc"]
    details = {
        "comparison_rows": int(len(fair)),
        "champion_roc_auc": round(champion_scores["roc_auc"], 4),
        "challenger_roc_auc": round(challenger_scores["roc_auc"], 4),
        "required_gain": margin,
    }
    if gain < margin:
        return reject(
            f"challenger ROC-AUC gain {gain:+.4f} is below the required {margin:+.4f}", **details
        )

    outcome = {"decision": "would_promote" if dry_run else "promoted", "champion": champion,
               **details}
    if dry_run:
        return outcome

    version = _next_version(state)
    summary = {
        **result.metrics,
        "params": result.params,
        "slow_threshold_hours": slow_threshold_hours,
        "data_source": data_source,
        "trained_at": _now(),
        "comparison": details,
    }
    staging = Path(models_dir) / "registry" / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    save_model(result.pipeline, staging / "model.joblib")
    save_json(summary, staging / "metrics.json")
    save_json(result.reference_stats, staging / "reference_stats.json")
    _save_version(models_dir, version, {name: staging / name for name in ARTIFACTS})
    shutil.rmtree(staging, ignore_errors=True)

    # If this copy fails, the registry still points at the old champion.
    _copy_to_live(models_dir, version)
    state["previous"].append(champion)
    state["champion"] = version
    state["next_number"] += 1
    state["versions"][version] = {
        "registered_at": _now(),
        "roc_auc": result.metrics["model"]["roc_auc"],
    }
    _write_state(models_dir, state)
    audit(models_dir, {"event": "promoted", "from": champion, "to": version, **details})
    outcome["new_champion"] = version
    return outcome


def rollback(models_dir: Path = config.MODELS_DIR, reason: str = "manual rollback") -> dict:
    """Make the previous champion the live model again."""
    models_dir = Path(models_dir)
    state = _read_state(models_dir)
    if not state["previous"]:
        raise RegistryError("There is no earlier version to roll back to.")
    current, target = state["champion"], state["previous"][-1]
    _copy_to_live(models_dir, target)  # checks the old version is intact before changing anything
    state["previous"].pop()
    state["champion"] = target
    _write_state(models_dir, state)
    audit(models_dir, {"event": "rolled_back", "from": current, "to": target, "reason": reason})
    return {"rolled_back_from": current, "champion": target}


# ---- command line ----------------------------------------------------------


def _load_frames(paths: list[str], slow_hours: float, max_rows: int | None) -> pd.DataFrame:
    frames = [load_training_data(Path(p), False, slow_hours) for p in paths]
    df = pd.concat(frames, ignore_index=True).sort_values("created_date").reset_index(drop=True)
    if max_rows and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=config.RANDOM_STATE).sort_values("created_date")
        df = df.reset_index(drop=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Model versions, promotion and rollback.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="register the live model as the first version")
    commands.add_parser("status", help="show the champion and saved versions")
    log = commands.add_parser("log", help="show recent audit events")
    log.add_argument("--limit", type=int, default=10)
    roll = commands.add_parser("rollback", help="go back to the previous champion")
    roll.add_argument("--reason", default="manual rollback")
    chall = commands.add_parser(
        "challenge", help="train a challenger and promote it only if better"
    )
    chall.add_argument(
        "--data", nargs="+", required=True, help="one or more downloaded 311 CSV files"
    )
    chall.add_argument("--slow-hours", type=float, default=config.SLOW_THRESHOLD_HOURS)
    chall.add_argument("--margin", type=float, default=config.PROMOTION_MARGIN)
    chall.add_argument("--max-rows", type=int, default=None, help="use a random sample (demo)")
    chall.add_argument("--dry-run", action="store_true", help="compare only; change nothing")
    args = parser.parse_args()

    try:
        if args.command == "init":
            state = init()
            auc = state["versions"]["v0001"]["roc_auc"]
            print(f"Registered v0001 as champion (ROC-AUC {auc:.3f}).")
        elif args.command == "status":
            state = status()
            print(f"Champion: {state['champion']}   (earlier: {state['previous'] or 'none'})")
            for name, info in state["versions"].items():
                print(f"  {name}  registered {info['registered_at']}  "
                      f"ROC-AUC {info['roc_auc']:.3f}")
        elif args.command == "log":
            for event in read_audit(config.MODELS_DIR, args.limit):
                print(json.dumps(event))
        elif args.command == "rollback":
            print(rollback(reason=args.reason))
            print("Restart the API so it loads the restored model.")
        else:
            df = _load_frames(args.data, args.slow_hours, args.max_rows)
            outcome = challenge(
                df, margin=args.margin, dry_run=args.dry_run,
                slow_threshold_hours=args.slow_hours, data_source=" + ".join(args.data),
            )
            for key, value in outcome.items():
                print(f"{key:<20} {value}")
            if outcome["decision"] == "promoted":
                print("Restart the API so it loads the new champion.")
    except RegistryError as exc:
        print(f"Registry error: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
