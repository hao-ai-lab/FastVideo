# SPDX-License-Identifier: Apache-2.0
"""Shared HuggingFace storage utilities for performance tracking."""

import glob
import json
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.constants import ENDPOINT

from fastvideo.utils import DEPRECATED_HF_TOKEN_ENV_VARS, HF_TOKEN_ENV_VARS, resolve_hf_token

# Configuration is read once at import time.
HF_REPO_ID: str = os.environ.get("HF_REPO_ID", "FastVideo/performance-tracking")
SYNC_MARKER = ".hf_sync_complete"
SYNC_REUSE_TTL_SECONDS = int(os.environ.get("PERFORMANCE_TRACKING_SYNC_REUSE_TTL_SECONDS", "3600"))


def sanitize(value: str) -> str:
    """Return a filesystem- and HF-path-safe version of *value*."""
    sanitized = re.sub(r"[^A-Za-z0-9._-]", "_", value)
    return f"_{sanitized}" if not sanitized or sanitized.startswith(".") else sanitized


def safe_float(value: Any) -> float | None:
    """Coerce *value* to float, returning None on failure."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def is_baseline_eligible_record(record: dict[str, Any]) -> bool:
    """Return whether *record* may contribute to rolling baselines.

    Legacy records predate ``baseline_eligible`` and ``run_source``. They were
    uploaded only by the old successful main/full-suite path, so keep them
    eligible until the HF history naturally rolls forward.
    """
    return record.get("baseline_eligible") is True or not ("baseline_eligible" in record or "run_source" in record)


def _parse_iso_timestamp(raw_ts: str) -> datetime:
    ts = datetime.fromisoformat(raw_ts)
    return ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts


def _parse_record_timestamp(record: dict[str, Any]) -> datetime | None:
    raw_ts = record.get("timestamp")
    if not raw_ts:
        return None
    try:
        return _parse_iso_timestamp(str(raw_ts))
    except ValueError:
        return None


def _sync_marker_path(local_dir: str) -> str:
    return os.path.join(local_dir, SYNC_MARKER)


def _sync_marker_is_fresh(marker_path: str) -> bool:
    try:
        with open(marker_path, encoding="utf-8") as marker:
            synced_at_raw = json.load(marker).get("synced_at")
        if not synced_at_raw:
            return False
        synced_at = _parse_iso_timestamp(synced_at_raw)
    except (OSError, ValueError, TypeError):
        return False
    return (datetime.now(timezone.utc) - synced_at).total_seconds() <= SYNC_REUSE_TTL_SECONDS


def _sync_marker_matches_request(marker_path: str, revision: str | None) -> bool:
    try:
        with open(marker_path, encoding="utf-8") as marker:
            marker_data = json.load(marker)
    except (OSError, json.JSONDecodeError):
        return False
    return (marker_data.get("endpoint") == ENDPOINT and marker_data.get("repo_id") == HF_REPO_ID
            and marker_data.get("revision") == revision)


def sync_from_hf(
    local_dir: str,
    *,
    strict: bool = False,
    reuse_existing: bool = False,
    revision: str | None = None,
) -> str:
    """Download the HF dataset repo snapshot to *local_dir*.

    Returns *local_dir* so callers can chain: ``load_records(sync_from_hf(...))``.

    By default failures are only logged. Callers that depend on the sync for
    correctness (e.g. the main-branch baseline writer) must pass ``strict=True``
    so that errors fail loud rather than silently reset the baseline.

    ``reuse_existing=True`` reuses a previous successful sync in ``local_dir``
    while its marker is fresh and matches the request. Conditional writers pass
    ``revision`` to pin the snapshot to the Hub commit they will use as parent.
    """
    marker_path = _sync_marker_path(local_dir)
    if os.path.exists(marker_path):
        if (reuse_existing and _sync_marker_is_fresh(marker_path)
                and _sync_marker_matches_request(marker_path, revision)):
            print(f"hf_store: reusing existing sync at {local_dir}")
            return local_dir
        os.remove(marker_path)
        if reuse_existing:
            print(f"hf_store: existing sync at {local_dir} is stale or mismatched; refreshing")

    if not HF_REPO_ID:
        msg = "hf_store: HF_REPO_ID not set"
        if strict:
            raise RuntimeError(f"{msg}; cannot sync.")
        print(f"{msg}, skipping sync.")
        return local_dir

    print(f"hf_store: syncing from {HF_REPO_ID} → {local_dir}")
    try:
        snapshot_download(
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            local_dir=local_dir,
            token=resolve_hf_token(),
            allow_patterns="*.json",
            revision=revision,
        )
        os.makedirs(local_dir, exist_ok=True)
        with open(marker_path, "w", encoding="utf-8") as marker:
            json.dump(
                {
                    "endpoint": ENDPOINT,
                    "repo_id": HF_REPO_ID,
                    "synced_at": datetime.now(timezone.utc).isoformat(),
                    "revision": revision,
                }, marker)
    except Exception as exc:
        if strict:
            raise
        print(f"hf_store: sync skipped — {exc}")

    return local_dir


def upload_record(local_path: str, record: dict[str, Any], *, strict: bool = False) -> None:
    """Upload *local_path* to the HF repo under ``<model_id>/<filename>``.

    By default failures are only logged. Pass ``strict=True`` on write-paths that
    must not silently lose records, or the rolling baseline can stop advancing.
    """
    token = resolve_hf_token()
    if not token:
        msg = f"hf_store: none of {', '.join(HF_TOKEN_ENV_VARS + DEPRECATED_HF_TOKEN_ENV_VARS)} set"
        if strict:
            raise RuntimeError(f"{msg}; cannot upload.")
        print(f"{msg}, skipping upload.")
        return

    model_id = record.get("model_id", "unknown")
    path_in_repo = f"{sanitize(model_id)}/{os.path.basename(local_path)}"
    commit_sha = (record.get("commit_sha") or "unknown")[:7]

    api = HfApi(token=token)
    try:
        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=path_in_repo,
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            commit_message=f"Perf: {model_id} at {commit_sha}",
        )
        print(f"hf_store: uploaded → {HF_REPO_ID}/{path_in_repo}")
    except Exception as exc:
        if strict:
            raise
        print(f"hf_store: upload failed — {exc}")


def load_records(
    local_dir: str,
    *,
    days: int | None = None,
    successful_only: bool = False,
    baseline_eligible_only: bool = False,
) -> list[dict[str, Any]]:
    """Return raw JSON dicts from *local_dir*, sorted by ``timestamp`` ascending.

    Unreadable files are skipped. ``days`` drops older records but keeps those
    with a missing or unparsable timestamp. ``baseline_eligible_only`` applies
    :func:`is_baseline_eligible_record`.
    """
    cutoff = None if days is None else datetime.now(timezone.utc) - timedelta(days=days)
    records: list[tuple[datetime, str, dict[str, Any]]] = []
    for path in sorted(glob.glob(os.path.join(local_dir, "**", "*.json"), recursive=True)):
        try:
            with open(path, encoding="utf-8") as fh:
                data: dict[str, Any] = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue

        if successful_only and not data.get("success", True):
            continue
        if baseline_eligible_only and not is_baseline_eligible_record(data):
            continue
        ts = _parse_record_timestamp(data)
        if cutoff is not None and ts is not None and ts < cutoff:
            continue
        records.append((ts or datetime.min.replace(tzinfo=timezone.utc), path, data))

    return [data for _ts, _path, data in sorted(records)]


def _select_identity(records: list[dict[str, Any]], filters: dict[str, str],
                     last_n: int | None) -> list[dict[str, Any]]:
    """Keep the records that match every filter, then only the most recent *last_n*."""
    for key, expected in filters.items():
        records = [r for r in records if str(r.get(key)) == str(expected)]
    return records if last_n is None else records[-last_n:]


def load_records_for_model(
    local_dir: str,
    model_id: str,
    gpu_type: str | None = None,
    *,
    workload_id: str | None = None,
    variant_id: str | None = None,
    benchmark_version: str | None = None,
    recipe_fingerprint: str | None = None,
    hardware_profile_id: str | None = None,
    software_profile_id: str | None = None,
    last_n: int | None = None,
    successful_only: bool = True,
    baseline_eligible_only: bool = False,
) -> list[dict[str, Any]]:
    """Return records for a specific *model_id*, optionally filtered by cohort.

    A filter left at ``None`` matches every record. ``last_n`` keeps only the most
    recent records after all filters. See :func:`load_records` for the other arguments.
    """
    model_dir = os.path.join(local_dir, sanitize(model_id))
    if not os.path.isdir(model_dir):
        return []

    records = load_records(model_dir, successful_only=successful_only, baseline_eligible_only=baseline_eligible_only)
    if gpu_type is not None:
        records = [r for r in records if r.get("gpu_type") == gpu_type]

    identity_filters = {
        "workload_id": workload_id,
        "variant_id": variant_id,
        "benchmark_version": benchmark_version,
        "recipe_fingerprint": recipe_fingerprint,
        "hardware_profile_id": hardware_profile_id,
        "software_profile_id": software_profile_id,
    }
    return _select_identity(records, {k: v for k, v in identity_filters.items() if v is not None}, last_n)


def load_records_for_identity(
    local_dir: str,
    identity_filters: dict[str, str],
    *,
    last_n: int | None = None,
    successful_only: bool = True,
    baseline_eligible_only: bool = False,
) -> list[dict[str, Any]]:
    """Return records matching comparable identity fields.

    V2 performance comparison is intentionally independent from the legacy
    ``model_id`` directory and ``gpu_type`` display string.
    """
    records = load_records(local_dir, successful_only=successful_only, baseline_eligible_only=baseline_eligible_only)
    return _select_identity(records, identity_filters, last_n)


_NUMERIC_COLS = ("latency", "throughput", "memory", "text_encoder_time_s", "dit_time_s", "vae_decode_time_s")


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce timestamps and metric columns in place and add ``config_id`` (first 7 chars of ``commit_sha``)."""
    if df.empty:
        return df

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df["config_id"] = df.get("commit_sha", pd.Series(dtype=str)).fillna("unknown").str[:7]

    for col in _NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def load_as_dataframe(local_dir: str, *, days: int | None = None, successful_only: bool = False) -> pd.DataFrame:
    """Load records via :func:`load_records` into a normalized DataFrame, empty if none were found."""
    records = load_records(local_dir, days=days, successful_only=successful_only)
    return normalize_dataframe(pd.DataFrame(records)) if records else pd.DataFrame()
