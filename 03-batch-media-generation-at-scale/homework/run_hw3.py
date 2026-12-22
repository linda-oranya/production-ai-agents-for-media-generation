"""Homework 3: 200 illustrations, one interrupted Spot Job, resume, judge, summary."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import boto3
from PIL import Image

ROOT = Path(__file__).resolve().parent
ORDERS = ROOT / "orders.csv"
RUN_DIR = ROOT / "run"
BUCKET = "linda-hw3-media"
REGION = "eu-north1"
RUN_ID = "hw3-20261221"
PREFIX = f"runs/03-batch-media-generation-at-scale/{RUN_ID}"
WORKER = "docker.io/mnrozhkov/santa-worker:v0.1.0"
PLATFORM = "gpu-h100-sxm"
PRESET = "1gpu-16vcpu-200gb"
SPOT_USD_PER_HOUR = 2.15
PRICE_DATE = "2026-12-21"
BUDGET_USD = 10.0
DEADLINE_MIN = 180
MIN_PASS_RATE = 0.40
GROUP_SIZE = 25
INTERRUPT_AFTER = 5
PNG_END = bytes.fromhex("00000000 49454e44 ae426082")
IMAGE_SIZE = (512, 512)
TERMINAL = {"COMPLETED", "CANCELLED", "CANCELED", "FAILED", "ERROR", "DELETING"}
JUDGE_IN = 0.10
JUDGE_OUT = 0.30


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(message: str) -> None:
    line = f"{now()} {message}"
    print(line, flush=True)
    with (RUN_DIR / "run.log").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def cli(*args: str) -> str:
    result = subprocess.run(["nebius", *args], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result.stdout.strip()


def load_orders() -> list[dict[str, str]]:
    with ORDERS.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 200:
        raise SystemExit(f"expected 200 orders, got {len(rows)}")
    return rows


def write_shard(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def job_state(job_id: str) -> tuple[str, dict]:
    job = json.loads(cli("ai", "job", "get", job_id, "--format", "json"))
    status = job.get("status") or {}
    state = status.get("state") or status.get("status") or ""
    return str(state).upper(), job


def submit(label: str, rows: list[dict[str, str]], project: str, bucket_id: str) -> str:
    receipt = RUN_DIR / f"{label}-job.json"
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved.get("job_id"):
            log(f"reuse {label} {saved['job_id']}")
            return saved["job_id"]
    shard = RUN_DIR / f"{label}.csv"
    write_shard(shard, rows)
    args = (
        f"/app/batch_inference.py --kids /inputs/kids.csv --n {len(rows)} "
        f"--step text --step illustration --out /data/{PREFIX}/{label} "
        f"--region {REGION} --platform {PLATFORM} --preset {PRESET} --billing preemptible"
    )
    request = [
        "ai", "job", "create",
        "--parent-id", project,
        "--name", f"{RUN_ID}-{label}",
        "--image", WORKER,
        "--container-command", "python",
        "--args", args,
        "--platform", PLATFORM,
        "--preset", PRESET,
        "--preemptible",
        "--follows-spot-price",
        "--disk-size", "100Gi",
        "--timeout", "1h",
        "--restart-policy", "never",
        "--inject-file", f"{shard}:/inputs/kids.csv",
        "--volume", f"{bucket_id}:/data:rw",
        "--async",
        "--format", "json",
    ]
    cli(*request[:-2], "--dry-run")
    operation = json.loads(cli(*request))
    job_id = operation["resource_id"]
    receipt.write_text(json.dumps({"label": label, "job_id": job_id, "submitted_at": now(), "n": len(rows)}))
    log(f"submitted {label} {job_id} n={len(rows)}")
    return job_id


def wait_terminal(job_id: str, timeout_s: int = 75 * 60) -> str:
    start = time.monotonic()
    while True:
        state, _ = job_state(job_id)
        if state in TERMINAL:
            log(f"{job_id} {state}")
            return state
        if time.monotonic() - start > timeout_s:
            raise TimeoutError(f"{job_id} still {state}")
        time.sleep(15)


def s3_client():
    return boto3.client("s3", region_name=REGION, endpoint_url=f"https://storage.{REGION}.nebius.cloud")


def read_object(s3, key: str) -> bytes | None:
    try:
        return s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()
    except s3.exceptions.ClientError as error:
        if error.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def valid_png(data: bytes) -> bool:
    if not data.endswith(PNG_END):
        return False
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG" or image.size != IMAGE_SIZE:
                return False
            image.load()
    except OSError:
        return False
    return True


def complete_ids(s3, label: str, ids: list[str]) -> dict[str, str]:
    found = {}
    for child in ids:
        data = read_object(s3, f"{PREFIX}/{label}/cards/{child}/illustration.png")
        if data and valid_png(data):
            found[child] = hashlib.sha256(data).hexdigest()
    return found


def spent_usd(job_seconds: list[float]) -> float:
    return sum(job_seconds) / 3600 * SPOT_USD_PER_HOUR


def main() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    orders = load_orders()
    by_id = {row["id"]: row for row in orders}
    groups = [orders[i : i + GROUP_SIZE] for i in range(0, len(orders), GROUP_SIZE)]
    project = cli("config", "get", "parent-id")
    bucket_id = json.loads(
        cli("storage", "bucket", "get-by-name", "--name", BUCKET, "--parent-id", project, "--format", "json")
    )["metadata"]["id"]
    limits = {
        "budget_usd": BUDGET_USD,
        "deadline_min": DEADLINE_MIN,
        "min_pass_rate": MIN_PASS_RATE,
        "spot_usd_per_hour": SPOT_USD_PER_HOUR,
        "price_date": PRICE_DATE,
        "region": REGION,
    }
    (RUN_DIR / "limits.json").write_text(json.dumps(limits, indent=2) + "\n")
    s3 = s3_client()
    s3.head_bucket(Bucket=BUCKET)

    started = time.monotonic()
    started_at = now()
    job_ids: list[str] = []
    job_seconds: list[float] = []
    peak = 1
    outcome = "completed"
    interrupted_label = "g01"
    completed_before: list[str] = []
    fingerprints_before: dict[str, str] = {}
    generated_on_resume: list[str] = []

    def guard() -> None:
        elapsed_min = (time.monotonic() - started) / 60
        if elapsed_min > DEADLINE_MIN:
            raise RuntimeError(f"deadline {DEADLINE_MIN} min reached")
        if spent_usd(job_seconds) > BUDGET_USD:
            raise RuntimeError(f"budget ${BUDGET_USD} reached")

    try:
        for index, group in enumerate(groups, start=1):
            guard()
            label = f"g{index:02d}"
            ids = [row["id"] for row in group]
            job_started = time.monotonic()
            job_id = submit(label, group, project, bucket_id)
            job_ids.append(job_id)

            if label == interrupted_label:
                while True:
                    guard()
                    state, _ = job_state(job_id)
                    saved = complete_ids(s3, label, ids)
                    log(f"{label} state={state} saved={len(saved)}")
                    if len(saved) >= INTERRUPT_AFTER and state not in TERMINAL:
                        cli("ai", "job", "cancel", job_id, "--async")
                        log(f"cancelled {job_id} after {len(saved)} pictures")
                        break
                    if state in TERMINAL:
                        log(f"{label} ended {state} before interrupt; saved={len(saved)}")
                        break
                    time.sleep(10)
                state = wait_terminal(job_id)
                job_seconds.append(time.monotonic() - job_started)
                saved = complete_ids(s3, label, ids)
                completed_before = sorted(saved)
                fingerprints_before = saved
                (RUN_DIR / "before-resume.json").write_text(
                    json.dumps({"ids": completed_before, "sha256": fingerprints_before, "job_id": job_id}, indent=2)
                    + "\n"
                )
                missing = [row for row in group if row["id"] not in saved]
                log(f"resume missing {len(missing)} of {len(group)}")
                if missing:
                    guard()
                    resume_started = time.monotonic()
                    resume_id = submit("g01-resume", missing, project, bucket_id)
                    job_ids.append(resume_id)
                    resume_state = wait_terminal(resume_id)
                    job_seconds.append(time.monotonic() - resume_started)
                    if resume_state != "COMPLETED":
                        outcome = f"resume ended {resume_state}"
                    metrics = read_object(s3, f"{PREFIX}/g01-resume/metrics_batch.json")
                    if metrics:
                        generated_on_resume = sorted(
                            json.loads(metrics)["steps"]["illustration"]["latency_s"]
                        )
                    else:
                        generated_on_resume = sorted(complete_ids(s3, "g01-resume", [r["id"] for r in missing]))
                    (RUN_DIR / "resume-metrics.json").write_bytes(metrics or b"{}")
                continue

            state = wait_terminal(job_id)
            job_seconds.append(time.monotonic() - job_started)
            if state != "COMPLETED":
                outcome = f"{label} ended {state}"
                # Recover whatever this group did not finish, once.
                saved = complete_ids(s3, label, ids)
                missing = [row for row in group if row["id"] not in saved]
                if missing and state != "COMPLETED":
                    guard()
                    resume_started = time.monotonic()
                    resume_id = submit(f"{label}-resume", missing, project, bucket_id)
                    job_ids.append(resume_id)
                    wait_terminal(resume_id)
                    job_seconds.append(time.monotonic() - resume_started)
    except Exception as error:
        outcome = str(error)
        log(f"stopped: {error}")
        for job_id in job_ids:
            try:
                state, _ = job_state(job_id)
                if state not in TERMINAL:
                    cli("ai", "job", "cancel", job_id, "--async")
                    log(f"cancelled leftover {job_id}")
            except Exception as cancel_error:
                log(f"cancel failed {job_id}: {cancel_error}")

    # Collect pictures. An order counts once, from its group folder or the resume folder.
    pictures: dict[str, dict] = {}
    for index, group in enumerate(groups, start=1):
        label = f"g{index:02d}"
        for row in group:
            child = row["id"]
            for folder in (label, f"{label}-resume"):
                data = read_object(s3, f"{PREFIX}/{folder}/cards/{child}/illustration.png")
                if data and valid_png(data):
                    pictures[child] = {
                        "folder": folder,
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "bytes": data,
                    }
                    break

    redrawn = sorted(set(completed_before) & set(generated_on_resume))
    fingerprints_after = {}
    fingerprint_ok = True
    for child, digest in fingerprints_before.items():
        data = read_object(s3, f"{PREFIX}/g01/cards/{child}/illustration.png")
        after = hashlib.sha256(data).hexdigest() if data else None
        fingerprints_after[child] = after
        if after != digest:
            fingerprint_ok = False

    wall_min = (time.monotonic() - started) / 60
    gpu_cost = spent_usd(job_seconds)
    progress = {
        "started_at": started_at,
        "finished_generation_at": now(),
        "outcome": outcome,
        "job_ids": job_ids,
        "job_seconds": job_seconds,
        "peak_parallel_jobs": peak,
        "actual_wall_min": round(wall_min, 2),
        "gpu_cost_usd": round(gpu_cost, 4),
        "completed_records": len(pictures),
        "completed_before_interruption": completed_before,
        "generated_on_resume": generated_on_resume,
        "regenerated_count": len(redrawn),
        "regenerated_ids": redrawn,
        "fingerprints_unchanged": fingerprint_ok,
        "fingerprints_after": fingerprints_after,
    }
    (RUN_DIR / "generation.json").write_text(json.dumps(progress, indent=2) + "\n")
    # Keep picture bytes out of the progress file. Judge separately.
    pic_dir = RUN_DIR / "pictures"
    pic_dir.mkdir(exist_ok=True)
    index_rows = []
    for child, info in pictures.items():
        (pic_dir / f"{child}.png").write_bytes(info["bytes"])
        index_rows.append({"id": child, "folder": info["folder"], "sha256": info["sha256"]})
    (RUN_DIR / "pictures.json").write_text(json.dumps(index_rows, indent=2) + "\n")
    log(f"generation done completed={len(pictures)} redrawn={len(redrawn)} gpu=${gpu_cost:.4f} wall_min={wall_min:.1f}")


if __name__ == "__main__":
    main()
