"""Judge the 200 saved illustrations and write summary.json."""

from __future__ import annotations

import asyncio
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from pydantic_ai import Agent, BinaryContent, PromptedOutput, UnexpectedModelBehavior

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
CODE = Path("/tmp/hw3-code/02-multi-agent-media-workflows/code")
sys.path.insert(0, str(CODE))

from agent_utils import token_factory_model  # noqa: E402

VISION = "google/gemma-3-27b-it"
JUDGE_IN = 0.10
JUDGE_OUT = 0.30
GPU_USD = 1.099  # started_at..finished_at at $2.15/h, cancelled Job through 20:39:45Z
STARTED = datetime.fromisoformat("2026-12-21T20:31:18.519903+00:00")


def load_key() -> None:
    env = Path(
        "/Users/lindaoranya/Documents/pprojects/production-ai-agents-for-media-generation/02-multi-agent-media-workflows/code/.env"
    )
    for line in env.read_text().splitlines():
        if line.startswith("NEBIUS_API_KEY=") and "your-token" not in line:
            os.environ["NEBIUS_API_KEY"] = line.split("=", 1)[1].strip()
            return
    raise SystemExit("missing NEBIUS_API_KEY")


def brief_for(order: dict[str, str]) -> str:
    return (
        f"Storybook scene: {order['prompt']}\n"
        f"Must show: a child using this gift: {order['wishlist']}.\n"
        "Must not show: lettering or logos."
    )


async def main() -> None:
    load_key()
    orders = list(csv.DictReader((ROOT / "orders.csv").open()))
    pictures = {row["id"]: row for row in json.loads((RUN / "pictures.json").read_text())}
    generation = json.loads((RUN / "generation.json").read_text())
    out_path = RUN / "reviews.jsonl"
    done = {}
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["id"]] = row

    from typing import Literal

    from pydantic import BaseModel, model_validator

    class Review(BaseModel):
        verdict: Literal["PASS", "RETRY"]
        problems: list[str]
        fix: str

        @model_validator(mode="after")
        def retry_says_what_to_change(self):
            if self.verdict == "RETRY" and not (self.problems and self.fix.strip()):
                raise ValueError("A RETRY needs at least one problem and a fix.")
            return self

    response_format = {
        "type": "json_schema",
        "json_schema": {"name": "review", "schema": Review.model_json_schema()},
    }
    judge = Agent(
        token_factory_model(VISION),
        output_type=PromptedOutput(Review),
        instructions=(
            "Review the illustration against the supplied brief. PASS only if everything "
            "under Must show is clearly visible and nothing under Must not show appears. "
            "Otherwise RETRY, list the problems and suggest a fix for the prompt."
        ),
        model_settings={"temperature": 0, "extra_body": {"response_format": response_format}},
    )

    sem = asyncio.Semaphore(4)
    lock = asyncio.Lock()

    async def one(order: dict[str, str]) -> None:
        child = order["id"]
        if child in done:
            return
        path = RUN / "pictures" / f"{child}.png"
        async with sem:
            tokens_in = tokens_out = 0
            try:
                run = await judge.run(
                    [brief_for(order), BinaryContent(data=path.read_bytes(), media_type="image/png")]
                )
                verdict = run.output.verdict
                problems = run.output.problems
                tokens_in = run.usage.input_tokens or 0
                tokens_out = run.usage.output_tokens or 0
            except (UnexpectedModelBehavior, Exception) as exc:
                verdict, problems = "UNPARSEABLE", [str(exc)[:200]]
            row = {
                "id": child,
                "verdict": verdict,
                "problems": problems,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
            }
            async with lock:
                with out_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row) + "\n")
                done[child] = row
                print(f"{len(done)}/200 {child} {verdict}", flush=True)

    await asyncio.gather(*(one(order) for order in orders))
    reviews = [done[order["id"]] for order in orders if order["id"] in done]
    accepted = sum(row["verdict"] == "PASS" for row in reviews)
    tokens_in = sum(row["tokens_in"] for row in reviews)
    tokens_out = sum(row["tokens_out"] for row in reviews)
    judge_usd = (tokens_in * JUDGE_IN + tokens_out * JUDGE_OUT) / 1e6
    ended = datetime.now(timezone.utc)
    wall_min = (ended - STARTED).total_seconds() / 60
    summary = {
        "records": 200,
        "completed_records": generation["completed_records"],
        "outcome": generation["outcome"],
        "job_ids": generation["job_ids"],
        "peak_parallel_jobs": generation["peak_parallel_jobs"],
        "actual_wall_min": round(wall_min, 1),
        "total_cost_usd": round(GPU_USD + judge_usd, 4),
        "gpu_cost_usd": GPU_USD,
        "judge_cost_usd": round(judge_usd, 4),
        "spot_usd_per_hour": 2.15,
        "price_date": "2026-12-21",
        "accepted_illustrations": accepted,
        "reviewed_illustrations": len(reviews),
        "completed_before_interruption": generation["completed_before_interruption"],
        "generated_on_resume": generation["generated_on_resume"],
        "regenerated_count": generation["regenerated_count"],
        "fingerprints_unchanged": generation["fingerprints_unchanged"],
        "min_pass_rate": 0.40,
        "pass_rate": round(accepted / len(reviews), 4) if reviews else None,
    }
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
