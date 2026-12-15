"""Homework 2: Byte Brew media agent.

The loop lives in ../code/review_loop.py (plan, keyframe, judge, video, trace).
This script saves the bad keyframe, runs the fixture recovery and the normal run,
and copies events.jsonl plus the video out of the gitignored runs folder.

Offline, no credits. Scripted judge, placeholder image and video:

    uv run python 02-multi-agent-media-workflows/homework/run_homework.py --fake

Live, after 02-multi-agent-media-workflows/code/.env has the Token Factory key
and both Endpoints are RUNNING. Prices are USD per hour and USD per 1M tokens,
from the Nebius pages on the day you run. The fixture run is budget-capped so
it stops after PASS and does not spend a video; the normal run makes the video.

    uv run python 02-multi-agent-media-workflows/homework/run_homework.py \
        --image-gpu-price 0.75 --video-gpu-price 4.50 \
        --llm-price-in 0.25 --llm-price-out 0.75
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import typer
from PIL import Image, ImageDraw, ImageFont

HOMEWORK = Path(__file__).resolve().parent
CODE = HOMEWORK.parent / "code"
RUNS = CODE / "runs" / "02-multi-agent-media-workflows"
WIDTH, HEIGHT = 832, 480

LIVE_KEYS = (
    "NEBIUS_API_KEY",
    "SANA_BASE_URL",
    "SANA_TOKEN",
    "SANA_ENDPOINT_ID",
    "WAN22_I2V_BASE_URL",
    "WAN22_I2V_TOKEN",
    "WAN22_I2V_ENDPOINT_ID",
)


def make_fixture(path: Path) -> None:
    """A 832x480 keyframe that fails the brief: developer and laptop, no cup, readable code."""
    image = Image.new("RGB", (WIDTH, HEIGHT), (22, 24, 38))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 300, WIDTH, HEIGHT), fill=(72, 52, 36))
    draw.rectangle((0, 0, WIDTH, 300), fill=(18, 22, 40))
    draw.ellipse((300, 70, 430, 200), fill=(214, 176, 148))
    draw.polygon([(330, 190), (250, 340), (490, 340)], fill=(36, 52, 92))
    draw.rectangle((500, 220, 780, 340), fill=(28, 28, 32))
    draw.rectangle((518, 236, 762, 318), fill=(186, 214, 176))
    font = _font(28)
    draw.text((532, 258), "def main():", fill=(12, 40, 16), font=font)
    path.write_bytes(_png(image))


def _font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _png(image: Image.Image) -> bytes:
    import io

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def missing_live_keys() -> list[str]:
    """Keys still absent from code/.env. Does not print values."""
    env: dict[str, str] = {}
    path = CODE / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                env[key.strip()] = value.strip()
    return [key for key in LIVE_KEYS if not env.get(key)]


def run_dirs() -> set[str]:
    if not RUNS.exists():
        return set()
    return {path.name for path in RUNS.iterdir() if path.is_dir()}


def run_loop(
    *,
    fake: bool,
    fixture: Path | None,
    budget_usd: float,
    image_gpu_price: float | None,
    video_gpu_price: float | None,
    llm_price_in: float | None,
    llm_price_out: float | None,
) -> Path:
    """Run review_loop.py once and return the new run folder."""
    before = run_dirs()
    command = [
        sys.executable,
        str(CODE / "review_loop.py"),
        "--brief",
        str(HOMEWORK / "brief.yaml"),
        "--rubric",
        str(HOMEWORK / "rubric.yaml"),
        "--budget-usd",
        str(budget_usd),
    ]
    if fake:
        command.append("--fake")
    if fixture is not None:
        command.extend(["--fixture", str(fixture)])
    if image_gpu_price is not None:
        command.extend(["--image-gpu-price", str(image_gpu_price)])
    if video_gpu_price is not None:
        command.extend(["--video-gpu-price", str(video_gpu_price)])
    if llm_price_in is not None and llm_price_out is not None:
        command.extend(
            ["--llm-price-in", str(llm_price_in), "--llm-price-out", str(llm_price_out)]
        )
    subprocess.run(command, cwd=CODE, check=True)
    created = run_dirs() - before
    if len(created) != 1:
        raise RuntimeError(f"expected one new run folder, found {sorted(created)}")
    return RUNS / next(iter(created))


def publish(run: Path, name: str, *, publish_final: bool) -> Path:
    """Copy the trace, metrics and video to homework/submission/<name>/."""
    dest = HOMEWORK / "submission" / name
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for filename in ("events.jsonl", "metrics.json"):
        shutil.copy2(run / filename, dest / filename)
    videos = sorted(run.glob("video-*.mp4"))
    if videos:
        shutil.copy2(videos[-1], dest / "video.mp4")
        if name == "normal" and publish_final:
            shutil.copy2(videos[-1], HOMEWORK / "final_video.mp4")
    if name == "normal":
        shutil.copy2(dest / "events.jsonl", HOMEWORK / "events.jsonl")
    if name == "fixture":
        shutil.copy2(dest / "events.jsonl", HOMEWORK / "fixture_events.jsonl")
    return dest


def judge_verdicts(events_path: Path) -> list[tuple[int | None, str]]:
    rows = []
    for line in events_path.read_text().splitlines():
        event = json.loads(line)
        if event.get("kind") == "judge" and event.get("verdict"):
            rows.append((event.get("attempt"), event["verdict"]))
    return rows


def check_trace(events_path: Path) -> None:
    subprocess.run([sys.executable, str(CODE / "check_trace.py"), str(events_path)], cwd=CODE, check=True)


def write_offline_notes(fixture_verdicts: list[tuple[int | None, str]], metrics: dict) -> None:
    """Q1-Q4 are design answers. Q5-Q9 from an offline run are not the submission numbers."""
    cost = metrics.get("cost_by_step") or {}
    notes = HOMEWORK / "submission" / "OFFLINE.md"
    notes.write_text(
        "\n".join(
            [
                "# Homework 2 notes",
                "",
                "The run below used `--fake`: a scripted judge and placeholder GPU tools.",
                "Submit Q5-Q9 from the live normal run (`fixture_run` is false in metrics.json).",
                "The fixture run does not count toward marginal cost.",
                "",
                "## Question 1",
                "",
                "Hybrid. The stages are fixed in code: plan, keyframe, judge, then video only after PASS.",
                "The generator is the only step that chooses a tool, and code maps the judge scores to PASS, RETRY or WEAK.",
                "That keeps a bad first keyframe from becoming a paid video.",
                "",
                "## Question 2",
                "",
                "Sana",
                "",
                "## Question 3",
                "",
                "Plain Python functions",
                "",
                "## Question 4",
                "",
                f"Expected RETRY. Offline judge verdicts: {fixture_verdicts}",
                "",
                "## Offline normal-run metrics (do not submit as the billed run)",
                "",
                f"- stop: {metrics.get('stop_reason')}",
                f"- steps (model requests and tool calls): {metrics.get('steps')}",
                f"- keyframe generations: {metrics.get('attempts', {}).get('keyframe')}",
                f"- marginal cost USD: {metrics.get('marginal_cost_usd')}",
                f"- cost by step: {cost}",
                f"- rejected share: {metrics.get('rejected_share')}",
                "",
            ]
        )
    )


def main(
    fake: bool = typer.Option(False, help="Scripted models and placeholder GPU tools. No credits."),
    which: str = typer.Option("both", help="fixture, normal, or both"),
    image_gpu_price: float | None = typer.Option(None, help="USD/h of the Sana GPU"),
    video_gpu_price: float | None = typer.Option(None, help="USD/h of the Wan GPU"),
    llm_price_in: float | None = typer.Option(None, help="USD per 1M input tokens"),
    llm_price_out: float | None = typer.Option(None, help="USD per 1M output tokens"),
    budget_usd: float = typer.Option(2.0, help="GPU budget for the normal run"),
) -> None:
    """Run the Byte Brew homework loop and publish the traces."""
    if which not in {"fixture", "normal", "both"}:
        raise typer.BadParameter("which must be fixture, normal, or both")
    if not fake:
        missing = missing_live_keys()
        if missing:
            typer.echo("Live run needs these keys in 02-multi-agent-media-workflows/code/.env:")
            for key in missing:
                typer.echo(f"  {key}")
            typer.echo("Start Sana and Wan, stop them when the run finishes, then rerun without --fake.")
            raise typer.Exit(2)
        if image_gpu_price is None or video_gpu_price is None:
            typer.echo("Pass --image-gpu-price and --video-gpu-price (USD/h) or the trace charges $0.")
            raise typer.Exit(2)

    fixture_path = HOMEWORK / "fixture_keyframe.png"
    # Keep a Sana-made fixture if you replace the drawing. A vision judge may call a diagram WEAK.
    if not fixture_path.exists():
        make_fixture(fixture_path)
    opened = Image.open(fixture_path)
    if opened.size != (WIDTH, HEIGHT):
        raise typer.Exit(f"fixture is {opened.size}, video model expects {WIDTH}x{HEIGHT}")

    prices = dict(
        image_gpu_price=image_gpu_price,
        video_gpu_price=video_gpu_price,
        llm_price_in=llm_price_in,
        llm_price_out=llm_price_out,
    )
    fixture_verdicts: list[tuple[int | None, str]] = []
    if which in {"fixture", "both"}:
        # Live: reserve room for keyframe retries only, so this run does not spend a video.
        fixture_budget = budget_usd if fake or video_gpu_price is None else min(budget_usd, 0.05)
        folder = run_loop(fake=fake, fixture=fixture_path, budget_usd=fixture_budget, **prices)
        dest = publish(folder, "fixture", publish_final=False)
        check_trace(dest / "events.jsonl")
        fixture_verdicts = judge_verdicts(dest / "events.jsonl")
        if not fixture_verdicts or fixture_verdicts[0][1] != "RETRY":
            raise typer.Exit(f"fixture judge did not start with RETRY: {fixture_verdicts}")
        if "PASS" not in [verdict for _, verdict in fixture_verdicts]:
            raise typer.Exit(f"fixture loop did not reach PASS: {fixture_verdicts}")
        typer.echo(f"Fixture recovery: {fixture_verdicts}")

    if which in {"normal", "both"}:
        folder = run_loop(fake=fake, fixture=None, budget_usd=budget_usd, **prices)
        dest = publish(folder, "normal", publish_final=not fake)
        check_trace(dest / "events.jsonl")
        metrics = json.loads((dest / "metrics.json").read_text())
        verdicts = judge_verdicts(dest / "events.jsonl")
        typer.echo(f"Normal run: {verdicts} steps={metrics.get('steps')} cost={metrics.get('marginal_cost_usd')}")
        if fake:
            write_offline_notes(fixture_verdicts, metrics)


if __name__ == "__main__":
    typer.run(main)
