"""
Ingot Miner CLI — manual override commands.

Usage:
    python cli.py status
    python cli.py check-king
    python cli.py run-strategy scale_optim --base-gguf model.gguf
    python cli.py submit --experiment-id 42
    python cli.py experiments [--status completed] [--limit 20]
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import click
from loguru import logger

from agents.base import load_config, EventBus
from db.store import Store


def _store(config: dict) -> Store:
    db_path = config.get("paths", {}).get("db_path", "ingot_miner.db")
    return Store(db_path)


@click.group()
@click.option("--config", default="config/miner.yaml", help="Config file path")
@click.pass_context
def cli(ctx: click.Context, config: str) -> None:
    """Ingot Miner CLI — manual overrides for the autonomous mining system."""
    ctx.ensure_object(dict)
    ctx.obj["config"] = load_config(config)
    ctx.obj["store"] = _store(ctx.obj["config"])


@cli.command()
@click.pass_context
def status(ctx: click.Context) -> None:
    """Show current system status."""
    store = ctx.obj["store"]
    config = ctx.obj["config"]

    # King
    king = store.latest_king()
    if king:
        click.echo(f"King: {king.king_name} (KL={king.king_kl:.4f}, observed={king.observed_at})")
        if king.domain_kls:
            click.echo("  Domain KLs:")
            for d, kl in sorted(king.domain_kls.items(), key=lambda x: -x[1]):
                click.echo(f"    {d}: {kl:.4f}")
    else:
        click.echo("King: not observed yet")

    # Orchestrator state
    agent_state = store.load_agent_state("orchestrator")
    if agent_state:
        click.echo(f"Phase: {agent_state.get('phase', 'unknown')}")

    # Recent experiments
    exps = store.list_experiments(limit=5)
    if exps:
        click.echo(f"\nRecent experiments ({len(exps)}):")
        for exp in exps:
            click.echo(
                f"  #{exp.id} [{exp.status}] {exp.strategy} "
                f"smoke_kl={exp.smoke_kl or 'N/A'} flips={exp.codes_flipped or 0}"
            )

    # Submissions
    subs = store.list_submissions(limit=5)
    if subs:
        click.echo(f"\nRecent submissions ({len(subs)}):")
        for sub in subs:
            click.echo(
                f"  #{sub.id} [{sub.status}] exp={sub.experiment_id} "
                f"smoke_kl={sub.smoke_kl:.4f} king_kl={sub.king_kl_at_submit:.4f}"
            )


@cli.command("check-king")
@click.pass_context
def check_king(ctx: click.Context) -> None:
    """Fetch and display the current king from the API."""
    from agents.scout import ScoutAgent

    config = ctx.obj["config"]
    store = ctx.obj["store"]
    bus = EventBus()
    scout = ScoutAgent(config, bus, store)

    async def _run():
        await scout.run_once()

    asyncio.run(_run())

    king = store.latest_king()
    if king:
        click.echo(f"King: {king.king_name}")
        click.echo(f"KL: {king.king_kl:.6f}")
        if king.domain_kls:
            click.echo("Domain KLs:")
            for d, kl in sorted(king.domain_kls.items(), key=lambda x: -x[1]):
                click.echo(f"  {d}: {kl:.6f}")
    else:
        click.echo("No king detected")


@cli.command("run-strategy")
@click.argument("strategy_name")
@click.option("--base-gguf", required=True, type=click.Path(exists=True))
@click.option("--teacher-dir", type=click.Path(exists=True))
@click.option("--data", "data_path", type=click.Path(exists=True))
@click.option("--prev-delta", type=click.Path(exists=True))
@click.option("--work-dir", type=click.Path(), default=None)
@click.pass_context
def run_strategy(
    ctx: click.Context,
    strategy_name: str,
    base_gguf: str,
    teacher_dir: str | None,
    data_path: str | None,
    prev_delta: str | None,
    work_dir: str | None,
) -> None:
    """Run a single training strategy manually."""
    from strategies.composite import STRATEGY_CLASSES

    config = ctx.obj["config"]
    store = ctx.obj["store"]

    cls = STRATEGY_CLASSES.get(strategy_name)
    if cls is None:
        click.echo(f"Unknown strategy: {strategy_name}")
        click.echo(f"Available: {', '.join(STRATEGY_CLASSES.keys())}")
        sys.exit(1)

    strategy = cls(config)
    exp_id = store.create_experiment(
        strategy=strategy_name,
        base_gguf=base_gguf,
    )
    click.echo(f"Created experiment #{exp_id}")

    async def _run():
        result = await strategy.run(
            base_gguf=Path(base_gguf),
            teacher_dir=Path(teacher_dir) if teacher_dir else Path("models/teacher"),
            data_path=Path(data_path) if data_path else None,
            prev_delta=Path(prev_delta) if prev_delta else None,
            work_dir=Path(work_dir) if work_dir else None,
        )
        return result

    result = asyncio.run(_run())

    store.update_experiment(
        exp_id,
        status="completed" if result.success else "failed",
        output_path=result.output_path,
        train_kl=result.train_kl,
        holdout_kl=result.holdout_kl,
        smoke_kl=result.smoke_kl,
        codes_flipped=result.codes_flipped,
        gpu_hours=result.gpu_hours,
    )

    if result.success:
        click.echo(f"Strategy succeeded: {result.output_path}")
        click.echo(f"  Codes flipped: {result.codes_flipped}")
        if result.holdout_kl:
            click.echo(f"  Holdout KL: {result.holdout_kl:.6f}")
    else:
        click.echo(f"Strategy failed: {result.error}")
        sys.exit(1)


@cli.command("submit")
@click.option("--experiment-id", required=True, type=int)
@click.pass_context
def submit(ctx: click.Context, experiment_id: int) -> None:
    """Manually submit an experiment's model."""
    store = ctx.obj["store"]
    config = ctx.obj["config"]

    exp = store.get_experiment(experiment_id)
    if exp is None:
        click.echo(f"Experiment #{experiment_id} not found")
        sys.exit(1)

    if not exp.output_path:
        click.echo(f"Experiment #{experiment_id} has no output path")
        sys.exit(1)

    king = store.latest_king()
    king_kl = king.king_kl if king else 0

    bus = EventBus()
    from agents.submitter import SubmitterAgent
    submitter = SubmitterAgent(config, bus, store)

    # Queue the submission
    bus.publish(
        __import__("agents.base", fromlist=["Event"]).Event(
            name="submit_ready",
            data={
                "experiment_id": experiment_id,
                "model_path": exp.output_path,
                "smoke_kl": exp.smoke_kl or 0,
                "king_kl": king_kl,
            },
        )
    )

    async def _run():
        await submitter.run_once()

    asyncio.run(_run())
    click.echo("Submission initiated. Check status with: python cli.py status")


@cli.command()
@click.option("--status", "filter_status", type=str, default=None)
@click.option("--limit", type=int, default=20)
@click.pass_context
def experiments(ctx: click.Context, filter_status: str | None, limit: int) -> None:
    """List experiments."""
    store = ctx.obj["store"]
    exps = store.list_experiments(status=filter_status, limit=limit)

    if not exps:
        click.echo("No experiments found")
        return

    click.echo(f"{'ID':>5} {'Status':<12} {'Strategy':<20} {'Smoke KL':>10} {'Flips':>8} {'GPU h':>7}")
    click.echo("-" * 70)
    for exp in exps:
        click.echo(
            f"{exp.id:>5} {exp.status:<12} {exp.strategy:<20} "
            f"{exp.smoke_kl or 0:>10.4f} {exp.codes_flipped or 0:>8} "
            f"{exp.gpu_hours:>7.2f}"
        )


def main() -> None:
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    cli()


if __name__ == "__main__":
    main()
