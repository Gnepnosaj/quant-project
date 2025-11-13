from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT_DIR / "report"


def _ensure_dir(path: Path | None = None) -> Path:
    target = path or REPORT_DIR
    target.mkdir(parents=True, exist_ok=True)
    return target


def _save_fig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_equity(equity: pd.Series, top_n: int, costs_bps: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(equity.index, equity.values, label="Net Equity", color="#005f73")
    ax.set_title(f"Equity Curve | Top-{top_n} | Costs {costs_bps:.1f} bps")
    ax.set_ylabel("Cumulative return (x)")
    ax.grid(alpha=0.3, linestyle="--", linewidth=0.7)
    ax.legend(loc="upper left")
    _save_fig(path)


def plot_drawdown(drawdown: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.fill_between(drawdown.index, drawdown.values, 0, color="#bb3e03", alpha=0.6)
    ax.set_title("Drawdown")
    ax.set_ylabel("Drawdown")
    ax.grid(alpha=0.3, linestyle="--", linewidth=0.7)
    _save_fig(path)


def plot_turnover(turnover: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(turnover.index, turnover.values, color="#94d2bd")
    ax.set_title("Daily Turnover")
    ax.set_ylabel("Turnover (sum abs weights)")
    ax.grid(alpha=0.3, linestyle="--", linewidth=0.7)
    _save_fig(path)


def plot_annual_heatmap(net: pd.Series, path: Path) -> None:
    annual = ((1.0 + net).groupby(net.index.year).prod() - 1.0).to_frame(name="return")

    if annual.empty:
        fig, ax = plt.subplots(figsize=(4, 2))
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        ax.axis("off")
        _save_fig(path)
        return

    data = annual["return"].values.reshape(-1, 1)
    vmax = np.nanmax(np.abs(data))
    vmax = vmax if np.isfinite(vmax) and vmax > 0 else 0.5

    fig, ax = plt.subplots(figsize=(3, max(2, 0.5 * len(annual) + 1)))
    im = ax.imshow(
        data,
        cmap="RdYlGn",
        aspect="auto",
        vmin=-vmax,
        vmax=vmax,
    )
    ax.set_xticks([0])
    ax.set_xticklabels(["Return"])
    ax.set_yticks(range(len(annual)))
    ax.set_yticklabels(annual.index.astype(str))
    ax.set_title("Annual Returns Heatmap")

    for idx, value in enumerate(annual["return"].values):
        ax.text(0, idx, f"{value:.1%}", ha="center", va="center", color="black", fontsize=9)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _save_fig(path)


def save_summary_csv(metrics_dict: Dict[str, float], path: Path) -> None:
    df = pd.DataFrame([metrics_dict])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def generate_report_assets(
    results: Dict[str, pd.Series],
    metrics_dict: Dict[str, float],
    top_n: int,
    costs_bps: float,
    output_dir: Path | None = None,
) -> Dict[str, Path]:
    out_dir = _ensure_dir(output_dir)
    paths = {
        "equity": out_dir / "equity.png",
        "drawdown": out_dir / "drawdown.png",
        "turnover": out_dir / "turnover.png",
        "annual_heatmap": out_dir / "annual_heatmap.png",
        "summary": out_dir / "summary.csv",
    }

    plot_equity(results["equity"], top_n, costs_bps, paths["equity"])
    plot_drawdown(results["drawdown"], paths["drawdown"])
    plot_turnover(results["turnover"], paths["turnover"])
    plot_annual_heatmap(results["net"], paths["annual_heatmap"])
    save_summary_csv(metrics_dict, paths["summary"])

    return paths
