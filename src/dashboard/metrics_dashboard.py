"""
Monitoring dashboard for VoiceAgentAI.
Displays latency histogram, queries per minute, token usage, CPU, memory.
Uses matplotlib and can be run as script or imported for Streamlit.
"""
from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Optional: pull from metrics collector or Prometheus
def get_metrics_data(log_path: Optional[Path] = None) -> pd.DataFrame:
    """Load query log and return DataFrame for dashboard."""
    if log_path is None:
        log_path = Path(__file__).resolve().parent.parent.parent / "logs" / "voice_queries.json"
    if not log_path.exists():
        return pd.DataFrame(columns=["timestamp", "latency_ms", "tokens", "query"])
    import json
    with open(log_path) as f:
        rows = json.load(f)
    if not rows:
        return pd.DataFrame(columns=["timestamp", "latency_ms", "tokens", "query"])
    return pd.DataFrame(rows)


def plot_latency_histogram(df: pd.DataFrame, out_path: Optional[Path] = None) -> None:
    """Plot latency histogram (latency_ms)."""
    if df.empty or "latency_ms" not in df.columns:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df["latency_ms"].dropna(), bins=20, edgecolor="black", alpha=0.7)
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Count")
    ax.set_title("Voice Query Latency Histogram")
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=100)
    plt.close()


def plot_queries_per_minute(df: pd.DataFrame, out_path: Optional[Path] = None) -> None:
    """Plot queries per minute over time (if timestamp available)."""
    if df.empty or "timestamp" not in df.columns:
        return
    df = df.copy()
    df["ts"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["ts"])
    if df.empty:
        return
    df = df.set_index("ts").sort_index()
    qpm = df.resample("1min").size()
    fig, ax = plt.subplots(figsize=(8, 4))
    qpm.plot(ax=ax)
    ax.set_xlabel("Time")
    ax.set_ylabel("Queries per minute")
    ax.set_title("Voice Queries per Minute")
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=100)
    plt.close()


def plot_token_usage(df: pd.DataFrame, out_path: Optional[Path] = None) -> None:
    """Plot cumulative or per-query token usage."""
    if df.empty or "tokens" not in df.columns:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(df)), df["tokens"].fillna(0))
    ax.set_xlabel("Query index")
    ax.set_ylabel("Tokens")
    ax.set_title("Tokens per Query")
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=100)
    plt.close()


def plot_system_metrics(cpu: float, memory: float, out_path: Optional[Path] = None) -> None:
    """Plot current CPU and memory usage as bar chart."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["CPU %", "Memory %"], [cpu, memory], color=["#2ecc71", "#3498db"])
    ax.set_ylabel("Usage %")
    ax.set_title("System Metrics")
    ax.set_ylim(0, 100)
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=100)
    plt.close()


def generate_all_charts(
    log_path: Optional[Path] = None,
    metrics_dir: Optional[Path] = None,
) -> None:
    """Generate all dashboard charts and save to metrics_dir."""
    if metrics_dir is None:
        metrics_dir = Path(__file__).resolve().parent.parent.parent / "metrics"
    metrics_dir = Path(metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    df = get_metrics_data(log_path)
    plot_latency_histogram(df, metrics_dir / "latency_histogram.png")
    plot_queries_per_minute(df, metrics_dir / "qpm.png")
    plot_token_usage(df, metrics_dir / "tokens.png")
    try:
        from src.monitoring.system_metrics import get_cpu_usage, get_memory_usage
        plot_system_metrics(get_cpu_usage(), get_memory_usage(), metrics_dir / "system.png")
    except Exception:
        pass


if __name__ == "__main__":
    generate_all_charts()
