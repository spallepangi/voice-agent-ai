#!/usr/bin/env python3
"""
Run monitoring dashboard (generate charts and optionally serve).
Usage: from voice-agent-ai directory:
  PYTHONPATH=. python scripts/run_monitoring.py
"""
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.dashboard.metrics_dashboard import generate_all_charts


def main():
    generate_all_charts()
    print("Charts written to metrics/")


if __name__ == "__main__":
    main()
