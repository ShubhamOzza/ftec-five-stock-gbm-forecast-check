"""Write reports/card.json, the portfolio card, from results.json. The thumbnail draws the histogram of the percentile
at which the actual price landed in the rolling forecasts, so the card carries no typed number.

    python tools/make_card.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

DESC = ("Five stocks' daily log returns from 2023 to 2025 fail every normality test, with "
        "{{results.prose.beyond3_ratio_min:.1f}} to {{results.prose.beyond3_ratio_max:.1f}} times the normal rate of "
        "extreme days. Yet a normal 30-day price simulation, its drift corrected from my submitted R script, held the "
        "actual price inside its 90% band {{results.rolling.cover_normal:.0%}} of the time over "
        "{{results.rolling.n:,}} rolling forecasts, and a bootstrap of real returns did no better.")


def thumb() -> str:
    roll = pd.read_csv(ROOT / "reports" / "rolling_forecasts.csv")
    counts, _ = np.histogram(roll["pit_normal"], bins=10, range=(0, 1))
    scale = 110 / counts.max()
    parts = ['<svg viewBox="0 0 320 160" preserveAspectRatio="none">',
             '<text x="160" y="16" font-family="IBM Plex Mono,monospace" font-size="8.5" fill="rgba(20,30,20,.45)" '
             'text-anchor="middle">WHERE THE ACTUAL PRICE LANDED</text>',
             '<line x1="20" y1="140" x2="300" y2="140" stroke="#9aa5b1" stroke-width="0.8"/>']
    for i, c in enumerate(counts):
        h = c * scale
        parts.append(f'<rect x="{30 + i * 27}" y="{140 - h:.1f}" width="21" height="{h:.1f}" rx="3" fill="#1F5C3E"/>')
    flat = 140 - len(roll) / 10 * scale
    parts.append(f'<line x1="20" y1="{flat:.1f}" x2="300" y2="{flat:.1f}" stroke="#B5432F" stroke-width="1" stroke-dasharray="4 3"/>')
    return "".join(parts) + "</svg>"


if __name__ == "__main__":
    ctx = load_context(ROOT)
    card = {"tag": "Course project",
            "title": "Are Daily Returns Normal, and Does a Normal 30-Day Simulation Still Work?",
            "desc": render_text(DESC, ctx),
            "stack": ["Python", "Monte Carlo", "Bootstrap", "yfinance", "R"],
            "page": "projects/ftec-five-stock-gbm-forecast-check.html",
            "thumb": thumb()}
    out = ROOT / "reports" / "card.json"
    out.write_text(json.dumps(card, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out.relative_to(ROOT))
