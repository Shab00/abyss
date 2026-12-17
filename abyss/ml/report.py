"""Phase 4 Session 7: ML vs rules-based chart and feature importance report.

Pieces used by scripts/ml_comparison_report.py:
    plot_net_pnl_through_day   net P&L over the test day: ML vs baseline vs controls
    plot_net_pnl_bars          end-of-day net P&L, all strategies, coloured by kind
    importance_section         top-20 importance per model (gain / ANOVA F)
    correlation_heatmap        correlation of the midprice model's top-20 features
    shap_importance            mean |SHAP| from LightGBM's built-in TreeSHAP
                               (pred_contrib=True; no extra dependency)
    write_ml_report            assemble the HTML page
"""
from __future__ import annotations

import base64
import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

KIND_COLORS = {"rules": "#7f7f7f", "ml": "#9467bd", "control": "#ff7f0e", "baseline": "#1f77b4"}


def fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _img(b64: str, alt: str) -> str:
    return f'<img src="data:image/png;base64,{b64}" alt="{alt}">'


# ---------------------------------------------------------------------------
# ML vs rules charts
# ---------------------------------------------------------------------------

def net_pnl_curve(result, maker_fee_bps: float, taker_fee_bps: float) -> pd.DataFrame:
    """Net P&L through the day: engine gross (realized + mark) minus fees paid so far."""
    eq = result.equity
    if eq is None or len(eq) == 0:
        return pd.DataFrame(columns=["recv_ts_ns", "net"])
    eq = eq.sort_values("recv_ts_ns")[["recv_ts_ns", "total_pnl"]].copy()
    f = result.fills
    if len(f):
        f = f.sort_values("recv_ts_ns").copy()
        bps = f["is_maker"].map({True: maker_fee_bps, False: taker_fee_bps}).astype(float)
        f["cum_fee"] = (f["notional"].astype(float) * bps / 1e4).cumsum()
        eq = pd.merge_asof(eq, f[["recv_ts_ns", "cum_fee"]], on="recv_ts_ns", direction="backward")
        eq["cum_fee"] = eq["cum_fee"].fillna(0.0)
    else:
        eq["cum_fee"] = 0.0
    eq["net"] = eq["total_pnl"] - eq["cum_fee"]
    return eq[["recv_ts_ns", "net"]]


def plot_net_pnl_through_day(runs: list[tuple[str, str, object]], maker_fee_bps: float,
                             taker_fee_bps: float, title: str) -> str:
    """runs: (label, kind, BacktestResult). Controls drawn thin."""
    fig, ax = plt.subplots(figsize=(12, 4.5))
    t0 = None
    for label, kind, res in runs:
        c = net_pnl_curve(res, maker_fee_bps, taker_fee_bps)
        if c.empty:
            continue
        t0 = c["recv_ts_ns"].iloc[0] if t0 is None else min(t0, c["recv_ts_ns"].iloc[0])
    for label, kind, res in runs:
        c = net_pnl_curve(res, maker_fee_bps, taker_fee_bps)
        if c.empty:
            continue
        hours = (c["recv_ts_ns"] - t0) / 3.6e12
        ax.plot(hours, c["net"], label=label, color=KIND_COLORS.get(kind, "#333"),
                linewidth=0.9 if kind == "control" else 1.8,
                alpha=0.6 if kind == "control" else 1.0)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlabel("Hours into the test day")
    ax.set_ylabel("Net P&L (USD, after fees)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    return fig_to_base64(fig)


def plot_net_pnl_bars(rows: pd.DataFrame, title: str) -> str:
    """rows: label, kind, net_usd, fills — sorted by net."""
    r = rows.sort_values("net_usd")
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(r) + 1.2))
    ax.barh(r["label"], r["net_usd"], color=[KIND_COLORS.get(k, "#333") for k in r["kind"]])
    for y, (v, n) in enumerate(zip(r["net_usd"], r["fills"])):
        ax.text(v, y, f"  ${v:+.2f}  ({n:,} fills)  ", va="center",
                ha="left" if v >= 0 else "right", fontsize=8)
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_xlabel("Net P&L on the test day (USD)")
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="x")
    lim = max(1.0, r["net_usd"].abs().max()) * 1.6
    ax.set_xlim(-lim, lim)
    return fig_to_base64(fig)


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------

def load_importance(model_dir: Path) -> Optional[pd.Series]:
    p = Path(model_dir) / "importance.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, index_col=0)
    return df.iloc[:, 0].sort_values(ascending=False)


def plot_importance(imp: pd.Series, title: str, xlabel: str, top: int = 20) -> str:
    s = imp.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(s) + 1.0))
    ax.barh(s.index, s.values, color="#9467bd")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="x")
    return fig_to_base64(fig)


def correlation_heatmap(df: pd.DataFrame, features: list[str], title: str) -> str:
    corr = df[features].corr(method="spearman").to_numpy()
    n = len(features)
    fig, ax = plt.subplots(figsize=(0.42 * n + 3, 0.42 * n + 2))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n), features, rotation=90, fontsize=7)
    ax.set_yticks(range(n), features, fontsize=7)
    for i in range(n):
        for j in range(n):
            if abs(corr[i, j]) >= 0.7 and i != j:
                ax.text(j, i, f"{corr[i, j]:.1f}", ha="center", va="center", fontsize=5,
                        color="white" if abs(corr[i, j]) > 0.85 else "black")
    fig.colorbar(im, ax=ax, fraction=0.04)
    ax.set_title(title)
    return fig_to_base64(fig)


def shap_importance(booster, x: np.ndarray, feature_names: list[str],
                    num_iteration: Optional[int] = None) -> pd.Series:
    """Mean |SHAP| per feature, normalised to shares (LightGBM TreeSHAP)."""
    contrib = booster.predict(x, pred_contrib=True, num_iteration=num_iteration)
    contrib = np.asarray(contrib)[:, :-1]          # last column = expected value
    s = pd.Series(np.abs(contrib).mean(axis=0), index=feature_names).sort_values(ascending=False)
    return s / s.sum() if s.sum() > 0 else s


def importance_table(gain: pd.Series, shap: Optional[pd.Series], top: int = 20) -> str:
    rows = ""
    for rank, (feat, g) in enumerate(gain.head(top).items(), 1):
        sh = f"{shap.get(feat, 0.0):.4f}" if shap is not None else "—"
        srank = (f"{list(shap.index).index(feat) + 1}" if shap is not None and feat in shap.index else "—")
        rows += f"<tr><td>{rank}</td><td>{feat}</td><td class='num'>{g:.4f}</td><td class='num'>{sh}</td><td class='num'>{srank}</td></tr>"
    return ("<table><tr><th>#</th><th>Feature</th><th class='num'>Gain share</th>"
            "<th class='num'>|SHAP| share</th><th class='num'>SHAP rank</th></tr>" + rows + "</table>")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

CSS = """
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
       max-width: 1200px; margin: 2em auto; padding: 0 1em; color: #222; }
h1 { border-bottom: 3px solid #9467bd; padding-bottom: 0.3em; }
h2 { color: #9467bd; margin-top: 2em; border-bottom: 1px solid #ddd; padding-bottom: 0.3em; }
h3 { margin-top: 1.5em; }
table { border-collapse: collapse; width: 100%; margin: 1em 0; }
th, td { text-align: left; padding: 0.4em 0.8em; border-bottom: 1px solid #eee; }
th { background: #f5f5f5; font-weight: 600; }
td.num, th.num { text-align: right; font-family: monospace; }
img { max-width: 100%; margin: 1em 0; border: 1px solid #eee; }
.summary { padding: 1em; background: #f9f9f9; border-left: 4px solid #9467bd; margin: 1em 0; }
.note { color: #666; font-size: 0.9em; }
.footer { margin-top: 3em; padding-top: 1em; border-top: 1px solid #ddd; color: #999; font-size: 0.85em; }
"""


def write_ml_report(output_path: Path, title: str, sections: list[tuple[str, str]],
                    summary_html: str = "") -> None:
    generated = datetime.now(timezone.utc).isoformat()
    body = "".join(f"<h2>{h}</h2>\n{content}\n" for h, content in sections)
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>{CSS}</style></head><body>
<h1>{title}</h1>
<p>Generated: {generated}</p>
{f'<div class="summary">{summary_html}</div>' if summary_html else ''}
{body}
<div class="footer">ABYSS Phase 4 · Generated {generated} · All figures simulated.</div>
</body></html>"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html)
