"""Slide-sized figures for the result tables (optional: needs the ``report`` extra, matplotlib).

One colour per condition in every figure (validated categorical slots 1-5: blue,
orange, aqua, yellow, magenta; aqua, yellow and magenta are below 3:1 on the surface,
so every bar carries a visible successes/attempts label and the tables are the table
view). A role without a slot is drawn in the neutral muted ink rather than failing. Outcome cells use the
reserved status colours and always carry a glyph or word, never colour alone.
"""

from __future__ import annotations

from pathlib import Path
import textwrap
from typing import Any, Mapping

from .tables import NOT_PLANNED, ROLE_LABELS, ROLES, outcome_text

CONDITION_COLORS = {"direct": "#2a78d6", "oeh_fast": "#eb6834", "oeh_hybrid": "#1baf7a", "oeh_review": "#eda100",
                    "oeh_hybrid_v4": "#e87ba4"}
SURFACE, INK, INK_2, MUTED, GRID, BASELINE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def condition_color(role: str) -> str:
    return CONDITION_COLORS.get(role, MUTED)
OUTCOME_FILL = {"success": "#0ca30c", "failure": "#d03b3b", "not_completed": "#e1e0d9",
                "missing": SURFACE, NOT_PLANNED: SURFACE}
OUTCOME_TEXT = {"success": "#ffffff", "failure": "#ffffff", "not_completed": INK,
                "missing": MUTED, NOT_PLANNED: MUTED}
BASES = (("planned", "All planned attempts"), ("judged", "Judged attempts only"))


def _text(value: Any) -> str:
    """Figure text: a `$` in a name must not switch matplotlib into mathtext."""
    return str(value).replace("$", r"\$")


def _pyplot():
    try:
        import matplotlib
    except ImportError:
        return None
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12,
        "axes.edgecolor": BASELINE, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "legend.frameon": False, "svg.hashsalt": "oeh-eval-tables", "svg.fonttype": "none"})
    return plt


def _save(fig, stem: Path) -> list[str]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    png, svg = stem.with_suffix(".png"), stem.with_suffix(".svg")
    fig.savefig(png, dpi=200, bbox_inches="tight", metadata={"Software": None})
    fig.savefig(svg, bbox_inches="tight", metadata={"Date": None})
    return [str(png), str(svg)]


def _caption(table: Mapping[str, Any]) -> str:
    parts = [f"{ROLE_LABELS[role]} = {' / '.join(table['conditions'][role]['display_names']) or 'not planned'}"
             for role in ROLES]
    return _text("\n".join(textwrap.wrap(" · ".join(parts), 130)))


def _percent_axis(ax, label: str = "Native success") -> None:
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel(label)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _bar(ax, x: float, width: float, role: str, successes: int, n: int, ci) -> None:
    if not n:
        ax.text(x, 0.02, "n=0", ha="center", va="bottom", fontsize=9, color=MUTED)
        return
    rate = successes / n
    ax.bar(x, rate, width, color=condition_color(role), linewidth=0, zorder=2)
    ax.errorbar(x, rate, yerr=[[rate - ci[0]], [ci[1] - rate]], color=INK_2, linewidth=1.2,
                capsize=4, capthick=1.2, zorder=3)
    ax.text(x, ci[1] + 0.025, f"{successes}/{n}", ha="center", va="bottom", fontsize=10, color=INK)


def _legend(fig_or_ax, **kwargs) -> None:
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=condition_color(role), label=ROLE_LABELS.get(role, role)) for role in ROLES]
    fig_or_ax.legend(handles=handles, **kwargs)


def _header(fig, title: str, subtitle: str) -> None:
    fig.text(0.01, 0.985, title, fontsize=14, color=INK, va="top")
    fig.text(0.01, 0.915, subtitle, fontsize=9, color=INK_2, va="top")


def success_figure(plt, table: Mapping[str, Any], stem: Path) -> list[str]:
    fig, ax = plt.subplots(figsize=(9, 5.6))
    width, step = 0.16, 0.2
    for group, (basis, label) in enumerate(BASES):
        for index, role in enumerate(ROLES):
            a = table["aggregates"][role]
            _bar(ax, group + (index - (len(ROLES) - 1) / 2) * step, width, role, a["successes"], a[basis], a[f"ci_{basis}"])
    ax.set_xticks([0, 1])
    ax.set_xticklabels([label for _, label in BASES])
    ax.set_xlim(-0.5, 1.5)
    _percent_axis(ax)
    cases = len(table["cases"])
    _header(fig, _text(f"{table['title']}: native success by condition ({cases} case{'s' if cases != 1 else ''})"),
            "Bars: success rate · whiskers: Wilson 95% CI · labels: successes/attempts.\n"
            "Planned basis counts every non-completed attempt as not-success.")
    _legend(fig, loc="upper left", ncol=3, fontsize=10, bbox_to_anchor=(0.01, 0.84), handlelength=1.2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.78))
    fig.text(0.01, 0.0, _caption(table), fontsize=8, color=INK_2, va="top")
    paths = _save(fig, stem)
    plt.close(fig)
    return paths


def outcome_figure(plt, table: Mapping[str, Any], stem: Path) -> list[str]:
    from matplotlib.patches import Patch, Rectangle
    rows = table["cases"]
    height = max(2.6, 0.55 * len(rows) + 1.9)
    fig, ax = plt.subplots(figsize=(10.5, height))
    gap = 0.04
    for y, row in enumerate(rows):
        for x, role in enumerate(ROLES):
            cell = row["cells"][role]
            kind = (cell["outcome"] if cell["judged"] else
                    cell["status"] if cell["status"] in {"missing", NOT_PLANNED} else "not_completed")
            ax.add_patch(Rectangle((x + gap, y + gap), 1 - 2 * gap, 1 - 2 * gap, facecolor=OUTCOME_FILL[kind],
                                   edgecolor=BASELINE if kind in {"missing", NOT_PLANNED} else "none",
                                   linewidth=0.8))
            text = _text(outcome_text(cell, table["scored"]).replace(" (native", "\n(native"))
            ax.text(x + 0.5, y + 0.5, text, ha="center", va="center", fontsize=10 if cell["judged"] else 9,
                    color=OUTCOME_TEXT[kind], fontweight="bold" if cell["judged"] else "normal")
    ax.set_xlim(0, len(ROLES))
    ax.set_ylim(len(rows), 0)
    ax.set_xticks([x + 0.5 for x in range(len(ROLES))])
    ax.set_xticklabels([ROLE_LABELS[role] for role in ROLES])
    ax.xaxis.tick_top()
    ax.set_yticks([y + 0.5 for y in range(len(rows))])
    ax.set_yticklabels([_text(f"{row['case_id']}" + (f"  ({row['domain']})" if row["domain"] else "") +
                              ("  · pilot" if row["case_role"] == "pilot" else "")) for row in rows], fontsize=10)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(_text(f"{table['title']}: native outcome per case and condition"), loc="left", color=INK, pad=30)
    handles = [Patch(facecolor=OUTCOME_FILL["success"], label="✓ success (judged)"),
               Patch(facecolor=OUTCOME_FILL["failure"], label="✗ failure (judged)"),
               Patch(facecolor=OUTCOME_FILL["not_completed"], label="not completed: status shown"),
               Patch(facecolor=SURFACE, edgecolor=BASELINE, label="missing / not planned")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.02), ncol=4, fontsize=9)
    fig.text(0.01, -0.06 if len(rows) > 3 else -0.12, _caption(table), fontsize=8, color=INK_2, va="top")
    paths = _save(fig, stem)
    plt.close(fig)
    return paths


def summary_figure(plt, tables: Mapping[str, Any], stem: Path) -> list[str]:
    items = [item for item in tables["summary"] if item["benchmark"] != "pooled"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True)
    width, step = 0.16, 0.2
    for ax, (basis, label) in zip(axes, BASES):
        for group, item in enumerate(items):
            for index, role in enumerate(ROLES):
                a = item["aggregates"][role]
                _bar(ax, group + (index - (len(ROLES) - 1) / 2) * step, width, role, a["successes"], a[basis], a[f"ci_{basis}"])
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels([_text(item["title"]) for item in items])
        ax.set_xlim(-0.5, len(items) - 0.5)
        _percent_axis(ax, "Native success" if basis == "planned" else "")
        ax.set_title(label, loc="left", color=INK, fontsize=12)
    fig.suptitle("Native success by benchmark and condition", x=0.01, y=0.99, ha="left", color=INK, fontsize=14)
    fig.text(0.01, 0.925, "Whiskers: Wilson 95% CI · labels: successes/attempts · left: every planned attempt, "
                          "non-completed = not-success; right: judged attempts only", fontsize=9, color=INK_2)
    _legend(fig, loc="upper right", ncol=3, fontsize=10, bbox_to_anchor=(0.99, 0.995), handlelength=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    paths = _save(fig, stem)
    plt.close(fig)
    return paths


def escalation_figure(plt, tables: Mapping[str, Any], stem: Path) -> list[str]:
    tables_with = [(name, table) for name, table in tables["benchmarks"].items() if table["escalation"]["episodes"]]
    labels, counts, denied = [], [], []
    for _, table in tables_with:
        esc = table["escalation"]
        for reason in sorted(set(esc["by_reason"]) | set(esc["denied_by_reason"])) or ["(none)"]:
            labels.append(_text(f"{table['title']} · {reason}"))
            counts.append(esc["by_reason"].get(reason, 0))
            denied.append(esc["denied_by_reason"].get(reason, 0))
    from matplotlib.ticker import MaxNLocator
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, max(3.6, 0.42 * len(labels) + 1.6)),
                                      gridspec_kw={"width_ratios": [1.35, 1]})
    color = CONDITION_COLORS["oeh_hybrid"]
    ys = list(range(len(labels)))
    left.barh(ys, counts, height=0.5, color=color, linewidth=0)
    left.barh(ys, denied, left=counts, height=0.5, color=color, alpha=0.35, linewidth=0)
    top = max([c + d for c, d in zip(counts, denied)] + [1])
    for y, (c, d) in enumerate(zip(counts, denied)):
        left.text(c + d + top * 0.015, y, f"{c}" + (f" (+{d} denied)" if d else ""), va="center", fontsize=10,
                  color=INK)
    left.set_yticks(ys)
    left.set_yticklabels(labels, fontsize=10)
    left.invert_yaxis()
    left.set_xlim(0, top * 1.25)
    left.xaxis.grid(True, color=GRID, linewidth=0.8)
    left.set_axisbelow(True)
    left.tick_params(length=0)
    left.set_xlabel("Escalations (all hybrid episodes); pale = denied by the call budget")
    left.set_title("Escalations by reason", loc="left", color=INK, fontsize=12)
    names = [_text(table["title"]) for _, table in tables_with]
    for y, (_, table) in enumerate(tables_with):
        calls = [item["codex_calls"] for item in table["escalation"]["per_episode"] if item["codex_calls"] is not None]
        right.scatter(calls, [y] * len(calls), s=64, color=color, edgecolor=SURFACE, linewidth=2, zorder=3)
        if calls:
            mean = sum(calls) / len(calls)
            right.plot([mean, mean], [y - 0.3, y + 0.3], color=INK, linewidth=2, zorder=2)
            right.text(mean, y - 0.36, f"mean {mean:.1f} (n={len(calls)})", ha="center", va="bottom", fontsize=9,
                       color=INK_2)
        unknown = len(table["escalation"]["per_episode"]) - len(calls)
        if unknown:
            right.text(0, y + 0.32, f"{unknown} episode(s) without a call count", fontsize=8, color=MUTED,
                       va="top")
    right.set_yticks(range(len(names)))
    right.set_yticklabels(names)
    right.set_ylim(len(names) - 0.5, -0.7)
    right.set_xlim(left=0)
    right.xaxis.set_major_locator(MaxNLocator(integer=True))
    left.xaxis.set_major_locator(MaxNLocator(integer=True))
    right.xaxis.grid(True, color=GRID, linewidth=0.8)
    right.set_axisbelow(True)
    right.tick_params(length=0)
    right.set_xlabel("Codex calls per hybrid episode (dots; bar = mean)")
    right.set_title("Codex calls per episode", loc="left", color=INK, fontsize=12)
    fig.suptitle(f"{ROLE_LABELS['oeh_hybrid']}: escalations and Codex usage", x=0.01, y=0.99, ha="left",
                 color=INK, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    paths = _save(fig, stem)
    plt.close(fig)
    return paths


def render_figures(tables: Mapping[str, Any], directory: Path) -> dict[str, Any]:
    """Write every figure the data supports; without matplotlib, say so and write none."""
    plt = _pyplot()
    if plt is None:
        return {"skipped": "matplotlib is not installed (pip install 'oeh-eval[report]'); tables were written "
                           "without figures", "written": []}
    written: list[str] = []
    for name, table in tables["benchmarks"].items():
        if table["cases"]:
            written += success_figure(plt, table, directory / f"{name}-success")
            written += outcome_figure(plt, table, directory / f"{name}-outcomes")
    if any(item["benchmark"] != "pooled" for item in tables["summary"]):
        written += summary_figure(plt, tables, directory / "summary-success")
    if any(table["escalation"]["episodes"] for table in tables["benchmarks"].values()):
        written += escalation_figure(plt, tables, directory / "hybrid-escalations")
    return {"skipped": None, "written": written}
