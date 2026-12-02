"""
scenarios.py - run pessimistic / base / optimistic and save tables + charts.

Run:  python scenarios.py
Writes to outputs/:
    scenario_monthly.csv      month-by-month results for each scenario
    scenario_summary.csv      the headline numbers for PRD chapters 1-5
    adoption_curve.png        active students and UMKM over time
    umkm_income.png           monthly UMKM income recovered
    student_saving.png        monthly saving per active student
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

import model as m

ORDER = ["pess", "base", "opt"]


def run_all(raw):
    """Run the three scenarios. Returns {name: (outputs, headline)}."""
    results = {}
    for name in ORDER:
        out = m.simulate(m.scenario_params(raw, name))
        results[name] = (out, m.headline(out))
    return results


def save_tables(results):
    monthly = []
    for name in ORDER:
        df = m.monthly_frame(results[name][0])
        df.insert(0, "scenario", m.LABELS[name])
        df["phase"] = df["month"].map(lambda t: "Proyek (RAB)" if t <= 12 else "Lanjutan (ilustratif)")
        monthly.append(df)
    pd.concat(monthly).to_csv(m.OUT_DIR / "scenario_monthly.csv", index=False)

    summary = pd.DataFrame(
        {m.LABELS[n]: {k: float(v[0]) for k, v in results[n][1].items()} for n in ORDER}
    )
    summary.index.name = "metric"
    summary.to_csv(m.OUT_DIR / "scenario_summary.csv")
    return summary


def line_chart(results, column, ylabel, title, fname, formatter=None, log=None):
    """One line per scenario, labelled at the line end (no colour-only reading)."""
    fig, ax = m.new_figure()
    for name in ORDER:
        df = m.monthly_frame(results[name][0]).head(12)
        ax.plot(df["month"], df[column], color=m.COLORS[name], linewidth=2,
                label=m.LABELS[name])
        ax.annotate(m.LABELS[name], (df["month"].iloc[-1], df[column].iloc[-1]),
                    xytext=(6, 0), textcoords="offset points", va="center",
                    color=m.INK, fontsize=9)
    m.style_axes(ax, ylabel=ylabel, xlabel=m.XLAB, title=title)
    ax.set_xlim(1, 12)
    ax.margins(x=0.02)
    ax.set_xticks(range(1, 13))
    if log:
        ax.set_yscale("symlog", linthresh=log)
    if formatter:
        ax.yaxis.set_major_formatter(FuncFormatter(formatter))
    ax.legend(frameon=False, labelcolor=m.INK2, loc="upper left")
    fig.subplots_adjust(right=0.86)
    fig.savefig(m.OUT_DIR / fname, dpi=160, facecolor=m.SURFACE, bbox_inches="tight")
    plt.close(fig)


def adoption_chart(results):
    """Two panels (one axis each): students and UMKM. Never a dual-axis chart."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor=m.SURFACE)
    for ax, col, ttl in zip(axes, ["active_students", "active_umkm"],
                            ["Mahasiswa aktif", "UMKM mitra aktif"]):
        for name in ORDER:
            df = m.monthly_frame(results[name][0]).head(12)
            ax.plot(df["month"], df[col], color=m.COLORS[name], linewidth=2,
                    label=m.LABELS[name])
        m.style_axes(ax, xlabel=m.XLAB, title=ttl)
        ax.set_xticks(range(1, 13))
        ax.axvspan(0.5, 2.5, color=m.GRID, alpha=0.5, linewidth=0)
        ax.text(1.5, ax.get_ylim()[1] * 0.97, "Fase 5", ha="center", va="top", fontsize=8, color=m.INK2)
        ax.legend(frameon=False, labelcolor=m.INK2, loc="upper left", bbox_to_anchor=(0.18, 1))
    fig.savefig(m.OUT_DIR / "adoption_curve.png", dpi=160, facecolor=m.SURFACE,
                bbox_inches="tight")
    plt.close(fig)


def benefit_cost_chart(results):
    """Base case: monthly benefit vs RAB run cost (t=1..12) and sustain cost (t=13..36)."""
    from rab_costs import SUSTAIN_MONTHLY
    df = m.monthly_frame(results["base"][0])
    fig, ax = m.new_figure(8.5, 4.4)
    ax.bar(df["month"], df["program_cost"], color=m.GRID, edgecolor=m.INK2, linewidth=0.4,
           label="Biaya bulanan (RAB s.d. t=12, lalu biaya keberlanjutan)")
    ax.plot(df["month"], df["benefit"], color=m.COLORS["base"], linewidth=2.2,
            label="Manfaat bulanan (skenario dasar)")
    ax.axvline(12.5, color=m.INK, linewidth=1, linestyle="--")
    ax.text(12.8, ax.get_ylim()[1] * 0.55, "Proyek selesai 28 Des 2026\n→ proyeksi lanjutan (ilustratif)",
            fontsize=8, color=m.INK2, va="top")
    m.style_axes(ax, ylabel="Rp juta per bulan", xlabel=m.XLAB,
                 title="Manfaat vs biaya bulanan, skenario dasar")
    ax.set_xticks([1, 3, 6, 9, 12, 18, 24, 30, 36])
    ax.yaxis.set_major_formatter(FuncFormatter(m.rp_juta))
    ax.legend(frameon=False, labelcolor=m.INK2, loc="upper right", fontsize=8, bbox_to_anchor=(1, 1.0))
    fig.savefig(m.OUT_DIR / "benefit_vs_cost.png", dpi=160, facecolor=m.SURFACE, bbox_inches="tight")
    plt.close(fig)


def main():
    m.OUT_DIR.mkdir(exist_ok=True)
    raw = m.load_raw()
    results = run_all(raw)
    summary = save_tables(results)
    adoption_chart(results)
    line_chart(results, "umkm_income", "Rp juta per bulan",
               "Pendapatan UMKM yang dipulihkan per bulan", "umkm_income.png", m.rp_juta)
    line_chart(results, "saving_per_student", "Rp per mahasiswa aktif per bulan",
               "Penghematan per mahasiswa aktif per bulan", "student_saving.png",
               lambda x, _p: f"{x:,.0f}")
    benefit_cost_chart(results)

    pd.options.display.float_format = "{:,.2f}".format
    print(summary)


if __name__ == "__main__":
    main()
