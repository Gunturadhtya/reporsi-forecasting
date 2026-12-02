"""
compare_scale.py - skala proposal (params_proposal.yaml) vs potensi penuh (params.yaml).
Writes outputs/scale_comparison.csv and outputs/scale_comparison.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

import model as m

KEYS = ["active_umkm_month12", "active_students_month12", "umkm_income_total_rp",
        "student_saving_total_rp", "waste_avoided_kg_total", "co2e_avoided_kg_total",
        "benefit_total_rp", "total_program_cost_rp", "sroi", "sroi_ext36", "pilot_portions_completed_t1"]


def main():
    rows, monthly = [], {}
    for label, f in [("Skala proposal", "params_proposal.yaml"), ("Potensi penuh", "params.yaml")]:
        raw = m.load_raw(m.HERE / f)
        p = m.scenario_params(raw, "base")
        out = m.simulate(p)
        h = m.headline(out)
        rows.append({"profile": label, **{k: float(h[k][0]) for k in KEYS}})
        monthly[label] = m.monthly_frame(out)
    df = pd.DataFrame(rows).set_index("profile").T
    df.to_csv(m.OUT_DIR / "scale_comparison.csv")
    fig, ax = m.new_figure(8.5, 4.4)
    for (label, d), col in zip(monthly.items(), [m.INK2, m.COLORS["base"]]):
        ax.plot(d["month"], d["benefit"], color=col, linewidth=2.2)
        ax.annotate(label, (d["month"].iloc[-1], d["benefit"].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=m.INK)
    ax.axvline(12.5, color=m.INK, linewidth=1, linestyle="--")
    ax.text(12.8, ax.get_ylim()[1] * 0.92, "proyek selesai →\nlanjutan (ilustratif)", fontsize=8, color=m.INK2, va="top")
    m.style_axes(ax, ylabel="Manfaat per bulan (Rp juta)", xlabel=m.XLAB,
                 title="Manfaat bulanan: skala proposal vs potensi penuh (skenario dasar)")
    ax.yaxis.set_major_formatter(FuncFormatter(m.rp_juta))
    ax.set_xticks([1, 3, 6, 9, 12, 18, 24, 30, 36])
    fig.subplots_adjust(right=0.85)
    fig.savefig(m.OUT_DIR / "scale_comparison.png", dpi=160, facecolor=m.SURFACE, bbox_inches="tight")
    plt.close(fig)
    pd.options.display.float_format = "{:,.2f}".format
    print(df)


if __name__ == "__main__":
    main()
