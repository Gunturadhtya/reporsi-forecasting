"""
montecarlo.py - uncertainty: median + 90% interval.

Idea: instead of 3 hand-picked scenarios, draw every uncertain parameter
from a triangular distribution (worst extreme, base as the peak, best
extreme), run the full model 10,000 times, and report the spread.

Run:  python montecarlo.py
Writes to outputs/:
    montecarlo_summary.csv    P5 / median / P95 of every headline metric
    montecarlo_monthly.csv    P5 / median / P95 of UMKM income per month
    mc_income_fan.png         monthly income, median line + 90% band
    mc_income_hist.png        distribution of 6-month cumulative income
Notes:
  * Parameters are drawn independently (a simplification).
  * Because all 'pessimistic' values rarely happen together, the 90%
    interval is narrower than the pessimistic-to-optimistic scenario span.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

import model as m


def main():
    m.OUT_DIR.mkdir(exist_ok=True)
    raw = m.load_raw()
    n = raw["montecarlo"]["runs"]
    p = m.sample_params(raw, n, raw["montecarlo"]["seed"])
    out = m.simulate(p)
    head = m.headline(out)

    # ---- summary table
    rows = {k: {"P5": np.percentile(v, 5), "Median": np.percentile(v, 50),
                "P95": np.percentile(v, 95)} for k, v in head.items()}
    summary = pd.DataFrame(rows).T
    summary.index.name = "metric"
    summary.to_csv(m.OUT_DIR / "montecarlo_summary.csv")

    # ---- probability of bad outcomes (use these in the risk chapter)
    from rab_costs import SUSTAIN_MONTHLY
    bad = pd.DataFrame({
        "outcome": ["NPV 12 bulan < 0",
                    "SROI 12 bulan < 1",
                    "SROI 36 bulan (ilustratif) < 1",
                    "Pilot t=1: transaksi selesai < 3 porsi",
                    "UMKM aktif t=12 < 5",
                    "Sell-through t=12 < 40%",
                    "Efisiensi anggaran mahasiswa t=12 < 1%",
                    "Manfaat bulanan t=12 < biaya keberlanjutan pasca-proyek",
                    "Kontingensi 10% habis (biaya > RAB Rp609,9 jt)"],
        "probability": [(head["npv_rp"] < 0).mean(), (head["sroi"] < 1).mean(),
                        (head["sroi_ext36"] < 1).mean(),
                        (head["pilot_portions_completed_t1"] < 3).mean(),
                        (head["active_umkm_month12"] < 5).mean(),
                        (head["sell_through_month12"] < 0.4).mean(),
                        (head["student_efficiency_month12"] < 0.01).mean(),
                        (head["benefit_month12_rp"] < SUSTAIN_MONTHLY).mean(),
                        (head["contingency_used_rp"] > 55_445_037).mean()],
    })
    bad.to_csv(m.OUT_DIR / "montecarlo_risk_probabilities.csv", index=False)

    # ---- monthly bands for UMKM income
    inc = out["umkm_income"][:, :12]
    bands = pd.DataFrame({
        "month": np.arange(1, inc.shape[1] + 1),
        "P5": np.percentile(inc, 5, axis=0),
        "Median": np.percentile(inc, 50, axis=0),
        "P95": np.percentile(inc, 95, axis=0),
    })
    bands.to_csv(m.OUT_DIR / "montecarlo_monthly.csv", index=False)

    # ---- fan chart
    fig, ax = m.new_figure()
    c = m.COLORS["base"]
    ax.fill_between(bands["month"], bands["P5"], bands["P95"], color=c, alpha=0.18,
                    linewidth=0, label="Selang 90% (P5-P95)")
    ax.plot(bands["month"], bands["Median"], color=c, linewidth=2, label="Median")
    m.style_axes(ax, ylabel="Rp juta per bulan", xlabel=m.XLAB,
                 title="Pendapatan UMKM: median dan selang 90%")
    ax.set_xticks(range(1, 13))
    ax.set_xlim(1, 12)
    ax.yaxis.set_major_formatter(FuncFormatter(m.rp_juta))
    ax.legend(frameon=False, labelcolor=m.INK2, loc="upper left")
    fig.savefig(m.OUT_DIR / "mc_income_fan.png", dpi=160, facecolor=m.SURFACE,
                bbox_inches="tight")
    plt.close(fig)

    # ---- histogram of 6-month cumulative income
    total = head["umkm_income_total_rp"]
    p5, p50, p95 = np.percentile(total, [5, 50, 95])
    fig, ax = m.new_figure()
    ax.hist(total / 1e6, bins=50, color=m.COLORS["base"], alpha=0.85, edgecolor=m.SURFACE)
    for val, lab in [(p5, "P5"), (p50, "Median"), (p95, "P95")]:
        ax.axvline(val / 1e6, color=m.INK, linewidth=1, linestyle="--")
        ax.text(val / 1e6, ax.get_ylim()[1] * 0.96, f" {lab}\n {val / 1e6:,.0f}",
                color=m.INK, fontsize=9, va="top")
    m.style_axes(ax, ylabel="Jumlah simulasi",
                 xlabel="Total pendapatan UMKM 12 bulan (Rp juta)",
                 title="Sebaran total pendapatan UMKM 12 bulan")
    fig.savefig(m.OUT_DIR / "mc_income_hist.png", dpi=160, facecolor=m.SURFACE,
                bbox_inches="tight")
    plt.close(fig)

    # ---- SROI 36-month distribution (funder chart)
    sx = head["sroi_ext36"]
    fig, ax = m.new_figure()
    ax.hist(sx, bins=60, color=m.COLORS["base"], alpha=0.85, edgecolor=m.SURFACE)
    ax.axvline(1.0, color=m.COLORS["pess"], linewidth=1.5)
    ax.text(1.0, ax.get_ylim()[1] * 0.96, " SROI = 1", color=m.INK, fontsize=9, va="top")
    for val, lab in zip(np.percentile(sx, [5, 50, 95]), ["P5", "Median", "P95"]):
        ax.axvline(val, color=m.INK, linewidth=1, linestyle="--")
        ax.text(val, ax.get_ylim()[1] * 0.80, f" {lab}\n {val:,.2f}", color=m.INK, fontsize=9, va="top")
    m.style_axes(ax, ylabel="Jumlah simulasi", xlabel="SROI kumulatif 36 bulan (12 bulan proyek + 24 bulan lanjutan)",
                 title="Sebaran SROI 36 bulan (ilustratif)")
    fig.savefig(m.OUT_DIR / "mc_sroi36_hist.png", dpi=160, facecolor=m.SURFACE, bbox_inches="tight")
    plt.close(fig)

    pd.options.display.float_format = "{:,.2f}".format
    print(summary)
    print(bad.to_string(index=False))


if __name__ == "__main__":
    main()
