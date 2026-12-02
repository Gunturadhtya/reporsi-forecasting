"""
sensitivity.py - which assumption matters most? (tornado chart)

Method (one-at-a-time): start from the base case, switch ONE parameter to its
pessimistic value, then to its optimistic value, and record the result.
The bigger the swing, the more that assumption deserves real data.

Run:  python sensitivity.py
Writes to outputs/:
    sensitivity_<metric>.csv   swing per parameter
    tornado_<metric>.png       tornado chart
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

import model as m

# metric key (from model.headline) -> (chart title, axis label, formatter, divisor)
METRICS = {
    "umkm_income_total_rp": ("Total pendapatan UMKM 12 bulan", "Rp juta", m.rp_juta),
    "student_efficiency_month12": ("Efisiensi anggaran mahasiswa (t=12)",
                                    "% anggaran makan bulanan yang dihemat",
                                    lambda x, _p: f"{x * 100:.1f}"),
    "npv_rp": ("NPV pemberi dana 12 bulan", "Rp juta", m.rp_juta),
    "sroi_ext36": ("SROI 36 bulan (ilustratif)", "SROI", lambda x, _p: f"{x:.2f}"),
}


def value_of(raw, key, override):
    p = m.scenario_params(raw, "base", override)
    return float(m.headline(m.simulate(p))[key][0])


def tornado(raw, key):
    base = value_of(raw, key, {})
    rows = []
    for param in m.tunable_keys(raw):
        low = value_of(raw, key, {param: "pess"})
        high = value_of(raw, key, {param: "opt"})
        rows.append({"parameter": param, "pessimistic": low, "optimistic": high,
                     "swing": abs(high - low)})
    df = pd.DataFrame(rows).sort_values("swing", ascending=False)
    return base, df


def draw(base, df, key, top=10):
    title, xlabel, fmt = METRICS[key]
    d = df[df["swing"] > 0].head(top).iloc[::-1]          # biggest bar on top
    fig, ax = m.new_figure(8, 4.6)
    y = range(len(d))
    # bars start at the base value; orange = pessimistic setting, aqua = optimistic
    ax.barh(y, d["pessimistic"] - base, left=base, color=m.COLORS["pess"],
            label="Nilai pesimistis", height=0.6)
    ax.barh(y, d["optimistic"] - base, left=base, color=m.COLORS["opt"],
            label="Nilai optimistis", height=0.6)
    ax.axvline(base, color=m.INK, linewidth=1)
    ax.set_yticks(list(y))
    ax.set_yticklabels(d["parameter"], color=m.INK)
    m.style_axes(ax, xlabel=xlabel, title=f"Sensitivitas: {title}")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=m.GRID, linewidth=0.8)
    ax.xaxis.set_major_formatter(FuncFormatter(fmt))
    ax.legend(frameon=False, labelcolor=m.INK2, loc="lower right")
    short = key.replace("_rp", "").replace("_total", "")
    fig.savefig(m.OUT_DIR / f"tornado_{short}.png", dpi=160, facecolor=m.SURFACE,
                bbox_inches="tight")
    plt.close(fig)


def main():
    m.OUT_DIR.mkdir(exist_ok=True)
    raw = m.load_raw()
    for key in METRICS:
        base, df = tornado(raw, key)
        short = key.replace("_rp", "").replace("_total", "")
        df.to_csv(m.OUT_DIR / f"sensitivity_{short}.csv", index=False)
        draw(base, df, key)
        print(f"\n{key}  (base = {base:,.2f})")
        print(df.head(6).to_string(index=False, float_format=lambda x: f"{x:,.2f}"))


if __name__ == "__main__":
    main()
