"""
risk.py - risk register, 5x5 matrix, and risk-adjusted vs risk-free forecast.

For PRD section 1 (Risk Assessment):
    1.2 Identification  -> risk_register in params.yaml (15 risks, 4 categories)
    1.3 Risk matrix     -> risk_matrix.png + risk_register.csv

How the scores are built
    Likelihood (1-5) : TEAM JUDGMENT, typed in params.yaml. Edit it there.
    Impact     (1-5) : COMPUTED. We move the risk's parameter(s) from base to
                       the pessimistic value, keep everything else at base, and
                       take the LARGER of
                         (a) 12-month benefit lost, % of base 12-month benefit
                         (b) extra program cost, % of total RAB (Rp609,9 jt)
                       <5% ->1,  5-10% ->2,  10-20% ->3,  20-40% ->4,  >=40% ->5
                       (18-month version: with a Rp610 jt budget, "NPV lost as %
                       of cost" would score every benefit-side risk as 1.)
    Score = Likelihood x Impact.   <=4 Low, 5-9 Medium, 10-16 High, >=20 Extreme.

Run:  python risk.py
Writes to outputs/:
    risk_register.csv      every risk with likelihood, impact, score, level
    risk_adjustment.csv    risk-free forecast vs risk-adjusted (base) forecast
    risk_matrix.png        5x5 matrix with risk IDs
    risk_impact.png        NPV lost per risk (bar chart)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

import model as m
import rab_costs as rab

IMPACT_BANDS = [(0.05, 1), (0.10, 2), (0.20, 3), (0.40, 4)]   # upper edge -> score
LEVELS = [(4, "Low"), (9, "Medium"), (16, "High"), (25, "Extreme")]
LEVEL_COLORS = {"Low": "#fdf1ea", "Medium": "#f9cdb5", "High": "#f2996d", "Extreme": "#d9622f"}


def impact_score(pct):
    for edge, score in IMPACT_BANDS:
        if pct < edge:
            return score
    return 5


def level_of(score):
    for edge, name in LEVELS:
        if score <= edge:
            return name
    return "Extreme"


def run(raw, override):
    return m.headline(m.simulate(m.scenario_params(raw, "base", override)))


def risk_free_vs_adjusted(raw):
    """Same model, once with every risk switched off, once with base-case risks."""
    ideal = {k: "ideal" for k in m.RISK_IDEAL}
    free, adj = run(raw, ideal), run(raw, {})
    keys = ["umkm_income_total_rp", "student_saving_total_rp", "waste_avoided_kg_total",
            "benefit_total_rp", "total_program_cost_rp", "npv_rp", "sroi", "sroi_ext36"]
    rows = []
    for k in keys:
        a, b = float(free[k][0]), float(adj[k][0])
        rows.append({"metric": k, "risk_free": a, "risk_adjusted_base": b,
                     "change_pct": (b - a) / abs(a) * 100 if a else float("nan")})
    return pd.DataFrame(rows)


def build_register(raw):
    base = run(raw, {})
    g = lambda h, k: float(h[k][0])
    rows = []
    for r in raw["risk_register"]:
        res = run(raw, {k: "pess" for k in r["params"]})
        d_npv = g(base, "npv_rp") - g(res, "npv_rp")
        d_ben = g(base, "benefit_total_rp") - g(res, "benefit_total_rp")
        d_cost = g(res, "total_program_cost_rp") - g(base, "total_program_cost_rp")
        ben_pct = d_ben / g(base, "benefit_total_rp")
        cost_pct = d_cost / rab.RAB_TOTAL
        pct = max(ben_pct, cost_pct)
        imp = impact_score(pct)
        score = r["likelihood"] * imp
        rows.append({
            "id": r["id"], "category": r["category"], "risk": r["name"],
            "model_params": ", ".join(r["params"]),
            "base_value": ", ".join(f"{raw['params'][k]['base']}" for k in r["params"]),
            "pessimistic_value": ", ".join(f"{raw['params'][k]['pess']}" for k in r["params"]),
            "benefit_lost_rp": d_ben, "benefit_lost_pct": ben_pct * 100,
            "cost_added_rp": d_cost, "cost_added_pct_of_rab": cost_pct * 100,
            "impact_basis": "manfaat" if ben_pct >= cost_pct else "biaya",
            "npv_lost_rp": d_npv,
            "sroi36_after": g(res, "sroi_ext36"),
            "likelihood": r["likelihood"], "impact": imp,
            "score": score, "level": level_of(score),
        })
    return pd.DataFrame(rows)


def draw_matrix(df):
    fig, ax = plt.subplots(figsize=(7.5, 6), facecolor=m.SURFACE)
    for L in range(1, 6):
        for I in range(1, 6):
            lvl = level_of(L * I)
            ax.add_patch(plt.Rectangle((I - 0.5, L - 0.5), 1, 1, facecolor=LEVEL_COLORS[lvl],
                                       edgecolor=m.SURFACE, linewidth=3))
            ax.text(I + 0.44, L - 0.44, str(L * I), ha="right", va="bottom",
                    fontsize=7, color=m.INK2)
            ids = df[(df["likelihood"] == L) & (df["impact"] == I)]["id"].tolist()
            if ids:
                ax.text(I, L, "\n".join(", ".join(ids[i:i + 2]) for i in range(0, len(ids), 2)),
                        ha="center", va="center", fontsize=8.5, color=m.INK, fontweight="bold")
    ax.set_xlim(0.5, 5.5)
    ax.set_ylim(0.5, 5.5)
    ax.set_xticks(range(1, 6))
    ax.set_yticks(range(1, 6))
    ax.set_xlabel("Dampak (dihitung dari model)", color=m.INK2)
    ax.set_ylabel("Kemungkinan (penilaian tim)", color=m.INK2)
    ax.tick_params(colors=m.INK2, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Matriks risiko (18 bulan, t=1..12)", loc="left", color=m.INK, fontsize=12, fontweight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor=m.INK2, linewidth=0.5)
               for c in LEVEL_COLORS.values()]
    ax.legend(handles, ["Rendah", "Sedang", "Tinggi", "Ekstrem"], frameon=False, labelcolor=m.INK2,
              loc="upper left", bbox_to_anchor=(1.01, 1), title="Level", title_fontsize=9)
    fig.savefig(m.OUT_DIR / "risk_matrix.png", dpi=160, facecolor=m.SURFACE, bbox_inches="tight")
    plt.close(fig)


def draw_impact(df):
    """Two panels with ONE axis each: benefit lost (%) and cost added (% of RAB)."""
    d = df.assign(key=df[["benefit_lost_pct", "cost_added_pct_of_rab"]].max(axis=1)).sort_values("key")
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), facecolor=m.SURFACE, sharey=True)
    y = range(len(d))
    axes[0].barh(y, d["benefit_lost_pct"], color=m.COLORS["pess"], height=0.6)
    axes[1].barh(y, d["cost_added_pct_of_rab"], color=m.COLORS["base"], height=0.6)
    axes[0].set_yticks(list(y))
    axes[0].set_yticklabels([f"{i}  {r[:44]}" for i, r in zip(d["id"], d["risk"])], color=m.INK, fontsize=8.5)
    for ax, ttl, xl in [(axes[0], "Manfaat 12 bulan yang hilang", "% dari manfaat dasar"),
                        (axes[1], "Biaya tambahan", "% dari total RAB Rp609,9 jt")]:
        m.style_axes(ax, xlabel=xl, title=ttl)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=m.GRID, linewidth=0.8)
        for edge in (5, 10, 20, 40):
            ax.axvline(edge, color=m.INK2, linewidth=0.6, linestyle=":")
    fig.savefig(m.OUT_DIR / "risk_impact.png", dpi=160, facecolor=m.SURFACE, bbox_inches="tight")
    plt.close(fig)


def main():
    m.OUT_DIR.mkdir(exist_ok=True)
    raw = m.load_raw()
    adj = risk_free_vs_adjusted(raw)
    adj.to_csv(m.OUT_DIR / "risk_adjustment.csv", index=False)
    df = build_register(raw)
    df.to_csv(m.OUT_DIR / "risk_register.csv", index=False)
    draw_matrix(df)
    draw_impact(df)

    pd.options.display.float_format = "{:,.2f}".format
    print("RISK-FREE vs RISK-ADJUSTED (base case)")
    print(adj.to_string(index=False))
    print("\nRISK REGISTER (sorted by score)")
    cols = ["id", "likelihood", "impact", "score", "level", "benefit_lost_pct", "cost_added_pct_of_rab", "npv_lost_rp", "sroi36_after"]
    print(df.sort_values("score", ascending=False)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
