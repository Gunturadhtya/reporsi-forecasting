"""
features.py - which feature is worth building, and when?

For every candidate feature (most are OUT of the locked MVP scope in the KAK)
we describe its effect as multipliers on model parameters, each with a
pessimistic / base / optimistic value backed by evidence where it exists.

Method
  * The model runs twice: without the feature, and with it.  Months before the
    launch month L use the "without" run, months from L on use the "with" run
    (an approximation: the S-curve jumps to its new path at L).
  * Value  = present value (PV) of the extra benefit over t = 1..36
             (12 project months + 24 illustrative months after the project).
  * Cost   = development hours x Rp120.000/jam (blended rate used in the RAB's
             UCP validation) at L, + extra running cost per month (payment
             gateway fee, referral voucher, delivery integration), discounted.
  * Monte Carlo: base parameters AND feature effects are drawn together
    (triangular, seed 67), giving P(value > cost) and the median value/cost.
  * Timing: the base-case value/cost is recomputed for launch months 1, 3, 6, 9, 12.

Run:  python features.py
Writes to outputs/:
    feature_ranking.csv, feature_timing.csv, feature_ranking.png, feature_timing.png
"""
import copy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

import model as m

RATE_PER_HOUR = 120_000
HORIZON = 36
LAUNCHES = [1, 3, 6, 9, 12]
N_MC = 3000

# effect: {param: (pess, base, opt)} multiplier;  "set" = absolute value instead of multiplier
FEATURES = [
    {"id": "F1", "name": "Pengingat ambil otomatis (notifikasi 30 menit sebelum batas ambil)",
     "effects": {"no_show": (0.84, 0.71, 0.66)}, "hours": (8, 16, 30),
     "evidence": "Kuat: meta-analisis pengingat otomatis -29% non-attendance; restoran -16% (SMS)",
     "scope": "Di dalam MVP (perluasan FR-06, FCM sudah ada)"},
    {"id": "F2", "name": "Jual ulang porsi kedaluwarsa (listing otomatis kembali aktif)",
     "effects": {"resale_share": ("set", 0.3, 0.5, 0.7)}, "hours": (16, 24, 40),
     "evidence": "Lemah: asumsi tim (porsi masih layak di jam yang sama)",
     "scope": "Perubahan kecil FR-06"},
    {"id": "F3", "name": "Prabayar QRIS / deposit (pembayaran digital)",
     "effects": {"no_show": (0.50, 0.35, 0.30), "fraud_dispute_rate": (0.5, 0.3, 0.2),
                 "adoption_max": (0.90, 0.97, 1.00)},
     "hours": (80, 120, 200), "gmv_fee": (0.007, 0.007, 0.004),
     "evidence": "Sedang: deposit 0,80% vs 2,47% no-show (Resos, 3,8 jt reservasi); Tock -50%",
     "scope": "Di luar lingkup KAK (pembayaran digital)"},
    {"id": "F4", "name": "Rating & ulasan pembeli",
     "effects": {"adoption_max": (1.00, 1.10, 1.25), "foodsafety_user_loss": (0.9, 0.8, 0.7)},
     "hours": (40, 60, 100),
     "evidence": "Sedang: 5 ulasan menaikkan peluang beli 270% di e-commerce (Spiegel); efek ke adopsi dibuat jauh lebih kecil",
     "scope": "Di luar lingkup KAK (ulasan)"},
    {"id": "F5", "name": "Toko favorit + notifikasi surplus personal",
     "effects": {"orders_per_user_month": (1.03, 1.10, 1.20)}, "hours": (20, 30, 50),
     "evidence": "Lemah: asumsi tim",
     "scope": "Perluasan FR-03 dan FCM"},
    {"id": "F6", "name": "Program referral (ajak teman, voucher dua sisi)",
     "effects": {"growth_rate": (1.10, 1.25, 1.40), "adoption_max": (1.00, 1.05, 1.10)},
     "hours": (20, 30, 50), "referral_cost": 10_000, "referral_share": 0.3,
     "evidence": "Sedang: pelanggan referral 16%-25% lebih bernilai (Schmitt, Skiera & Van den Bulte); efek pertumbuhan = asumsi",
     "scope": "Baru (di luar FR-01 s.d. FR-08)"},
    {"id": "F7", "name": "Listing terjadwal & stok berulang untuk UMKM",
     "effects": {"umkm_monthly_churn": (0.9, 0.7, 0.5), "seller_cancel": (0.9, 0.8, 0.7),
                 "stock_sync_error": (0.9, 0.7, 0.5)},
     "hours": (24, 40, 60),
     "evidence": "Lemah: asumsi tim (mengurangi beban unggah harian UMKM)",
     "scope": "Perluasan FR-02"},
    {"id": "F8", "name": "Rekomendasi algoritmik",
     "effects": {"orders_per_user_month": (1.00, 1.05, 1.12)}, "hours": (120, 160, 240),
     "evidence": "Lemah: asumsi tim; butuh data riwayat yang cukup",
     "scope": "Di luar lingkup KAK"},
    {"id": "F9", "name": "Layanan antar (integrasi kurir pihak ketiga)",
     "effects": {"students_in_radius": (1.2, 1.5, 2.0), "orders_per_user_month": (0.85, 0.90, 0.95),
                 "foodsafety_incident_prob_annual": (1.5, 1.25, 1.1)},
     "hours": (150, 200, 320),
     "evidence": "Lemah: asumsi tim; ongkir dibayar pembeli mengurangi minat pesan",
     "scope": "Di luar lingkup KAK (pengiriman)"},
]


def apply(p, feat, which):
    """Return a copy of p with the feature's effects at 'pess'|'base'|'opt' or sampled arrays."""
    q = dict(p)
    for k, v in feat["effects"].items():
        if v[0] == "set":
            val = v[1:][["pess", "base", "opt"].index(which)] if isinstance(which, str) else which[k]
            q[k] = np.broadcast_to(np.asarray(val, dtype=float).reshape(-1, 1), p["no_show"].shape).copy()
        else:
            mult = v[["pess", "base", "opt"].index(which)] if isinstance(which, str) else which[k]
            q[k] = p[k] * np.asarray(mult, dtype=float).reshape(-1, 1)
    return q


def sample_effects(feat, n, rng):
    out = {}
    for k, v in feat["effects"].items():
        lo_mode_hi = v[1:] if v[0] == "set" else v
        a, b = sorted([lo_mode_hi[0], lo_mode_hi[2]])
        out[k] = rng.triangular(a, lo_mode_hi[1], b, size=n) if a < b else np.full(n, lo_mode_hi[1])
    return out


def run(p):
    q = dict(p)
    q["extension"] = HORIZON - p["horizon"]
    return m.simulate(q)


def value_cost(p, feat, launch, which, hours, out0=None):
    """PV extra benefit (t=launch..36) and PV cost, for arrays of runs."""
    out0 = out0 or run(p)
    out1 = run(apply(p, feat, which))
    t = np.arange(1, HORIZON + 1)
    i_m = 1.10 ** (1 / 12) - 1
    disc = (1 + i_m) ** (-t)
    after = (t >= launch).astype(float)
    d_benefit = (out1["benefit"] - out0["benefit"]) * after
    running = np.zeros_like(d_benefit)
    if "gmv_fee" in feat:
        fee = feat["gmv_fee"][["pess", "base", "opt"].index(which)] if isinstance(which, str) else feat["gmv_fee"][1]
        gmv = out1["portions_completed"] * p["price"] * (1 - p["discount"])
        running += fee * gmv * after
    if "referral_cost" in feat:
        newU = np.maximum(np.diff(out1["active_students"], axis=1, prepend=0), 0)
        running += feat["referral_share"] * newU * feat["referral_cost"] * after
    pv_value = (d_benefit * disc).sum(axis=1)
    pv_cost = (np.asarray(hours, dtype=float) * RATE_PER_HOUR) * (1 + i_m) ** (-launch) + (running * disc).sum(axis=1)
    return pv_value, pv_cost


def main():
    m.OUT_DIR.mkdir(exist_ok=True)
    raw = m.load_raw()
    base_p = m.scenario_params(raw, "base")
    out0 = run(base_p)
    rng = np.random.default_rng(raw["montecarlo"]["seed"])
    mc_p = m.sample_params(raw, N_MC, raw["montecarlo"]["seed"])
    mc_out0 = run(mc_p)

    rows, timing = [], []
    for f in FEATURES:
        # base case, launch at t=3 (after Go-Live) - the reference
        v, c = value_cost(base_p, f, 3, "base", f["hours"][1], out0)
        vp, cp = value_cost(base_p, f, 3, "pess", f["hours"][2], out0)
        vo, co = value_cost(base_p, f, 3, "opt", f["hours"][0], out0)
        eff = sample_effects(f, N_MC, rng)
        hrs = rng.triangular(f["hours"][0], f["hours"][1], f["hours"][2], size=N_MC)
        mv, mcst = value_cost(mc_p, f, 3, eff, hrs, mc_out0)
        ratio = mv / mcst
        rows.append({
            "id": f["id"], "feature": f["name"], "scope": f["scope"], "evidence": f["evidence"],
            "dev_hours_base": f["hours"][1], "dev_cost_rp": f["hours"][1] * RATE_PER_HOUR,
            "pv_value_rp": float(v[0]), "pv_cost_rp": float(c[0]), "value_cost_ratio": float(v[0] / c[0]),
            "ratio_pess": float(vp[0] / cp[0]), "ratio_opt": float(vo[0] / co[0]),
            "mc_ratio_p5": np.percentile(ratio, 5), "mc_ratio_median": np.median(ratio),
            "mc_ratio_p95": np.percentile(ratio, 95), "mc_prob_value_gt_cost": float((ratio > 1).mean()),
            "mc_value_median_rp": float(np.median(mv)),
        })
        for L in LAUNCHES:
            v, c = value_cost(base_p, f, L, "base", f["hours"][1], out0)
            timing.append({"id": f["id"], "launch_month": L, "pv_value_rp": float(v[0]),
                           "pv_cost_rp": float(c[0]), "value_cost_ratio": float(v[0] / c[0])})
    rank = pd.DataFrame(rows).sort_values("mc_ratio_median", ascending=False)
    rank.to_csv(m.OUT_DIR / "feature_ranking.csv", index=False)
    tim = pd.DataFrame(timing)
    tim.to_csv(m.OUT_DIR / "feature_timing.csv", index=False)

    # ---- chart 1: median value/cost with P5-P95 whisker (log scale), sorted
    d = rank.iloc[::-1]
    fig, ax = m.new_figure(9, 5.2)
    y = np.arange(len(d))
    ax.hlines(y, d["mc_ratio_p5"], d["mc_ratio_p95"], color=m.COLORS["base"], linewidth=2, alpha=0.45)
    ax.plot(d["mc_ratio_median"], y, "o", color=m.COLORS["base"], markersize=7)
    ax.axvline(1, color=m.COLORS["pess"], linewidth=1.3)
    ax.text(1, -0.9, " nilai = biaya", color=m.INK, fontsize=8.5, va="center")
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{i}  {n[:46]}" for i, n in zip(d["id"], d["feature"])], color=m.INK, fontsize=8.5)
    for yi, med, pr in zip(y, d["mc_ratio_median"], d["mc_prob_value_gt_cost"]):
        ax.text(d["mc_ratio_p95"].max() * 1.6, yi, f"{med:,.1f}×  ·  P={pr:.0%}", va="center", fontsize=8, color=m.INK2)
    m.style_axes(ax, xlabel="Nilai / biaya (PV 36 bulan, rilis t = 3), skala log; titik = median, garis = P5–P95",
                 title="Prioritas fitur: manfaat tambahan dibanding biaya pengembangan")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=m.GRID, linewidth=0.8)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _p: f"{x:g}"))
    fig.savefig(m.OUT_DIR / "feature_ranking.png", dpi=160, facecolor=m.SURFACE, bbox_inches="tight")
    plt.close(fig)

    # ---- chart 2: PV value (Rp juta) by launch month, top features, one line each
    top = ["F1", "F2", "F4", "F5", "F6", "F7"]   # F6 shown: the one feature that gains from a later launch
    fig, ax = m.new_figure(8.5, 4.6)
    palette = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cd6", "#c9a227", "#52514e"]
    for col, fid in zip(palette, top):
        s = tim[tim["id"] == fid]
        ax.plot(s["launch_month"], s["pv_value_rp"], marker="o", color=col, linewidth=2)
        ax.annotate(fid, (s["launch_month"].iloc[-1], s["pv_value_rp"].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=m.INK)
    m.style_axes(ax, ylabel="Manfaat tambahan, PV 36 bulan (Rp juta)", xlabel="Bulan rilis fitur (t)",
                 title="Manfaat tambahan menurut bulan rilis (skenario dasar); F6 terbaik di t = 6")
    ax.set_xticks(LAUNCHES)
    ax.yaxis.set_major_formatter(FuncFormatter(m.rp_juta))
    fig.subplots_adjust(right=0.9)
    fig.savefig(m.OUT_DIR / "feature_timing.png", dpi=160, facecolor=m.SURFACE, bbox_inches="tight")
    plt.close(fig)

    # ---- bundles: features share levers (F1, F2, F3 all act on no-show), so values do not add up
    bundles = {"Paket A (F1+F2+F5+F7, perluasan kecil MVP)": ["F1", "F2", "F5", "F7"],
               "Paket B (Paket A + F4 + F6)": ["F1", "F2", "F5", "F7", "F4", "F6"],
               "Paket C (Paket B + F3 QRIS)": ["F1", "F2", "F5", "F7", "F4", "F6", "F3"]}
    brow = []
    byid = {f["id"]: f for f in FEATURES}
    for name, ids in bundles.items():
        merged = {"id": name, "name": name, "effects": {}, "hours": [0, 0, 0]}
        for fid in ids:
            f = byid[fid]
            for k, v in f["effects"].items():
                if v[0] == "set":
                    merged["effects"][k] = v
                elif k in merged["effects"]:
                    old = merged["effects"][k]
                    merged["effects"][k] = tuple(a * b for a, b in zip(old, v))
                else:
                    merged["effects"][k] = v
            merged["hours"] = [a + b for a, b in zip(merged["hours"], f["hours"])]
            for extra in ("gmv_fee", "referral_cost", "referral_share"):
                if extra in f:
                    merged[extra] = f[extra]
        v, c = value_cost(base_p, merged, 3, "base", merged["hours"][1], out0)
        sum_single = rank[rank["id"].isin(ids)]["pv_value_rp"].sum()
        brow.append({"bundle": name, "dev_hours": merged["hours"][1], "pv_value_rp": float(v[0]),
                     "pv_cost_rp": float(c[0]), "value_cost_ratio": float(v[0] / c[0]),
                     "sum_of_single_values_rp": sum_single, "overlap_pct": 100 * (1 - float(v[0]) / sum_single)})
    bdf = pd.DataFrame(brow)
    bdf.to_csv(m.OUT_DIR / "feature_bundles.csv", index=False)

    pd.options.display.float_format = "{:,.2f}".format
    pd.options.display.width = 250
    print(bdf.to_string(index=False))
    print(rank[["id", "dev_hours_base", "pv_value_rp", "pv_cost_rp", "value_cost_ratio", "ratio_pess",
                "ratio_opt", "mc_ratio_p5", "mc_ratio_median", "mc_ratio_p95", "mc_prob_value_gt_cost"]].to_string(index=False))
    print(tim.pivot(index="id", columns="launch_month", values="pv_value_rp").div(1e6).round(1))


if __name__ == "__main__":
    main()
