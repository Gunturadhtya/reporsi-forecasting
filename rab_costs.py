"""
rab_costs.py - turns the RAB (RAB_RePorsi.xlsx, 18 bulan, Rp609.895.407) into
a month-by-month cost schedule for the forecasting model.

Time axis (same as the 18-month plan "Ops 1"):
    Build  = project months 1-6  (28 Jun - 28 Des 2025)  -> booked at t = 0
    Run    = deployment months t = 1..12 (29 Des 2025 - 28 Des 2026)
             t = 1-2  Fase 5 (t=1 Live Pilot, t=2 Go-Live Production)
             t = 3-12 Fase 6 (ekspansi, SLA, evaluasi & penutupan)

Every RAB line is split into a BUILD amount and a RUN vector of 12 months.
The split follows the RAB's own text (FTE matrix per phase, termin dates,
"6 bulan Dev/Staging + 12 bulan Production", 12 orang-bulan tim lapangan, ...).
`check()` proves that the split adds back to the RAB subtotal exactly.

usd=True marks items priced in USD in the RAB (kurs Rp18.354) - these move
with the exchange-rate risk R-B5.
"""
import numpy as np

T_RUN = 12
RAB_DIRECT = 554_450_370       # Subtotal biaya langsung (kategori 1-4)
RAB_CONTINGENCY = 55_445_037   # Dana cadangan 10%
RAB_TOTAL = 609_895_407
RAB_UMKM = 10                 # field team & materials in the RAB are sized for 10 active UMKM


def _run(spec):
    """spec: {t: amount} or (list_of_t, amount_each) -> 12-month vector."""
    v = np.zeros(T_RUN)
    if isinstance(spec, dict):
        for t, a in spec.items():
            v[t - 1] += a
    else:
        months, each = spec
        for t in months:
            v[t - 1] += each
    return v


F5 = [1, 2]
F6 = list(range(3, 13))
ALL = list(range(1, 13))


def fte(rate, f1_4_mm, f5_per_month, f6_per_month):
    """Internal team: build MM x rate at t=0; F5/F6 monthly FTE x rate."""
    run = _run((F5, f5_per_month * rate)) + _run((F6, f6_per_month * rate))
    return f1_4_mm * rate, run


# (No, kategori, item, build_amount, run_vector, usd?)
ITEMS = []


def add(no, cat, name, build, run, usd=False):
    ITEMS.append({"no": no, "category": cat, "item": name, "build": float(build),
                  "run": np.asarray(run, dtype=float), "usd": usd})


DEV = "Pengembangan Aplikasi & Teknologi"
INF = "Infrastruktur & IT"
OPS = "Operasional & Legalitas"
MKT = "Pemasaran & Akuisisi Pengguna"

# ---- 1-5 Tim internal (matriks FTE per fase, tab "RINCIAN UCP & ALOKASI FTE")
add(1, DEV, "Project Manager", *fte(8_000_000, 0.75 + 0.5 + 2 * 0.5 + 2 * 0.75, 0.75, 0.30))
add(2, DEV, "Assistant PM / BA & Treasurer", *fte(5_500_000, 0.75 + 0.5 + 2 * 0.25 + 2 * 0.75, 0.75, 0.35))
add(3, DEV, "UI/UX Designer & User Researcher", *fte(6_000_000, 0.75 + 1.0 + 2 * 0.25 + 2 * 0.25, 0.25, 0.10))
add(4, DEV, "Front-End Technical Liaison", *fte(5_500_000, 0.0 + 0.25 + 2 * 0.5 + 2 * 0.5, 0.25, 0.10))
add(5, DEV, "Back-End Technical Lead", *fte(7_000_000, 0.25 + 0.5 + 2 * 0.5 + 2 * 0.75, 0.50, 0.20))
# ---- 6 Vendor build MVP: termin 1-3 (75%) di Build, termin 4 Feb 2026 (t=2), termin 5 28 Des 2026 (t=12)
add(6, DEV, "Vendor Build MVP (5 termin)", 0.75 * 174_000_000, _run({2: 0.15 * 174_000_000, 12: 0.10 * 174_000_000}))
# ---- 7 SLA retainer Mar-Des 2026
add(7, DEV, "Vendor SLA Retainer", 0, _run((F6, 1_800_000)))
# ---- 8-11 Tools (USD)
add(8, DEV, "Figma Professional", 5 * 293_664, _run((range(1, 8), 293_664)), usd=True)          # Agu 2025 - Jul 2026
add(9, DEV, "GitHub Team", 4 * 4 * 73_416, _run((ALL, 4 * 73_416)), usd=True)                  # Sep 2025 - Des 2026
add(10, DEV, "Jira Standard", 6 * 5 * 145_180, _run((ALL, 5 * 145_180)), usd=True)             # Jun 2025 - Des 2026
add(11, DEV, "Google Play Console", 458_850, np.zeros(T_RUN), usd=True)
# ---- 12-24 Infrastruktur: 6 bln Dev/Staging (Build) + 12 bln Production (Run)
add(12, INF, "AWS Lambda & API GW (Dev/Staging)", 6 * 100_000, np.zeros(T_RUN), usd=True)
add(13, INF, "AWS Lambda & API GW (Production)", 0, _run((ALL, 250_000)), usd=True)
add(14, INF, "DynamoDB (Dev/Staging)", 6 * 50_000, np.zeros(T_RUN), usd=True)
add(15, INF, "DynamoDB (Production)", 0, _run((ALL, 150_000)), usd=True)
add(16, INF, "S3 (Dev/Staging)", 6 * 75_000, np.zeros(T_RUN), usd=True)
add(17, INF, "S3 (Production)", 0, _run((ALL, 237_000)), usd=True)
add(20, INF, "Domain & SSL (2 tahun)", 438_000, np.zeros(T_RUN))
add(21, INF, "Google Maps API (Dev/Staging)", 6 * 100_000, np.zeros(T_RUN), usd=True)
add(22, INF, "Google Maps API (Production)", 0, _run((ALL, 250_000)), usd=True)
add(23, INF, "WA Gateway / OTP (Dev/Staging)", 6 * 75_000, np.zeros(T_RUN))
add(24, INF, "WA Gateway / OTP (Production)", 0, _run((ALL, 150_000)))
# ---- 25-29 Operasional & legalitas
add(25, OPS, "Pencatatan Hak Cipta", 0, _run({2: 200_000}))
FIELD = 3_855_894
add(26, OPS, "Tim Lapangan UMKM (12 OB)", 4 * FIELD, _run((F5, 2 * FIELD)) + _run((range(3, 7), FIELD)))
add(27, OPS, "Transportasi & Komunikasi Lapangan", 4 * 600_000, _run((F5, 2 * 600_000)) + _run((range(3, 7), 600_000)))
add(28, OPS, "Co-working (Build)", 6 * 2_000_000, np.zeros(T_RUN))
add(29, OPS, "Co-working (Operasional Lean)", 0, _run((ALL, 1_500_000)))
# ---- 30-36 Pemasaran (seluruhnya fase Run)
add(30, MKT, "Materi Cetak Warung (25 paket)", 0, _run({1: 1_250_000, 3: 1_250_000}))
add(31, MKT, "Ads Instagram (6 bln)", 0, _run(([2, 3, 4, 6, 8, 10], 1_000_000)))
add(32, MKT, "Ads TikTok (6 bln)", 0, _run(([2, 3, 4, 6, 8, 10], 1_000_000)))
add(33, MKT, "Voucher Pengguna Baru (1.000)", 0, _run((ALL, 5_000_000 / 12)))
add(34, MKT, "Nano-Influencer Mahasiswa (20)", 0, _run({2: 3_000_000, 3: 3_000_000}))
add(35, MKT, "Micro-Influencer Kuliner (10)", 0, _run((range(4, 9), 2_000_000)))
add(36, MKT, "Partnership Event (2)", 0, _run({2: 2_500_000, 9: 2_500_000}))

# Biaya keberlanjutan minimum pasca-proyek (per bulan): infrastruktur Production
# + domain + retainer SLA. Dipakai untuk proyeksi lanjutan (ilustratif).
SUSTAIN_ITEMS = [7, 13, 15, 17, 22, 24]
SUSTAIN_MONTHLY = sum(next(i for i in ITEMS if i["no"] == n)["run"][-1] for n in SUSTAIN_ITEMS) + 438_000 / 24


def totals():
    build = sum(i["build"] for i in ITEMS)
    run = sum(i["run"] for i in ITEMS)
    build_usd = sum(i["build"] for i in ITEMS if i["usd"])
    run_usd = sum(i["run"] for i in ITEMS if i["usd"])
    return build, run, build_usd, run_usd


def check():
    build, run, *_ = totals()
    total = build + run.sum()
    assert abs(total - RAB_DIRECT) < 1, f"RAB split {total:,.0f} != {RAB_DIRECT:,.0f}"
    return build, run


BUILD_COST, RUN_COST, BUILD_USD, RUN_USD = totals()

if __name__ == "__main__":
    b, r = check()
    print(f"Build (t=0)          Rp{b:,.0f}")
    print(f"Run t=1..12          Rp{r.sum():,.0f}")
    print(f"  per bulan          " + " ".join(f"{x / 1e6:,.1f}" for x in r))
    print(f"Total langsung       Rp{b + r.sum():,.0f}  (RAB {RAB_DIRECT:,.0f})")
    print(f"USD-linked run       Rp{RUN_USD.sum():,.0f}")
    print(f"Sustain / bulan      Rp{SUSTAIN_MONTHLY:,.0f}")
