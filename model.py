"""
model.py - the forecasting engine (one source of truth).

The whole model is ONE chain, reused by every PRD chapter:

    adoption(t) -> demand -> sales -> UMKM income -> student saving
                                   -> waste / CO2e -> cost & ROI

Every function below is one link of that chain. They work on numpy arrays,
so the same code runs a single scenario (arrays of shape (1, T)) or 10,000
Monte Carlo runs at once (shape (10000, T)).  R = number of runs, T = months.

Units: money in Rupiah (Rp), weight in kg, time in months.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import poisson

import rab_costs as rab

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"

RISK_IDEAL = {
    "app_availability": 1.0, "txn_failure": 0.0, "stock_sync_error": 0.0,
    "fraud_dispute_rate": 0.0, "umkm_monthly_churn": 0.0,
    "security_incident_prob_annual": 0.0, "security_user_loss": 0.0,
    "foodsafety_incident_prob_annual": 0.0, "foodsafety_user_loss": 0.0,
    "launch_delay_months": 0.0, "build_overrun": 1.0, "run_cost_factor": 1.0,
    "fx_factor": 1.0, "post_handover_availability_drop": 0.0,
    "rumor_prob_annual": 0.0,
    "no_show": 0.0, "seller_cancel": 0.0,
}

# ---------------------------------------------------------------------
# 1. Loading parameters
# ---------------------------------------------------------------------

def load_raw(path=None):
    """Read params.yaml as a plain dict."""
    path = Path(path) if path else HERE / "params.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def tunable_keys(raw):
    """Parameters that have pess/base/opt values (the ones we can vary)."""
    return [k for k, v in raw["params"].items()
            if isinstance(v, dict) and "base" in v]


def scenario_params(raw, which="base", override=None):
    """
    Flatten params.yaml into {name: array shape (1,1)} for one scenario.
    which    : 'pess' | 'base' | 'opt'  (applied to every tunable parameter)
    override : {name: 'pess'|'base'|'opt'} to change single parameters
               (used by the sensitivity analysis).
    """
    override = override or {}
    p = {}
    for k, v in raw["params"].items():
        if isinstance(v, dict) and "base" in v:
            choice = override.get(k, which)
            p[k] = RISK_IDEAL[k] if choice == "ideal" else float(v[choice])
        else:
            p[k] = float(v)
    p["operating_days"] = float(raw["operating_days"])
    p["horizon"] = int(raw["horizon_months"])
    p["extension"] = int(raw.get("extension_months", 0))
    cap = raw.get("pilot_umkm_max")
    p["pilot_umkm_max"] = float(cap) if cap is not None else 1e9   # None = no cap (full potential)
    # make every value a (1,1) array so the engine is always vectorised
    return {k: (np.full((1, 1), v) if k not in ("horizon", "extension") else v) for k, v in p.items()}


def sample_params(raw, n, seed):
    """
    Monte Carlo: draw every tunable parameter from a triangular distribution
    (min = worse/better extreme, mode = base, max = other extreme).
    Parameters are drawn independently.  Returns arrays of shape (n, 1).
    """
    rng = np.random.default_rng(seed)
    p = scenario_params(raw, "base")
    for k, v in raw["params"].items():
        if isinstance(v, dict) and "base" in v:
            lo, mode, hi = sorted([v["pess"], v["opt"]])[0], v["base"], sorted([v["pess"], v["opt"]])[1]
            if lo == hi:
                p[k] = np.full((n, 1), float(mode))
            else:
                p[k] = rng.triangular(lo, mode, hi, size=(n, 1))
    # Reuse event draws when comparing features on the same simulated population.
    if "public_escalation" in p:
        for key in ("food_draw", "public_draw", "rumor_draw"):
            p[key] = rng.random((n, 1))
    return p

# ---------------------------------------------------------------------
# 2. The links of the chain
# ---------------------------------------------------------------------

def logistic(t, K, r, t0):
    """S-curve: K / (1 + e^(-r (t - t0))). Used for adoption over time."""
    return K / (1.0 + np.exp(-r * (t - t0)))


def timeline(p, t):
    """
    Project risk: a launch delay shifts the whole curve to the right.
      t_eff  = month counted from launch
      live   = share of the month the service is live (0 before launch, 1 after)
      t_live = months since launch (0 before launch)
    """
    t_eff = t - p["launch_delay_months"]
    return t_eff, np.clip(t_eff, 0.0, 1.0), np.maximum(t_eff, 0.0)


def trust_factor(t_live, prob_annual, loss):
    """
    Expected share of users kept after a possible incident (security, food safety).
    P(incident has happened by t) = 1 - (1 - prob)^(t/12);  users lost = P * loss.
    This is an EXPECTED value (average over many possible futures), not one event.
    """
    happened = 1.0 - (1.0 - prob_annual) ** (t_live / 12.0)
    return 1.0 - happened * loss


def first_event(t_live, annual_prob, draw=None):
    """Monthly probability mass, or a single realized event for each MC run."""
    cumulative = 1 - (1 - annual_prob) ** (t_live / 12)
    if draw is not None:
        cumulative = (draw < cumulative).astype(float)
    return np.diff(cumulative, axis=1, prepend=0.0)


def reputation(p, t):
    """Dependent public escalation and an independent unverified rumor channel."""
    _, _, t_live = timeline(p, t)
    food = first_event(t_live, p["foodsafety_incident_prob_annual"], p.get("food_draw"))
    rumor = first_event(t_live, p.get("rumor_prob_annual", 0), p.get("rumor_draw"))
    escalation = p.get("public_escalation", 0)
    if "public_draw" in p:
        escalation = p["public_draw"] < escalation
    public = food * escalation
    decay = 0.5 ** (1 / p.get("reputation_half_life", 2))
    def lingering(events):
        result = events.copy()
        for month in range(1, events.shape[1]):
            result[:, month:month+1] += result[:, month-1:month] * decay
        return result

    direct = p["foodsafety_user_loss"]
    social = p.get("social_reach", 0) * p.get("exposed_pause_share", 0)
    # Escalation acts on buyers retained after the SAME food event.
    retained = 1 - food.cumsum(axis=1) * direct - lingering(public) * (1-direct) * social
    retained *= 1 - lingering(rumor) * social
    cost = food * p.get("investigation_cost", 0) + (public + rumor) * p.get("communication_cost", 0)
    return retained, food, public, rumor, cost


def adoption(p, t, food_trust=None):
    """
    Active students U(t) and active UMKM M(t), including risk effects:
      - launch delay (project risk)
      - trust loss after security / food-safety incidents (students)
      - monthly UMKM drop-out (operational risk)
    UMKM join `umkm_lead_months` earlier than students (supply first).
    """
    t_eff, live, t_live = timeline(p, t)
    if food_trust is None:
        food_trust = reputation(p, t)[0]
    trust = (trust_factor(t_live, p["security_incident_prob_annual"], p["security_user_loss"])
             * food_trust)
    U = logistic(t_eff, p["students_in_radius"] * p["adoption_max"],
                 p["growth_rate"], p["midpoint_month"]) * live * trust
    M = (logistic(t_eff, p["umkm_max"], p["growth_rate"],
                  p["midpoint_month"] - p["umkm_lead_months"])
         * live * (1.0 - p["umkm_monthly_churn"]) ** t_live)
    # 18-month plan: the first live month is the Live Pilot with only 1-2 UMKM
    M = np.where(t_eff <= 1.0, np.minimum(M, p["pilot_umkm_max"]), M)
    return U, M


def availability(p, t):
    """NFR-04 availability; from t=3 (SLA on-call instead of full vendor team) it may drop."""
    return np.clip(p["app_availability"]
                   - p["post_handover_availability_drop"] * (t >= 3), 0.0, 1.0)


def demand(p, U, M, t):
    """
    Expected orders per UMKM per day (Poisson mean, lambda).
        lambda = U * n * w(d) * availability / operating_days / M
        w(d)   = ((1-d)/(1-d_ref)) ** (-eps)     (price response)
    Technical risk: demand that arrives while the app is down or too slow is lost
    (app_availability).
    """
    w = ((1.0 - p["discount"]) / (1.0 - p["discount_ref"])) ** (-p["elasticity"])
    return (U * p["orders_per_user_month"] * w * availability(p, t)
            / p["operating_days"] / np.maximum(M, 1e-9))


def expected_sold(S, lam):
    """
    E[min(S, D)] with D ~ Poisson(lam): portions reserved per UMKM per day.
    Exact formula: sum over j of P(D >= j) * (share of the j-th portion that exists).
    Works with non-integer S (the j-th portion counts fractionally).
    """
    jmax = int(np.ceil(np.max(S)))
    total = np.zeros(np.broadcast(S, lam).shape)
    for j in range(1, jmax + 1):
        weight = np.clip(S - (j - 1), 0.0, 1.0)
        total = total + poisson.sf(j - 1, lam) * weight   # sf(j-1) = P(D >= j)
    return total


def sales(p, M, lam):
    """Reserved and completed portions per month (all UMKM together)."""
    reserved_per_day = expected_sold(p["surplus_portions"], lam)
    reserved = M * reserved_per_day * p["operating_days"]
    # Reserved orders that never become a completed sale: buyer no-show, seller
    # cancel, stock out of sync / double order, network failure at the cashier.
    fail = p["no_show"] + p["seller_cancel"] + p["stock_sync_error"] + p["txn_failure"]
    completed = reserved * np.clip(1.0 - fail, 0.0, 1.0)
    # feature hook: share of no-show portions re-listed and sold again (0 = feature absent)
    completed = completed + reserved * p.get("no_show", 0) * p.get("resale_share", 0.0)
    listed = M * p["surplus_portions"] * p["operating_days"]
    return reserved, completed, listed


def umkm_income(p, completed, listed):
    """
    Income recovered by UMKM (Rp/month).  The leftover food is already paid
    for (sunk cost), so every rupiah collected is new money.
        cost_recovery = income / (listed portions * production cost)
        (can exceed 1 if the discounted price is above production cost)
    """
    # fraud_dispute_rate: fake pickup codes / cash disputes mean some income is not collected
    income = (completed * p["price"] * (1.0 - p["discount"])
              * (1.0 - p["fraud_dispute_rate"]))
    cost_of_listed = listed * p["price"] * p["cost_ratio"]
    return income, income / np.maximum(cost_of_listed, 1e-9)


def student_saving(p, completed, U):
    """
    Student expense efficiency.
      saving  = alpha * portions * P * d            (meals that REPLACE a normal purchase)
      extra   = (1-alpha) * portions * P * (1-d)    (extra meals they would not have bought)
      E       = saving per active student / monthly food budget
    """
    saving = p["replace_share"] * completed * p["price"] * p["discount"]
    extra = (1.0 - p["replace_share"]) * completed * p["price"] * (1.0 - p["discount"])
    per_student = saving / np.maximum(U, 1e-9)
    efficiency = per_student / p["food_budget"]
    return saving, extra, per_student, efficiency


def waste(p, completed):
    """Food waste avoided (kg) and CO2e avoided (kg)."""
    kg = completed * p["portion_weight_kg"]
    return kg, kg * p["emission_factor"]


def cost_schedule(p, t):
    """
    Monthly program cost (Rp) from the RAB (rab_costs.py), shape (R, T):
      t = 1..12  : RAB Run vector x run_cost_factor, USD items x fx_factor
      t > 12     : minimum sustain cost after the project (infra Production +
                   SLA + domain), x fx_factor on its USD part - ILLUSTRATIVE.
    Build-phase cost is returned separately (booked at t = 0).
    """
    T = t.shape[1]
    run = np.zeros(T)
    usd = np.zeros(T)
    n = min(T, rab.T_RUN)
    run[:n] = rab.RUN_COST[:n]
    usd[:n] = rab.RUN_USD[:n]
    if T > rab.T_RUN:
        run[rab.T_RUN:] = rab.SUSTAIN_MONTHLY
        usd[rab.T_RUN:] = rab.RUN_USD[-1]          # AWS + Maps share of sustain
    cost = run[None, :] * p["run_cost_factor"] + usd[None, :] * (p["fx_factor"] - 1.0)
    build = rab.BUILD_COST * p["build_overrun"][:, 0]   # Build already paid at RAB rate
    return cost, build


def variable_cost(p, t, completed):
    """
    Costs that grow with scale (not in the RAB, which was sized for 10 UMKM):
      - onboarding every UMKM beyond the RAB's 10 (field visit, materials)
      - variable infra / OTP / notification cost per completed order
    """
    t_eff, live, _ = timeline(p, t)
    curve = logistic(t_eff, p["umkm_max"], p["growth_rate"],
                     p["midpoint_month"] - p["umkm_lead_months"]) * live
    prev = logistic(t_eff - 1, p["umkm_max"], p["growth_rate"],
                    p["midpoint_month"] - p["umkm_lead_months"]) * np.clip(t_eff - 1, 0.0, 1.0)
    extra_new = np.maximum(np.maximum(curve - rab.RAB_UMKM, 0) - np.maximum(prev - rab.RAB_UMKM, 0), 0.0)
    return (p["onboarding_cost_per_umkm"] * extra_new
            + p["variable_cost_per_order"] * completed)


def npv_sroi(benefit, cost, build, t, rate):
    i_m = (1.0 + rate) ** (1.0 / 12.0) - 1.0
    disc = (1.0 + i_m) ** (-t)
    pv_b = (benefit * disc).sum(axis=1)
    pv_c = build + (cost * disc).sum(axis=1)
    return pv_b - pv_c, pv_b / pv_c


def roi(p, income, saving, co2_kg, t, completed=0.0, response_cost=0.0):
    """
    Funder view.  Costs: RAB Build cost x build_overrun (t = 0) + RAB Run cost
    per month (paid even during a launch delay; project end date is fixed).
    Benefits: UMKM income + student saving + monetised CO2e.
    Monthly discounting i_m = (1+i)^(1/12) - 1.
    Main result = 12 months (t=1..12); extended result = whole horizon (t=1..36).
    """
    cost, build = cost_schedule(p, t)
    cost = cost + variable_cost(p, t, completed) + response_cost
    benefit = income + saving + co2_kg * p["carbon_price"]
    H = p["horizon"]
    npv12, sroi12 = npv_sroi(benefit[:, :H], cost[:, :H], build, t[:, :H],
                             p["discount_rate_annual"][:, 0])
    npv_x, sroi_x = npv_sroi(benefit, cost, build, t, p["discount_rate_annual"][:, 0])
    return {"cost": cost, "benefit": benefit, "build": build,
            "npv": npv12, "sroi": sroi12, "npv_ext": npv_x, "sroi_ext": sroi_x}

# ---------------------------------------------------------------------
# 3. Running the whole chain
# ---------------------------------------------------------------------

def simulate(p):
    """Run the full chain. Returns dict of arrays (R, T) plus per-run scalars."""
    T = p["horizon"] + p.get("extension", 0)
    t = np.arange(1, T + 1)[None, :].astype(float)       # months 1..T

    trust, food, public, rumor, response_cost = reputation(p, t)
    U, M = adoption(p, t, trust)
    live_days = timeline(p, t)[1] * p["operating_days"]
    hold = np.minimum(p.get("listing_hold_days", 0), live_days) / p["operating_days"]
    M = M - food * np.minimum(M, hold)
    lam = demand(p, U, M, t)
    reserved, completed, listed = sales(p, M, lam)
    income, cost_recovery = umkm_income(p, completed, listed)
    saving, extra, per_student, eff = student_saving(p, completed, U)
    kg, co2 = waste(p, completed)
    finance = roi(p, income, saving, co2, t, completed, response_cost)

    out = {
        "month": np.broadcast_to(t, U.shape),
        "food_event": food, "food_escalation": public, "independent_rumor": rumor,
        "response_cost_rp": response_cost,
        "active_students": U, "active_umkm": M,
        "demand_per_umkm_day": lam,
        "portions_listed": listed, "portions_reserved": reserved,
        "portions_completed": completed,
        "sell_through": completed / np.maximum(listed, 1e-9),
        "umkm_income": income, "cost_recovery": cost_recovery,
        "student_saving": saving, "student_extra_spend": extra,
        "saving_per_student": per_student, "student_efficiency": eff,
        "waste_kg": kg, "co2e_kg": co2,
        "program_cost": finance["cost"], "benefit": finance["benefit"],
    }
    out["_npv"] = finance["npv"]
    out["_sroi"] = finance["sroi"]
    out["_npv_ext"] = finance["npv_ext"]
    out["_sroi_ext"] = finance["sroi_ext"]
    out["_fixed_cost"] = finance["build"]
    out["_H"] = p["horizon"]
    return out


def headline(out):
    """
    The numbers that go into Bab 4 and Bab 8 - one value per run (arrays (R,)).
    Main metrics cover the 12 deployment months (t=1..12).
    """
    H = out["_H"]
    c = {k: v[:, :H] for k, v in out.items() if not k.startswith("_")}
    total_cost = out["_fixed_cost"] + c["program_cost"].sum(axis=1)
    run_cost = c["program_cost"].sum(axis=1)
    waste_total = c["waste_kg"].sum(axis=1)
    income_total = c["umkm_income"].sum(axis=1)
    benefit_total = c["benefit"].sum(axis=1)
    last = H - 1
    return {
        # 4.1 UMKM
        "umkm_income_total_rp": income_total,
        "umkm_income_month12_rp": c["umkm_income"][:, last],
        "active_umkm_month12": c["active_umkm"][:, last],
        "umkm_income_per_umkm_month12_rp": c["umkm_income"][:, last] / np.maximum(c["active_umkm"][:, last], 1e-9),
        "sell_through_month12": c["sell_through"][:, last],
        "cost_recovery_month12": c["cost_recovery"][:, last],
        "pilot_portions_completed_t1": c["portions_completed"][:, 0],
        # 4.2 students
        "student_saving_total_rp": c["student_saving"].sum(axis=1),
        "saving_per_student_month12_rp": c["saving_per_student"][:, last],
        "student_efficiency_month12": c["student_efficiency"][:, last],
        "active_students_month12": c["active_students"][:, last],
        # 4.3 social / environment
        "portions_completed_total": c["portions_completed"].sum(axis=1),
        "waste_avoided_kg_total": waste_total,
        "co2e_avoided_kg_total": c["co2e_kg"].sum(axis=1),
        "response_cost_total_rp": c["response_cost_rp"].sum(axis=1),
        # 4.4 funder
        "build_cost_rp": out["_fixed_cost"],
        "run_cost_rp": run_cost,
        "total_program_cost_rp": total_cost,
        "contingency_used_rp": np.maximum(total_cost - rab.RAB_DIRECT, 0.0),
        "benefit_total_rp": benefit_total,
        "benefit_month12_rp": c["benefit"][:, last],
        "benefit_run_cost_ratio": benefit_total / np.maximum(run_cost, 1e-9),
        "npv_rp": out["_npv"],
        "sroi": out["_sroi"],
        "npv_ext36_rp": out["_npv_ext"],
        "sroi_ext36": out["_sroi_ext"],
        "cost_per_kg_waste_avoided_rp": total_cost / np.maximum(waste_total, 1e-9),
        "cost_per_rp_benefit": total_cost / np.maximum(benefit_total, 1e-9),
    }


def monthly_frame(out, run=0):
    """One run as a tidy DataFrame (rows = months)."""
    cols = {k: v[run] for k, v in out.items() if not k.startswith("_")}
    df = pd.DataFrame(cols)
    df["month"] = df["month"].astype(int)
    return df

# ---------------------------------------------------------------------
# 4. Plot helpers (shared by the three analysis scripts)
# ---------------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e6e5e1"
# categorical slots 1-3 of the validated reference palette (blue, orange, aqua)
COLORS = {"base": "#2a78d6", "pess": "#eb6834", "opt": "#1baf7a"}
LABELS = {"base": "Dasar", "pess": "Pesimistis", "opt": "Optimistis"}
XLAB = "Bulan deployment (t)"


def style_axes(ax, ylabel=None, xlabel=None, title=None):
    """Quiet chart: no box, faint horizontal grid, readable ink."""
    import matplotlib.pyplot as plt  # noqa: F401  (imported lazily)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, length=0)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2)
    if title:
        ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")


def new_figure(w=7.5, h=4.2):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(w, h), facecolor=SURFACE)
    return fig, ax


def rp_juta(x, _pos=None):
    """Axis formatter: Rp -> 'juta' (millions)."""
    return f"{x / 1e6:,.0f}"
