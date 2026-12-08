"""Uji tekanan dengan profil dasar. Kejadian dipaksakan di bulan deployment ke-6."""
import pandas as pd
import model as m


def main():
    p = m.scenario_params(m.load_raw())
    elapsed = 6 - p["launch_delay_months"] - 0.5
    food_draw = 1 - (1 - p["foodsafety_incident_prob_annual"]) ** (elapsed / 12)
    rumor_draw = 1 - (1 - p["rumor_prob_annual"]) ** (elapsed / 12)
    rows = []
    for label, food, public, rumor in [
        ("Tanpa kejadian pangan atau reputasi", False, False, False),
        ("Insiden lokal", True, False, False),
        ("Insiden dan keluhan meluas", True, True, False),
        ("Rumor independen", False, False, True),
    ]:
        case = dict(p, food_draw=food_draw if food else 1.0,
                    public_draw=0.0 if public else 1.0,
                    rumor_draw=rumor_draw if rumor else 1.0)
        out = m.simulate(case)
        for key, active in [("food_event", food), ("food_escalation", public),
                            ("independent_rumor", rumor)]:
            assert out[key].sum() == int(active) and out[key][0, 5] == int(active)
        h = m.headline(out)
        rows.append({"skenario": label, **{k: h[k][0] for k in (
            "portions_completed_total", "umkm_income_total_rp", "response_cost_total_rp",
            "student_saving_total_rp", "total_program_cost_rp", "sroi")}})
    m.OUT_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(m.OUT_DIR / "stress_reputasi.csv", index=False)


if __name__ == "__main__":
    main()
