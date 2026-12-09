"""
Anàlisi de robustesa i revisió crítica dels resultats econòmics.

  A. El benefici unitari depèn del mode d'enviament?  (proves estadístiques)
  B. Test de permutació: quin "guany per redistribuir entre modes" s'obté
     només amb soroll?
  C. Validació fora de mostra (partició aleatòria per línies, per comandes i
     temporal), amb b_irm (model del projecte) i amb b_ir agrupat per modes.
  D. Revisió del risc de retard: comprovació del càlcul, per què augmenta, i
     formulació ALTERNATIVA amb un cost per unitat endarrerida (kappa).
  E. Sensibilitat al factor de capacitat (C = factor x històric).

El model del projecte NO es modifica. Les alternatives es construeixen només
canviant els paràmetres que s'entreguen al mateix optimitzador:
  - b_ir agrupat: mateix b per a tots els modes d'una (categoria, regió);
  - kappa: max sum (b - kappa*p) x - lambda p x^2, és a dir b' = b - kappa*p.
Com a solucionador es fa servir el Newton projectat corregit, validat a
experiments.py (mateix òptim que SLSQP i gradient projectat, residus KKT < 1e-12).
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from data_prep import load_and_clean_data, build_model_parameters
from model_math import net_benefit, expected_late_rate
from optimizers import projected_newton_method
from grafics import plt, save, MODE_COLORS, C_OPT, C_HIST, C_ALT, INK, INK2, GRID

LOW, BASE = 0.05, 1.0  # lambda / lambda_0: cobertura ~100 % i lambda calibrat


def solve(b, p, D, C, lam):
    return projected_newton_method(b, p, D, C, lam)["x"]


def pooled_b(params):
    """b_ir: benefici unitari mitjà de (categoria, regió), igual per a tots els modes."""
    xh = params["x_hist"]
    b_ir = (params["b"] * xh).sum(axis=2, keepdims=True) / xh.sum(axis=2, keepdims=True)
    return np.broadcast_to(b_ir, params["b"].shape).copy()


def eta_squared(values, groups):
    """Proporció de variància explicada per un factor (ANOVA d'un factor)."""
    grand = values.mean()
    ss_tot = ((values - grand) ** 2).sum()
    ss_between = sum(len(v) * (v.mean() - grand) ** 2 for _, v in values.groupby(groups))
    return float(ss_between / ss_tot)


def mean_ci(v):
    m = v.mean()
    h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return m, m - h, m + h


def run(output_dir=os.path.join("results", "robustesa")):
    os.makedirs(output_dir, exist_ok=True)
    df = load_and_clean_data()
    P = build_model_parameters(df, 8, 8, 1.05)
    cats, regs, modes = P["categories"], P["regions"], P["modes"]
    b, p, D, C, xh, lam0 = P["b"], P["p"], P["D"], P["C"], P["x_hist"], P["lambda_0"]
    sub = df[df["Category_Name"].isin(cats) & df["Order_Region"].isin(regs)].copy()
    out = {}

    # ================================================================ A
    print("=== A. El benefici unitari depèn del mode d'enviament? ===")
    up = sub["unit_profit"]
    rows = []
    for m in modes:
        v = up[sub["Shipping_Mode"] == m]
        mean, lo, hi = mean_ci(v)
        rows.append({"grup": "mode", "nom": m, "n_linies": len(v), "mitjana": mean,
                     "ic95_inf": lo, "ic95_sup": hi, "mediana": v.median()})
    for c in cats:
        v = up[sub["Category_Name"] == c]
        mean, lo, hi = mean_ci(v)
        rows.append({"grup": "categoria", "nom": c, "n_linies": len(v), "mitjana": mean,
                     "ic95_inf": lo, "ic95_sup": hi, "mediana": v.median()})
    df_a = pd.DataFrame(rows)
    df_a.to_csv(os.path.join(output_dir, "benefici_unitari_per_mode_i_categoria.csv"), index=False)

    kw_mode = stats.kruskal(*[up[sub["Shipping_Mode"] == m] for m in modes]).pvalue
    kw_cat = stats.kruskal(*[up[sub["Category_Name"] == c] for c in cats]).pvalue
    kw_within = {c: float(stats.kruskal(*[g["unit_profit"] for _, g in
                                          sub[sub["Category_Name"] == c].groupby("Shipping_Mode")]).pvalue)
                 for c in cats}
    eta = {f: eta_squared(up, sub[col]) for f, col in
           [("mode", "Shipping_Mode"), ("categoria", "Category_Name"), ("regio", "Order_Region")]}
    cell = sub.groupby(["Category_Name", "Order_Region", "Shipping_Mode"])["unit_profit"].agg(["size", "std"])
    se_cell = (cell["std"] / np.sqrt(cell["size"])).mean()
    spread = float((b.max(axis=2) - b.min(axis=2)).mean())
    out["A"] = {"kruskal_p_mode": float(kw_mode), "kruskal_p_categoria": float(kw_cat),
                "kruskal_p_mode_dins_categoria": kw_within, "eta2": eta,
                "linies_min_per_cella": int(cell["size"].min()),
                "error_estandard_mitja_b_cella": float(se_cell),
                "rang_mitja_b_entre_modes_dins_ir": spread}
    print(f"Kruskal-Wallis mode: p = {kw_mode:.3f} | categoria: p = {kw_cat:.1e}")
    print(f"Kruskal-Wallis mode dins de cada categoria: min p = {min(kw_within.values()):.3f}")
    print("Variància explicada (eta^2): " + ", ".join(f"{k} {v:.2%}" for k, v in eta.items()))
    print(f"Rang mitjà de b entre modes dins (i,r): {spread:.2f} €/u | error estàndard mitjà "
          f"d'una cel·la: {se_cell:.2f} €/u | mín. línies per cel·la: {int(cell['size'].min())}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True,
                             gridspec_kw=dict(width_ratios=[1, 1.9]))
    for ax, grup, col in [(axes[0], "mode", None), (axes[1], "categoria", C_OPT)]:
        d = df_a[df_a["grup"] == grup].reset_index(drop=True)
        if grup == "categoria":
            d = d.sort_values("mitjana").reset_index(drop=True)
        colors = MODE_COLORS if grup == "mode" else [col] * len(d)
        ax.bar(range(len(d)), d["mitjana"], color=colors, width=0.6)
        ax.errorbar(range(len(d)), d["mitjana"], yerr=[d["mitjana"] - d["ic95_inf"],
                    d["ic95_sup"] - d["mitjana"]], fmt="none", ecolor=INK, capsize=3, lw=1)
        ax.set_xticks(range(len(d)))
        ax.set_xticklabels(d["nom"], rotation=30, ha="right", fontsize=8)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Benefici per unitat (€/u, mitjana i IC 95 %)")
    axes[0].set_title(f"(a) Per mode — Kruskal-Wallis p = {kw_mode:.2f}\n"
                      f"η² = {eta['mode']:.2%} de la variància")
    axes[1].set_title(f"(b) Per categoria — Kruskal-Wallis p < 1e-10\n"
                      f"η² = {eta['categoria']:.1%} de la variància")
    save(fig, output_dir, "benefici_per_mode_i_categoria.png")

    # ================================================================ B
    print("\n=== B. Test de permutació: guany per redistribuir entre modes amb soroll pur ===")
    x_low = solve(b, p, D, C, LOW * lam0)
    gain_obs = float((b * x_low).sum() / (b * xh).sum() - 1)
    rng = np.random.default_rng(12345)
    perm_gains = []
    groups = sub.groupby(["Category_Name", "Order_Region"]).indices
    base_up = sub["unit_profit"].to_numpy()
    qty = sub["Order_Item_Quantity"].to_numpy()
    for _ in range(30):
        shuffled = base_up.copy()
        for idx in groups.values():
            shuffled[idx] = rng.permutation(shuffled[idx])
        s2 = sub.copy()
        s2["Order_Profit_Per_Order"] = shuffled * qty  # el mode ja no aporta informació
        Q = build_model_parameters(s2, None, None, 1.05)
        x = solve(Q["b"], Q["p"], Q["D"], Q["C"], LOW * Q["lambda_0"])
        perm_gains.append(float((Q["b"] * x).sum() / (Q["b"] * Q["x_hist"]).sum() - 1))
    perm_gains = np.array(perm_gains)
    p_perm = float((np.sum(perm_gains >= gain_obs) + 1) / (len(perm_gains) + 1))
    out["B"] = {"guany_observat": gain_obs, "guany_permutacions_mitjana": float(perm_gains.mean()),
                "guany_permutacions_min": float(perm_gains.min()),
                "guany_permutacions_max": float(perm_gains.max()), "p_valor": p_perm,
                "n_permutacions": len(perm_gains)}
    pd.DataFrame({"guany_permutacio": perm_gains}).to_csv(
        os.path.join(output_dir, "permutacions_guany.csv"), index=False)
    print(f"Guany observat (lambda = {LOW} lambda_0, cobertura 100 %): {gain_obs:+.1%}")
    print(f"Guany amb el benefici barrejat entre modes (30 permutacions): mitjana "
          f"{perm_gains.mean():+.1%}, rang [{perm_gains.min():+.1%}, {perm_gains.max():+.1%}]"
          f" -> p-valor = {p_perm:.2f}")

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.hist(perm_gains * 100, bins=12, color=GRID, edgecolor=INK2,
            label="Guany amb el benefici permutat entre modes (soroll pur)")
    ax.axvline(gain_obs * 100, color=C_HIST, lw=2.5, label=f"Guany observat amb les dades reals ({gain_obs:+.1%})")
    ax.set_xlabel("Increment del benefici brut vs. històric amb cobertura 100 % (%)")
    ax.set_ylabel("Nre. de permutacions")
    ax.set_title(f"Test de permutació (30 permutacions dins de cada categoria-regió) — p = {p_perm:.2f}")
    ax.legend(loc="upper left")
    save(fig, output_dir, "test_permutacio.png")

    # ================================================================ C
    print("\n=== C. Validació fora de mostra ===")
    splits = []
    for seed in range(10):
        splits.append(("aleatòria per línies", seed,
                       np.random.default_rng(seed).random(len(sub)) < 0.5))
    if "Order_Id" in sub.columns:
        orders = sub["Order_Id"].unique()
        for seed in range(10):
            chosen = set(np.random.default_rng(100 + seed).choice(orders, len(orders) // 2, replace=False))
            splits.append(("aleatòria per comandes", seed, sub["Order_Id"].isin(chosen).to_numpy()))
    date_col = next((c for c in sub.columns if c.lower().startswith("order_date")), None)
    if date_col is not None:
        dates = pd.to_datetime(sub[date_col], errors="coerce")
        splits.append(("temporal (2015-16 → 2017-18)", 0, (dates < "2017-01-01").to_numpy()))

    rows = []
    for split_name, seed, mask in splits:
        s_a, s_b = sub[mask], sub[~mask]
        keep_c = set(s_a["Category_Name"]) & set(s_b["Category_Name"])
        keep_r = set(s_a["Order_Region"]) & set(s_b["Order_Region"])
        if len(keep_c) < len(cats) or len(keep_r) < len(regs):
            # (passa a la partició temporal: algunes regions no tenen vendes el 2017-18)
            print(f"  Partició '{split_name}': es restringeix a {len(keep_c)} categories i "
                  f"{len(keep_r)} regions presents als dos períodes")
            s_a = s_a[s_a["Category_Name"].isin(keep_c) & s_a["Order_Region"].isin(keep_r)]
            s_b = s_b[s_b["Category_Name"].isin(keep_c) & s_b["Order_Region"].isin(keep_r)]
        A = build_model_parameters(s_a, None, None, 1.05)
        B = build_model_parameters(s_b, None, None, 1.05)
        for est, bA in [("b_irm (model del projecte)", A["b"]), ("b_ir agrupat per modes", pooled_b(A))]:
            for mult in [LOW, BASE]:
                x = solve(bA, A["p"], A["D"], A["C"], mult * A["lambda_0"])
                rows.append({
                    "particio": split_name, "seed": seed, "estimador": est, "lambda_mult": mult,
                    "cobertura": x.sum() / A["D"].sum(),
                    "guany_dins_mostra": (bA * x).sum() / (bA * A["x_hist"]).sum() - 1,
                    "guany_fora_mostra": (B["b"] * x).sum() / (B["b"] * A["x_hist"]).sum() - 1,
                    "risc_dins_mostra": expected_late_rate(x, A["p"]),
                    "risc_fora_mostra": expected_late_rate(x, B["p"]),
                    "risc_historic_fora_mostra": expected_late_rate(A["x_hist"], B["p"]),
                    "benefici_unitari_vs_hist_fora": ((B["b"] * x).sum() / x.sum())
                    / ((B["b"] * A["x_hist"]).sum() / A["x_hist"].sum()) - 1,
                })
    df_c = pd.DataFrame(rows)
    df_c.to_csv(os.path.join(output_dir, "validacio_fora_mostra.csv"), index=False)
    agg = (df_c.groupby(["particio", "estimador", "lambda_mult"])
           [["cobertura", "guany_dins_mostra", "guany_fora_mostra", "risc_fora_mostra",
             "risc_historic_fora_mostra", "benefici_unitari_vs_hist_fora"]]
           .agg(["mean", "std"]))
    agg.to_csv(os.path.join(output_dir, "validacio_fora_mostra_resum.csv"))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print((agg.xs("mean", axis=1, level=1) * 100).round(1))
    out["C"] = {f"{k[0]} | {k[1]} | {k[2]}": {c: float(agg.loc[k, (c, 'mean')]) for c in
                ["cobertura", "guany_dins_mostra", "guany_fora_mostra", "benefici_unitari_vs_hist_fora"]}
                for k in agg.index}

    split_names = list(dict.fromkeys(df_c["particio"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, mult in zip(axes, [LOW, BASE]):
        labels, ins, outs, outs_sd = [], [], [], []
        for est in ["b_irm (model del projecte)", "b_ir agrupat per modes"]:
            for sp in split_names:
                g = df_c[(df_c["estimador"] == est) & (df_c["particio"] == sp) & (df_c["lambda_mult"] == mult)]
                short = {"aleatòria per línies": "línies", "aleatòria per comandes": "comandes"}
                labels.append(f"{'b_irm' if est.startswith('b_irm') else 'b_ir'}\n"
                              f"{short.get(sp, sp.split(' (')[0])}")
                ins.append(g["guany_dins_mostra"].mean() * 100)
                outs.append(g["guany_fora_mostra"].mean() * 100)
                outs_sd.append(g["guany_fora_mostra"].std() * 100 if len(g) > 1 else 0)
        xx = np.arange(len(labels))
        ax.bar(xx - 0.19, ins, 0.36, color=C_OPT, label="Dins de mostra (dades d'estimació)")
        ax.bar(xx + 0.19, outs, 0.36, yerr=outs_sd, color=C_HIST, capsize=3,
               error_kw=dict(ecolor=INK2, lw=1), label="Fora de mostra (dades no vistes)")
        for xi, v in zip(xx + 0.19, outs):
            ax.text(xi, v + (1.2 if v >= 0 else -3.2), f"{v:+.1f}", ha="center", fontsize=7.5)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(xx); ax.set_xticklabels(labels, fontsize=7.5)
        ax.grid(axis="x", visible=False)
        cov = df_c[df_c["lambda_mult"] == mult]["cobertura"].mean()
        ax.set_title(f"λ = {mult:g}·λ₀  (cobertura ≈ {cov:.0%})")
    axes[0].set_ylabel("Variació del benefici brut vs. històric (%)")
    axes[0].legend(loc="lower left")
    save(fig, output_dir, "validacio_fora_mostra.png")

    # ================================================================ D
    print("\n=== D. Risc de retard ===")
    late_model = expected_late_rate(xh, p)
    late_qty = float((sub["Late_delivery_risk"] * sub["Order_Item_Quantity"]).sum()
                     / sub["Order_Item_Quantity"].sum())
    late_lines = float(sub["Late_delivery_risk"].mean())
    sched = sub.groupby("Shipping_Mode")[["Days_for_shipment_scheduled", "Days_for_shipping_real",
                                          "Late_delivery_risk"]].mean().reindex(modes)
    sched.to_csv(os.path.join(output_dir, "terminis_i_risc_per_mode.csv"))
    print(f"Risc històric segons el model Σp·x/Σx = {late_model:.2%} | proporció real d'unitats "
          f"tard = {late_qty:.2%} | proporció de línies tard = {late_lines:.2%}")
    print(sched.round(2).to_string())

    # Per què augmenta: amb b_ir agrupat (sense soroll) també passa?
    x_pool_low = solve(pooled_b(P), p, D, C, LOW * lam0)
    x_pool_base = solve(pooled_b(P), p, D, C, BASE * lam0)
    late_limit = float(np.maximum(b, 0).sum() / (np.maximum(b, 0) / p).sum())
    print(f"Risc amb b_ir agrupat: cobertura 100 % -> {expected_late_rate(x_pool_low, p):.2%}; "
          f"lambda_0 -> {expected_late_rate(x_pool_base, p):.2%} (històric {late_model:.2%})")

    # Formulació alternativa: cost per unitat endarrerida kappa (€/unitat tard)
    kappas = [0, 1, 2, 5, 10, 15, 20, 30]
    b_pool = pooled_b(P)  # per avaluar el brut sense el soroll de b entre modes
    rows = []
    for mult in [LOW, BASE]:
        for kp in kappas:
            x = solve(b - kp * p, p, D, C, mult * lam0)
            rows.append({"lambda_mult": mult, "kappa": kp,
                         "gross_profit": float((b * x).sum()),
                         "gross_profit_b_ir": float((b_pool * x).sum()),
                         "net_benefit_model_original": net_benefit(x, b, p, mult * lam0),
                         "late_rate": expected_late_rate(x, p),
                         "late_units": float((p * x).sum()),
                         "coverage": x.sum() / D.sum(),
                         **{f"share_{m}": float(x[:, :, k].sum() / x.sum()) for k, m in enumerate(modes)}})
    df_d = pd.DataFrame(rows)
    df_d.to_csv(os.path.join(output_dir, "alternativa_kappa.csv"), index=False)
    print("Alternativa kappa (cost per unitat endarrerida):")
    print(df_d[["lambda_mult", "kappa", "gross_profit", "gross_profit_b_ir", "late_rate", "coverage",
                "share_Standard Class", "share_First Class"]].round(3).to_string(index=False))
    out["D"] = {"risc_model_historic": late_model, "risc_real_unitats": late_qty,
                "risc_real_linies": late_lines, "limit_sense_restriccions": late_limit,
                "risc_b_ir_cobertura100": expected_late_rate(x_pool_low, p),
                "risc_b_ir_lambda0": expected_late_rate(x_pool_base, p)}

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True)
    for mult, ls, lab in [(LOW, "--", "λ = 0,05·λ₀"), (BASE, "-", "λ = λ₀")]:
        g = df_d[df_d["lambda_mult"] == mult]
        axes[0].plot(g["kappa"], g["late_rate"] * 100, color=C_ALT, ls=ls, marker="o", ms=4, label=lab)
        axes[1].plot(g["kappa"], g["gross_profit_b_ir"] / 1e6, color=C_ALT, ls=ls, marker="o", ms=4, label=lab)
        axes[2].plot(g["kappa"], g["coverage"] * 100, color=C_ALT, ls=ls, marker="o", ms=4, label=lab)
    axes[0].axhline(late_model * 100, color=C_HIST, lw=1.5, label="Històric")
    axes[1].axhline((b_pool * xh).sum() / 1e6, color=C_HIST, lw=1.5, label="Històric")
    axes[0].set_title("(a) Risc de retard mitjà (%)")
    axes[1].set_title("(b) Benefici brut avaluat amb b_ir (M€)")
    axes[2].set_title("(c) Cobertura de la demanda (%)")
    for a in axes:
        a.set_xlabel("κ (€ de cost per unitat endarrerida)")
        a.legend(fontsize=7.5)
    fig.suptitle("ALTERNATIVA (no és el model del projecte): max Σ (b − κ·p)·x − λ·p·x²",
                 x=0.01, ha="left", fontsize=10.5)
    save(fig, output_dir, "alternativa_cost_per_retard.png")

    # ================================================================ E
    print("\n=== E. Sensibilitat al factor de capacitat (C = factor x històric) ===")
    rows = []
    for cm in [1.0, 1.05, 1.1, 1.25, 1.5, 2.0, 3.0]:
        Q = build_model_parameters(df, 8, 8, cm)
        sol = projected_newton_method(Q["b"], Q["p"], Q["D"], Q["C"], lam0)
        x = sol["x"]
        sd = Q["C"][:, 3] - x[:, :, 3].sum(axis=0)
        rows.append({"capacity_multiplier": cm, "net_benefit": sol["net_benefit"],
                     "gross_profit": float((Q["b"] * x).sum()), "late_rate": expected_late_rate(x, Q["p"]),
                     "coverage": x.sum() / Q["D"].sum(),
                     "active_capacity": int((Q["C"] - x.sum(axis=0) < 1e-3).sum()),
                     "same_day_regions_saturated": int((sd < 1e-3).sum()),
                     "same_day_share": float(x[:, :, 3].sum() / x.sum())})
    df_e = pd.DataFrame(rows)
    df_e.to_csv(os.path.join(output_dir, "sensibilitat_capacitat.csv"), index=False)
    print(df_e.round(4).to_string(index=False))
    out["E"] = df_e.to_dict(orient="records")

    with open(os.path.join(output_dir, "resum_robustesa.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False, default=float)
    print(f"\nResultats guardats a '{output_dir}/'.")


if __name__ == "__main__":
    run()
