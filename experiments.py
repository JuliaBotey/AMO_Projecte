"""
Experiments principals del projecte:
  1. Comparació d'algorismes (gradient projectat, Newton projectat, SLSQP) amb lambda_0.
  2. Verificació KKT de la solució de cada mètode.
  3. Comparació política històrica vs òptima (brut, penalització, net, risc, cobertura).
  4. Preus ombra (mu, nu).
  5. Anàlisi de sensibilitat sobre lambda.
Tots els resultats es guarden a results/ (CSV, JSON i PNG).
"""
import json
import os

import numpy as np
import pandas as pd

from data_prep import load_and_clean_data, build_model_parameters
from model_math import (
    net_benefit, expected_late_rate, check_kkt_conditions, hessian_diag_min,
)
from optimizers import (
    projected_gradient_descent,
    projected_newton_method,
    solve_with_scipy_sqp,
    estimate_multipliers,
    _projected_descent,
)
from grafics import plt, save, MODE_COLORS, C_OPT, C_HIST, INK, INK2, GRID

LAMBDA_MULTS = np.unique(np.round(np.concatenate([
    [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0],
    np.geomspace(0.02, 16, 25),
]), 6))


def allocation_metrics(x, b, p, D, lam, alpha=2.0) -> dict:
    total = float(np.sum(x))
    return {
        "gross_profit": float(np.sum(b * x)),
        "penalty": float(np.sum(lam * p * x**alpha)),
        "net_benefit": net_benefit(x, b, p, lam, alpha),
        "units": total,
        "demand_coverage": total / float(np.sum(D)),
        "expected_late_rate": expected_late_rate(x, p),
        "expected_late_units": float(np.sum(p * x)),
    }


def run_experiments(output_dir: str = "results") -> dict:
    os.makedirs(output_dir, exist_ok=True)
    alpha = 2.0

    # ------------------------------------------------------------------ dades
    df_orders = load_and_clean_data()
    params = build_model_parameters(df_orders, top_categories=8, top_regions=8,
                                    capacity_multiplier=1.05)
    b, p, D, C = params["b"], params["p"], params["D"], params["C"]
    x_hist, lam0 = params["x_hist"], params["lambda_0"]
    cats, regs, modes = params["categories"], params["regions"], params["modes"]

    print("=== RESUM DEL PROBLEMA ===")
    print(f"Línies de comanda vàlides: {len(df_orders)}")
    print(f"Categories ({len(cats)}): {cats}")
    print(f"Regions ({len(regs)}): {regs}")
    print(f"Modes ({len(modes)}): {modes}")
    print(f"Variables: {b.size} | Restriccions de demanda: {D.size} | de capacitat: {C.size}")
    print(f"Combinacions (i,r,m) sense dades: {params['n_unobserved']}")
    print(f"Lambda base calibrat (lam_0): {lam0:.6e}")

    # --------------------------------------------- 1-2. algorismes + KKT
    res_pgd = projected_gradient_descent(b, p, D, C, lam=lam0, alpha=alpha)
    res_newton = projected_newton_method(b, p, D, C, lam=lam0, alpha=alpha)
    res_sqp = solve_with_scipy_sqp(b, p, D, C, lam=lam0, alpha=alpha)

    # Versió inicial de Newton (projecció euclidiana) només per documentar l'error
    def _h(x):
        return np.maximum(hessian_diag_min(x, p, lam0, alpha), 1e-12)

    res_newton_v1 = _projected_descent(
        b, p, D, C, lam0, alpha,
        direction=lambda x, g: g / _h(x), metric=lambda x: None,
        initial_step=1.0, max_iter=300, tol=1e-10,
        method_name="Newton amb projecció euclidiana (v1)",
    )

    x_ref = res_newton["x"]
    rows = []
    print("\n=== COMPARACIÓ D'ALGORISMES (lambda = lambda_0, alpha = 2) ===")
    for r in [res_pgd, res_newton, res_sqp, res_newton_v1]:
        mu, nu = (r["mu"], r["nu"]) if "mu" in r else estimate_multipliers(
            r["x"], b, p, D, C, lam0, alpha)
        kkt = check_kkt_conditions(r["x"], mu, nu, b, p, D, C, lam0, alpha)
        rows.append({
            "method": r["method"],
            "net_benefit": r["net_benefit"],
            "iterations": r["iterations"],
            "elapsed_sec": r["elapsed_sec"],
            "converged_or_success": r.get("converged", r.get("success")),
            "max_abs_diff_x_vs_newton": float(np.max(np.abs(r["x"] - x_ref))),
            "kkt_max_relative_residual": kkt["max_relative_residual"],
            "kkt_satisfied": kkt["kkt_satisfied"],
            **{f"kkt_rel_{k}": v for k, v in kkt["relative"].items()},
            **{f"kkt_abs_{k}": v for k, v in kkt["absolute"].items()},
        })
        print(f"- {r['method']:38s} | Benefici net: {r['net_benefit']:13.2f} | "
              f"Iter.: {r['iterations']:4d} | Temps: {r['elapsed_sec']:.3f} s | "
              f"KKT (res. rel. màx.): {kkt['max_relative_residual']:.1e} -> "
              f"{'OK' if kkt['kkt_satisfied'] else 'NO'}")
    df_alg = pd.DataFrame(rows)
    df_alg.to_csv(os.path.join(output_dir, "comparacio_algorismes.csv"), index=False)

    print(f"\nEstat SLSQP: success={res_sqp['success']} (status {res_sqp['status']}): "
          f"{res_sqp['message']}")
    if not res_sqp["success"]:
        print("  -> SLSQP no pot millorar més l'objectiu amb la seva cerca lineal. La solució "
              "és vàlida només si passa la comprovació KKT (vegeu la taula).")

    # --------------------------------------- 3. històric vs òptim
    x_opt, mu_opt, nu_opt = res_sqp["x"], res_sqp["mu"], res_sqp["nu"]
    m_hist = allocation_metrics(x_hist, b, p, D, lam0, alpha)
    m_opt = allocation_metrics(x_opt, b, p, D, lam0, alpha)
    df_cmp = pd.DataFrame([{"politica": "Historica", **m_hist}, {"politica": "Optima", **m_opt}])
    df_cmp.to_csv(os.path.join(output_dir, "historic_vs_optim.csv"), index=False)

    print("\n=== COMPARACIÓ POLÍTICA HISTÒRICA VS. ÒPTIMA (lambda_0) ===")
    for name, m in [("Històrica", m_hist), ("Òptima", m_opt)]:
        print(f"{name:9s} -> Brut: {m['gross_profit']:12.2f} | Penalització: {m['penalty']:12.2f} | "
              f"Net: {m['net_benefit']:12.2f} | Risc mitjà: {m['expected_late_rate']:.2%} | "
              f"Cobertura: {m['demand_coverage']:.1%}")
    print("  Nota: l'òptim sempre té un benefici net >= que l'històric, perquè l'històric és "
          "factible; la magnitud de la diferència depèn de lambda (vegeu la sensibilitat).")

    by_mode = pd.DataFrame({
        "mode": modes,
        "hist_units": x_hist.sum(axis=(0, 1)),
        "opt_units": x_opt.sum(axis=(0, 1)),
        "capacity_total": C.sum(axis=0),
        "mean_p": [float(np.mean(p[:, :, k])) for k in range(len(modes))],
    })
    by_mode["hist_share"] = by_mode["hist_units"] / by_mode["hist_units"].sum()
    by_mode["opt_share"] = by_mode["opt_units"] / by_mode["opt_units"].sum()
    by_mode.to_csv(os.path.join(output_dir, "distribucio_per_mode.csv"), index=False)

    by_cat = pd.DataFrame({
        "category": cats,
        "mean_unit_profit": (b * x_hist).sum(axis=(1, 2)) / x_hist.sum(axis=(1, 2)),
        "demand": D.sum(axis=1),
        "opt_units": x_opt.sum(axis=(1, 2)),
    })
    by_cat["coverage"] = by_cat["opt_units"] / by_cat["demand"]
    by_cat.to_csv(os.path.join(output_dir, "cobertura_per_categoria.csv"), index=False)

    # ------------------------------------------------ 4. preus ombra
    pd.DataFrame(nu_opt, index=regs, columns=modes).to_csv(
        os.path.join(output_dir, "preus_ombra_capacitat_nu.csv"))
    pd.DataFrame(mu_opt, index=cats, columns=regs).to_csv(
        os.path.join(output_dir, "preus_ombra_demanda_mu.csv"))
    print("\n=== PREUS OMBRA (lambda_0) ===")
    print(f"Restriccions actives: demanda {int((mu_opt > 0).sum())}/{mu_opt.size}, "
          f"capacitat {int((nu_opt > 0).sum())}/{nu_opt.size}")
    for r_i, m_i in zip(*np.where(nu_opt > 0)):
        print(f"  nu[{regs[r_i]}, {modes[m_i]}] = {nu_opt[r_i, m_i]:.2f} €/unitat de capacitat")

    # ----------------------------------------------- 5. sensibilitat lambda
    sens_rows = []
    for mult in LAMBDA_MULTS:
        lam_val = mult * lam0
        sol = solve_with_scipy_sqp(b, p, D, C, lam=lam_val, alpha=alpha)
        x_s = sol["x"]
        sens_rows.append({
            "lambda_mult": mult,
            "lambda": lam_val,
            **allocation_metrics(x_s, b, p, D, lam_val, alpha),
            "hist_net_benefit": net_benefit(x_hist, b, p, lam_val, alpha),
            **{f"share_{modes[k]}": float(x_s[:, :, k].sum() / max(x_s.sum(), 1e-12))
               for k in range(len(modes))},
            "active_demand": int((D - x_s.sum(axis=2) < 1e-3).sum()),
            "active_capacity": int((C - x_s.sum(axis=0) < 1e-3).sum()),
            "slsqp_success": sol["success"],
            # Validació de cada solució (SLSQP sovint acaba amb status 8)
            "kkt_max_relative_residual": check_kkt_conditions(
                x_s, sol["mu"], sol["nu"], b, p, D, C, lam_val, alpha)["max_relative_residual"],
        })
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(os.path.join(output_dir, "sensitivity_lambda.csv"), index=False)
    print(f"\nSensibilitat: {len(df_sens)} valors de lambda; SLSQP success=True en "
          f"{int(df_sens['slsqp_success'].sum())}; residu KKT relatiu màxim de totes les "
          f"solucions = {df_sens['kkt_max_relative_residual'].max():.1e}")

    # Límit teòric del risc quan cap restricció és activa: x* = b / (2 lam p)
    # => risc mitjà = sum(b+) / sum(b+/p), independent de lambda
    b_pos = np.maximum(b, 0.0)
    late_limit = float(b_pos.sum() / (b_pos / p).sum())
    lam_hist_zero = m_hist["gross_profit"] / float(np.sum(p * x_hist**2))

    # ===================================================== GRÀFICS
    figs = []

    # G1. Convergència: distància a l'òptim en escala logarítmica
    f_star = max(r["net_benefit"] for r in [res_pgd, res_newton, res_sqp])
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    curves = [
        (res_pgd, C_OPT, "-", "Gradient projectat (pas 1/L)"),
        (res_newton, MODE_COLORS[1], "-", "Newton projectat (mètrica H)"),
        (res_sqp, MODE_COLORS[2], "-", "SLSQP (SciPy)"),
        (res_newton_v1, INK2, ":", "Newton amb projecció euclidiana (v1, incorrecte)"),
    ]
    floor = 1e-6
    for r, col, ls, lab in curves:
        gap = np.maximum(f_star - np.asarray(r["history"]), floor)
        ax.plot(np.arange(len(gap)), gap, color=col, ls=ls,
                marker="o" if len(gap) < 12 else None, ms=7, label=f"{lab} — {r['iterations']} it.")
    ax.set_yscale("log")
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlim(0, max(len(r["history"]) for r, *_ in curves) * 1.1)
    ax.axhline(floor, color=GRID, lw=1)
    ax.text(0.2, floor * 2.2, "precisió de màquina (gap ≤ 1e-6 €)", fontsize=8, color=INK2)
    ax.set_xlabel("Iteració (escala lineal fins a 10, logarítmica després)")
    ax.set_ylabel("F* − F(x_k)  (€, escala log)")
    ax.set_title(f"Convergència cap a l'òptim amb λ = λ₀   (F* = {f_star:,.2f} €)".replace(",", " "))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    figs.append(save(fig, output_dir, "convergencia_algorismes.png"))

    # G2. Sensibilitat en lambda: 4 subgràfics amb escales independents
    s = df_sens
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    a = axes[0, 0]
    a.plot(s["lambda_mult"], s["net_benefit"] / 1e6, color=C_OPT, label="Òptim")
    a.plot(s["lambda_mult"], s["hist_net_benefit"] / 1e6, color=C_HIST, label="Històric")
    a.axhline(0, color=INK2, lw=0.8)
    a.set_ylim(-3, 2.6)  # l'històric cau fins a ~-41 M€: es retalla i s'indica
    a.annotate("l'històric continua baixant\n"
               f"({s['hist_net_benefit'].iloc[-1] / 1e6:.0f} M€ a "
               f"{s['lambda_mult'].iloc[-1]:.0f}·λ₀)", (s["lambda_mult"].iloc[-1], -3),
               xytext=(-10, 18), textcoords="offset points", ha="right", fontsize=8, color=INK2)
    a.set_ylabel("M€"); a.set_title("(a) Benefici net ajustat Σ(b·x − λ·p·x²)")
    a.legend(loc="lower left")
    a = axes[0, 1]
    a.plot(s["lambda_mult"], s["gross_profit"] / 1e6, color=C_OPT, label="Òptim")
    a.axhline(m_hist["gross_profit"] / 1e6, color=C_HIST, label="Històric (no depèn de λ)")
    a.set_ylabel("M€"); a.set_title("(b) Benefici brut Σ b·x"); a.legend()
    a = axes[1, 0]
    a.plot(s["lambda_mult"], s["expected_late_rate"] * 100, color=C_OPT, label="Òptim")
    a.axhline(m_hist["expected_late_rate"] * 100, color=C_HIST, label="Històric")
    a.axhline(late_limit * 100, color=INK2, ls="--", lw=1,
              label=f"Límit sense restriccions Σb/Σ(b/p) = {late_limit:.2%}")
    a.set_ylim(50, 65)
    a.set_ylabel("%"); a.set_title("(c) Risc de retard mitjà Σp·x / Σx (eix 50–65 %)")
    a.legend(loc="lower right")
    a = axes[1, 1]
    a.plot(s["lambda_mult"], s["demand_coverage"] * 100, color=C_OPT, label="Òptim")
    a.axhline(100, color=C_HIST, label="Històric (100 % per definició de D)")
    a.set_ylim(0, 105)
    a.set_ylabel("%"); a.set_title("(d) Cobertura de la demanda Σx / ΣD"); a.legend(loc="lower left")
    for a in axes.ravel():
        a.set_xscale("log")
        a.axvline(1.0, color=GRID, lw=2, zorder=0)
    for a in axes[1]:
        a.set_xlabel("λ / λ₀ (escala log; línia vertical = λ₀)")
    figs.append(save(fig, output_dir, "sensibilitat_lambda.png"))

    # G3. Composició per modes en funció de lambda
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    bottom = np.zeros(len(s))
    hist_share = by_mode["hist_share"].values
    for k, m in enumerate(modes):
        v = s[f"share_{m}"].values * 100
        ax.fill_between(s["lambda_mult"], bottom, bottom + v, color=MODE_COLORS[k], lw=0,
                        label=f"{m} (hist. {hist_share[k]:.0%})")
        ax.plot(s["lambda_mult"], bottom + v, color="white", lw=1.5)
        bottom += v
    ax.set_xscale("log"); ax.set_ylim(0, 100)
    ax.set_xlabel("λ / λ₀ (escala log)"); ax.set_ylabel("Quota del volum enviat (%)")
    ax.set_title("Repartiment del volum entre modes a la solució òptima")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    figs.append(save(fig, output_dir, "mix_modes_lambda.png"))

    # G4. Distribució per mode: unitats i quota
    idx = np.arange(len(modes)); w = 0.38
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.bar(idx - w / 2, by_mode["hist_units"] / 1e3, w, color=C_HIST, label="Històric")
    a1.bar(idx + w / 2, by_mode["opt_units"] / 1e3, w, color=C_OPT, label="Òptim (λ₀)")
    a1.set_ylabel("Milers d'unitats"); a1.set_title("(a) Unitats enviades per mode")
    a2.bar(idx - w / 2, by_mode["hist_share"] * 100, w, color=C_HIST, label="Històric")
    a2.bar(idx + w / 2, by_mode["opt_share"] * 100, w, color=C_OPT, label="Òptim (λ₀)")
    a2.set_ylabel("% del volum"); a2.set_title("(b) Quota del volum per mode")
    for a in (a1, a2):
        a.set_xticks(idx); a.set_xticklabels(modes, fontsize=8.5); a.legend()
        a.grid(axis="x", visible=False)
    for k in idx:
        a2.text(k, max(by_mode["hist_share"][k], by_mode["opt_share"][k]) * 100 + 1.5,
                f"p̄={by_mode['mean_p'][k]:.2f}", ha="center", fontsize=8, color=INK2)
    figs.append(save(fig, output_dir, "distribucio_modes.png"))

    # G5. Preus ombra
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw=dict(width_ratios=[1, 1.7]))
    for ax_, M, xl, yl, title in [
        (a1, nu_opt, modes, regs, "ν (capacitat), €/unitat extra"),
        (a2, mu_opt, [r.replace(" ", "\n", 1) for r in regs], cats, "μ (demanda), €/unitat extra"),
    ]:
        ax_.imshow(M, cmap="Blues", vmin=0, aspect="auto")
        ax_.set_xticks(range(len(xl))); ax_.set_xticklabels(xl, fontsize=7.5, rotation=25 if ax_ is a1 else 0)
        ax_.set_yticks(range(len(yl))); ax_.set_yticklabels(yl, fontsize=8)
        ax_.grid(False); ax_.set_title(title)
        for (i, j), v in np.ndenumerate(M):
            ax_.text(j, i, "·" if v < 1e-6 else f"{v:.1f}", ha="center", va="center", fontsize=7.5,
                     color="white" if v > 0.55 * M.max() else INK)
    figs.append(save(fig, output_dir, "preus_ombra.png"))

    # G6. Cobertura per categoria
    o = np.argsort(by_cat["mean_unit_profit"].values)
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.barh(np.arange(len(o)), by_cat["coverage"].values[o] * 100, color=C_OPT, height=0.6)
    for k, i in enumerate(o):
        ax.text(by_cat["coverage"][i] * 100 + 1, k,
                f"{by_cat['coverage'][i]:.0%}   (b̄ = {by_cat['mean_unit_profit'][i]:.1f} €/u;  "
                f"D = {by_cat['demand'][i]:,.0f} u)".replace(",", "."), va="center", fontsize=8)
    ax.set_yticks(np.arange(len(o))); ax.set_yticklabels([cats[i] for i in o]); ax.set_xlim(0, 165)
    ax.set_xlabel("Cobertura de la demanda a l'òptim (%)")
    ax.set_title("Cobertura per categoria (ordenades per benefici unitari mitjà, λ = λ₀)")
    figs.append(save(fig, output_dir, "cobertura_categories.png"))

    # G7. Equilibri marginal KKT: b = 2 lam p x + mu + nu a les rutes actives
    act = x_opt > 1e-3
    lhs = b[act]
    rhs = (2 * lam0 * p * x_opt + mu_opt[:, :, None] + nu_opt[None, :, :])[act]
    fig, ax = plt.subplots(figsize=(5.2, 5))
    lo, hi = min(lhs.min(), rhs.min()) - 2, max(lhs.max(), rhs.max()) + 2
    ax.plot([lo, hi], [lo, hi], color=GRID, lw=2)
    ax.scatter(rhs, lhs, s=34, color=C_OPT, edgecolor="white", lw=1)
    ax.set_xlabel("2λp·x* + μ + ν   (cost marginal, €/u)")
    ax.set_ylabel("b   (benefici marginal, €/u)")
    ax.set_title(f"Equilibri marginal KKT a les {int(act.sum())} rutes actives\n"
                 f"error màxim = {np.abs(lhs - rhs).max():.1e} €/u")
    figs.append(save(fig, output_dir, "equilibri_kkt.png"))

    # G8. Frontera benefici brut - unitats amb retard esperades
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.plot(s["expected_late_units"] / 1e3, s["gross_profit"] / 1e6, color=C_OPT, marker="o", ms=4,
            label="Solucions òptimes (cada punt és un λ)")
    for lab_m in [0.05, 0.25, 1.0, 4.0, 16.0]:
        i = int(np.argmin(np.abs(np.log(s["lambda_mult"] / lab_m))))
        ax.annotate(f"λ={s['lambda_mult'][i]:.2g}λ₀ · cob. {s['demand_coverage'][i]:.0%}",
                    (s["expected_late_units"][i] / 1e3, s["gross_profit"][i] / 1e6),
                    xytext=(8, -12), textcoords="offset points", fontsize=7.5, color=INK2)
    ax.scatter([m_hist["expected_late_units"] / 1e3], [m_hist["gross_profit"] / 1e6], s=70,
               color=C_HIST, edgecolor="white", lw=2, zorder=5, label="Històric DataCo")
    ax.set_xlim(0, None)
    ax.set_xlabel("Unitats amb retard esperades Σ p·x (milers)")
    ax.set_ylabel("Benefici brut Σ b·x (M€)")
    ax.set_title("Compromís benefici–retard (b estimat dins de mostra; vegeu la validació)")
    ax.legend(loc="lower right")
    figs.append(save(fig, output_dir, "frontera_benefici_retard.png"))

    # --------------------------------------------------- resum JSON
    summary = {
        "n_lines": int(len(df_orders)),
        "lambda_0": lam0,
        "algorithms": df_alg.drop(columns=[c for c in df_alg.columns if c.startswith("kkt_abs")])
                            .to_dict(orient="records"),
        "slsqp": {"success": res_sqp["success"], "status": res_sqp["status"],
                  "message": res_sqp["message"]},
        "historic": m_hist,
        "optimal": m_opt,
        "late_rate_limit_no_constraints": late_limit,
        "lambda_mult_where_hist_net_is_zero": lam_hist_zero / lam0,
        "active_demand": int((mu_opt > 0).sum()),
        "active_capacity": int((nu_opt > 0).sum()),
        "figures": [os.path.basename(f) for f in figs],
    }
    with open(os.path.join(output_dir, "resum_experiments.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False, default=float)

    print(f"\nLímit teòric del risc sense restriccions: {late_limit:.2%}")
    print(f"El benefici net històric és 0 per a lambda = {lam_hist_zero / lam0:.3f} * lambda_0")
    print(f"Resultats i gràfiques guardats a la carpeta '{output_dir}/'.")
    return summary


if __name__ == "__main__":
    run_experiments()
