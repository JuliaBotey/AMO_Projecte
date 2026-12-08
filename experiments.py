import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data_prep import load_and_clean_data, build_model_parameters
from model_math import net_benefit, expected_late_rate, check_kkt_conditions
from optimizers import (
    projected_gradient_descent,
    projected_newton_method,
    solve_with_scipy_sqp,
)


def run_experiments(output_dir: str = "results") -> None:
    os.makedirs(output_dir, exist_ok=True)

    # 1. Càrrega de dades des de /data i construcció de paràmetres
    df_orders, _ = load_and_clean_data()
    params = build_model_parameters(
        df_orders,
        top_categories=8,
        top_regions=8,
        capacity_multiplier=1.05,
    )

    b = params["b"]
    p = params["p"]
    D = params["D"]
    C = params["C"]
    x_hist = params["x_hist"]
    lam0 = params["lambda_0"]
    alpha = 2.0

    print("=== RESUM DEL PROBLEMA ===")
    print(f"Categories ({len(params['categories'])}): {params['categories']}")
    print(f"Regions ({len(params['regions'])}): {params['regions']}")
    print(f"Modes ({len(params['modes'])}): {params['modes']}")
    print(f"Lambda base calibrat (lam_0): {lam0:.6e}")

    # 2. Comparació d'algorismes per a lam = lam_0
    res_pgd = projected_gradient_descent(b, p, D, C, lam=lam0, alpha=alpha)
    res_newton = projected_newton_method(b, p, D, C, lam=lam0, alpha=alpha)
    res_sqp = solve_with_scipy_sqp(b, p, D, C, lam=lam0, alpha=alpha)

    kkt_report = check_kkt_conditions(
        x=res_sqp["x"],
        mu=res_sqp["mu"],
        nu=res_sqp["nu"],
        b=b,
        p=p,
        D=D,
        C=C,
        lam=lam0,
        alpha=alpha,
    )

    print("=== COMPARACIÓ D'ALGORISMES (lambda = lambda_0, alpha = 2) ===")
    for r in [res_pgd, res_newton, res_sqp]:
        print(
            f"- {r['method']:26s} | Benefici Net: {r['net_benefit']:12.2f} | "
            f"Iteracions: {r['iterations']:4d} | Temps: {r['elapsed_sec']:.4f} s"
        )

    print("=== VERIFICACIÓ CONDICIONS KKT (Solució SLSQP) ===")
    for k, v in kkt_report.items():
        if k != "gamma":
            print(f"  {k}: {v}")

    # Comparació amb l'assignació històrica real
    hist_gross = float(np.sum(b * x_hist))
    hist_net = net_benefit(x_hist, b, p, lam=lam0, alpha=alpha)
    hist_late = expected_late_rate(x_hist, p)

    opt_x = res_sqp["x"]
    opt_gross = float(np.sum(b * opt_x))
    opt_net = res_sqp["net_benefit"]
    opt_late = expected_late_rate(opt_x, p)

    print("=== COMPARACIÓ POLÍTICA HISTÒRICA VS. ÒPTIMA ===")
    print(
        f"Històrica -> Benefici Brut: {hist_gross:12.2f} | "
        f"Benefici Net Ajustat: {hist_net:12.2f} | Risc Retard Mitjà: {hist_late:.2%}"
    )
    print(
        f"Òptima    -> Benefici Brut: {opt_gross:12.2f} | "
        f"Benefici Net Ajustat: {opt_net:12.2f} | Risc Retard Mitjà: {opt_late:.2%}"
    )

    # 3. Anàlisi de sensibilitat sobre lambda
    multipliers = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    sens_rows = []
    total_demand = float(np.sum(D))

    for mult in multipliers:
        lam_val = mult * lam0
        sol = solve_with_scipy_sqp(b, p, D, C, lam=lam_val, alpha=alpha)
        x_s = sol["x"]
        gross_s = float(np.sum(b * x_s))
        late_s = expected_late_rate(x_s, p)
        cov_s = float(np.sum(x_s)) / total_demand if total_demand > 0 else 0.0

        sens_rows.append(
            {
                "lambda_mult": mult,
                "lambda": lam_val,
                "gross_profit": gross_s,
                "net_benefit": sol["net_benefit"],
                "expected_late_rate": late_s,
                "demand_coverage": cov_s,
            }
        )

    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(os.path.join(output_dir, "sensitivity_lambda.csv"), index=False)

    # 4. Gràfiques per a l'informe
    # Gràfica 1: Convergència PGD vs Newton
    plt.figure(figsize=(8, 4.5))
    plt.plot(res_pgd["history"], label="Descens de Gradient Projectat")
    plt.plot(res_newton["history"], label="Newton Projectat")
    plt.xlabel("Iteració")
    plt.ylabel("Benefici Net Ajustat")
    plt.title("Convergència dels algorismes d'optimització (lambda = lambda_0)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "convergencia_algorismes.png"), dpi=150)
    plt.close()

    # Gràfica 2: Compromís (Trade-off) Benefici vs Risc de Retard segons lambda
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(
        df_sens["lambda_mult"],
        df_sens["gross_profit"],
        marker="o",
        color="#1f4e78",
        label="Benefici Brut",
    )
    ax1.set_xlabel("Factor multiplicador de lambda (x lambda_0)")
    ax1.set_ylabel("Benefici Brut", color="#1f4e78")
    ax1.set_xscale("log")

    ax2 = ax1.twinx()
    ax2.plot(
        df_sens["lambda_mult"],
        df_sens["expected_late_rate"] * 100.0,
        marker="s",
        linestyle="--",
        color="#c0392b",
        label="Risc de Retard Mitjà (%)",
    )
    ax2.set_ylabel("Risc de Retard Mitjà (%)", color="#c0392b")

    plt.title("Anàlisi de sensibilitat: Benefici vs. Risc de Retard")
    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, "sensibilitat_lambda.png"), dpi=150)
    plt.close()

    # Gràfica 3: Distribució modal Històrica vs Òptima
    hist_by_mode = x_hist.sum(axis=(0, 1))
    opt_by_mode = opt_x.sum(axis=(0, 1))
    modes = params["modes"]
    idx = np.arange(len(modes))
    width = 0.35

    plt.figure(figsize=(8, 4.5))
    plt.bar(idx - width / 2, hist_by_mode, width, label="Històric DataCo", color="#7f8c8d")
    plt.bar(idx + width / 2, opt_by_mode, width, label="Assignació Òptima", color="#2e86c1")
    plt.xticks(idx, modes)
    plt.ylabel("Unitats enviades")
    plt.title("Comparació de distribució per mode d'enviament")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "distribucio_modes.png"), dpi=150)
    plt.close()

    print(f"Resultats i gràfiques guardats a la carpeta '{output_dir}/'.")


if __name__ == "__main__":
    run_experiments()
