import numpy as np


def net_benefit(
    x: np.ndarray,
    b: np.ndarray,
    p: np.ndarray,
    lam: float,
    alpha: float = 2.0,
) -> float:
    """
    Calcula el benefici net ajustat per retards (funció a MAXIMITZAR):
        sum_{i,r,m} (b_{i,r,m} * x_{i,r,m} - lam * p_{i,r,m} * x_{i,r,m}^alpha)
    """
    x_safe = np.maximum(x, 0.0)
    return float(np.sum(b * x_safe - lam * p * (x_safe**alpha)))


def objective_min(
    x: np.ndarray,
    b: np.ndarray,
    p: np.ndarray,
    lam: float,
    alpha: float = 2.0,
) -> float:
    """
    Funció objectiu en forma estàndard de MINIMITZACIÓ: f(x) = -net_benefit(x).
    """
    return -net_benefit(x, b, p, lam, alpha)


def gradient_min(
    x: np.ndarray,
    b: np.ndarray,
    p: np.ndarray,
    lam: float,
    alpha: float = 2.0,
) -> np.ndarray:
    """
    Gradient de f(x) respecte a x_{i,r,m}:
        df/dx_{i,r,m} = -b_{i,r,m} + alpha * lam * p_{i,r,m} * x_{i,r,m}^{alpha - 1}
    """
    x_safe = np.maximum(x, 0.0)
    if alpha == 2.0:
        return -b + 2.0 * lam * p * x_safe
    return -b + alpha * lam * p * (x_safe ** (alpha - 1.0))


def hessian_diag_min(
    x: np.ndarray,
    p: np.ndarray,
    lam: float,
    alpha: float = 2.0,
) -> np.ndarray:
    """
    Diagonal de la matriu Hessiana de f(x) (les derivades creuades són 0):
        d^2f/dx_{i,r,m}^2 = alpha * (alpha - 1) * lam * p_{i,r,m} * x_{i,r,m}^{alpha - 2}
    """
    if alpha == 2.0:
        return 2.0 * lam * p
    x_safe = np.maximum(x, 1e-12)
    return alpha * (alpha - 1.0) * lam * p * (x_safe ** (alpha - 2.0))


def expected_late_rate(x: np.ndarray, p: np.ndarray) -> float:
    """
    Taxa mitjana ponderada de risc de retard de l'assignació x.
    """
    total = float(np.sum(x))
    if total <= 0.0:
        return 0.0
    return float(np.sum(x * p) / total)


def check_kkt_conditions(
    x: np.ndarray,
    mu: np.ndarray,
    nu: np.ndarray,
    b: np.ndarray,
    p: np.ndarray,
    D: np.ndarray,
    C: np.ndarray,
    lam: float,
    alpha: float = 2.0,
    tol: float = 1e-4,
) -> dict:
    """
    Avalua el compliment numèric dels 4 blocs de condicions KKT:
      1. Factibilitat primal (demanda, capacitat, x >= 0)
      2. Factibilitat dual (mu >= 0, nu >= 0, gamma >= 0)
      3. Estacionarietat del Lagrangià
      4. Folgança complementària (complementary slackness)
    """
    grad = gradient_min(x, b, p, lam, alpha)
    # A l'estacionarietat: grad + mu_{i,r} + nu_{r,m} - gamma_{i,r,m} = 0
    gamma = grad + mu[:, :, None] + nu[None, :, :]
    # Per a x > 0, gamma ha de ser ~0; per a x == 0, gamma ha de ser >= 0
    gamma_pos = np.maximum(gamma, 0.0)

    # 1. Residuals primals
    demand_excess = np.maximum(0.0, np.sum(x, axis=2) - D)
    cap_excess = np.maximum(0.0, np.sum(x, axis=0) - C)
    neg_x = np.maximum(0.0, -x)
    primal_res = float(
        max(
            np.max(demand_excess),
            np.max(cap_excess),
            np.max(neg_x),
        )
    )

    # 2. Residuals duals
    dual_res = float(
        max(
            np.max(np.maximum(0.0, -mu)),
            np.max(np.maximum(0.0, -nu)),
            np.max(np.maximum(0.0, -gamma)),
        )
    )

    # 3. Estacionarietat
    stationarity_arr = grad + mu[:, :, None] + nu[None, :, :] - gamma_pos
    stationarity_res = float(np.max(np.abs(stationarity_arr)))

    # 4. Folgança complementària
    cs_demand = np.abs(mu * (np.sum(x, axis=2) - D))
    cs_cap = np.abs(nu * (np.sum(x, axis=0) - C))
    cs_nonneg = np.abs(gamma_pos * x)
    comp_slack_res = float(
        max(
            np.max(cs_demand),
            np.max(cs_cap),
            np.max(cs_nonneg),
        )
    )

    max_residual = max(primal_res, dual_res, stationarity_res, comp_slack_res)

    return {
        "primal_residual": primal_res,
        "dual_residual": dual_res,
        "stationarity_residual": stationarity_res,
        "complementary_slackness_residual": comp_slack_res,
        "max_kkt_residual": max_residual,
        "kkt_satisfied": bool(max_residual <= tol),
        "gamma": gamma_pos,
    }
