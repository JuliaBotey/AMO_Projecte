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
    tol: float = 1e-5,
    x_tol: float = 1e-5,
) -> dict:
    """
    Comprova numèricament les condicions KKT del problema en forma de minimització
        min f(x)  s.a.  sum_m x <= D,  sum_i x <= C,  x >= 0.

    Estacionarietat del Lagrangià:  grad f + mu_{i,r} + nu_{r,m} - gamma_{i,r,m} = 0,
    d'on es dedueix directament el multiplicador de x >= 0:
        gamma = grad f + mu + nu.
    Per això es comproven els blocs següents (sense repeticions):
      1. Factibilitat primal: demanda, capacitat, x >= 0.
      2. Factibilitat dual:   mu >= 0, nu >= 0 i gamma >= 0 on x = 0.
      3. Estacionarietat:     gamma = 0 on x > 0.
      4. Complementarietat:   mu * folga_D = 0, nu * folga_C = 0.

    Els residus es donen ABSOLUTS i RELATIUS a l'escala del problema
    (residus de gradient / max|b|, de volum / max(D, C), de complementarietat /
    (max|b| * max(D, C))). La decisió kkt_satisfied es pren amb els relatius:
    una tolerància absoluta no té sentit quan D arriba a ~1e4 i b a ~1e2.
    tol = 1e-5 relatiu equival a ~7e-4 €/u en el gradient (max|b| ~ 74 €/u) i a
    ~0,1 unitats en les restriccions (max D ~ 1,2e4).
    """
    grad = gradient_min(x, b, p, lam, alpha)
    gamma = grad + mu[:, :, None] + nu[None, :, :]
    positive = x > x_tol
    scale_g = float(np.max(np.abs(b))) + 1e-12
    scale_v = float(max(np.max(D), np.max(C))) + 1e-12

    slack_d = D - np.sum(x, axis=2)
    slack_c = C - np.sum(x, axis=0)

    absolute = {
        "primal": float(max(np.max(-slack_d), np.max(-slack_c), np.max(-x), 0.0)),
        "dual": float(max(np.max(-mu), np.max(-nu),
                          np.max(np.where(positive, 0.0, -gamma)), 0.0)),
        "stationarity": float(np.max(np.where(positive, np.abs(gamma), 0.0))),
        "complementarity": float(max(np.max(np.abs(mu * slack_d)),
                                     np.max(np.abs(nu * slack_c)))),
    }
    absolute = {k: v + 0.0 for k, v in absolute.items()}  # evita -0.0
    relative = {
        "primal": absolute["primal"] / scale_v,
        "dual": absolute["dual"] / scale_g,
        "stationarity": absolute["stationarity"] / scale_g,
        "complementarity": absolute["complementarity"] / (scale_g * scale_v),
    }
    max_rel = max(relative.values())

    return {
        "absolute": absolute,
        "relative": relative,
        "max_relative_residual": max_rel,
        "kkt_satisfied": bool(max_rel <= tol),
        "gamma": np.maximum(gamma, 0.0),
    }
