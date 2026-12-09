import time
import numpy as np
from scipy.optimize import minimize, nnls
from model_math import objective_min, gradient_min, hessian_diag_min


# ---------------------------------------------------------------------------
# Projecció sobre el conjunt factible
# ---------------------------------------------------------------------------
def project_onto_feasible_set(
    y: np.ndarray,
    D: np.ndarray,
    C: np.ndarray,
    weights: np.ndarray | None = None,
    dykstra_iters: int = 500,
    tol: float = 1e-9,
) -> np.ndarray:
    """
    Projecta y (forma (|I|, |R|, |M|)) sobre el polítop convex
      X = { x >= 0,  sum_m x_{i,r,m} <= D_{i,r},  sum_i x_{i,r,m} <= C_{r,m} }
    mitjançant l'algorisme de projecció alternada de Dykstra.

    - weights = None  -> projecció euclidiana:  min ||z - y||^2
    - weights = w > 0 -> projecció en la mètrica diagonal W = diag(w):
                         min (z - y)^T W (z - y)
      (necessària per al mètode de Newton, amb w = diagonal de la Hessiana)

    Projecció d'un semiespai {sum_k z_k <= c} en la mètrica W:
        z = y - max(0, sum_k y_k - c) * W^{-1} 1 / (1^T W^{-1} 1)
    (amb W = I es redueix a restar l'excés repartit a parts iguals).
    """
    w_inv = np.ones_like(y) if weights is None else 1.0 / weights
    share_dem = w_inv / np.sum(w_inv, axis=2, keepdims=True)
    share_cap = w_inv / np.sum(w_inv, axis=0, keepdims=True)

    x = y.copy()
    p_nonneg = np.zeros_like(x)
    p_dem = np.zeros_like(x)
    p_cap = np.zeros_like(x)

    for _ in range(dykstra_iters):
        x_prev = x.copy()

        # 1. Projecció sobre x >= 0 (igual en qualsevol mètrica diagonal)
        z1 = x + p_nonneg
        x1 = np.maximum(z1, 0.0)
        p_nonneg = z1 - x1

        # 2. Projecció sobre sum_m x_{i,r,m} <= D_{i,r}
        z2 = x1 + p_dem
        excess_d = np.maximum(0.0, np.sum(z2, axis=2, keepdims=True) - D[:, :, None])
        x2 = z2 - excess_d * share_dem
        p_dem = z2 - x2

        # 3. Projecció sobre sum_i x_{i,r,m} <= C_{r,m}
        z3 = x2 + p_cap
        excess_c = np.maximum(0.0, np.sum(z3, axis=0, keepdims=True) - C[None, :, :])
        x = z3 - excess_c * share_cap
        p_cap = z3 - x

        if np.max(np.abs(x - x_prev)) < tol:
            break

    return np.maximum(x, 0.0)


# ---------------------------------------------------------------------------
# Esquema comú: pas escalat + projecció + cerca lineal d'Armijo
# ---------------------------------------------------------------------------
def _projected_descent(b, p, D, C, lam, alpha, direction, metric, initial_step,
                       max_iter, tol, method_name):
    """
    x_{k+1} = P_W( x_k - t * d_k ),  amb t triat per backtracking d'Armijo:
        f(x_{k+1}) <= f(x_k) + sigma * grad_k^T (x_{k+1} - x_k)
    Aturada: ||x_{k+1} - x_k|| <= tol * (1 + ||x_k||)   (criteri relatiu).
    'iterations' = nombre de passos realitzats (sense comptar el punt inicial).
    """
    t0 = time.perf_counter()
    x = np.zeros_like(b)
    history = [-objective_min(x, b, p, lam, alpha)]  # benefici net de x0
    converged = False
    it = 0

    for it in range(1, max_iter + 1):
        f_curr = objective_min(x, b, p, lam, alpha)
        grad = gradient_min(x, b, p, lam, alpha)
        d, w = direction(x, grad), metric(x)

        step = initial_step
        for _ in range(40):
            x_cand = project_onto_feasible_set(x - step * d, D, C, weights=w)
            if objective_min(x_cand, b, p, lam, alpha) <= f_curr + 1e-4 * np.sum(grad * (x_cand - x)):
                break
            step *= 0.5

        step_norm = float(np.linalg.norm(x_cand - x))
        x = x_cand
        history.append(-objective_min(x, b, p, lam, alpha))

        if step_norm <= tol * (1.0 + np.linalg.norm(x)):
            converged = True
            break

    return {
        "method": method_name,
        "x": x,
        "net_benefit": -objective_min(x, b, p, lam, alpha),
        "iterations": it,
        "converged": converged,
        "elapsed_sec": time.perf_counter() - t0,
        "history": history,
    }


def projected_gradient_descent(
    b: np.ndarray,
    p: np.ndarray,
    D: np.ndarray,
    C: np.ndarray,
    lam: float,
    alpha: float = 2.0,
    max_iter: int = 5000,
    tol: float = 1e-10,
    initial_step: float | None = None,
) -> dict:
    """
    Mètode de primer ordre: descens de gradient projectat amb Armijo.

    Pas inicial per defecte = 1/L, on L = 2*lambda*max(p) és la constant de
    Lipschitz del gradient quan alpha = 2 (amb pas <= 1/L el gradient projectat
    convergeix sense haver de reduir el pas). Per a alpha != 2 es fa servir 1.0
    i Armijo s'encarrega d'ajustar-lo.
    """
    if initial_step is None:
        initial_step = 1.0 / (2.0 * lam * np.max(p)) if alpha == 2.0 else 1.0
    return _projected_descent(
        b, p, D, C, lam, alpha,
        direction=lambda x, g: g,
        metric=lambda x: None,
        initial_step=initial_step, max_iter=max_iter, tol=tol,
        method_name="Gradient projectat",
    )


def projected_newton_method(
    b: np.ndarray,
    p: np.ndarray,
    D: np.ndarray,
    C: np.ndarray,
    lam: float,
    alpha: float = 2.0,
    max_iter: int = 300,
    tol: float = 1e-10,
) -> dict:
    """
    Mètode de segon ordre: Newton projectat (escalat per la Hessiana diagonal).

        x_{k+1} = P_H( x_k - t * H^{-1} grad f(x_k) )

    IMPORTANT: la projecció es fa en la mètrica de la mateixa Hessiana,
    P_H(y) = argmin_{z in X} (z - y)^T H (z - y). Amb la projecció euclidiana
    (versió anterior) el punt fix x = P(x - H^{-1} grad) NO compleix KKT quan H
    no és proporcional a la identitat, i el mètode s'aturava un 9,4 % per sota
    de l'òptim. Amb P_H, el punt fix compleix exactament les condicions KKT.

    Amb alpha = 2 la Hessiana és constant i el model local és la funció
    objectiu exacta: el primer pas (t = 1) ja dona l'òptim.
    """
    def hess(x):
        return np.maximum(hessian_diag_min(x, p, lam, alpha), 1e-12)

    return _projected_descent(
        b, p, D, C, lam, alpha,
        direction=lambda x, g: g / hess(x),
        metric=hess,
        initial_step=1.0, max_iter=max_iter, tol=tol,
        method_name="Newton projectat",
    )


# ---------------------------------------------------------------------------
# Multiplicadors de Lagrange
# ---------------------------------------------------------------------------
def constraint_matrix(shape: tuple, D: np.ndarray, C: np.ndarray):
    """Matriu A i vector ub de les restriccions A x <= ub (demanda, capacitat)."""
    n_i, n_r, n_m = shape
    rows, ubs = [], []
    for i in range(n_i):
        for r in range(n_r):
            row = np.zeros(shape)
            row[i, r, :] = 1.0
            rows.append(row.ravel())
            ubs.append(D[i, r])
    for r in range(n_r):
        for m in range(n_m):
            row = np.zeros(shape)
            row[:, r, m] = 1.0
            rows.append(row.ravel())
            ubs.append(C[r, m])
    return np.array(rows), np.array(ubs)


def estimate_multipliers(x, b, p, D, C, lam, alpha=2.0, act_tol=1e-4, x_tol=1e-5):
    """
    Estima mu >= 0 (demanda) i nu >= 0 (capacitat) a partir de l'estacionarietat
    en les variables positives:  grad_j + sum_k A_kj * mult_k = 0  per a x_j > 0,
    resolent un problema de mínims quadrats NO NEGATIUS (NNLS) només amb les
    restriccions actives. Serveix per a qualsevol mètode (PGD, Newton, SLSQP).
    """
    shape = x.shape
    A, ub = constraint_matrix(shape, D, C)
    grad = gradient_min(x, b, p, lam, alpha).ravel()
    slack = ub - A @ x.ravel()
    active = np.where(slack <= act_tol * (1.0 + np.abs(ub)))[0]
    pos = np.where(x.ravel() > x_tol)[0]

    mult = np.zeros(len(ub))
    if len(active) > 0 and len(pos) > 0:
        sol, _ = nnls(A[np.ix_(active, pos)].T, -grad[pos])
        mult[active] = sol

    n_dem = shape[0] * shape[1]
    return mult[:n_dem].reshape(shape[:2]), mult[n_dem:].reshape(shape[1:])


# ---------------------------------------------------------------------------
# SLSQP (referència)
# ---------------------------------------------------------------------------
def solve_with_scipy_sqp(
    b: np.ndarray,
    p: np.ndarray,
    D: np.ndarray,
    C: np.ndarray,
    lam: float,
    alpha: float = 2.0,
) -> dict:
    """
    Resol el problema amb SLSQP (Sequential Least Squares Programming) de SciPy.
    Retorna la solució, l'estat del solver (success/message) i els
    multiplicadors mu, nu estimats amb estimate_multipliers.

    Nota: amb l'objectiu en escala ~1e6, SLSQP sol acabar amb el missatge
    "Positive directional derivative for linesearch" (status 8): vol dir que la
    cerca lineal ja no pot millorar l'objectiu amb precisió de màquina. Per això
    el resultat s'ha de validar sempre amb la comprovació KKT (experiments.py).
    """
    t0 = time.perf_counter()
    shape = b.shape
    A, ub = constraint_matrix(shape, D, C)

    history = [-objective_min(np.zeros(shape), b, p, lam, alpha)]

    def record(v):  # guarda el benefici net de cada iterat (per al gràfic)
        history.append(-objective_min(np.maximum(v.reshape(shape), 0.0), b, p, lam, alpha))

    res = minimize(
        fun=lambda v: objective_min(v.reshape(shape), b, p, lam, alpha),
        callback=record,
        x0=np.zeros(b.size),
        jac=lambda v: gradient_min(v.reshape(shape), b, p, lam, alpha).ravel(),
        method="SLSQP",
        bounds=[(0.0, None)] * b.size,
        constraints=[{"type": "ineq", "fun": lambda v: ub - A @ v, "jac": lambda v: -A}],
        options={"ftol": 1e-10, "maxiter": 1000},
    )

    x_opt = np.maximum(res.x.reshape(shape), 0.0)
    mu_opt, nu_opt = estimate_multipliers(x_opt, b, p, D, C, lam, alpha)

    return {
        "method": "SLSQP (SciPy)",
        "x": x_opt,
        "mu": mu_opt,
        "nu": nu_opt,
        "net_benefit": -objective_min(x_opt, b, p, lam, alpha),
        "iterations": int(res.nit),
        "elapsed_sec": time.perf_counter() - t0,
        "success": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
        "history": history,
    }
