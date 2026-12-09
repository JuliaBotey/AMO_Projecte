import time
import numpy as np
from scipy.optimize import LinearConstraint, Bounds, minimize
from model_math import objective_min, gradient_min, hessian_diag_min


def project_onto_feasible_set(
    y: np.ndarray,
    D: np.ndarray,
    C: np.ndarray,
    dykstra_iters: int = 80,
    tol: float = 1e-9,
) -> np.ndarray:
    """
    Projecta euclidianament un tensor y de forma (|I|, |R|, |M|) sobre el conjunt
    convexe format per:
      - x >= 0
      - sum_m x_{i,r,m} <= D_{i,r}
      - sum_i x_{i,r,m} <= C_{r,m}
    mitjançant l'algorisme de projecció alternada de Dykstra.
    """
    x = y.copy()
    p_nonneg = np.zeros_like(x)
    p_dem = np.zeros_like(x)
    p_cap = np.zeros_like(x)

    for _ in range(dykstra_iters):
        x_prev = x.copy()

        # 1. Projecció sobre x >= 0
        z1 = x + p_nonneg
        x1 = np.maximum(z1, 0.0)
        p_nonneg = z1 - x1

        # 2. Projecció sobre sum_m x_{i,r,m} <= D_{i,r}
        z2 = x1 + p_dem
        row_sums = np.sum(z2, axis=2, keepdims=True)
        excess_d = np.maximum(0.0, row_sums - D[:, :, None])
        x2 = z2 - excess_d / z2.shape[2]
        p_dem = z2 - x2

        # 3. Projecció sobre sum_i x_{i,r,m} <= C_{r,m}
        z3 = x2 + p_cap
        col_sums = np.sum(z3, axis=0, keepdims=True)
        excess_c = np.maximum(0.0, col_sums - C[None, :, :])
        x = z3 - excess_c / z3.shape[0]
        p_cap = z3 - x

        if np.max(np.abs(x - x_prev)) < tol:
            break

    return np.maximum(x, 0.0)


def projected_gradient_descent(
    b: np.ndarray,
    p: np.ndarray,
    D: np.ndarray,
    C: np.ndarray,
    lam: float,
    alpha: float = 2.0,
    max_iter: int = 1000,
    tol: float = 1e-6,
    initial_step: float = 1.0,
) -> dict:
    """
    Mètode de primer ordre: Descens de Gradient Projectat amb cerca lineal
    d'Armijo (backtracking) sobre el conjunt factible lineal.
    """
    t0 = time.perf_counter()
    x = np.zeros_like(b)
    history = []

    for it in range(max_iter):
        f_curr = objective_min(x, b, p, lam, alpha)
        grad = gradient_min(x, b, p, lam, alpha)
        history.append(-f_curr)  # guardem el benefici net (maximització)

        # Cerca lineal d'Armijo amb projecció
        step = initial_step
        accepted = False
        for _ in range(40):
            x_cand = project_onto_feasible_set(x - step * grad, D, C)
            diff = x_cand - x
            f_cand = objective_min(x_cand, b, p, lam, alpha)
            if f_cand <= f_curr + 1e-4 * np.sum(grad * diff):
                accepted = True
                break
            step *= 0.5

        if not accepted:
            x_cand = project_onto_feasible_set(x - 1e-8 * grad, D, C)

        step_norm = float(np.linalg.norm(x_cand - x))
        x = x_cand

        if step_norm < tol:
            break

    elapsed = time.perf_counter() - t0
    return {
        "method": "Projected Gradient Descent",
        "x": x,
        "net_benefit": -objective_min(x, b, p, lam, alpha),
        "iterations": len(history),
        "elapsed_sec": elapsed,
        "history": history,
    }


def projected_newton_method(
    b: np.ndarray,
    p: np.ndarray,
    D: np.ndarray,
    C: np.ndarray,
    lam: float,
    alpha: float = 2.0,
    max_iter: int = 300,
    tol: float = 1e-7,
) -> dict:
    """
    Mètode de segon ordre: Newton Projectat (escalat diagonal per la inversa de la
    Hessiana + projecció sobre el polítop factible amb cerca lineal d'Armijo).
    Aprofita que la Hessiana és estrictament diagonal.
    """
    t0 = time.perf_counter()
    x = np.zeros_like(b)
    history = []

    for it in range(max_iter):
        f_curr = objective_min(x, b, p, lam, alpha)
        grad = gradient_min(x, b, p, lam, alpha)
        hess_diag = np.maximum(hessian_diag_min(x, p, lam, alpha), 1e-12)
        newton_dir = grad / hess_diag  # H^{-1} * grad
        history.append(-f_curr)

        step = 1.0
        accepted = False
        for _ in range(40):
            x_cand = project_onto_feasible_set(x - step * newton_dir, D, C)
            diff = x_cand - x
            f_cand = objective_min(x_cand, b, p, lam, alpha)
            if f_cand <= f_curr + 1e-4 * np.sum(grad * diff):
                accepted = True
                break
            step *= 0.5

        if not accepted:
            x_cand = project_onto_feasible_set(x - 1e-8 * newton_dir, D, C)

        step_norm = float(np.linalg.norm(x_cand - x))
        x = x_cand

        if step_norm < tol:
            break

    elapsed = time.perf_counter() - t0
    return {
        "method": "Projected Newton",
        "x": x,
        "net_benefit": -objective_min(x, b, p, lam, alpha),
        "iterations": len(history),
        "elapsed_sec": elapsed,
        "history": history,
    }


def solve_with_scipy_sqp(
    b: np.ndarray,
    p: np.ndarray,
    D: np.ndarray,
    C: np.ndarray,
    lam: float,
    alpha: float = 2.0,
) -> dict:
    """
    Resol el problema mitjançant SLSQP (Sequential Least Squares Programming)
    de SciPy per obtenir tant la solució de referència com els multiplicadors
    de Lagrange (mu i nu) associats a les restriccions.
    """
    t0 = time.perf_counter()
    shape = b.shape
    n_i, n_r, n_m = shape
    n_vars = n_i * n_r * n_m

    # Matriu de restriccions lineals A @ x_flat <= ub
    rows = []
    ubs = []

    # 1. Restriccions de demanda: sum_m x_{i,r,m} <= D_{i,r}
    for i in range(n_i):
        for r in range(n_r):
            row = np.zeros(shape)
            row[i, r, :] = 1.0
            rows.append(row.ravel())
            ubs.append(D[i, r])

    # 2. Restriccions de capacitat: sum_i x_{i,r,m} <= C_{r,m}
    for r in range(n_r):
        for m in range(n_m):
            row = np.zeros(shape)
            row[:, r, m] = 1.0
            rows.append(row.ravel())
            ubs.append(C[r, m])

    A = np.array(rows)
    ub = np.array(ubs)

    # En SLSQP de SciPy, les desigualtats s'escriuen com ub - A @ x >= 0
    ineq_constraint = {
        "type": "ineq",
        "fun": lambda x_flat: ub - A @ x_flat,
        "jac": lambda x_flat: -A,
    }

    bounds = [(0.0, None)] * n_vars
    x0 = np.zeros(n_vars)

    res = minimize(
        fun=lambda x_flat: objective_min(x_flat.reshape(shape), b, p, lam, alpha),
        x0=x0,
        jac=lambda x_flat: gradient_min(x_flat.reshape(shape), b, p, lam, alpha).ravel(),
        method="SLSQP",
        bounds=bounds,
        constraints=[ineq_constraint],
        options={"ftol": 1e-10, "maxiter": 1000},
    )

    x_opt = np.maximum(res.x.reshape(shape), 0.0)

    # Estimació directa dels multiplicadors de Lagrange via mínims quadrats no negatius
    # sobre les restriccions actives (A_active^T * [mu; nu] ≈ -grad)
    grad_opt = gradient_min(x_opt, b, p, lam, alpha).ravel()
    slack = ub - A @ x_opt.ravel()
    active_idx = np.where(slack <= 1e-4)[0]

    multipliers_flat = np.zeros(len(ub))
    if len(active_idx) > 0:
        # Només considerem variables actives x_opt > 1e-5 on gamma = 0
        active_vars = np.where(x_opt.ravel() > 1e-5)[0]
        if len(active_vars) > 0:
            A_sub = A[np.ix_(active_idx, active_vars)].T
            rhs = -grad_opt[active_vars]
            sol_mult, _, _, _ = np.linalg.lstsq(A_sub, rhs, rcond=None)
            multipliers_flat[active_idx] = np.maximum(sol_mult, 0.0)

    n_dem = n_i * n_r
    mu_opt = multipliers_flat[:n_dem].reshape((n_i, n_r))
    nu_opt = multipliers_flat[n_dem:].reshape((n_r, n_m))

    elapsed = time.perf_counter() - t0
    return {
        "method": "SLSQP (SciPy)",
        "x": x_opt,
        "mu": mu_opt,
        "nu": nu_opt,
        "net_benefit": -objective_min(x_opt, b, p, lam, alpha),
        "iterations": res.nit,
        "elapsed_sec": elapsed,
        "success": res.success,
        "message": res.message,
    }
