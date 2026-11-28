#!/usr/bin/env python3
"""
Quadrature de Gauss-Legendre.
Nœuds et poids précalculés pour ordres 1 à 10 (exact pour polynômes degré ≤ 2n-1).
"""

import numpy as np
from typing import Callable, Tuple, List, Union
from functools import lru_cache


# Nœuds et poids de Gauss-Legendre précalculés sur [-1, 1]
# Exact pour polynômes de degré ≤ 2n-1
GAUSS_LEGENDRE_DATA = {
    1: {
        'nodes': np.array([0.0]),
        'weights': np.array([2.0])
    },
    2: {
        'nodes': np.array([-0.5773502691896257, 0.5773502691896257]),
        'weights': np.array([1.0, 1.0])
    },
    3: {
        'nodes': np.array([-0.7745966692414834, 0.0, 0.7745966692414834]),
        'weights': np.array([0.5555555555555556, 0.8888888888888888, 0.5555555555555556])
    },
    4: {
        'nodes': np.array([
            -0.8611363115940526, -0.3399810435848563,
            0.3399810435848563, 0.8611363115940526
        ]),
        'weights': np.array([
            0.3478548451374538, 0.6521451548625461,
            0.6521451548625461, 0.3478548451374538
        ])
    },
    5: {
        'nodes': np.array([
            -0.9061798459386640, -0.5384693101056831, 0.0,
            0.5384693101056831, 0.9061798459386640
        ]),
        'weights': np.array([
            0.2369268850561891, 0.4786286704993665, 0.5688888888888889,
            0.4786286704993665, 0.2369268850561891
        ])
    },
    6: {
        'nodes': np.array([
            -0.9324695142031521, -0.6612093864662645, -0.2386191860831969,
            0.2386191860831969, 0.6612093864662645, 0.9324695142031521
        ]),
        'weights': np.array([
            0.1713244923791704, 0.3607615730481386, 0.4679139345726910,
            0.4679139345726910, 0.3607615730481386, 0.1713244923791704
        ])
    },
    7: {
        'nodes': np.array([
            -0.9491079123427585, -0.7415311855993944, -0.4058451513773972, 0.0,
            0.4058451513773972, 0.7415311855993944, 0.9491079123427585
        ]),
        'weights': np.array([
            0.1294849661688697, 0.2797053914892767, 0.3818300505051189, 0.4179591836734694,
            0.3818300505051189, 0.2797053914892767, 0.1294849661688697
        ])
    },
    8: {
        'nodes': np.array([
            -0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498,
            0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363
        ]),
        'weights': np.array([
            0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.3626837833783620,
            0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763
        ])
    },
    9: {
        'nodes': np.array([
            -0.9681602395076261, -0.8360311073266358, -0.6133714327005904, -0.3242534234038089, 0.0,
            0.3242534234038089, 0.6133714327005904, 0.8360311073266358, 0.9681602395076261
        ]),
        'weights': np.array([
            0.0812743883615744, 0.1806481606948574, 0.2606106964029355, 0.3123470770400028, 0.3302393550012598,
            0.3123470770400028, 0.2606106964029355, 0.1806481606948574, 0.0812743883615744
        ])
    },
    10: {
        'nodes': np.array([
            -0.9739065285171717, -0.8650633666889845, -0.6794095682990244, -0.4333953941292472, -0.1488743389816312,
            0.1488743389816312, 0.4333953941292472, 0.6794095682990244, 0.8650633666889845, 0.9739065285171717
        ]),
        'weights': np.array([
            0.0666713443086881, 0.1494513491505806, 0.2190863625159820, 0.2692667193099963, 0.2955242247147529,
            0.2955242247147529, 0.2692667193099963, 0.2190863625159820, 0.1494513491505806, 0.0666713443086881
        ])
    }
}


def gauss_legendre_nodes_weights(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Retourne les nœuds et poids de Gauss-Legendre d'ordre n sur [-1, 1].

    Args:
        n: Ordre de la quadrature (1 à 10)

    Returns:
        (nodes, weights) : tableaux numpy
    """
    if n not in GAUSS_LEGENDRE_DATA:
        raise ValueError(f"Ordre n={n} non disponible. Choisissez 1 à 10.")
    return GAUSS_LEGENDRE_DATA[n]['nodes'].copy(), GAUSS_LEGENDRE_DATA[n]['weights'].copy()


def gauss_legendre_quadrature(f: Callable,
                               a: float,
                               b: float,
                               n: int) -> float:
    """
    Quadrature de Gauss-Legendre d'ordre n sur [a, b].

    Transformation : x = (b-a)/2 * t + (a+b)/2
    ∫_a^b f(x) dx ≈ (b-a)/2 * Σ w_i f(x_i)

    Args:
        f: Fonction à intégrer
        a: Borne inférieure
        b: Borne supérieure
        n: Ordre (1 à 10)

    Returns:
        Approximation de l'intégrale
    """
    if a == b:
        return 0.0

    t_nodes, weights = gauss_legendre_nodes_weights(n)

    # Transformation [-1, 1] → [a, b]
    x_nodes = (b - a) / 2 * t_nodes + (a + b) / 2

    # Évaluation
    y = f(x_nodes)
    integral = (b - a) / 2 * np.sum(weights * y)

    return integral


def composite_gauss_legendre(f: Callable,
                              a: float,
                              b: float,
                              n: int,
                              m: int) -> float:
    """
    Quadrature de Gauss-Legendre composite.

    Divise [a,b] en m sous-intervalles, applique Gauss-Legendre d'ordre n sur chacun.
    Total évaluations = m * n.

    Args:
        f: Fonction à intégrer
        a: Borne inférieure
        b: Borne supérieure
        n: Ordre par sous-intervalle
        m: Nombre de sous-intervalles

    Returns:
        Approximation de l'intégrale
    """
    if m <= 0:
        raise ValueError("m doit être > 0")

    sub_intervals = np.linspace(a, b, m + 1)
    total = 0.0

    for i in range(m):
        total += gauss_legendre_quadrature(f, sub_intervals[i], sub_intervals[i+1], n)

    return total


def adaptive_gauss_legendre(f: Callable,
                             a: float,
                             b: float,
                             n: int = 5,
                             tol: float = 1e-12,
                             max_subdiv: int = 1000) -> Tuple[float, int, float]:
    """
    Quadrature de Gauss-Legendre adaptative (subdivision récursive).

    Returns:
        (integral, subdivisions_used, error_estimate)
    """
    if a >= b:
        return 0.0, 0, 0.0

    def _adaptive_recursive(f, a, b, tol, depth, whole):
        if depth > 20:  # Limite récursion
            return whole, 1, 0.0

        mid = (a + b) / 2
        left = gauss_legendre_quadrature(f, a, mid, n)
        right = gauss_legendre_quadrature(f, mid, b, n)
        sum_lr = left + right

        # Estimation d'erreur
        error_est = abs(sum_lr - whole)

        if error_est <= 15 * tol:  # Facteur sécurité
            # Extrapolation de Richardson (correction)
            return sum_lr + (sum_lr - whole) / 15, 1, error_est

        # Subdiviser
        left_val, left_sub, left_err = _adaptive_recursive(f, a, mid, tol/2, depth+1, left)
        right_val, right_sub, right_err = _adaptive_recursive(f, mid, b, tol/2, depth+1, right)

        return left_val + right_val, left_sub + right_sub, left_err + right_err

    whole = gauss_legendre_quadrature(f, a, b, n)
    result, subs, err = _adaptive_recursive(f, a, b, tol, 0, whole)
    return result, subs, err


# === Fonctions utilitaires pour calculer nœuds/poids d'ordre supérieur ===
def legendre_poly_roots_weights(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calcule les nœuds et poids de Gauss-Legendre par méthode de Golub-Welsch.
    Utilise les valeurs propres de la matrice tridiagonale de Jacobi.

    Permet d'aller au-delà de l'ordre 10 si nécessaire.
    """
    # Matrice de Jacobi pour polynômes de Legendre
    # α_k = 0 (symétrie), β_k = k / sqrt(4k² - 1)
    if n == 1:
        return np.array([0.0]), np.array([2.0])

    beta = np.zeros(n - 1)
    for k in range(1, n):
        beta[k-1] = k / np.sqrt(4 * k**2 - 1)

    # Matrice tridiagonale symétrique
    J = np.diag(beta, 1) + np.diag(beta, -1)

    # Valeurs propres = nœuds, poids = 2 * (premier composant vecteur propre)²
    eigvals, eigvecs = np.linalg.eigh(J)
    nodes = eigvals
    weights = 2 * eigvecs[0, :]**2

    # Trier par nœuds croissants
    idx = np.argsort(nodes)
    return nodes[idx], weights[idx]


def gauss_legendre_high_order(f: Callable,
                               a: float,
                               b: float,
                               n: int) -> float:
    """
    Quadrature de Gauss-Legendre d'ordre arbitraire (n > 10).
    Utilise Golub-Welsch pour calculer nœuds/poids.
    """
    if n <= 10:
        return gauss_legendre_quadrature(f, a, b, n)

    nodes, weights = legendre_poly_roots_weights(n)
    x_nodes = (b - a) / 2 * nodes + (a + b) / 2
    y = f(x_nodes)
    return (b - a) / 2 * np.sum(weights * y)


# === Bornes d'erreur ===
def gauss_legendre_error_bound(f_2n_deriv_max: float,
                                a: float,
                                b: float,
                                n: int) -> float:
    """
    Borne d'erreur théorique pour Gauss-Legendre d'ordre n.

    |E| ≤ (b-a)^{2n+1} (n!)^4 / ((2n+1)[(2n)!]^3) * max|f^{(2n)}|

    Approximation pour grand n : ~ (b-a) / (2n+1) * (h/4)^{2n} * max|f^{(2n)}|
    """
    from math import factorial

    h = b - a
    num = h**(2*n + 1) * factorial(n)**4
    den = (2*n + 1) * factorial(2*n)**3
    return num / den * f_2n_deriv_max


# === Tests et démonstration ===
if __name__ == "__main__":
    print("=== Test Quadrature Gauss-Legendre ===\n")

    # Fonctions test
    def f_poly(x):
        # Polynôme degré 9 : exact pour n=5
        return x**9 - 3*x**7 + 2*x**5 - x**3 + 5*x

    def f_exp(x):
        return np.exp(-x**2)

    def f_runge(x):
        return 1 / (1 + 25 * x**2)

    # Test 1 : Exactitude polynomiale
    print("--- Exactitude polynomiale (degré 9) ---")
    for n in range(1, 6):
        I = gauss_legendre_quadrature(f_poly, -1, 1, n)
        I_exact = 0.0  # Fonction impaire sur [-1,1]
        print(f"  n={n} : I={I:.10f}  erreur={abs(I-I_exact):.2e}")

    # Test 2 : Convergence exp(-x²) sur [0,1]
    print("\n--- Convergence ∫₀¹ exp(-x²) dx ---")
    from scipy.integrate import quad
    I_exact, _ = quad(f_exp, 0, 1)

    for n in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
        I = gauss_legendre_quadrature(f_exp, 0, 1, n)
        err = abs(I - I_exact)
        print(f"  n={n:2d} : I={I:.10f}  err={err:.2e}")

    # Test 3 : Composite
    print("\n--- Composite Gauss-Legendre (n=3, m variable) ---")
    for m in [1, 2, 4, 8, 16]:
        I = composite_gauss_legendre(f_exp, 0, 1, n=3, m=m)
        err = abs(I - I_exact)
        print(f"  m={m:2d} (evals={m*3}) : err={err:.2e}")

    # Test 4 : Adaptatif
    print("\n--- Adaptatif Gauss-Legendre (n=5, tol=1e-12) ---")
    I, subs, err = adaptive_gauss_legendre(f_exp, 0, 1, n=5, tol=1e-12)
    print(f"  I={I:.12f}  subs={subs}  err_est={err:.2e}  err_vrai={abs(I-I_exact):.2e}")

    # Test 5 : Ordre élevé (Golub-Welsch)
    print("\n--- Ordre élevé (n=15, 20) via Golub-Welsch ---")
    for n in [12, 15, 20]:
        I = gauss_legendre_high_order(f_exp, 0, 1, n)
        err = abs(I - I_exact)
        print(f"  n={n:2d} : I={I:.12f}  err={err:.2e}")

    # Test 6 : Données France (Lorenz) via spline
    print("\n--- Intégration courbe de Lorenz (France) ---")
    x_fra = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    y_fra = np.array([0.000, 0.029, 0.071, 0.124, 0.190, 0.271, 0.369, 0.491, 0.646, 0.843, 1.000])

    from interpolation.splines import natural_cubic_spline
    spline = natural_cubic_spline(x_fra, y_fra)

    for n in [3, 4, 5, 6, 7, 8]:
        I = gauss_legendre_quadrature(spline, 0, 1, n)
        gini = 1 - 2 * I
        print(f"  n={n} : ∫L={I:.8f}  Gini={gini:.6f}")

    I_exact_spline = spline.integral()
    gini_exact = 1 - 2 * I_exact_spline
    print(f"  Exact : ∫L={I_exact_spline:.8f}  Gini={gini_exact:.6f}")

    # Test 7 : Comparaison évaluations-fonction
    print("\n--- Efficacité : erreur vs nb évaluations ---")
    target_err = 1e-10

    # Simpson composite
    from integration.newton_cotes import simpson, adaptive_newton_cotes, NewtonCotesMethod
    I_s, n_s, _ = adaptive_newton_cotes(f_exp, 0, 1, NewtonCotesMethod.SIMPSON, tol=target_err)
    evals_s = n_s + 1

    # Gauss-Legendre composite
    for n_gl in [2, 3, 4, 5]:
        m = 1
        while True:
            I_gl = composite_gauss_legendre(f_exp, 0, 1, n_gl, m)
            if abs(I_gl - I_exact) < target_err:
                break
            m += 1
            if m > 100:
                break
        evals_gl = m * n_gl
        print(f"  GL n={n_gl} m={m} : evals={evals_gl}  Simpson evals={evals_s}  ratio={evals_gl/evals_s:.2f}")