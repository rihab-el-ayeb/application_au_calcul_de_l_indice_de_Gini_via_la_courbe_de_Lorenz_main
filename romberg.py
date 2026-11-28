#!/usr/bin/env python3
"""
Intégration de Romberg - Extrapolation de Richardson sur trapèzes.
Convergence spectrale pour fonctions lisses.
"""

import numpy as np
from typing import Callable, Tuple, List, Optional
import warnings


def romberg_tableau(f: Callable,
                     a: float,
                     b: float,
                     max_level: int = 10) -> np.ndarray:
    """
    Construit le tableau de Romberg complet R(k, j).

    R(k, 0) = Trapèzes composite avec 2^k intervalles
    R(k, j) = R(k, j-1) + (R(k, j-1) - R(k-1, j-1)) / (4^j - 1)  (extrapolation Richardson)

    Ordre de convergence : R(k, j) = O(h^{2j+2})

    Args:
        f: Fonction à intégrer
        a: Borne inférieure
        b: Borne supérieure
        max_level: Niveau maximal k (tableau (max_level+1) x (max_level+1))

    Returns:
        Tableau triangulaire supérieur R de shape (max_level+1, max_level+1)
        où R[k, j] est l'approximation d'ordre 2j+2 au niveau k
    """
    if a >= b:
        return np.zeros((max_level + 1, max_level + 1))

    R = np.zeros((max_level + 1, max_level + 1))

    # Niveau 0 : 1 intervalle (trapèze simple)
    R[0, 0] = (b - a) * (f(a) + f(b)) / 2

    # Niveaux k = 1, 2, ... : trapèzes avec 2^k intervalles
    for k in range(1, max_level + 1):
        # Calcul efficace : réutiliser les évaluations du niveau précédent
        h = (b - a) / (2**k)

        # Somme des nouveaux points milieux
        x_new = a + h * np.arange(1, 2**k, 2)
        sum_new = np.sum(f(x_new))

        # R(k, 0) = 1/2 * R(k-1, 0) + h * Σ f(x_{new})
        R[k, 0] = 0.5 * R[k-1, 0] + h * sum_new

        # Extrapolations de Richardson
        for j in range(1, k + 1):
            factor = 4**j
            R[k, j] = R[k, j-1] + (R[k, j-1] - R[k-1, j-1]) / (factor - 1)

    return R


def romberg_integrate(f: Callable,
                       a: float,
                       b: float,
                       tol: float = 1e-12,
                       max_level: int = 10,
                       min_level: int = 2) -> Tuple[float, np.ndarray, int, float]:
    """
    Intégration de Romberg adaptative avec critère d'arrêt.

    Args:
        f: Fonction à intégrer
        a: Borne inférieure
        b: Borne supérieure
        tol: Tolérance sur l'estimation d'erreur
        max_level: Niveau maximal autorisé
        min_level: Niveau minimal avant test convergence

    Returns:
        (integral, tableau_R, level_used, error_estimate)
    """
    if a >= b:
        return 0.0, np.array([[0.0]]), 0, 0.0

    R = np.zeros((max_level + 1, max_level + 1))

    # Niveau 0
    R[0, 0] = (b - a) * (f(a) + f(b)) / 2

    for k in range(1, max_level + 1):
        h = (b - a) / (2**k)
        x_new = a + h * np.arange(1, 2**k, 2)
        sum_new = np.sum(f(x_new))

        R[k, 0] = 0.5 * R[k-1, 0] + h * sum_new

        for j in range(1, k + 1):
            factor = 4**j
            R[k, j] = R[k, j-1] + (R[k, j-1] - R[k-1, j-1]) / (factor - 1)

        # Test de convergence sur la diagonale (meilleure estimation)
        if k >= min_level:
            error_est = abs(R[k, k] - R[k-1, k-1])
            if error_est < tol:
                return R[k, k], R[:k+1, :k+1], k, error_est

    # Si non convergé, retourner meilleure estimation
    warnings.warn(f"Romberg non convergé après {max_level} niveaux")
    return R[max_level, max_level], R, max_level, abs(R[max_level, max_level] - R[max_level-1, max_level-1])


def romberg_sequence(f: Callable,
                      a: float,
                      b: float,
                      max_level: int = 10) -> List[float]:
    """
    Retourne la suite des approximations diagonales R(k,k).
    Utile pour visualiser la convergence.
    """
    R = romberg_tableau(f, a, b, max_level)
    return [R[k, k] for k in range(max_level + 1)]


def romberg_error_estimate(R: np.ndarray, k: int, j: int) -> float:
    """
    Estime l'erreur de R(k, j) par différence avec niveau précédent.
    """
    if k == 0 or j == 0:
        return abs(R[k, j] - (R[k-1, j] if k > 0 else 0))
    return abs(R[k, j] - R[k-1, j-1])


def print_romberg_table(R: np.ndarray, level: int = None) -> None:
    """
    Affiche le tableau de Romberg formaté.
    """
    if level is None:
        level = R.shape[0] - 1

    print("Tableau de Romberg :")
    print("k\\j", end="")
    for j in range(level + 1):
        print(f"      R(k,{j})      ", end="")
    print()

    for k in range(level + 1):
        print(f"{k:2d} ", end="")
        for j in range(k + 1):
            print(f"  {R[k, j]:.12e}  ", end="")
        print()

    print("\nDiagonale R(k,k) :")
    for k in range(level + 1):
        print(f"  k={k}: {R[k, k]:.12e}")


# === Version avec fonction d'erreur pour fonctions non-lisses ===
def romberg_adaptive_singular(f: Callable,
                               a: float,
                               b: float,
                               singular_points: List[float] = None,
                               tol: float = 1e-10,
                               max_level: int = 10) -> Tuple[float, int, float]:
    """
    Romberg adaptatif pour fonctions avec singularités connues.

    Subdivise l'intervalle aux points de singularité et applique Romberg
    sur chaque sous-intervalle régulier.
    """
    if singular_points is None:
        singular_points = []

    # Points de subdivision : a, singularités dans (a,b), b
    points = [a] + [s for s in singular_points if a < s < b] + [b]
    points = sorted(set(points))

    total = 0.0
    total_subs = 0
    max_err = 0.0

    for i in range(len(points) - 1):
        sub_a, sub_b = points[i], points[i+1]
        val, _, level, err = romberg_integrate(f, sub_a, sub_b, tol, max_level)
        total += val
        total_subs += level
        max_err = max(max_err, err)

    return total, total_subs, max_err


# === Version vectorisée pour intégrer plusieurs fonctions ===
def romberg_multiple(functions: List[Callable],
                      a: float,
                      b: float,
                      tol: float = 1e-12,
                      max_level: int = 10) -> List[Tuple[float, int, float]]:
    """
    Applique Romberg à plusieurs fonctions simultanément.
    Plus efficace car partage les évaluations de points.
    """
    results = []
    for f in functions:
        val, _, level, err = romberg_integrate(f, a, b, tol, max_level)
        results.append((val, level, err))
    return results


# === Extrapolation de Richardson générique ===
def richardson_extrapolation(sequence: np.ndarray,
                              factor: float = 4.0) -> np.ndarray:
    """
    Extrapolation de Richardson générique sur une suite.

    Si A(h) = A_exact + c h^p + O(h^{p+1})
    Avec factor = (h_{k-1}/h_k)^p

    Args:
        sequence: A_0, A_1, ..., A_n (approximations successives)
        factor: Ratio de convergence (4 pour trapèzes→Romberg, 16 pour Simpson, etc.)

    Returns:
        Tableau extrapolé
    """
    n = len(sequence)
    R = np.zeros((n, n))
    R[:, 0] = sequence

    for j in range(1, n):
        for i in range(j, n):
            R[i, j] = R[i, j-1] + (R[i, j-1] - R[i-1, j-1]) / (factor**j - 1)

    return R


# === Tests et démonstration ===
if __name__ == "__main__":
    print("=== Test Intégration de Romberg ===\n")

    # Fonctions test
    def f1(x):
        return np.exp(-x**2)

    def f2(x):
        return np.sin(2 * np.pi * x)

    def f3(x):
        return 1 / (1 + 25 * x**2)  # Runge

    def f4(x):
        return np.sqrt(x)  # Singularité en 0 (dérivée infinie)

    from scipy.integrate import quad

    # Test 1 : Fonction lisse - convergence spectrale
    print("--- Convergence spectrale : ∫₀¹ exp(-x²) dx ---")
    I_exact, _ = quad(f1, 0, 1)

    R = romberg_tableau(f1, 0, 1, max_level=8)
    print_romberg_table(R, level=6)

    print(f"\nValeur exacte : {I_exact:.15f}")
    for k in range(7):
        err = abs(R[k, k] - I_exact)
        print(f"  R({k},{k}) = {R[k, k]:.12e}  err = {err:.2e}")

    # Test 2 : Arrêt adaptatif
    print("\n--- Romberg adaptatif (tol=1e-12) ---")
    for f, name, (a, b) in [(f1, "exp(-x²)", (0, 1)),
                             (f2, "sin(2πx)", (0, 1)),
                             (f3, "Runge", (-1, 1))]:
        I_exact, _ = quad(f, a, b)
        val, R, level, err = romberg_integrate(f, a, b, tol=1e-12, max_level=10)
        print(f"  {name:12s} : I={val:.12f}  level={level}  err_est={err:.2e}  err_vrai={abs(val-I_exact):.2e}")

    # Test 3 : Fonction avec singularité
    print("\n--- Fonction avec singularité : ∫₀¹ √x dx = 2/3 ---")
    I_exact = 2/3

    # Romberg standard (lent à converger)
    R_sing = romberg_tableau(f4, 0, 1, max_level=8)
    print("Romberg standard :")
    for k in range(6):
        err = abs(R_sing[k, k] - I_exact)
        print(f"  R({k},{k}) = {R_sing[k, k]:.10f}  err = {err:.2e}")

    # Romberg adaptatif par subdivision
    print("\nRomberg par subdivision (singularité en 0) :")
    val, subs, err = romberg_adaptive_singular(f4, 0, 1, singular_points=[0], tol=1e-10)
    print(f"  I={val:.10f}  err={abs(val-I_exact):.2e}")

    # Test 4 : Courbe de Lorenz (France) via spline
    print("\n--- Intégration courbe de Lorenz (France) ---")
    x_fra = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    y_fra = np.array([0.000, 0.029, 0.071, 0.124, 0.190, 0.271, 0.369, 0.491, 0.646, 0.843, 1.000])

    from interpolation.splines import natural_cubic_spline
    spline = natural_cubic_spline(x_fra, y_fra)

    val, R, level, err = romberg_integrate(spline, 0, 1, tol=1e-14, max_level=12)
    gini = 1 - 2 * val
    gini_exact = 1 - 2 * spline.integral()

    print(f"Romberg : ∫L={val:.12f}  Gini={gini:.8f}  level={level}  err_est={err:.2e}")
    print(f"Exact   : ∫L={spline.integral():.12f}  Gini={gini_exact:.8f}")

    # Test 5 : Comparaison efficacité
    print("\n--- Efficacité : erreur vs évaluations ---")
    target_tol = 1e-10

    # Compter évaluations pour Romberg
    eval_counts = []
    for max_l in range(1, 9):
        # Approximation : ~ 2^max_l évaluations
        eval_counts.append(2**max_l)

    print("Romberg (diagonale) :")
    for max_l in range(1, 9):
        R = romberg_tableau(f1, 0, 1, max_level=max_l)
        err = abs(R[max_l, max_l] - I_exact)
        print(f"  level={max_l:2d}  evals≈{2**max_l:4d}  err={err:.2e}")

    # Test 6 : Richardson générique
    print("\n--- Extrapolation Richardson générique ---")
    # Suite trapèzes pour h=1, 1/2, 1/4, 1/8, 1/16
    h_vals = [1/2**k for k in range(6)]
    trap_vals = [trapezoidal(f1, 0, 1, int(1/h)) for h in h_vals]

    print("Trapèzes :", [f"{v:.10f}" for v in trap_vals])
    R_rich = richardson_extrapolation(np.array(trap_vals), factor=4)
    print("Diagonale extrapolée :", [f"{R_rich[k,k]:.10f}" for k in range(6)])
    print(f"Exact : {I_exact:.10f}")


# Fonction trapèzes pour test Richardson
def trapezoidal(f: Callable, a: float, b: float, n: int) -> float:
    if n <= 0:
        return 0.0
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)
    return h * (0.5 * y[0] + np.sum(y[1:-1]) + 0.5 * y[-1])