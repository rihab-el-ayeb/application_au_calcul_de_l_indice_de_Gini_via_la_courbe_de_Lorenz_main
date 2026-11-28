#!/usr/bin/env python3
"""
Méthodes de Newton-Cotes composites : Rectangle, Trapèzes, Simpson.
Formules fermées (composite) avec bornes d'erreur.
"""

import numpy as np
from typing import Callable, Union, Tuple, Optional
from enum import Enum
import warnings


class NewtonCotesMethod(Enum):
    RECTANGLE_LEFT = "rectangle_left"      # Point gauche
    RECTANGLE_RIGHT = "rectangle_right"    # Point droit
    RECTANGLE_MIDPOINT = "rectangle_midpoint"  # Point milieu
    TRAPEZOIDAL = "trapezoidal"
    SIMPSON = "simpson"
    SIMPSON_3_8 = "simpson_3_8"            # Simpson 3/8 (ordre 4)
    BOOLE = "boole"                        # Règle de Boole (ordre 6)


def rectangle_left(f: Callable, a: float, b: float, n: int) -> float:
    """Règle des rectangles (point gauche) composite."""
    if n <= 0:
        raise ValueError("n doit être > 0")
    h = (b - a) / n
    x = np.linspace(a, b - h, n)
    return h * np.sum(f(x))


def rectangle_right(f: Callable, a: float, b: float, n: int) -> float:
    """Règle des rectangles (point droit) composite."""
    if n <= 0:
        raise ValueError("n doit être > 0")
    h = (b - a) / n
    x = np.linspace(a + h, b, n)
    return h * np.sum(f(x))


def rectangle_midpoint(f: Callable, a: float, b: float, n: int) -> float:
    """Règle des rectangles (point milieu) composite. Ordre 2."""
    if n <= 0:
        raise ValueError("n doit être > 0")
    h = (b - a) / n
    x = np.linspace(a + h/2, b - h/2, n)
    return h * np.sum(f(x))


def trapezoidal(f: Callable, a: float, b: float, n: int) -> float:
    """Règle des trapèzes composite. Ordre 2."""
    if n <= 0:
        raise ValueError("n doit être > 0")
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)
    return h * (0.5 * y[0] + np.sum(y[1:-1]) + 0.5 * y[-1])


def simpson(f: Callable, a: float, b: float, n: int) -> float:
    """
    Règle de Simpson composite. Ordre 4.
    Nécessite n pair (nombre d'intervalles pairs).
    """
    if n <= 0:
        raise ValueError("n doit être > 0")
    if n % 2 != 0:
        n += 1
        warnings.warn(f"n impair → incrémenté à {n} pour Simpson")
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)

    # Simpson: h/3 * [y0 + 4*y1 + 2*y2 + 4*y3 + ... + 2*y_{n-2} + 4*y_{n-1} + yn]
    result = y[0] + y[-1]
    result += 4 * np.sum(y[1:-1:2])   # indices impairs
    result += 2 * np.sum(y[2:-2:2])   # indices pairs (sauf 0 et n)
    return h / 3 * result


def simpson_3_8(f: Callable, a: float, b: float, n: int) -> float:
    """
    Règle de Simpson 3/8 composite. Ordre 4.
    Nécessite n multiple de 3.
    """
    if n <= 0:
        raise ValueError("n doit être > 0")
    if n % 3 != 0:
        n = ((n + 2) // 3) * 3
        warnings.warn(f"n ajusté à {n} pour Simpson 3/8")
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)

    # 3h/8 * [y0 + 3y1 + 3y2 + 2y3 + 3y4 + 3y5 + 2y6 + ... + yn]
    result = y[0] + y[-1]
    for i in range(1, n):
        if i % 3 == 0:
            result += 2 * y[i]
        else:
            result += 3 * y[i]
    return 3 * h / 8 * result


def boole(f: Callable, a: float, b: float, n: int) -> float:
    """
    Règle de Boole (degré 4) composite. Ordre 6.
    Nécessite n multiple de 4.
    """
    if n <= 0:
        raise ValueError("n doit être > 0")
    if n % 4 != 0:
        n = ((n + 3) // 4) * 4
        warnings.warn(f"n ajusté à {n} pour Boole")
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)

    # 2h/45 * [7y0 + 32y1 + 12y2 + 32y3 + 14y4 + ... + 7yn]
    # Pattern sur 4 intervalles : 7, 32, 12, 32, 14
    result = 0.0
    for i in range(0, n, 4):
        block = y[i:i+5]
        result += 7*block[0] + 32*block[1] + 12*block[2] + 32*block[3] + 7*block[4]
    return 2 * h / 45 * result


# === Formules non-composites (un seul intervalle) pour analyse d'erreur ===
def rectangle_midpoint_simple(f: Callable, a: float, b: float) -> float:
    """Rectangle point milieu sur [a,b] (1 intervalle)."""
    return (b - a) * f((a + b) / 2)


def trapezoidal_simple(f: Callable, a: float, b: float) -> float:
    """Trapèze simple sur [a,b]."""
    return (b - a) * (f(a) + f(b)) / 2


def simpson_simple(f: Callable, a: float, b: float) -> float:
    """Simpson simple sur [a,b]."""
    m = (a + b) / 2
    return (b - a) / 6 * (f(a) + 4*f(m) + f(b))


# === Bornes d'erreur théoriques ===
def error_bound_rectangle_midpoint(f_second_deriv_max: float, a: float, b: float, n: int) -> float:
    """
    Borne d'erreur rectangle point milieu : |E| ≤ (b-a)³ / (24 n²) * max|f''|
    """
    h = (b - a) / n
    return (b - a) * h**2 / 24 * f_second_deriv_max


def error_bound_trapezoidal(f_second_deriv_max: float, a: float, b: float, n: int) -> float:
    """
    Borne d'erreur trapèzes : |E| ≤ (b-a)³ / (12 n²) * max|f''|
    """
    h = (b - a) / n
    return (b - a) * h**2 / 12 * f_second_deriv_max


def error_bound_simpson(f_fourth_deriv_max: float, a: float, b: float, n: int) -> float:
    """
    Borne d'erreur Simpson : |E| ≤ (b-a)⁵ / (180 n⁴) * max|f⁽⁴⁾|
    """
    h = (b - a) / n
    return (b - a) * h**4 / 180 * f_fourth_deriv_max


def error_bound_simpson_3_8(f_fourth_deriv_max: float, a: float, b: float, n: int) -> float:
    """Borne d'erreur Simpson 3/8."""
    h = (b - a) / n
    return (b - a) * h**4 / 80 * f_fourth_deriv_max


def error_bound_boole(f_sixth_deriv_max: float, a: float, b: float, n: int) -> float:
    """Borne d'erreur Boole (ordre 6)."""
    h = (b - a) / n
    return (b - a) * h**6 * 19 / (28350 * 64) * f_sixth_deriv_max


# === Wrapper unifié ===
def newton_cotes_composite(f: Callable,
                           a: float,
                           b: float,
                           n: int,
                           method: NewtonCotesMethod = NewtonCotesMethod.SIMPSON) -> float:
    """
    Interface unifiée pour toutes les méthodes de Newton-Cotes composites.

    Args:
        f: Fonction à intégrer
        a: Borne inférieure
        b: Borne supérieure
        n: Nombre de sous-intervalles
        method: Méthode à utiliser

    Returns:
        Approximation de l'intégrale
    """
    if method == NewtonCotesMethod.RECTANGLE_LEFT:
        return rectangle_left(f, a, b, n)
    elif method == NewtonCotesMethod.RECTANGLE_RIGHT:
        return rectangle_right(f, a, b, n)
    elif method == NewtonCotesMethod.RECTANGLE_MIDPOINT:
        return rectangle_midpoint(f, a, b, n)
    elif method == NewtonCotesMethod.TRAPEZOIDAL:
        return trapezoidal(f, a, b, n)
    elif method == NewtonCotesMethod.SIMPSON:
        return simpson(f, a, b, n)
    elif method == NewtonCotesMethod.SIMPSON_3_8:
        return simpson_3_8(f, a, b, n)
    elif method == NewtonCotesMethod.BOOLE:
        return boole(f, a, b, n)
    else:
        raise ValueError(f"Méthode inconnue : {method}")


# === Convergence adaptative ===
def adaptive_newton_cotes(f: Callable,
                          a: float,
                          b: float,
                          method: NewtonCotesMethod = NewtonCotesMethod.SIMPSON,
                          tol: float = 1e-10,
                          max_n: int = 10000) -> Tuple[float, int, float]:
    """
    Intégration adaptative par doublement de n (Richardson-like).

    Returns:
        (integral, n_used, error_estimate)
    """
    n = 4 if method in [NewtonCotesMethod.SIMPSON, NewtonCotesMethod.SIMPSON_3_8,
                        NewtonCotesMethod.BOOLE] else 2

    I_prev = newton_cotes_composite(f, a, b, n, method)

    while n < max_n:
        n *= 2
        I_curr = newton_cotes_composite(f, a, b, n, method)

        # Estimation d'erreur par extrapolation de Richardson
        # Pour méthode d'ordre p : erreur ≈ (I_curr - I_prev) / (2^p - 1)
        if method in [NewtonCotesMethod.RECTANGLE_LEFT, NewtonCotesMethod.RECTANGLE_RIGHT]:
            p = 1
        elif method in [NewtonCotesMethod.RECTANGLE_MIDPOINT, NewtonCotesMethod.TRAPEZOIDAL]:
            p = 2
        elif method in [NewtonCotesMethod.SIMPSON, NewtonCotesMethod.SIMPSON_3_8]:
            p = 4
        elif method == NewtonCotesMethod.BOOLE:
            p = 6
        else:
            p = 2

        error_est = abs(I_curr - I_prev) / (2**p - 1)

        if error_est < tol:
            return I_curr, n, error_est

        I_prev = I_curr

    warnings.warn(f"Tolérance non atteinte après n={n}")
    return I_curr, n, error_est


# === Intégration exacte de polynômes pour test ===
def integrate_poly_exact(coeffs: np.ndarray, a: float, b: float) -> float:
    """
    Intègre exactement un polynôme P(x) = Σ c_i x^i sur [a,b].

    Args:
        coeffs: Coefficients [c_0, c_1, ..., c_n] (ordre croissant)
        a, b: Bornes d'intégration

    Returns:
        ∫_a^b P(x) dx
    """
    total = 0.0
    for i, c in enumerate(coeffs):
        total += c * (b**(i+1) - a**(i+1)) / (i + 1)
    return total


# === Tests et démonstration ===
if __name__ == "__main__":
    print("=== Test Intégration Newton-Cotes ===\n")

    # Fonctions test
    def f1(x):
        return np.sin(2 * np.pi * x)

    def f2(x):
        return 1 / (1 + 25 * x**2)  # Runge

    def f3(x):
        return np.exp(-x**2)

    # Intégrales exactes
    from scipy.integrate import quad
    I1_exact = 0.0  # sin sur [0,1] période complète
    I2_exact, _ = quad(f2, -1, 1)
    I3_exact, _ = quad(f3, 0, 1)

    print(f"Intégrales exactes :")
    print(f"  ∫₀¹ sin(2πx) dx = {I1_exact:.10f}")
    print(f"  ∫₋₁¹ 1/(1+25x²) dx = {I2_exact:.10f}")
    print(f"  ∫₀¹ exp(-x²) dx = {I3_exact:.10f}")

    # Test convergence pour f3
    print("\n--- Convergence ∫₀¹ exp(-x²) dx ---")
    for n in [2, 4, 8, 16, 32, 64, 128]:
        I_trap = trapezoidal(f3, 0, 1, n)
        I_simp = simpson(f3, 0, 1, n)
        I_bool = boole(f3, 0, 1, n)

        err_trap = abs(I_trap - I3_exact)
        err_simp = abs(I_simp - I3_exact)
        err_bool = abs(I_bool - I3_exact)

        print(f"n={n:3d} : Trapèzes={err_trap:.2e}  Simpson={err_simp:.2e}  Boole={err_bool:.2e}")

    # Test adaptatif
    print("\n--- Intégration adaptative (tol=1e-10) ---")
    for method in [NewtonCotesMethod.TRAPEZOIDAL, NewtonCotesMethod.SIMPSON, NewtonCotesMethod.BOOLE]:
        I, n, err = adaptive_newton_cotes(f3, 0, 1, method, tol=1e-10)
        print(f"  {method.value:20s} : I={I:.10f}  n={n:5d}  err_est={err:.2e}")

    # Test sur données discrètes (Lorenz France)
    print("\n--- Intégration courbe de Lorenz (France) ---")
    x_fra = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    y_fra = np.array([0.000, 0.029, 0.071, 0.124, 0.190, 0.271, 0.369, 0.491, 0.646, 0.843, 1.000])

    # Créer une fonction par interpolation (spline)
    from interpolation.splines import natural_cubic_spline
    spline = natural_cubic_spline(x_fra, y_fra)

    # Intégrer le spline
    for method in [NewtonCotesMethod.TRAPEZOIDAL, NewtonCotesMethod.SIMPSON,
                   NewtonCotesMethod.SIMPSON_3_8, NewtonCotesMethod.BOOLE]:
        I = adaptive_newton_cotes(spline, 0, 1, method, tol=1e-12)[0]
        gini = 1 - 2 * I
        print(f"  {method.value:20s} : ∫L={I:.8f}  Gini={gini:.6f}")

    # Comparaison avec intégrale exacte du spline
    I_exact_spline = spline.integral()
    gini_exact = 1 - 2 * I_exact_spline
    print(f"  {'Spline exact':20s} : ∫L={I_exact_spline:.8f}  Gini={gini_exact:.6f}")

    # Test bornes d'erreur
    print("\n--- Bornes d'erreur théoriques (f = exp(-x²)) ---")
    # f''(x) = (4x²-2)e^{-x²}, max sur [0,1] ≈ 2
    # f⁽⁴⁾(x) = (16x⁴-48x²+12)e^{-x²}, max ≈ 12
    f2_max = 2.0
    f4_max = 12.0

    for n in [4, 8, 16]:
        e_trap = error_bound_trapezoidal(f2_max, 0, 1, n)
        e_simp = error_bound_simpson(f4_max, 0, 1, n)
        print(f"n={n:2d} : Trapèzes ≤ {e_trap:.2e}  Simpson ≤ {e_simp:.2e}")