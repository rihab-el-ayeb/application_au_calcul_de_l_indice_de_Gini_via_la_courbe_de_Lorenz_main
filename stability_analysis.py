#!/usr/bin/env python3
"""
Analyse de stabilité numérique et constante de Lebesgue.
Étude du conditionnement de l'interpolation.
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from interpolation.lagrange import LagrangeInterpolator
from interpolation.chebyshev import chebyshev_nodes_first_kind
from interpolation.splines import natural_cubic_spline

def compute_lebesgue_constant(x_nodes, n_samples=1000):
    """
    Calcule numériquement la constante de Lebesgue Λ_n = max_x Σ |l_i(x)|.
    """
    a, b = np.min(x_nodes), np.max(x_nodes)
    x_fine = np.linspace(a, b, n_samples)
    n = len(x_nodes)

    sum_abs_lagrange = np.zeros_like(x_fine)

    for i in range(n):
        # Polynôme de Lagrange élémentaire l_i
        y_basis = np.zeros(n)
        y_basis[i] = 1.0
        poly = LagrangeInterpolator(x_nodes, y_basis)
        sum_abs_lagrange += np.abs(poly(x_fine))

    return np.max(sum_abs_lagrange)

def analyze_stability():
    print("--- Analyse de la constante de Lebesgue ---")
    degrees = [4, 8, 12, 16, 20]

    print(f"{'n':>2} | {'Equidistants':>15} | {'Chebyshev':>15} | {'Ratio':>8}")
    print("-" * 50)

    for n in degrees:
        # Equidistants
        x_equi = np.linspace(-1, 1, n + 1)
        L_equi = compute_lebesgue_constant(x_equi)

        # Chebyshev
        x_cheb = chebyshev_nodes_first_kind(n, -1, 1)
        L_cheb = compute_lebesgue_constant(x_cheb)

        print(f"{n:2d} | {L_equi:15.2f} | {L_cheb:15.2f} | {L_equi/L_cheb:8.1f}x")

def analyze_noise_sensitivity():
    print("\n--- Sensibilité au bruit (Spline vs Lagrange) ---")
    x = np.linspace(0, 1, 11)
    y = np.sin(np.pi * x)

    # Ajouter du bruit
    noise_level = 1e-3
    np.random.seed(42)
    y_noisy = y + np.random.normal(0, noise_level, len(y))

    # Interpolateurs sur données bruitées
    poly_noisy = LagrangeInterpolator(x, y_noisy)
    spline_noisy = natural_cubic_spline(x, y_noisy)

    # Interpolateurs sur données propres
    poly_clean = LagrangeInterpolator(x, y)
    spline_clean = natural_cubic_spline(x, y)

    x_fine = np.linspace(0, 1, 100)
    err_poly = np.max(np.abs(poly_noisy(x_fine) - poly_clean(x_fine)))
    err_spline = np.max(np.abs(spline_noisy(x_fine) - spline_clean(x_fine)))

    print(f"Bruit σ = {noise_level:.1e}")
    print(f"Impact max Lagrange: {err_poly:.2e} ({err_poly/noise_level:.1f}x)")
    print(f"Impact max Spline:   {err_spline:.2e} ({err_spline/noise_level:.1f}x)")

if __name__ == "__main__":
    analyze_stability()
    analyze_noise_sensitivity()
