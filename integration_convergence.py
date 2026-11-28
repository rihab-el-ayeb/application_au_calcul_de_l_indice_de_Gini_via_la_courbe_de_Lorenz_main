#!/usr/bin/env python3
"""
Analyse de convergence des méthodes d'intégration numérique.
Vérification expérimentale des ordres de convergence.
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from integration.newton_cotes import trapezoidal, simpson, boole, NewtonCotesMethod
from integration.gauss_legendre import gauss_legendre_quadrature
from integration.romberg import romberg_integrate

def f_test(x):
    return np.exp(x)

# Valeur exacte : ∫₀¹ e^x dx = e - 1
I_exact = np.exp(1) - 1

def analyze_convergence():
    print("--- Analyse de convergence (Ordre de précision) ---")

    n_vals = [2, 4, 8, 16, 32, 64, 128]
    h_vals = [1.0/n for n in n_vals]

    results = {
        'Trapèzes': [],
        'Simpson': [],
        'Boole': []
    }

    for n in n_vals:
        err_t = abs(trapezoidal(f_test, 0, 1, n) - I_exact)
        err_s = abs(simpson(f_test, 0, 1, n) - I_exact)
        err_b = abs(boole(f_test, 0, 1, n) - I_exact)

        results['Trapèzes'].append(err_t)
        results['Simpson'].append(err_s)
        results['Boole'].append(err_b)

    print(f"{'n':>4} | {'Trapèzes (O(h²))':>18} | {'Simpson (O(h⁴))':>18} | {'Boole (O(h⁶))':>18}")
    print("-" * 70)

    for i, n in enumerate(n_vals):
        print(f"{n:4d} | {results['Trapèzes'][i]:18.2e} | {results['Simpson'][i]:18.2e} | {results['Boole'][i]:18.2e}")

    # Calcul des pentes (ordres)
    print("\nOrdres de convergence observés :")
    for name, errors in results.items():
        # log(err) = p * log(h) + C => p = log(err2/err1) / log(h2/h1)
        p = np.polyfit(np.log(h_vals), np.log(errors), 1)[0]
        print(f"  {name:10s} : p ≈ {p:.2f}")

def analyze_gauss_romberg():
    print("\n--- Comparaison Gauss-Legendre vs Romberg ---")

    print(f"{'Ordre/Niveau':>12} | {'Gauss-Legendre':>18} | {'Romberg (diag)':>18}")
    print("-" * 55)

    for k in range(1, 8):
        # Gauss-Legendre d'ordre k
        err_gl = abs(gauss_legendre_quadrature(f_test, 0, 1, k) - I_exact)

        # Romberg au niveau k (2^k intervalles)
        val_r, R, _, _ = romberg_integrate(f_test, 0, 1, max_level=k, tol=1e-18)
        err_r = abs(val_r - I_exact)

        print(f"{k:12d} | {err_gl:18.2e} | {err_r:18.2e}")

if __name__ == "__main__":
    analyze_convergence()
    analyze_gauss_romberg()
