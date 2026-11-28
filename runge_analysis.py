#!/usr/bin/env python3
"""
Analyse du phénomène de Runge et comparaison des méthodes d'interpolation.
Étude de l'oscillation des polynômes de haut degré sur des nœuds équidistants.
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from interpolation.lagrange import LagrangeInterpolator
from interpolation.newton import NewtonInterpolator
from interpolation.splines import natural_cubic_spline, monotone_cubic_spline
from interpolation.chebyshev import chebyshev_nodes_first_kind

def runge_function(x):
    return 1 / (1 + 25 * x**2)

def analyze_runge():
    print("--- Analyse du phénomène de Runge ---")

    # Degrés à tester
    degrees = [5, 10, 15, 20]
    x_fine = np.linspace(-1, 1, 1000)
    y_true = runge_function(x_fine)

    results = []

    for n in degrees:
        # Nœuds équidistants
        x_equi = np.linspace(-1, 1, n + 1)
        y_equi = runge_function(x_equi)

        # Nœuds de Chebyshev
        x_cheb = chebyshev_nodes_first_kind(n, -1, 1)
        y_cheb = runge_function(x_cheb)

        # Interpolateurs
        poly_equi = LagrangeInterpolator(x_equi, y_equi)
        poly_cheb = LagrangeInterpolator(x_cheb, y_cheb)
        spline = natural_cubic_spline(x_equi, y_equi)

        # Évaluations
        y_poly_equi = poly_equi(x_fine)
        y_poly_cheb = poly_cheb(x_fine)
        y_spline = spline(x_fine)

        # Erreurs max
        err_equi = np.max(np.abs(y_true - y_poly_equi))
        err_cheb = np.max(np.abs(y_true - y_poly_cheb))
        err_spline = np.max(np.abs(y_true - y_spline))

        results.append({
            'n': n,
            'err_equi': err_equi,
            'err_cheb': err_cheb,
            'err_spline': err_spline
        })

        print(f"Degré {n:2d} | Erreur Equi: {err_equi:.2e} | Chebyshev: {err_cheb:.2e} | Spline: {err_spline:.2e}")

    return results

def analyze_lorenz_runge():
    """
    Vérifie si le phénomène de Runge impacte les données de Lorenz réelles.
    """
    print("\n--- Analyse de Runge sur données de Lorenz (France) ---")
    x_fra = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    y_fra = np.array([0.000, 0.029, 0.071, 0.124, 0.190, 0.271, 0.369, 0.491, 0.646, 0.843, 1.000])

    # Lagrange (degré 10)
    poly = LagrangeInterpolator(x_fra, y_fra)
    # Spline
    spline = natural_cubic_spline(x_fra, y_fra)

    x_fine = np.linspace(0, 1, 500)
    y_poly = poly(x_fine)
    y_spline = spline(x_fine)

    # Vérifier les oscillations (dérivée négative)
    dy_poly = np.diff(y_poly)
    dy_spline = np.diff(y_spline)

    neg_poly = np.sum(dy_poly < -1e-6)
    neg_spline = np.sum(dy_spline < -1e-6)

    print(f"Points de décroissance (Lagrange): {neg_poly} / 500")
    print(f"Points de décroissance (Spline):   {neg_spline} / 500")

    if neg_poly > 0:
        print("=> Phénomène d'oscillation détecté pour Lagrange sur la courbe de Lorenz!")
    else:
        print("=> Pas d'oscillation majeure détectée sur ce jeu de données.")

if __name__ == "__main__":
    analyze_runge()
    analyze_lorenz_runge()
