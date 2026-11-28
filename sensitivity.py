#!/usr/bin/env python3
"""
Analyse de sensibilité pour l'indice de Gini.
Quelles sources d'erreur dominent : données, interpolation, quadrature ?
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gini.pipeline import GiniPipeline, InterpolationMethod, QuadratureMethod
from gini.uncertainty import sensitivity_analysis

def run_sensitivity():
    print("=== Analyse de Sensibilité Globale ===\n")

    # Données France
    x_fra = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    y_fra = np.array([0.000, 0.029, 0.071, 0.124, 0.190, 0.271, 0.369, 0.491, 0.646, 0.843, 1.000])

    # Pipeline de référence
    pipeline = GiniPipeline(InterpolationMethod.SPLINE_NATURAL, QuadratureMethod.ROMBERG)

    print("--- ANOVA simplifiée (sources d'erreur) ---")
    sens = sensitivity_analysis(x_fra, y_fra, pipeline, n_perturbations=100, perturbation_scale=0.01)

    print(f"Variance totale expliquée : {sens['var_total']:.6f}")
    print(f"  Interpolation : {sens['pct_interpolation']:.1f}%")
    print(f"  Quadrature    : {sens['pct_quadrature']:.1f}%")
    print(f"  Bruit données : {sens['pct_data']:.1f}%")
    print(f"  Interaction   : {sens['var_interaction']:.6f}")

    print("\n--- Analyse de sensibilité locale (dérivées partielles) ---")
    # Perturbation unilatérale
    base_gini = pipeline.fit(x_fra, y_fra).compute_gini().gini

    # Sensibilité à y_i
    sens_y = np.zeros(len(x_fra))
    for i in range(len(x_fra)):
        y_pert = y_fra.copy()
        y_pert[i] += 1e-4
        y_pert = np.clip(y_pert, 0, 1)
        y_pert[0] = 0.0
        y_pert[-1] = 1.0
        g = pipeline.fit(x_fra, y_pert).compute_gini().gini
        sens_y[i] = (g - base_gini) / 1e-4

    print("Sensibilité locale ∂Gini/∂y_i :")
    for i, (xi, si) in enumerate(zip(x_fra, sens_y)):
        print(f"  x={xi:.1f} : {si:.4f}")

    # Point le plus influent
    max_idx = np.argmax(np.abs(sens_y))
    print(f"\nPoint le plus influent : x={x_fra[max_idx]:.1f}, sensibilité={sens_y[max_idx]:.4f}")

if __name__ == "__main__":
    run_sensitivity()