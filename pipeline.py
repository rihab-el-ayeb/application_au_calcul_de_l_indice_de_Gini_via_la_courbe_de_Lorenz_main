#!/usr/bin/env python3
"""
Pipeline complet pour le calcul de l'indice de Gini.
Intègre interpolation, intégration numérique et analyse d'erreur.
"""

import numpy as np
from typing import Callable, Dict, List, Tuple, Optional, Union, Literal
from dataclasses import dataclass
from enum import Enum
import warnings

# Imports locaux
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from interpolation.lagrange import LagrangeInterpolator
from interpolation.newton import NewtonInterpolator
from interpolation.splines import (CubicSpline, SplineType, natural_cubic_spline,
                                    clamped_cubic_spline, not_a_knot_spline,
                                    monotone_cubic_spline)
from interpolation.chebyshev import chebyshev_nodes_first_kind, chebyshev_interpolant
from integration.newton_cotes import (NewtonCotesMethod, newton_cotes_composite,
                                       adaptive_newton_cotes)
from integration.gauss_legendre import (gauss_legendre_quadrature,
                                         composite_gauss_legendre,
                                         adaptive_gauss_legendre)
from integration.romberg import (romberg_integrate, romberg_tableau)


class InterpolationMethod(Enum):
    LAGRANGE = "lagrange"
    NEWTON = "newton"
    SPLINE_NATURAL = "spline_natural"
    SPLINE_CLAMPED = "spline_clamped"
    SPLINE_NOT_A_KNOT = "spline_not_a_knot"
    SPLINE_MONOTONE = "spline_monotone"
    CHEBYSHEV = "chebyshev"


class QuadratureMethod(Enum):
    TRAPEZOIDAL = "trapezoidal"
    SIMPSON = "simpson"
    SIMPSON_3_8 = "simpson_3_8"
    BOOLE = "boole"
    GAUSS_LEGENDRE_3 = "gauss_legendre_3"
    GAUSS_LEGENDRE_4 = "gauss_legendre_4"
    GAUSS_LEGENDRE_5 = "gauss_legendre_5"
    ROMBERG = "romberg"
    ADAPTIVE_GAUSS = "adaptive_gauss"


@dataclass
class GiniResult:
    """Résultat du calcul de Gini avec métadonnées."""
    gini: float
    integral_L: float
    interpolation_method: str
    quadrature_method: str
    error_estimate: float
    n_interp_nodes: int
    n_quad_evals: int
    gini_official: Optional[float] = None
    relative_error: Optional[float] = None

    def __str__(self):
        s = (f"Gini = {self.gini:.6f}  (∫L = {self.integral_L:.6f})\n"
             f"  Interpolation: {self.interpolation_method}\n"
             f"  Quadrature:    {self.quadrature_method}\n"
             f"  Nœuds interp:  {self.n_interp_nodes}\n"
             f"  Évals quad:    {self.n_quad_evals}\n"
             f"  Erreur estimée: {self.error_estimate:.2e}")
        if self.gini_official is not None:
            s += f"\n  Gini officiel:  {self.gini_official:.3f}"
            s += f"\n  Erreur relative: {self.relative_error:.2%}"
        return s


class GiniPipeline:
    """
    Pipeline complet pour calculer l'indice de Gini à partir de données discrètes.

    Pipeline:
    1. Données brutes (x_i, y_i) - points de la courbe de Lorenz
    2. Interpolation → fonction continue L(x)
    3. Intégration numérique → ∫₀¹ L(x) dx
    4. Gini = 1 - 2 ∫₀¹ L(x) dx
    """

    def __init__(self,
                 interpolation: InterpolationMethod = InterpolationMethod.SPLINE_NATURAL,
                 quadrature: QuadratureMethod = QuadratureMethod.ROMBERG,
                 quad_tol: float = 1e-12,
                 quad_max_level: int = 12):
        """
        Args:
            interpolation: Méthode d'interpolation
            quadrature: Méthode d'intégration
            quad_tol: Tolérance pour méthodes adaptatives
            quad_max_level: Niveau max pour Romberg
        """
        self.interpolation_method = interpolation
        self.quadrature_method = quadrature
        self.quad_tol = quad_tol
        self.quad_max_level = quad_max_level

        # État interne
        self._interpolator = None
        self._x_data = None
        self._y_data = None

    def fit(self, x_data: np.ndarray, y_data: np.ndarray) -> 'GiniPipeline':
        """
        Construit l'interpolateur à partir des données discrètes.

        Args:
            x_data: Abscisses (parts cumulées de population) - doit commencer à 0, finir à 1
            y_data: Ordonnées (parts cumulées de revenu) - doit commencer à 0, finir à 1

        Returns:
            self (pour chaînage)
        """
        x_data = np.asarray(x_data, dtype=float)
        y_data = np.asarray(y_data, dtype=float)

        if len(x_data) != len(y_data):
            raise ValueError("x_data et y_data doivent avoir la même longueur")
        if x_data[0] != 0 or x_data[-1] != 1:
            raise ValueError("x_data doit commencer à 0 et finir à 1")
        if y_data[0] != 0 or y_data[-1] != 1:
            raise ValueError("y_data doit commencer à 0 et finir à 1")
        if not np.all(np.diff(x_data) > 0):
            raise ValueError("x_data doit être strictement croissant")
        if not np.all(np.diff(y_data) >= -1e-10):
            warnings.warn("y_data non monotone - la courbe de Lorenz doit être croissante")

        self._x_data = x_data
        self._y_data = y_data

        # Construire l'interpolateur
        self._interpolator = self._build_interpolator(x_data, y_data)

        return self

    def _build_interpolator(self, x: np.ndarray, y: np.ndarray) -> Callable:
        """Construit l'interpolateur selon la méthode choisie."""
        method = self.interpolation_method

        if method == InterpolationMethod.LAGRANGE:
            return LagrangeInterpolator(x, y)

        elif method == InterpolationMethod.NEWTON:
            return NewtonInterpolator(x, y)

        elif method == InterpolationMethod.SPLINE_NATURAL:
            return natural_cubic_spline(x, y)

        elif method == InterpolationMethod.SPLINE_CLAMPED:
            # Estimer dérivées aux bornes par différences finies
            h0 = x[1] - x[0]
            hn = x[-1] - x[-2]
            deriv_left = (y[1] - y[0]) / h0
            deriv_right = (y[-1] - y[-2]) / hn
            return clamped_cubic_spline(x, y, deriv_left, deriv_right)

        elif method == InterpolationMethod.SPLINE_NOT_A_KNOT:
            return not_a_knot_spline(x, y)

        elif method == InterpolationMethod.SPLINE_MONOTONE:
            return monotone_cubic_spline(x, y)

        elif method == InterpolationMethod.CHEBYSHEV:
            # Interpoler les données sur nœuds Chebyshev via spline
            n_cheb = len(x) - 1
            x_cheb = chebyshev_nodes_first_kind(n_cheb, 0, 1)
            # Utiliser un spline pour évaluer aux nœuds Chebyshev
            temp_spline = natural_cubic_spline(x, y)
            y_cheb = temp_spline(x_cheb)
            return LagrangeInterpolator(x_cheb, y_cheb)

        else:
            raise ValueError(f"Méthode d'interpolation inconnue : {method}")

    def compute_gini(self, gini_official: float = None) -> GiniResult:
        """
        Calcule l'indice de Gini.

        Returns:
            GiniResult avec toutes les métadonnées
        """
        if self._interpolator is None:
            raise RuntimeError("Appelez fit() d'abord")

        # Intégration
        integral_L, error_est, n_evals = self._integrate()

        # Gini = 1 - 2 ∫ L(x) dx
        gini = 1 - 2 * integral_L

        # Calculer métadonnées
        result = GiniResult(
            gini=gini,
            integral_L=integral_L,
            interpolation_method=self.interpolation_method.value,
            quadrature_method=self.quadrature_method.value,
            error_estimate=error_est,
            n_interp_nodes=len(self._x_data),
            n_quad_evals=n_evals,
            gini_official=gini_official
        )

        if gini_official is not None:
            result.relative_error = abs(gini - gini_official) / gini_official

        return result

    def _integrate(self) -> Tuple[float, float, int]:
        """Effectue l'intégration numérique selon la méthode choisie."""
        f = self._interpolator
        method = self.quadrature_method

        if method == QuadratureMethod.TRAPEZOIDAL:
            from integration.newton_cotes import adaptive_newton_cotes, NewtonCotesMethod
            I, n, err = adaptive_newton_cotes(f, 0, 1, NewtonCotesMethod.TRAPEZOIDAL,
                                               tol=self.quad_tol)
            return I, err, n + 1

        elif method == QuadratureMethod.SIMPSON:
            from integration.newton_cotes import adaptive_newton_cotes, NewtonCotesMethod
            I, n, err = adaptive_newton_cotes(f, 0, 1, NewtonCotesMethod.SIMPSON,
                                               tol=self.quad_tol)
            return I, err, n + 1

        elif method == QuadratureMethod.SIMPSON_3_8:
            from integration.newton_cotes import adaptive_newton_cotes, NewtonCotesMethod
            I, n, err = adaptive_newton_cotes(f, 0, 1, NewtonCotesMethod.SIMPSON_3_8,
                                               tol=self.quad_tol)
            return I, err, n + 1

        elif method == QuadratureMethod.BOOLE:
            from integration.newton_cotes import adaptive_newton_cotes, NewtonCotesMethod
            I, n, err = adaptive_newton_cotes(f, 0, 1, NewtonCotesMethod.BOOLE,
                                               tol=self.quad_tol)
            return I, err, n + 1

        elif method == QuadratureMethod.GAUSS_LEGENDRE_3:
            I = gauss_legendre_quadrature(f, 0, 1, 3)
            # Estimation d'erreur par comparaison n=3 vs n=4
            I4 = gauss_legendre_quadrature(f, 0, 1, 4)
            return I, abs(I4 - I), 3

        elif method == QuadratureMethod.GAUSS_LEGENDRE_4:
            I = gauss_legendre_quadrature(f, 0, 1, 4)
            I5 = gauss_legendre_quadrature(f, 0, 1, 5)
            return I, abs(I5 - I), 4

        elif method == QuadratureMethod.GAUSS_LEGENDRE_5:
            I = gauss_legendre_quadrature(f, 0, 1, 5)
            I6 = gauss_legendre_quadrature(f, 0, 1, 6)
            return I, abs(I6 - I), 5

        elif method == QuadratureMethod.ROMBERG:
            I, R, level, err = romberg_integrate(f, 0, 1,
                                                  tol=self.quad_tol,
                                                  max_level=self.quad_max_level)
            n_evals = 2**level + 1
            return I, err, n_evals

        elif method == QuadratureMethod.ADAPTIVE_GAUSS:
            I, subs, err = adaptive_gauss_legendre(f, 0, 1, n=5, tol=self.quad_tol)
            return I, err, subs * 5

        else:
            raise ValueError(f"Méthode de quadrature inconnue : {method}")

    def __call__(self, x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Évalue l'interpolateur L(x)."""
        if self._interpolator is None:
            raise RuntimeError("Appelez fit() d'abord")
        return self._interpolator(x)


def compare_all_methods(x_data: np.ndarray,
                         y_data: np.ndarray,
                         gini_official: float = None) -> List[GiniResult]:
    """
    Teste toutes les combinaisons interpolation × quadrature.

    Returns:
        Liste de GiniResult triée par erreur relative
    """
    results = []

    interp_methods = list(InterpolationMethod)
    quad_methods = list(QuadratureMethod)

    for interp in interp_methods:
        for quad in quad_methods:
            try:
                pipeline = GiniPipeline(interpolation=interp, quadrature=quad)
                pipeline.fit(x_data, y_data)
                result = pipeline.compute_gini(gini_official)
                results.append(result)
            except Exception as e:
                print(f"  ⚠️ {interp.value} × {quad.value} : {e}")

    # Trier par erreur relative si dispo, sinon par erreur estimée
    if gini_official is not None:
        results.sort(key=lambda r: r.relative_error if r.relative_error else 1)
    else:
        results.sort(key=lambda r: r.error_estimate)

    return results


def print_comparison_table(results: List[GiniResult], top_n: int = 15) -> None:
    """Affiche un tableau comparatif formaté."""
    print(f"\n{'Rang':>4}  {'Interpolation':<20}  {'Quadrature':<18}  {'Gini':>8}  {'Err. rel.':>10}  {'Err. est.':>10}  {'Nœuds':>5}  {'Évals':>5}")
    print("-" * 110)

    for i, r in enumerate(results[:top_n]):
        err_rel = f"{r.relative_error:.2%}" if r.relative_error else "N/A"
        print(f"{i+1:>4}  {r.interpolation_method:<20}  {r.quadrature_method:<18}  "
              f"{r.gini:.6f}  {err_rel:>10}  {r.error_estimate:.2e}  {r.n_interp_nodes:>5}  {r.n_quad_evals:>5}")


# === Démonstration ===
if __name__ == "__main__":
    print("=== Test Pipeline Gini ===\n")

    # Données France (Lorenz)
    x_fra = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    y_fra = np.array([0.000, 0.029, 0.071, 0.124, 0.190, 0.271, 0.369, 0.491, 0.646, 0.843, 1.000])
    gini_official = 0.293

    print("Données France :")
    for xi, yi in zip(x_fra, y_fra):
        print(f"  x={xi:.1f} → y={yi:.3f}")

    # Test pipeline simple
    print("\n--- Pipeline simple (Spline naturel + Romberg) ---")
    pipeline = GiniPipeline(InterpolationMethod.SPLINE_NATURAL, QuadratureMethod.ROMBERG)
    pipeline.fit(x_fra, y_fra)
    result = pipeline.compute_gini(gini_official)
    print(result)

    # Test toutes combinaisons
    print("\n--- Comparaison toutes méthodes ---")
    results = compare_all_methods(x_fra, y_fra, gini_official)
    print_comparison_table(results, top_n=20)

    # Test autres pays
    print("\n--- Test multi-pays ---")
    countries = {
        'FRA': (x_fra, y_fra, 0.293),
        'USA': (np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
                np.array([0.000, 0.031, 0.087, 0.187, 0.368, 1.000]), 0.398),
        'BRA': (np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),
                np.array([0.000, 0.008, 0.025, 0.050, 0.087, 0.141, 0.218, 0.325, 0.475, 0.690, 1.000]), 0.529),
        'SWE': (np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),
                np.array([0.000, 0.036, 0.086, 0.147, 0.221, 0.309, 0.411, 0.530, 0.671, 0.840, 1.000]), 0.288),
        'ZAF': (np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
                np.array([0.000, 0.015, 0.045, 0.105, 0.235, 1.000]), 0.630),
    }

    best_pipeline = GiniPipeline(InterpolationMethod.SPLINE_NATURAL, QuadratureMethod.ROMBERG)

    for code, (x, y, gini_wb) in countries.items():
        best_pipeline.fit(x, y)
        res = best_pipeline.compute_gini(gini_wb)
        print(f"  {code:3s} : Gini={res.gini:.6f}  Officiel={gini_wb:.3f}  Err={res.relative_error:.2%}")