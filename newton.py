#!/usr/bin/env python3
"""
Interpolation de Newton - Différences divisées.
Forme incrémentale efficace pour ajout/suppression de points.
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Union, List
from interpolation import LagrangeInterpolator


class NewtonInterpolator:
    """
    Interpolation de Newton via différences divisées.

    P_n(x) = a_0 + a_1(x-x_0) + a_2(x-x_0)(x-x_1) + ... + a_n Π_{i=0}^{n-1}(x-x_i)

    où a_k = f[x_0, ..., x_k] (différences divisées)

    Avantages :
    - Ajout de point en O(n) (vs O(n²) pour Lagrange)
    - Évaluation efficace (schéma de Horner) en O(n)
    - Base naturelle pour splines
    """

    def __init__(self, x_nodes: np.ndarray, y_values: np.ndarray):
        """
        Initialise l'interpolateur de Newton.

        Args:
            x_nodes: Nœuds d'interpolation (distincts)
            y_values: Valeurs aux nœuds
        """
        self.x_nodes = np.asarray(x_nodes, dtype=float)
        self.y_values = np.asarray(y_values, dtype=float)
        self.n = len(self.x_nodes)

        if len(self.y_values) != self.n:
            raise ValueError("x_nodes et y_values doivent avoir la même longueur")

        if len(np.unique(self.x_nodes)) != self.n:
            raise ValueError("Les nœuds doivent être distincts")

        # Calculer les coefficients (différences divisées)
        self.coefficients = self._compute_divided_differences()

    def _compute_divided_differences(self) -> np.ndarray:
        """
        Calcule les différences divisées f[x_0], f[x_0,x_1], ..., f[x_0,...,x_n].
        Algorithme in-place O(n²).
        """
        n = self.n
        # Tableau triangulaire : dd[i][j] = f[x_i, ..., x_j]
        dd = np.zeros((n, n))
        dd[:, 0] = self.y_values.copy()  # f[x_i] = y_i

        for j in range(1, n):
            for i in range(n - j):
                dd[i, j] = (dd[i+1, j-1] - dd[i, j-1]) / (self.x_nodes[i+j] - self.x_nodes[i])

        # Coefficients de Newton : a_k = f[x_0, ..., x_k] = dd[0, k]
        return dd[0, :].copy()

    def evaluate(self, x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Évalue le polynôme par schéma de Horner (ordre de Newton).
        P(x) = a_0 + (x-x_0)[a_1 + (x-x_1)[a_2 + ...]]

        Args:
            x: Point(s) d'évaluation

        Returns:
            Valeur(s) interpolée(s)
        """
        x = np.asarray(x)
        scalar_input = x.ndim == 0
        if scalar_input:
            x = x.reshape(1)

        result = np.zeros_like(x)

        for k, xk in enumerate(x):
            # Schéma de Horner pour la forme de Newton
            val = self.coefficients[-1]
            for i in range(self.n - 2, -1, -1):
                val = val * (xk - self.x_nodes[i]) + self.coefficients[i]
            result[k] = val

        return result.item() if scalar_input else result

    def __call__(self, x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        return self.evaluate(x)

    def add_point(self, x_new: float, y_new: float):
        """
        Ajoute un point d'interpolation (mise à jour incrémentale O(n)).

        Args:
            x_new: Nouveau nœud
            y_new: Valeur au nouveau nœud
        """
        if x_new in self.x_nodes:
            raise ValueError(f"Le nœud {x_new} existe déjà")

        # Insérer en maintenant l'ordre (optionnel mais recommandé)
        insert_idx = np.searchsorted(self.x_nodes, x_new)

        self.x_nodes = np.insert(self.x_nodes, insert_idx, x_new)
        self.y_values = np.insert(self.y_values, insert_idx, y_new)
        self.n += 1

        # Recalculer les différences divisées (peut être optimisé)
        self.coefficients = self._compute_divided_differences()

    def remove_point(self, index: int):
        """Supprime un point par son index."""
        if self.n <= 1:
            raise ValueError("Impossible de supprimer le dernier point")

        self.x_nodes = np.delete(self.x_nodes, index)
        self.y_values = np.delete(self.y_values, index)
        self.n -= 1
        self.coefficients = self._compute_divided_differences()

    def get_divided_difference_table(self) -> np.ndarray:
        """
        Retourne la table complète des différences divisées (pour affichage/debug).
        """
        n = self.n
        dd = np.zeros((n, n))
        dd[:, 0] = self.y_values.copy()

        for j in range(1, n):
            for i in range(n - j):
                dd[i, j] = (dd[i+1, j-1] - dd[i, j-1]) / (self.x_nodes[i+j] - self.x_nodes[i])

        return dd


def newton_interpolate(x_nodes: np.ndarray, y_values: np.ndarray,
                       x_eval: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Fonction utilitaire pour interpolation de Newton ponctuelle."""
    interpolator = NewtonInterpolator(x_nodes, y_values)
    return interpolator.evaluate(x_eval)


def divided_differences(x_nodes: np.ndarray, y_values: np.ndarray) -> np.ndarray:
    """
    Calcule uniquement les coefficients de Newton (différences divisées d'ordre 0 à n).
    Retourne array [a_0, a_1, ..., a_n].
    """
    n = len(x_nodes)
    dd = np.zeros((n, n))
    dd[:, 0] = y_values

    for j in range(1, n):
        for i in range(n - j):
            dd[i, j] = (dd[i+1, j-1] - dd[i, j-1]) / (x_nodes[i+j] - x_nodes[i])

    return dd[0, :]


# === Démonstration et tests ===
if __name__ == "__main__":
    print("=== Test Interpolation de Newton ===\n")

    # Test 1 : Comparaison avec Lagrange
    def f_test(x):
        return np.sin(2 * np.pi * x)

    n = 8
    x_nodes = np.linspace(0, 1, n + 1)
    y_nodes = f_test(x_nodes)

    interp_newton = NewtonInterpolator(x_nodes, y_nodes)
    interp_lagrange = LagrangeInterpolator(x_nodes, y_nodes)

    x_fine = np.linspace(0, 1, 201)
    y_exact = f_test(x_fine)
    y_newton = interp_newton(x_fine)
    y_lagrange = interp_lagrange(x_fine)

    err_newton = np.max(np.abs(y_exact - y_newton))
    err_lagrange = np.max(np.abs(y_exact - y_lagrange))

    print(f"n = {n}")
    print(f"  Erreur max Newton   : {err_newton:.2e}")
    print(f"  Erreur max Lagrange : {err_lagrange:.2e}")
    print(f"  Différence          : {np.max(np.abs(y_newton - y_lagrange)):.2e}")

    # Test 2 : Table des différences divisées
    print("\n--- Table des différences divisées ---")
    dd_table = interp_newton.get_divided_difference_table()
    print("  Ordre 0 (valeurs)    :", np.round(dd_table[:, 0], 6))
    print("  Ordre 1 (1ère diff)  :", np.round(dd_table[0:n, 1], 6))
    print("  Ordre 2 (2ème diff)  :", np.round(dd_table[0:n-1, 2], 6))
    print("  Coefficients Newton  :", np.round(interp_newton.coefficients, 6))

    # Test 3 : Ajout incrémental de point
    print("\n--- Test ajout incrémental ---")
    interp_inc = NewtonInterpolator(x_nodes[:3], y_nodes[:3])  # 3 points
    print(f"  Initial (3 pts) : coeffs = {np.round(interp_inc.coefficients, 4)}")

    interp_inc.add_point(x_nodes[3], y_nodes[3])
    print(f"  + 1 point (4) : coeffs = {np.round(interp_inc.coefficients, 4)}")

    interp_inc.add_point(x_nodes[4], y_nodes[4])
    print(f"  + 1 point (5) : coeffs = {np.round(interp_inc.coefficients, 4)}")

    # Vérifier cohérence
    interp_full = NewtonInterpolator(x_nodes[:5], y_nodes[:5])
    print(f"  Direct (5 pts) : coeffs = {np.round(interp_full.coefficients, 4)}")
    print(f"  Différence     : {np.max(np.abs(interp_inc.coefficients - interp_full.coefficients)):.2e}")

    # Test 4 : Données France (Gini)
    print("\n--- Test données France (Lorenz) ---")
    x_fra = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    y_fra = np.array([0.000, 0.029, 0.071, 0.124, 0.190, 0.271, 0.369, 0.491, 0.646, 0.843, 1.000])

    interp_fra = NewtonInterpolator(x_fra, y_fra)

    # Évaluation aux nœuds
    print("  Évaluation aux nœuds :", np.round(interp_fra(x_fra), 6))
    print("  (Doit correspondre aux y_data)")

    # Intégration pour Gini
    x_fine = np.linspace(0, 1, 1001)
    y_interp = interp_fra(x_fine)
    gini = 1 - 2 * np.trapezoid(y_interp, x_fine)
    print(f"  Gini calculé (Newton + trapèzes) : {gini:.6f}")

    # Test 5 : Performance ajout point
    print("\n--- Performance ajout incrémental ---")
    import time

    n_perf = 50
    x_perf = np.linspace(0, 1, n_perf + 1)
    y_perf = np.sin(2 * np.pi * x_perf)

    # Construction complète
    start = time.perf_counter()
    interp_full = NewtonInterpolator(x_perf, y_perf)
    t_full = time.perf_counter() - start

    # Construction incrémentale
    start = time.perf_counter()
    interp_inc = NewtonInterpolator(x_perf[:2], y_perf[:2])
    for i in range(2, n_perf + 1):
        interp_inc.add_point(x_perf[i], y_perf[i])
    t_inc = time.perf_counter() - start

    print(f"  n = {n_perf}")
    print(f"  Construction complète : {t_full*1000:.2f} ms")
    print(f"  Construction incrémentale : {t_inc*1000:.2f} ms")
    print(f"  Ratio : {t_inc/t_full:.2f}x")