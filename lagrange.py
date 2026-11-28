#!/usr/bin/env python3
"""
Interpolation de Lagrange - Forme standard et forme barycentrique.
"""

import numpy as np
from typing import Callable, Union


class LagrangeInterpolator:
    """
    Interpolation de Lagrange avec évaluation efficace (forme barycentrique).

    Pour n+1 points (x_i, y_i), le polynôme est :
    P(x) = Σ y_i * ℓ_i(x) où ℓ_i(x) = Π_{j≠i} (x - x_j) / (x_i - x_j)

    Forme barycentrique (stable, O(n) évaluation) :
    P(x) = [Σ w_i * y_i / (x - x_i)] / [Σ w_i / (x - x_i)]
    où w_i = 1 / Π_{j≠i} (x_i - x_j)
    """

    def __init__(self, x_nodes: np.ndarray, y_values: np.ndarray):
        """
        Initialise l'interpolateur.

        Args:
            x_nodes: Nœuds d'interpolation (doivent être distincts)
            y_values: Valeurs aux nœuds
        """
        self.x_nodes = np.asarray(x_nodes, dtype=float)
        self.y_values = np.asarray(y_values, dtype=float)
        self.n = len(self.x_nodes)

        if len(self.y_values) != self.n:
            raise ValueError("x_nodes et y_values doivent avoir la même longueur")

        # Vérifier unicité des nœuds
        if len(np.unique(self.x_nodes)) != self.n:
            raise ValueError("Les nœuds d'interpolation doivent être distincts")

        # Calculer les poids barycentriques
        self.weights = self._compute_barycentric_weights()

    def _compute_barycentric_weights(self) -> np.ndarray:
        """Calcule les poids barycentriques w_i = 1/Π_{j≠i}(x_i - x_j)."""
        w = np.ones(self.n)
        for i in range(self.n):
            for j in range(self.n):
                if i != j:
                    w[i] *= (self.x_nodes[i] - self.x_nodes[j])
        return 1.0 / w

    def evaluate(self, x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Évalue le polynôme d'interpolation en x (forme barycentrique).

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
            # Vérifier si xk coïncide avec un nœud
            diff = xk - self.x_nodes
            exact_match = np.where(np.abs(diff) < 1e-14)[0]

            if len(exact_match) > 0:
                # Évaluation exacte en un nœud
                result[k] = self.y_values[exact_match[0]]
            else:
                # Forme barycentrique
                weights_div = self.weights / diff
                numerator = np.sum(weights_div * self.y_values)
                denominator = np.sum(weights_div)
                result[k] = numerator / denominator

        return result.item() if scalar_input else result

    def __call__(self, x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Appel direct : interpolator(x)."""
        return self.evaluate(x)

    def polynomial_coefficients(self) -> np.ndarray:
        """
        Calcule les coefficients du polynôme dans la base canonique (1, x, x², ...).
        Attention : numériquement instable pour n grand.
        """
        # Construction via matrice de Vandermonde
        V = np.vander(self.x_nodes, N=self.n, increasing=True)
        coeffs = np.linalg.solve(V, self.y_values)
        return coeffs[::-1]  # Ordre décroissant pour np.polyval


def lagrange_interpolate(x_nodes: np.ndarray, y_values: np.ndarray,
                         x_eval: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """
    Fonction utilitaire pour interpolation de Lagrange ponctuelle.

    Args:
        x_nodes: Nœuds d'interpolation
        y_values: Valeurs aux nœuds
        x_eval: Point(s) d'évaluation

    Returns:
        Valeur(s) interpolée(s)
    """
    interpolator = LagrangeInterpolator(x_nodes, y_values)
    return interpolator.evaluate(x_eval)


def lagrange_basis(x_nodes: np.ndarray, i: int,
                   x_eval: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """
    Évalue le i-ème polynôme de base de Lagrange ℓ_i(x).

    Args:
        x_nodes: Nœuds d'interpolation
        i: Indice du polynôme de base
        x_eval: Point(s) d'évaluation

    Returns:
        Valeur(s) de ℓ_i(x)
    """
    x_nodes = np.asarray(x_nodes)
    n = len(x_nodes)
    x_eval = np.asarray(x_eval)

    result = np.ones_like(x_eval, dtype=float)
    xi = x_nodes[i]

    for j in range(n):
        if j != i:
            result *= (x_eval - x_nodes[j]) / (xi - x_nodes[j])

    return result


def chebyshev_nodes(n: int, a: float = 0.0, b: float = 1.0) -> np.ndarray:
    """
    Génère n+1 nœuds de Chebyshev du 1er type sur [a, b].

    x_k = (a+b)/2 + (b-a)/2 * cos((2k+1)π/(2n+2)), k=0,...,n

    Ces nœuds minimisent max|Π(x-x_i)| et évitent le phénomène de Runge.
    """
    k = np.arange(n + 1)
    nodes = np.cos((2 * k + 1) * np.pi / (2 * n + 2))
    # Transformation [-1, 1] → [a, b]
    return (a + b) / 2 + (b - a) / 2 * nodes


def lebesgue_constant(x_nodes: np.ndarray, n_samples: int = 1000) -> float:
    """
    Estime la constante de Lebesgue Λ_n = max_x Σ|ℓ_i(x)|.

    Pour nœuds équidistants : Λ_n ~ 2^{n+1}/(e n log n)
    Pour nœuds de Chebyshev : Λ_n ~ (2/π) log n + O(1)
    """
    x_test = np.linspace(x_nodes[0], x_nodes[-1], n_samples)
    lambda_max = 0.0

    for x in x_test:
        basis_sum = 0.0
        for i in range(len(x_nodes)):
            basis_sum += abs(lagrange_basis(x_nodes, i, x))
        lambda_max = max(lambda_max, basis_sum)

    return lambda_max


# === Démonstration et tests ===
if __name__ == "__main__":
    print("=== Test Interpolation de Lagrange ===\n")

    # Test 1 : Fonction simple
    def f_test(x):
        return np.sin(2 * np.pi * x)

    # Nœuds équidistants
    n = 10
    x_eq = np.linspace(0, 1, n + 1)
    y_eq = f_test(x_eq)

    interp_eq = LagrangeInterpolator(x_eq, y_eq)

    # Nœuds de Chebyshev
    x_cheb = chebyshev_nodes(n, 0, 1)
    y_cheb = f_test(x_cheb)
    interp_cheb = LagrangeInterpolator(x_cheb, y_cheb)

    # Évaluation sur grille fine
    x_fine = np.linspace(0, 1, 201)
    y_exact = f_test(x_fine)
    y_eq_eval = interp_eq(x_fine)
    y_cheb_eval = interp_cheb(x_fine)

    err_eq = np.max(np.abs(y_exact - y_eq_eval))
    err_cheb = np.max(np.abs(y_exact - y_cheb_eval))

    print(f"n = {n} nœuds")
    print(f"  Erreur max (équidistants) : {err_eq:.2e}")
    print(f"  Erreur max (Chebyshev)    : {err_cheb:.2e}")
    print(f"  Constante Lebesgue équidist. : {lebesgue_constant(x_eq):.2f}")
    print(f"  Constante Lebesgue Chebyshev : {lebesgue_constant(x_cheb):.2f}")

    # Test 2 : Phénomène de Runge (f(x) = 1/(1+25x²) sur [-1,1])
    print("\n--- Phénomène de Runge ---")
    def runge(x):
        return 1 / (1 + 25 * x**2)

    for n_runge in [6, 10, 14]:
        x_r = np.linspace(-1, 1, n_runge + 1)
        y_r = runge(x_r)
        interp_r = LagrangeInterpolator(x_r, y_r)

        x_fine_r = np.linspace(-1, 1, 401)
        y_exact_r = runge(x_fine_r)
        y_interp_r = interp_r(x_fine_r)
        err_max = np.max(np.abs(y_exact_r - y_interp_r))
        print(f"  n={n_runge:2d} : erreur max = {err_max:.2e}")

    # Test 3 : Données France (Gini)
    print("\n--- Test données France (Lorenz) ---")
    x_fra = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    y_fra = np.array([0.000, 0.029, 0.071, 0.124, 0.190, 0.271, 0.369, 0.491, 0.646, 0.843, 1.000])

    interp_fra = LagrangeInterpolator(x_fra, y_fra)
    x_test = np.linspace(0, 1, 11)
    print("  Évaluation aux nœuds :", interp_fra(x_test))
    print("  (Doit correspondre aux y_data)")

    # Intégration pour Gini
    x_fine = np.linspace(0, 1, 1001)
    y_interp = interp_fra(x_fine)
    gini = 1 - 2 * np.trapezoid(y_interp, x_fine)
    print(f"  Gini calculé (Lagrange + trapèzes) : {gini:.6f}")
    print(f"  Gini officiel World Bank : 0.293")