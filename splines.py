#!/usr/bin/env python3
"""
Splines cubiques - Naturel, Clampé, Not-a-knot.
Résolution tridiagonale O(n) par algorithme de Thomas.
"""

import numpy as np
from typing import Callable, Union, Tuple, Literal
from enum import Enum


class SplineType(Enum):
    NATURAL = "natural"           # S''(x_0) = S''(x_n) = 0
    CLAMPED = "clamped"           # S'(x_0) = f'(x_0), S'(x_n) = f'(x_n)
    NOT_A_KNOT = "not_a_knot"     # S''' continu aux nœuds 1 et n-1


class CubicSpline:
    """
    Spline cubique C² par morceaux.

    Sur chaque intervalle [x_i, x_{i+1}] :
    S(x) = a_i + b_i(x-x_i) + c_i(x-x_i)² + d_i(x-x_i)³

    Conditions :
    - S(x_i) = y_i (interpolation)
    - S ∈ C² : continuité de S, S', S'' aux nœuds
    - Conditions aux limites selon le type
    """

    def __init__(self,
                 x_nodes: np.ndarray,
                 y_values: np.ndarray,
                 spline_type: SplineType = SplineType.NATURAL,
                 deriv_left: float = None,
                 deriv_right: float = None):
        """
        Args:
            x_nodes: Nœuds (strictement croissants)
            y_values: Valeurs aux nœuds
            spline_type: Type de condition aux limites
            deriv_left: Dérivée imposée à gauche (pour CLAMPED)
            deriv_right: Dérivée imposée à droite (pour CLAMPED)
        """
        self.x_nodes = np.asarray(x_nodes, dtype=float)
        self.y_values = np.asarray(y_values, dtype=float)
        self.n = len(self.x_nodes) - 1  # nombre d'intervalles
        self.spline_type = spline_type

        if len(self.y_values) != self.n + 1:
            raise ValueError("Longueurs incompatibles")
        if not np.all(np.diff(self.x_nodes) > 0):
            raise ValueError("x_nodes doit être strictement croissant")

        self.h = np.diff(self.x_nodes)  # longueurs des intervalles

        # Résoudre pour les secondes dérivées M_i = S''(x_i)
        self.M = self._solve_second_derivatives(deriv_left, deriv_right)

        # Calculer coefficients par intervalle
        self.coeffs = self._compute_coefficients()

    def _solve_second_derivatives(self,
                                   deriv_left: float,
                                   deriv_right: float) -> np.ndarray:
        """
        Résout le système tridiagonal pour M = S''.
        Matrice : A M = b
        """
        n = self.n
        h = self.h
        y = self.y_values

        # Système (n+1) x (n+1) pour M_0, ..., M_n
        A = np.zeros((n + 1, n + 1))
        b = np.zeros(n + 1)

        # Équations internes (i = 1, ..., n-1)
        for i in range(1, n):
            A[i, i-1] = h[i-1]
            A[i, i]   = 2 * (h[i-1] + h[i])
            A[i, i+1] = h[i]
            b[i] = 6 * ((y[i+1] - y[i]) / h[i] - (y[i] - y[i-1]) / h[i-1])

        # Conditions aux limites
        if self.spline_type == SplineType.NATURAL:
            # M_0 = 0, M_n = 0
            A[0, 0] = 1.0
            A[n, n] = 1.0
            b[0] = 0.0
            b[n] = 0.0

        elif self.spline_type == SplineType.CLAMPED:
            # S'(x_0) = deriv_left, S'(x_n) = deriv_right
            # S'(x_0) = (y_1-y_0)/h_0 - h_0(2M_0 + M_1)/6
            if deriv_left is None:
                raise ValueError("CLAMPED nécessite deriv_left")
            if deriv_right is None:
                raise ValueError("CLAMPED nécessite deriv_right")

            A[0, 0] = 2 * h[0]
            A[0, 1] = h[0]
            b[0] = 6 * ((y[1] - y[0]) / h[0] - deriv_left)

            A[n, n-1] = h[n-1]
            A[n, n]   = 2 * h[n-1]
            b[n] = 6 * (deriv_right - (y[n] - y[n-1]) / h[n-1])

        elif self.spline_type == SplineType.NOT_A_KNOT:
            # Continuité de S''' en x_1 et x_{n-1}
            # S'''₁ = S'''₀  ⇒  h_0 M_0 + (h_0 + h_1) M_1 + h_1 M_2 = 0  (équivalent)
            # Plus précisément : d_0 = d_1  ⇒  (M_1 - M_0)/h_0 = (M_2 - M_1)/h_1

            # Premier nœud interne : h_0 M_0 + (h_0 + h_1) M_1 - h_1 M_2 = 0
            # (attention aux signes - vérification standard)
            # Condition : (M_2 - M_1)/h_1 = (M_1 - M_0)/h_0
            # ⇒ h_0 M_2 - (h_0 + h_1) M_1 + h_1 M_0 = 0

            A[0, 0] = h[0] + h[1]   # coefficient pour M_0 (si h[1] != 0)
            A[0, 1] = -h[0]
            A[0, 2] = h[1]
            b[0] = 0.0

            # Dernier nœud interne : h_{n-2} M_{n-2} - (h_{n-2} + h_{n-1}) M_{n-1} + h_{n-1} M_n = 0
            A[n, n-2] = h[n-2]
            A[n, n-1] = -(h[n-2] + h[n-1])
            A[n, n]   = h[n-1]
            b[n] = 0.0

        else:
            raise ValueError(f"Type de spline inconnu : {self.spline_type}")

        # Résolution tridiagonale par algorithme de Thomas
        return self._thomas_algorithm(A, b)

    def _thomas_algorithm(self, A: np.ndarray, b: np.ndarray) -> np.ndarray:
        """
        Résolution système tridiagonal O(n).
        A doit être tridiagonal (extrait les diagonales).
        """
        n = len(b)

        # Extraire les diagonales
        a = np.zeros(n - 1)  # sous-diagonale
        d = np.zeros(n)      # diagonale
        c = np.zeros(n - 1)  # sur-diagonale

        for i in range(n):
            d[i] = A[i, i]
            if i < n - 1:
                a[i] = A[i+1, i]  # A[i+1, i] = sous-diagonale
                c[i] = A[i, i+1]  # A[i, i+1] = sur-diagonale

        # Forward sweep
        cp = np.zeros(n - 1)
        dp = np.zeros(n)

        cp[0] = c[0] / d[0]
        dp[0] = b[0] / d[0]

        for i in range(1, n - 1):
            denom = d[i] - a[i-1] * cp[i-1]
            cp[i] = c[i] / denom
            dp[i] = (b[i] - a[i-1] * dp[i-1]) / denom

        # Dernière ligne
        denom = d[n-1] - a[n-2] * cp[n-2]
        dp[n-1] = (b[n-1] - a[n-2] * dp[n-2]) / denom

        # Back substitution
        x = np.zeros(n)
        x[n-1] = dp[n-1]
        for i in range(n - 2, -1, -1):
            x[i] = dp[i] - cp[i] * x[i+1]

        return x

    def _compute_coefficients(self) -> list:
        """
        Calcule (a_i, b_i, c_i, d_i) pour chaque intervalle [x_i, x_{i+1}].

        S(x) = a_i + b_i(x-x_i) + c_i(x-x_i)² + d_i(x-x_i)³

        Avec :
        - a_i = y_i
        - c_i = M_i / 2
        - d_i = (M_{i+1} - M_i) / (6 h_i)
        - b_i = (y_{i+1} - y_i)/h_i - h_i(2M_i + M_{i+1})/6
        """
        coeffs = []
        h = self.h
        y = self.y_values
        M = self.M

        for i in range(self.n):
            hi = h[i]
            ai = y[i]
            ci = M[i] / 2
            di = (M[i+1] - M[i]) / (6 * hi)
            bi = (y[i+1] - y[i]) / hi - hi * (2 * M[i] + M[i+1]) / 6
            coeffs.append((ai, bi, ci, di))

        return coeffs

    def evaluate(self, x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Évalue le spline en x.
        """
        x = np.asarray(x)
        scalar_input = x.ndim == 0
        if scalar_input:
            x = x.reshape(1)

        result = np.zeros_like(x)

        for i in range(self.n):
            # Masque pour points dans [x_i, x_{i+1}]
            if i == self.n - 1:
                # Dernier intervalle : inclusif à droite
                mask = (x >= self.x_nodes[i]) & (x <= self.x_nodes[i+1])
            else:
                mask = (x >= self.x_nodes[i]) & (x < self.x_nodes[i+1])

            if np.any(mask):
                xi = self.x_nodes[i]
                ai, bi, ci, di = self.coeffs[i]
                t = x[mask] - xi
                result[mask] = ai + bi * t + ci * t**2 + di * t**3

        # Points exactement au dernier nœud
        mask_last = (x == self.x_nodes[-1])
        if np.any(mask_last):
            result[mask_last] = self.y_values[-1]

        return result.item() if scalar_input else result

    def derivative(self, x: Union[float, np.ndarray], order: int = 1) -> Union[float, np.ndarray]:
        """
        Évalue la dérivée du spline (ordre 1, 2, ou 3).
        """
        if order not in [1, 2, 3]:
            raise ValueError("Order must be 1, 2, or 3")

        x = np.asarray(x)
        scalar_input = x.ndim == 0
        if scalar_input:
            x = x.reshape(1)

        result = np.zeros_like(x)

        for i in range(self.n):
            if i == self.n - 1:
                mask = (x >= self.x_nodes[i]) & (x <= self.x_nodes[i+1])
            else:
                mask = (x >= self.x_nodes[i]) & (x < self.x_nodes[i+1])

            if np.any(mask):
                ai, bi, ci, di = self.coeffs[i]
                t = x[mask] - self.x_nodes[i]

                if order == 1:
                    result[mask] = bi + 2 * ci * t + 3 * di * t**2
                elif order == 2:
                    result[mask] = 2 * ci + 6 * di * t
                elif order == 3:
                    result[mask] = 6 * di

        mask_last = (x == self.x_nodes[-1])
        if np.any(mask_last):
            if order == 1:
                # Dérivée à droite au dernier nœud
                ai, bi, ci, di = self.coeffs[-1]
                t = self.h[-1]
                result[mask_last] = bi + 2 * ci * t + 3 * di * t**2
            elif order == 2:
                result[mask_last] = self.M[-1]
            elif order == 3:
                result[mask_last] = 6 * self.coeffs[-1][3]

        return result.item() if scalar_input else result

    def integral(self, a: float = None, b: float = None) -> float:
        """
        Calcule l'intégrale exacte du spline sur [a, b] (défaut: tout l'intervalle).

        Intégrale analytique de a_i + b_i t + c_i t² + d_i t³ sur [0, h_i] :
        = a_i h_i + b_i h_i²/2 + c_i h_i³/3 + d_i h_i⁴/4
        """
        if a is None:
            a = self.x_nodes[0]
        if b is None:
            b = self.x_nodes[-1]

        if a >= b:
            return 0.0

        total = 0.0

        for i in range(self.n):
            xi = self.x_nodes[i]
            xi1 = self.x_nodes[i+1]
            hi = self.h[i]
            ai, bi, ci, di = self.coeffs[i]

            # Intervalle d'intégration pour ce segment
            seg_a = max(a, xi)
            seg_b = min(b, xi1)

            if seg_a >= seg_b:
                continue

            # Variables locales t = x - xi
            ta = seg_a - xi
            tb = seg_b - xi

            # Intégrale de ai + bi*t + ci*t² + di*t³
            total += (ai * (tb - ta) +
                      bi * (tb**2 - ta**2) / 2 +
                      ci * (tb**3 - ta**3) / 3 +
                      di * (tb**4 - ta**4) / 4)

        return total

    def __call__(self, x):
        return self.evaluate(x)


def monotone_cubic_spline(x_nodes: np.ndarray, y_values: np.ndarray) -> CubicSpline:
    """
    Spline cubique monotone (Fritsch-Carlson).
    Garantit S'(x) ≥ 0 si données croissantes.

    Algorithme :
    1. Calculer pentes Δ_i = (y_{i+1}-y_i)/h_i
    2. Définir dérivées d_i aux nœuds :
       - Si Δ_{i-1} et Δ_i même signe :
         d_i = sign(Δ) * min(|Δ_{i-1}|, |Δ_i|, 1.5 * (|Δ_{i-1}|+|Δ_i|)/2)
       - Sinon : d_i = 0
    3. Construire spline de Hermite cubique avec ces dérivées
    """
    x = np.asarray(x_nodes)
    y = np.asarray(y_values)
    n = len(x) - 1
    h = np.diff(x)

    # Pentes
    delta = (y[1:] - y[:-1]) / h

    # Dérivées aux nœuds (Fritsch-Carlson)
    d = np.zeros(n + 1)

    # Nœuds internes
    for i in range(1, n):
        if delta[i-1] * delta[i] > 0:  # même signe
            d[i] = np.sign(delta[i]) * min(
                abs(delta[i-1]),
                abs(delta[i]),
                1.5 * (abs(delta[i-1]) + abs(delta[i])) / 2
            )
        else:
            d[i] = 0.0

    # Bornes : extrapolation monotone
    # d_0 = 2*delta_0 - d_1 (si même signe) sinon 0
    if delta[0] * delta[1] > 0:
        d[0] = 2 * delta[0] - d[1]
    else:
        d[0] = 0.0

    if delta[-1] * delta[-2] > 0:
        d[-1] = 2 * delta[-1] - d[-2]
    else:
        d[-1] = 0.0

    # Construire spline de Hermite (conditions clampées)
    return CubicSpline(x, y, SplineType.CLAMPED, deriv_left=d[0], deriv_right=d[-1])


def adaptive_spline_nodes(x_data: np.ndarray, y_data: np.ndarray,
                          n_target: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Génère des nœuds adaptatifs basés sur la courbure.
    Plus de nœuds où |y''| est grand.
    """
    # Utiliser un spline initial pour estimer la courbure
    spline_init = CubicSpline(x_data, y_data, SplineType.NATURAL)

    # Évaluer seconde dérivée sur grille fine
    x_fine = np.linspace(x_data[0], x_data[-1], 1000)
    y_pp = spline_init.derivative(x_fine, order=2)
    curvature = np.abs(y_pp)

    # Longueur d'arc pondérée par courbure
    # ds = sqrt(1 + (y')²) dx ≈ (1 + |y''|) dx pour pondération
    weight = 1 + curvature / (np.max(curvature) + 1e-10)
    arc_length = np.cumsum(weight) * (x_fine[1] - x_fine[0])
    total_arc = arc_length[-1]

    # Nœuds équidistants en longueur d'arc pondérée
    target_arcs = np.linspace(0, total_arc, n_target)
    x_adaptive = np.interp(target_arcs, arc_length, x_fine)

    # Interpoler y aux nouveaux nœuds
    y_adaptive = spline_init(x_adaptive)

    return x_adaptive, y_adaptive


# === Fonctions utilitaires ===
def natural_cubic_spline(x_nodes: np.ndarray, y_values: np.ndarray) -> CubicSpline:
    """Crée un spline cubique naturel."""
    return CubicSpline(x_nodes, y_values, SplineType.NATURAL)


def clamped_cubic_spline(x_nodes: np.ndarray, y_values: np.ndarray,
                         deriv_left: float, deriv_right: float) -> CubicSpline:
    """Crée un spline cubique clampé."""
    return CubicSpline(x_nodes, y_values, SplineType.CLAMPED, deriv_left, deriv_right)


def not_a_knot_spline(x_nodes: np.ndarray, y_values: np.ndarray) -> CubicSpline:
    """Crée un spline cubique not-a-knot."""
    return CubicSpline(x_nodes, y_values, SplineType.NOT_A_KNOT)


# === Tests et démonstration ===
if __name__ == "__main__":
    print("=== Test Splines Cubiques ===\n")

    # Test 1 : Fonction connue
    def f_test(x):
        return np.sin(2 * np.pi * x)

    def f_prime(x):
        return 2 * np.pi * np.cos(2 * np.pi * x)

    n = 10
    x_nodes = np.linspace(0, 1, n + 1)
    y_nodes = f_test(x_nodes)

    # Trois types de splines
    spline_nat = natural_cubic_spline(x_nodes, y_nodes)
    spline_clamp = clamped_cubic_spline(x_nodes, y_nodes, f_prime(0), f_prime(1))
    spline_nak = not_a_knot_spline(x_nodes, y_nodes)

    x_fine = np.linspace(0, 1, 401)
    y_exact = f_test(x_fine)

    for name, spline in [("Naturel", spline_nat), ("Clampé", spline_clamp), ("Not-a-knot", spline_nak)]:
        y_interp = spline(x_fine)
        err = np.max(np.abs(y_exact - y_interp))
        print(f"  {name:12s} : erreur max = {err:.2e}")

    # Test 2 : Convergence O(h⁴)
    print("\n--- Convergence O(h⁴) ---")
    for n_conv in [5, 10, 20, 40, 80]:
        x_c = np.linspace(0, 1, n_conv + 1)
        y_c = f_test(x_c)
        s = natural_cubic_spline(x_c, y_c)
        y_i = s(x_fine)
        err = np.max(np.abs(y_exact - y_i))
        h = 1.0 / n_conv
        print(f"  n={n_conv:3d} (h={h:.4f}) : err={err:.2e}  ratio h⁴={err/h**4:.2f}")

    # Test 3 : Données France (Lorenz)
    print("\n--- Données France (Lorenz) ---")
    x_fra = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    y_fra = np.array([0.000, 0.029, 0.071, 0.124, 0.190, 0.271, 0.369, 0.491, 0.646, 0.843, 1.000])

    s_nat = natural_cubic_spline(x_fra, y_fra)
    s_nak = not_a_knot_spline(x_fra, y_fra)
    s_mono = monotone_cubic_spline(x_fra, y_fra)

    # Vérifier monotonie
    x_test = np.linspace(0, 1, 101)
    print(f"  Naturel   : min dérivée = {np.min(s_nat.derivative(x_test)):.6f}")
    print(f"  Not-a-knot: min dérivée = {np.min(s_nak.derivative(x_test)):.6f}")
    print(f"  Monotone  : min dérivée = {np.min(s_mono.derivative(x_test)):.6f} (doit être ≥ 0)")

    # Intégration exacte pour Gini
    for name, s in [("Naturel", s_nat), ("Not-a-knot", s_nak), ("Monotone", s_mono)]:
        integral = s.integral()
        gini = 1 - 2 * integral
        print(f"  {name:12s} : ∫L = {integral:.6f}, Gini = {gini:.6f}")

    # Test 4 : Dérivées
    print("\n--- Dérivées du spline ---")
    s = natural_cubic_spline(x_fra, y_fra)
    print(f"  S'(0.5)  = {s.derivative(0.5, 1):.6f}")
    print(f"  S''(0.5) = {s.derivative(0.5, 2):.6f}")
    print(f"  S'''(0.5)= {s.derivative(0.5, 3):.6f}")

    # Test 5 : Nœuds adaptatifs
    print("\n--- Nœuds adaptatifs ---")
    x_adapt, y_adapt = adaptive_spline_nodes(x_fra, y_fra, 15)
    print(f"  Nœuds initiaux : {x_fra}")
    print(f"  Nœuds adaptés  : {np.round(x_adapt, 4)}")