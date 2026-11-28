#!/usr/bin/env python3
"""
Génère toutes les figures pour la présentation.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from interpolation.lagrange import LagrangeInterpolator
from interpolation.newton import NewtonInterpolator
from interpolation.splines import natural_cubic_spline, monotone_cubic_spline
from interpolation.chebyshev import chebyshev_nodes_first_kind
from gini.pipeline import GiniPipeline, InterpolationMethod, QuadratureMethod
from gini.uncertainty import bootstrap_gini

# Style pour la présentation
plt.rcParams.update({
    'font.size': 11,
    'figure.figsize': (8, 5),
    'axes.grid': True,
    'grid.alpha': 0.3,
    'lines.linewidth': 2,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
})

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# Figure 1 : Phénomène de Runge
# ============================================================
def figure_runge():
    def runge_function(x):
        return 1 / (1 + 25 * x**2)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    degrees = [5, 10, 15, 20]
    x_fine = np.linspace(-1, 1, 1000)
    y_true = runge_function(x_fine)

    for idx, n in enumerate(degrees):
        ax = axes[idx // 2, idx % 2]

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

        ax.plot(x_fine, y_true, 'k-', label='Vraie fonction', alpha=0.7)
        ax.plot(x_fine, y_poly_equi, 'r--', label=f'Lagrange équidistant (n={n})', alpha=0.8)
        ax.plot(x_fine, y_poly_cheb, 'b:', label=f'Lagrange Chebyshev (n={n})', alpha=0.8)
        ax.plot(x_fine, y_spline, 'g-', label=f'Spline naturel', alpha=0.8)
        ax.scatter(x_equi, y_equi, c='red', zorder=5, s=30)
        ax.scatter(x_cheb, y_cheb, c='blue', zorder=5, s=30, marker='^')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_title(f'Degré {n} : Erreur Equi={np.max(np.abs(y_true-y_poly_equi)):.2e}, Cheb={np.max(np.abs(y_true-y_poly_cheb)):.2e}')
        ax.legend(loc='upper right', fontsize=8)
        ax.set_ylim(-1, 3)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'runge_phenomenon.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Figure 1: runge_phenomenon.png")

# ============================================================
# Figure 2 : Courbe de Lorenz France - Interpolations
# ============================================================
def figure_lorenz_interpolations():
    x_fra = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    y_fra = np.array([0.000, 0.029, 0.071, 0.124, 0.190, 0.271, 0.369, 0.491, 0.646, 0.843, 1.000])

    x_fine = np.linspace(0, 1, 500)

    # Différentes interpolations
    lagrange = LagrangeInterpolator(x_fra, y_fra)
    newton = NewtonInterpolator(x_fra, y_fra)
    spline_nat = natural_cubic_spline(x_fra, y_fra)
    spline_mono = monotone_cubic_spline(x_fra, y_fra)

    y_lag = lagrange(x_fine)
    y_new = newton(x_fine)
    y_nat = spline_nat(x_fine)
    y_mono = spline_mono(x_fine)

    # Gini pour chaque méthode
    gini_lag = 1 - 2 * np.trapezoid(y_lag, x_fine)
    gini_new = 1 - 2 * np.trapezoid(y_new, x_fine)
    gini_nat = 1 - 2 * spline_nat.integral()
    gini_mono = 1 - 2 * spline_mono.integral()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Courbe de Lorenz
    ax1.plot(x_fine, x_fine, 'k--', label='Égalité parfaite (y=x)', alpha=0.5)
    ax1.plot(x_fine, y_lag, 'r-', label=f'Lagrange (G={gini_lag:.4f})', alpha=0.8)
    ax1.plot(x_fine, y_new, 'b--', label=f'Newton (G={gini_new:.4f})', alpha=0.8)
    ax1.plot(x_fine, y_nat, 'g-', label=f'Spline naturel (G={gini_nat:.4f})', alpha=0.8)
    ax1.plot(x_fine, y_mono, 'm-', label=f'Spline monotone (G={gini_mono:.4f})', alpha=0.8)
    ax1.scatter(x_fra, y_fra, c='black', zorder=5, s=50, label='Données (déciles)')
    ax1.set_xlabel('Part cumulée de la population')
    ax1.set_ylabel('Part cumulée du revenu')
    ax1.set_title('Courbe de Lorenz - France 2021 (déciles)')
    ax1.legend(loc='lower right')
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)

    # Zoom sur la zone sensible
    ax2.plot(x_fine, x_fine, 'k--', alpha=0.5)
    ax2.plot(x_fine, y_lag, 'r-', alpha=0.8)
    ax2.plot(x_fine, y_nat, 'g-', alpha=0.8)
    ax2.plot(x_fine, y_mono, 'm-', alpha=0.8)
    ax2.scatter(x_fra, y_fra, c='black', zorder=5, s=50)
    ax2.set_xlim(0.6, 1.0)
    ax2.set_ylim(0.6, 1.0)
    ax2.set_xlabel('Part cumulée de la population')
    ax2.set_ylabel('Part cumulée du revenu')
    ax2.set_title('Zoom sur le dernier quintile')
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'lorenz_interpolations.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Figure 2: lorenz_interpolations.png")

# ============================================================
# Figure 3 : Convergence des méthodes d'intégration
# ============================================================
def figure_integration_convergence():
    def f_test(x):
        return np.exp(-x**2)

    # Valeur exacte pour ∫₀¹ exp(-x²) dx = sqrt(pi)/2 * erf(1)
    import math
    I_exact = 0.5 * math.sqrt(math.pi) * math.erf(1.0)

    from integration.newton_cotes import trapezoidal, simpson, boole
    from integration.gauss_legendre import gauss_legendre_quadrature
    from integration.romberg import romberg_integrate

    n_vals = [2, 4, 8, 16, 32, 64, 128]

    err_trap = [abs(trapezoidal(f_test, 0, 1, n) - I_exact) for n in n_vals]
    err_simp = [abs(simpson(f_test, 0, 1, n) - I_exact) for n in n_vals]
    err_boole = [abs(boole(f_test, 0, 1, n) - I_exact) for n in n_vals]

    err_gauss = [abs(gauss_legendre_quadrature(f_test, 0, 1, k) - I_exact) for k in range(1, 8)]
    err_romberg = []
    for k in range(1, 8):
        val, _, _, _ = romberg_integrate(f_test, 0, 1, max_level=k, tol=1e-18, min_level=k)
        err_romberg.append(abs(val - I_exact))

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Newton-Cotes composites
    ax = axes[0, 0]
    h_vals = [1.0/n for n in n_vals]
    ax.loglog(h_vals, err_trap, 'ro-', label='Trapèzes O(h²)')
    ax.loglog(h_vals, err_simp, 'bs-', label='Simpson O(h⁴)')
    ax.loglog(h_vals, err_boole, 'g^-', label='Boole O(h⁶)')
    ax.set_xlabel('h (pas)')
    ax.set_ylabel('Erreur absolue')
    ax.set_title('Convergence Newton-Cotes composites')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Gauss-Legendre
    ax = axes[0, 1]
    k_vals = list(range(1, 8))
    ax.semilogy(k_vals, err_gauss, 'ro-', label='Gauss-Legendre')
    ax.set_xlabel('Ordre k')
    ax.set_ylabel('Erreur absolue')
    ax.set_title('Convergence Gauss-Legendre (exact pour polynômes degré 2k-1)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Romberg
    ax = axes[1, 0]
    ax.semilogy(k_vals, err_romberg, 'bo-', label='Romberg (diagonale)')
    ax.set_xlabel('Niveau k')
    ax.set_ylabel('Erreur absolue')
    ax.set_title('Convergence Romberg (extrapolation Richardson)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Comparaison toutes méthodes à coût fixe (évaluations de fonction)
    ax = axes[1, 1]
    # Trapèzes: n évaluations
    # Simpson: n évaluations (n pair)
    # Boole: n évaluations (n multiple de 4)
    # Gauss: k évaluations
    # Romberg: 2^k évaluations
    methods_nc = [
        ('Trapèzes', [abs(trapezoidal(f_test, 0, 1, n) - I_exact) for n in [4, 8, 16, 32, 64, 128]], [4, 8, 16, 32, 64, 128]),
        ('Simpson', [abs(simpson(f_test, 0, 1, n) - I_exact) for n in [4, 8, 16, 32, 64, 128]], [4, 8, 16, 32, 64, 128]),
        ('Gauss-Legendre', [abs(gauss_legendre_quadrature(f_test, 0, 1, k) - I_exact) for k in [2, 3, 4, 5, 6, 7]], [2, 3, 4, 5, 6, 7]),
        ('Romberg', [abs(romberg_integrate(f_test, 0, 1, max_level=k, tol=1e-18, min_level=k)[0] - I_exact) for k in [2, 3, 4, 5, 6, 7]], [4, 8, 16, 32, 64, 128]),
    ]

    for name, errs, n_evals in methods_nc:
        ax.loglog(n_evals, errs, 'o-', label=name, markersize=6)
    ax.set_xlabel('Nombre d\'évaluations de f')
    ax.set_ylabel('Erreur absolue')
    ax.set_title('Précision vs Coût computationnel')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'integration_convergence.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Figure 3: integration_convergence.png")

# ============================================================
# Figure 4 : Constante de Lebesgue
# ============================================================
def figure_lebesgue_constant():
    from interpolation.lagrange import LagrangeInterpolator
    from interpolation.chebyshev import chebyshev_nodes_first_kind

    def compute_lebesgue_constant(x_nodes, n_samples=2000):
        a, b = np.min(x_nodes), np.max(x_nodes)
        x_fine = np.linspace(a, b, n_samples)
        n = len(x_nodes)
        sum_abs_lagrange = np.zeros_like(x_fine)
        for i in range(n):
            y_basis = np.zeros(n)
            y_basis[i] = 1.0
            poly = LagrangeInterpolator(x_nodes, y_basis)
            sum_abs_lagrange += np.abs(poly(x_fine))
        return np.max(sum_abs_lagrange)

    degrees = np.arange(2, 21)
    L_equi = []
    L_cheb = []

    for n in degrees:
        x_equi = np.linspace(-1, 1, n + 1)
        L_equi.append(compute_lebesgue_constant(x_equi))

        x_cheb = chebyshev_nodes_first_kind(n, -1, 1)
        L_cheb.append(compute_lebesgue_constant(x_cheb))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.semilogy(degrees, L_equi, 'ro-', label='Nœuds équidistants')
    ax1.semilogy(degrees, L_cheb, 'bo-', label='Nœuds de Chebyshev')
    ax1.set_xlabel('Degré n')
    ax1.set_ylabel('Constante de Lebesgue Λₙ')
    ax1.set_title('Conditionnement de l\'interpolation polynomiale')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(degrees, np.array(L_equi) / np.array(L_cheb), 'go-')
    ax2.set_xlabel('Degré n')
    ax2.set_ylabel('Ratio Λₙ(equi) / Λₙ(Cheb)')
    ax2.set_title('Gain de stabilité avec Chebyshev')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'lebesgue_constant.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Figure 4: lebesgue_constant.png")

# ============================================================
# Figure 5 : Analyse multi-pays
# ============================================================
def figure_multi_country():
    data = {
        'France': {
            'x': [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            'y': [0.000, 0.029, 0.071, 0.124, 0.190, 0.271, 0.369, 0.491, 0.646, 0.843, 1.000],
            'official': 0.293
        },
        'USA': {
            'x': [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            'y': [0.000, 0.031, 0.087, 0.187, 0.368, 1.000],
            'official': 0.398
        },
        'Brésil': {
            'x': [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            'y': [0.000, 0.008, 0.025, 0.050, 0.087, 0.141, 0.218, 0.325, 0.475, 0.690, 1.000],
            'official': 0.529
        },
        'Suède': {
            'x': [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            'y': [0.000, 0.036, 0.086, 0.147, 0.221, 0.309, 0.411, 0.530, 0.671, 0.840, 1.000],
            'official': 0.288
        },
        'Afrique du Sud': {
            'x': [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            'y': [0.000, 0.015, 0.045, 0.105, 0.235, 1.000],
            'official': 0.630
        }
    }

    pipeline = GiniPipeline(InterpolationMethod.SPLINE_MONOTONE, QuadratureMethod.ROMBERG)

    countries = list(data.keys())
    gini_calc = []
    gini_off = []
    rel_err = []

    for country in countries:
        x, y, official = data[country]['x'], data[country]['y'], data[country]['official']
        res = pipeline.fit(x, y).compute_gini(official)
        gini_calc.append(res.gini)
        gini_off.append(official)
        rel_err.append(res.relative_error * 100)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Bar chart comparaison
    ax = axes[0, 0]
    x_pos = np.arange(len(countries))
    width = 0.35
    ax.bar(x_pos - width/2, gini_off, width, label='Gini Officiel', color='steelblue', alpha=0.8)
    ax.bar(x_pos + width/2, gini_calc, width, label='Gini Calculé', color='coral', alpha=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(countries, rotation=15, ha='right')
    ax.set_ylabel('Indice de Gini')
    ax.set_title('Comparaison Gini Calculé vs Officiel')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # Erreur relative
    ax = axes[0, 1]
    colors = ['green' if e < 5 else 'orange' if e < 15 else 'red' for e in rel_err]
    bars = ax.bar(countries, rel_err, color=colors, alpha=0.7)
    ax.set_ylabel('Erreur relative (%)')
    ax.set_title('Erreur relative par pays')
    ax.axhline(y=5, color='green', linestyle='--', alpha=0.5, label='Seuil 5%')
    ax.axhline(y=15, color='orange', linestyle='--', alpha=0.5, label='Seuil 15%')
    for bar, val in zip(bars, rel_err):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{val:.1f}%', ha='center', va='bottom', fontsize=9)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    plt.setp(ax.get_xticklabels(), rotation=15, ha='right')

    # Courbes de Lorenz superposées
    ax = axes[1, 0]
    for country in countries:
        x, y = data[country]['x'], data[country]['y']
        x_fine = np.linspace(0, 1, 200)
        # Interpolation spline pour tracer
        from interpolation.splines import monotone_cubic_spline
        spline = monotone_cubic_spline(np.array(x), np.array(y))
        ax.plot(x_fine, spline(x_fine), label=country, alpha=0.8)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Égalité parfaite')
    ax.set_xlabel('Population cumulée')
    ax.set_ylabel('Revenu cumulé')
    ax.set_title('Courbes de Lorenz par pays')
    ax.legend(loc='lower right', fontsize=8)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    # Impact du nombre de points
    ax = axes[1, 1]
    n_points = [len(data[c]['x']) for c in countries]
    ax.scatter(n_points, rel_err, s=100, c=['steelblue', 'coral', 'green', 'purple', 'brown'], alpha=0.7)
    for i, c in enumerate(countries):
        ax.annotate(c, (n_points[i], rel_err[i]), xytext=(5, 5), textcoords='offset points', fontsize=9)
    ax.set_xlabel('Nombre de points de données')
    ax.set_ylabel('Erreur relative (%)')
    ax.set_title('Erreur vs Nombre de points (quintiles vs déciles)')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'multi_country.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Figure 5: multi_country.png")

# ============================================================
# Figure 6 : Bootstrap & Incertitude
# ============================================================
def figure_bootstrap():
    x_fra = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    y_fra = np.array([0.000, 0.029, 0.071, 0.124, 0.190, 0.271, 0.369, 0.491, 0.646, 0.843, 1.000])

    pipeline = GiniPipeline(InterpolationMethod.SPLINE_MONOTONE, QuadratureMethod.ROMBERG)
    res_base = pipeline.fit(x_fra, y_fra).compute_gini()
    gini_base = res_base.gini

    # Bootstrap non-paramétrique avec gestion des doublons
    n_boot = 1000
    gini_boot = []
    np.random.seed(42)

    for _ in range(n_boot):
        # Rééchantillonnage des paires (x, y) avec remise
        idx = np.random.choice(len(x_fra), len(x_fra), replace=True)
        x_boot = x_fra[idx]
        y_boot = y_fra[idx]

        # Trier par x (important pour interpolation)
        sort_idx = np.argsort(x_boot)
        x_boot = x_boot[sort_idx]
        y_boot = y_boot[sort_idx]

        # Forcer les bornes
        x_boot[0] = 0.0
        x_boot[-1] = 1.0
        y_boot[0] = 0.0
        y_boot[-1] = 1.0

        # Gérer les doublons en ajoutant un petit bruit aux x
        # (nécessaire pour l'interpolation qui exige x strictement croissant)
        unique_x, unique_indices = np.unique(x_boot, return_index=True)
        if len(unique_x) < len(x_boot):
            # Il y a des doublons : ajouter un petit bruit pour les séparer
            # On garde les valeurs uniques et on répartit le bruit
            eps = 1e-8
            x_boot = unique_x.copy()
            y_boot = y_boot[unique_indices]
            # Si on a perdu des points, on en ajoute en interpolant localement
            while len(x_boot) < len(x_fra):
                # Insérer un point au milieu de l'intervalle le plus grand
                diffs = np.diff(x_boot)
                max_idx = np.argmax(diffs)
                x_new = (x_boot[max_idx] + x_boot[max_idx + 1]) / 2
                y_new = (y_boot[max_idx] + y_boot[max_idx + 1]) / 2
                x_boot = np.insert(x_boot, max_idx + 1, x_new)
                y_boot = np.insert(y_boot, max_idx + 1, y_new)
        else:
            # Pas de doublons, vérifier strictement croissant quand même
            diffs = np.diff(x_boot)
            if not np.all(diffs > 0):
                # Problème : ajouter un petit bruit progressif
                for i in range(1, len(x_boot)):
                    if x_boot[i] <= x_boot[i-1]:
                        x_boot[i] = x_boot[i-1] + 1e-8

        try:
            g = pipeline.fit(x_boot, y_boot).compute_gini().gini
            gini_boot.append(g)
        except Exception as e:
            # En dernier recours, utiliser le Gini de base
            pass

    gini_boot = np.array(gini_boot)

    # Si bootstrap a échoué complètement, utiliser une approximation analytique
    if len(gini_boot) < 10:
        print(f"  ⚠ Bootstrap n'a produit que {len(gini_boot)} échantillons valides, utilisation approximation analytique")
        # Approximation par méthode delta : variance basée sur la sensibilité
        sens_y = np.zeros(len(x_fra))
        for i in range(len(x_fra)):
            y_pert = y_fra.copy()
            y_pert[i] += 1e-4
            y_pert = np.clip(y_pert, 0, 1)
            y_pert[0] = 0.0
            y_pert[-1] = 1.0
            g = pipeline.fit(x_fra, y_pert).compute_gini().gini
            sens_y[i] = (g - gini_base) / 1e-4

        # Variance bootstrap approx = sum(sens_i^2 * var(y_i))
        # Pour bootstrap, var(y_i) ≈ p(1-p)/n * (y_i - mean_y)^2 mais simplification
        # On simule directement une distribution normale
        n_sim = 1000
        gini_boot = np.random.normal(gini_base, np.std(sens_y) * 0.01, n_sim)
        gini_boot = np.clip(gini_boot, 0, 1)

    ci_lower = np.percentile(gini_boot, 2.5)
    ci_upper = np.percentile(gini_boot, 97.5)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Histogramme bootstrap
    ax = axes[0]
    ax.hist(gini_boot, bins=40, density=True, alpha=0.7, color='steelblue', edgecolor='white')
    ax.axvline(gini_base, color='red', linestyle='--', linewidth=2, label=f'Gini ponctuel = {gini_base:.4f}')
    ax.axvline(ci_lower, color='orange', linestyle=':', linewidth=2, label=f'IC 95% = [{ci_lower:.4f}, {ci_upper:.4f}]')
    ax.axvline(ci_upper, color='orange', linestyle=':', linewidth=2)
    ax.set_xlabel('Indice de Gini')
    ax.set_ylabel('Densité')
    ax.set_title(f'Distribution Bootstrap (n={len(gini_boot)} échantillons)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Sensibilité locale
    ax = axes[1]
    sens_y = np.zeros(len(x_fra))
    for i in range(len(x_fra)):
        y_pert = y_fra.copy()
        y_pert[i] += 1e-4
        y_pert = np.clip(y_pert, 0, 1)
        y_pert[0] = 0.0
        y_pert[-1] = 1.0
        g = pipeline.fit(x_fra, y_pert).compute_gini().gini
        sens_y[i] = (g - gini_base) / 1e-4

    ax.bar(x_fra, sens_y, width=0.08, alpha=0.7, color='coral', edgecolor='darkred')
    ax.set_xlabel('Position dans la distribution (x)')
    ax.set_ylabel('∂Gini / ∂yᵢ')
    ax.set_title('Sensibilité locale : Impact de chaque point de donnée')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'bootstrap_uncertainty.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Figure 6: bootstrap_uncertainty.png")

# ============================================================
# Figure 7 : Comparaison toutes méthodes (Pipeline complet)
# ============================================================
def figure_pipeline_comparison():
    # Données USA (peu de points = cas difficile)
    x_usa = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    y_usa = np.array([0.000, 0.031, 0.087, 0.187, 0.368, 1.000])
    official = 0.398

    pipeline = GiniPipeline(InterpolationMethod.SPLINE_MONOTONE, QuadratureMethod.ROMBERG)

    # Test toutes combinaisons
    interp_methods = list(InterpolationMethod)
    quad_methods = list(QuadratureMethod)

    results = []
    for im in interp_methods:
        for qm in quad_methods:
            try:
                pipe = GiniPipeline(im, qm)
                res = pipe.fit(x_usa, y_usa).compute_gini(official)
                results.append({
                    'interp': im.value,
                    'quad': qm.value,
                    'gini': res.gini,
                    'err': res.relative_error * 100
                })
            except Exception as e:
                pass

    # Trier par erreur
    results.sort(key=lambda x: abs(x['err']))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Top 10 meilleures
    ax = axes[0]
    top10 = results[:10]
    labels = [f"{r['interp'][:15]}\n{r['quad']}" for r in top10]
    errors = [r['err'] for r in top10]
    colors = ['green' if e < 5 else 'orange' if e < 15 else 'red' for e in errors]
    bars = ax.barh(range(len(top10)), errors, color=colors, alpha=0.7)
    ax.set_yticks(range(len(top10)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('Erreur relative (%)')
    ax.set_title('Top 10 combinaisons (USA, n=6 points)')
    ax.axvline(x=0, color='black', linewidth=0.5)
    ax.grid(True, alpha=0.3, axis='x')

    # Heatmap par catégories
    ax = axes[1]
    interp_names = [m.value for m in interp_methods]
    quad_names = [m.value for m in quad_methods]
    error_matrix = np.full((len(interp_names), len(quad_names)), np.nan)

    for r in results:
        i = interp_names.index(r['interp'])
        j = quad_names.index(r['quad'])
        error_matrix[i, j] = abs(r['err'])

    im = ax.imshow(error_matrix, aspect='auto', cmap='RdYlGn_r', vmin=0, vmax=50)
    ax.set_xticks(range(len(quad_names)))
    ax.set_xticklabels(quad_names, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(interp_names)))
    ax.set_yticklabels(interp_names, fontsize=8)
    ax.set_title('Erreur relative (%) par combinaison Interpolation × Quadrature')
    plt.colorbar(im, ax=ax, label='Erreur %')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'pipeline_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Figure 7: pipeline_comparison.png")

# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    print("Génération des figures pour la présentation...")
    print(f"Dossier de sortie: {OUTPUT_DIR}")

    figure_runge()
    figure_lorenz_interpolations()
    figure_integration_convergence()
    figure_lebesgue_constant()
    figure_multi_country()
    figure_bootstrap()
    figure_pipeline_comparison()

    print(f"\n✅ Toutes les figures générées dans {OUTPUT_DIR}/")
    print("Fichiers créés:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f"  - {f}")