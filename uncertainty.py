#!/usr/bin/env python3
"""
Quantification d'incertitude pour l'indice de Gini.
Bootstrap non-paramétrique pour IC 95%.
Analyse de sensibilité et propagation d'erreur.
"""

import numpy as np
from typing import Callable, Tuple, List, Dict, Optional
from dataclasses import dataclass
import warnings
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gini.pipeline import GiniPipeline, InterpolationMethod, QuadratureMethod, GiniResult


@dataclass
class BootstrapResult:
    """Résultats du bootstrap pour l'indice de Gini."""
    gini_original: float
    gini_bootstrap_mean: float
    gini_bootstrap_std: float
    ci_95_lower: float
    ci_95_upper: float
    ci_95_percentile: Tuple[float, float]
    ci_95_bca: Tuple[float, float]  # Bias-corrected and accelerated
    n_bootstrap: int
    bootstrap_samples: np.ndarray
    bias: float
    acceleration: float

    def __str__(self):
        return (f"Gini original    : {self.gini_original:.6f}\n"
                f"Gini bootstrap   : {self.gini_bootstrap_mean:.6f} ± {self.gini_bootstrap_std:.6f}\n"
                f"Biais            : {self.bias:.6f}\n"
                f"IC 95% percentile: [{self.ci_95_percentile[0]:.6f}, {self.ci_95_percentile[1]:.6f}]\n"
                f"IC 95% BCa       : [{self.ci_95_bca[0]:.6f}, {self.ci_95_bca[1]:.6f}]\n"
                f"N bootstrap      : {self.n_bootstrap}")


def bootstrap_gini(x_data: np.ndarray,
                    y_data: np.ndarray,
                    pipeline: GiniPipeline,
                    n_bootstrap: int = 1000,
                    confidence: float = 0.95,
                    random_state: int = None) -> BootstrapResult:
    """
    Bootstrap non-paramétrique pour l'indice de Gini.

    Échantillonne avec remise parmi les points de données (x_i, y_i),
    recalcule le Gini à chaque itération.

    Args:
        x_data: Abscisses originales
        y_data: Ordonnées originales
        pipeline: Pipeline Gini configuré
        n_bootstrap: Nombre d'échantillons bootstrap
        confidence: Niveau de confiance (défaut 0.95)
        random_state: Graine pour reproductibilité

    Returns:
        BootstrapResult avec IC et statistiques
    """
    if random_state is not None:
        np.random.seed(random_state)

    n = len(x_data)
    original_result = pipeline.fit(x_data, y_data).compute_gini()
    gini_original = original_result.gini

    bootstrap_gini_values = np.zeros(n_bootstrap)

    for b in range(n_bootstrap):
        # Échantillonnage avec remise
        indices = np.random.choice(n, size=n, replace=True)
        x_boot = x_data[indices]
        y_boot = y_data[indices]

        # Trier par x (important pour interpolation)
        sort_idx = np.argsort(x_boot)
        x_boot = x_boot[sort_idx]
        y_boot = y_boot[sort_idx]

        # Forcer les bornes (0,0) et (1,1)
        x_boot[0] = 0.0
        x_boot[-1] = 1.0
        y_boot[0] = 0.0
        y_boot[-1] = 1.0

        # Recalculer Gini
        try:
            boot_result = pipeline.fit(x_boot, y_boot).compute_gini()
            bootstrap_gini_values[b] = boot_result.gini
        except Exception:
            # Si échec, utiliser valeur originale
            bootstrap_gini_values[b] = gini_original

    # Statistiques
    gini_mean = np.mean(bootstrap_gini_values)
    gini_std = np.std(bootstrap_gini_values, ddof=1)
    bias = gini_mean - gini_original

    # IC percentile
    alpha = (1 - confidence) / 2
    ci_lower = np.percentile(bootstrap_gini_values, 100 * alpha)
    ci_upper = np.percentile(bootstrap_gini_values, 100 * (1 - alpha))

    # IC BCa (Bias-corrected and accelerated)
    ci_bca = _bca_confidence_interval(bootstrap_gini_values, gini_original, confidence)

    # Accélération (jackknife)
    acceleration = _jackknife_acceleration(x_data, y_data, pipeline)

    return BootstrapResult(
        gini_original=gini_original,
        gini_bootstrap_mean=gini_mean,
        gini_bootstrap_std=gini_std,
        ci_95_lower=ci_lower,
        ci_95_upper=ci_upper,
        ci_95_percentile=(ci_lower, ci_upper),
        ci_95_bca=ci_bca,
        n_bootstrap=n_bootstrap,
        bootstrap_samples=bootstrap_gini_values,
        bias=bias,
        acceleration=acceleration
    )


def _jackknife_acceleration(x_data: np.ndarray,
                             y_data: np.ndarray,
                             pipeline: GiniPipeline) -> float:
    """
    Calcule l'accélération pour BCa via jackknife.
    a = (1/6) * Σ (θ_(.) - θ_(i))³ / [Σ (θ_(.) - θ_(i))²]^(3/2)
    """
    n = len(x_data)
    jackknife_vals = np.zeros(n)

    for i in range(n):
        # Omission du i-ème point
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        x_jack = x_data[mask]
        y_jack = y_data[mask]

        # Forcer bornes
        if x_jack[0] != 0:
            x_jack = np.concatenate([[0.0], x_jack])
            y_jack = np.concatenate([[0.0], y_jack])
        if x_jack[-1] != 1:
            x_jack = np.concatenate([x_jack, [1.0]])
            y_jack = np.concatenate([y_jack, [1.0]])

        try:
            jackknife_vals[i] = pipeline.fit(x_jack, y_jack).compute_gini().gini
        except Exception:
            jackknife_vals[i] = np.nan

    # Retirer NaN
    jackknife_vals = jackknife_vals[~np.isnan(jackknife_vals)]
    if len(jackknife_vals) < 3:
        return 0.0

    theta_dot = np.mean(jackknife_vals)
    diff = theta_dot - jackknife_vals

    num = np.sum(diff**3)
    den = np.sum(diff**2)**1.5

    if den == 0:
        return 0.0

    return num / (6 * den)


def _bca_confidence_interval(bootstrap_samples: np.ndarray,
                              original_estimate: float,
                              confidence: float = 0.95) -> Tuple[float, float]:
    """
    Intervalle de confiance BCa (Bias-Corrected and Accelerated).
    """
    n = len(bootstrap_samples)
    alpha = (1 - confidence) / 2

    # Correction de biais z0
    prop_less = np.sum(bootstrap_samples < original_estimate) / n
    z0 = _norm_ppf(prop_less) if 0 < prop_less < 1 else 0.0

    # Accélération via jackknife (approximation simplifiée)
    # Pour simplifier, on utilise une estimation robuste
    jackknife_vals = np.zeros(n)
    for i in range(n):
        idx = np.arange(n) != i
        jackknife_vals[i] = np.mean(bootstrap_samples[idx])

    theta_dot = np.mean(jackknife_vals)
    diff = theta_dot - jackknife_vals
    num = np.sum(diff**3)
    den = np.sum(diff**2)**1.5
    a = num / (6 * den) if den > 0 else 0.0

    # Quantiles ajustés
    z_alpha = _norm_ppf(alpha)
    z_1alpha = _norm_ppf(1 - alpha)

    alpha1 = _norm_cdf(z0 + (z0 + z_alpha) / (1 - a * (z0 + z_alpha)))
    alpha2 = _norm_cdf(z0 + (z0 + z_1alpha) / (1 - a * (z0 + z_1alpha)))

    alpha1 = np.clip(alpha1, 0, 1)
    alpha2 = np.clip(alpha2, 0, 1)

    ci_lower = np.percentile(bootstrap_samples, 100 * alpha1)
    ci_upper = np.percentile(bootstrap_samples, 100 * alpha2)

    return (ci_lower, ci_upper)


import math

def _norm_cdf(x: float) -> float:
    """CDF de la loi normale standard."""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _norm_ppf(p: float) -> float:
    """Percentile (inverse CDF) de la loi normale standard.
    Approximation de Wichura."""
    if p <= 0 or p >= 1:
        return np.inf if p >= 1 else -np.inf

    # Approximation rationnelle
    q = p - 0.5
    if abs(q) <= 0.425:
        r = 0.180625 - q * q
        return q * (((((2.5090809287301226727 * r + 33.430575583588128105) * r
                      + 172.60075019839951442) * r + 383.09941678780125073) * r
                     + 359.41203474869183637) * r + 137.62134119832899998) * r \
               / (((((5.226495278852854561 * r + 28.729085735721942674) * r
                      + 39.30789580009271061) * r + 17.77739248547133626) * r
                     + 2.6272719644767138) * r + 1)
    else:
        r = math.sqrt(-math.log(0.5 - abs(q)))
        r = r - 1.6
        val = (((((7.7454501427834140764e-4 * r + 2.2723844989269184583e-2) * r
                  + 2.4178072517745061177e-1) * r + 1.27045825245236838258) * r
                 + 3.64784832476320460504) * r + 5.7694972214606914055) * r \
              / (((((1.05075007164441684324e-9 * r + 5.4525993945401360382e-1) * r
                     + 1.52989285046940473988) * r + 1.5732402767965196378) * r
                    + 6.5433484301488408216) * r + 1)
        return -val if q < 0 else val


def parametric_bootstrap_gini(x_data: np.ndarray,
                               y_data: np.ndarray,
                               pipeline: GiniPipeline,
                               n_bootstrap: int = 1000,
                               noise_model: str = 'normal',
                               noise_scale: float = 0.01,
                               confidence: float = 0.95) -> BootstrapResult:
    """
    Bootstrap paramétrique : ajoute du bruit aux données originales.

    Utile quand les points de données sont des moyennes d'enquêtes
    avec incertitude connue.
    """
    np.random.seed(42)

    original_result = pipeline.fit(x_data, y_data).compute_gini()
    gini_original = original_result.gini

    n = len(x_data)
    bootstrap_gini_values = np.zeros(n_bootstrap)

    for b in range(n_bootstrap):
        if noise_model == 'normal':
            y_perturbed = y_data + np.random.normal(0, noise_scale, n)
        elif noise_model == 'uniform':
            y_perturbed = y_data + np.random.uniform(-noise_scale, noise_scale, n)
        elif noise_model == 'lognormal':
            # Bruit multiplicatif pour parts positives
            y_perturbed = y_data * np.random.lognormal(0, noise_scale, n)
        else:
            raise ValueError(f"Modèle de bruit inconnu : {noise_model}")

        # Contraindre dans [0,1] et monotone
        y_perturbed = np.clip(y_perturbed, 0, 1)
        y_perturbed[0] = 0.0
        y_perturbed[-1] = 1.0

        # Isotonisation (PAVA) pour garantir monotonie
        y_perturbed = _isotonic_regression(x_data, y_perturbed)

        try:
            boot_result = pipeline.fit(x_data, y_perturbed).compute_gini()
            bootstrap_gini_values[b] = boot_result.gini
        except Exception:
            bootstrap_gini_values[b] = gini_original

    gini_mean = np.mean(bootstrap_gini_values)
    gini_std = np.std(bootstrap_gini_values, ddof=1)
    bias = gini_mean - gini_original

    alpha = (1 - confidence) / 2
    ci_lower = np.percentile(bootstrap_gini_values, 100 * alpha)
    ci_upper = np.percentile(bootstrap_gini_values, 100 * (1 - alpha))

    return BootstrapResult(
        gini_original=gini_original,
        gini_bootstrap_mean=gini_mean,
        gini_bootstrap_std=gini_std,
        ci_95_lower=ci_lower,
        ci_95_upper=ci_upper,
        ci_95_percentile=(ci_lower, ci_upper),
        ci_95_bca=(ci_lower, ci_upper),  # Simplifié
        n_bootstrap=n_bootstrap,
        bootstrap_samples=bootstrap_gini_values,
        bias=bias,
        acceleration=0.0
    )


def _isotonic_regression(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Régression isotone (PAVA - Pool Adjacent Violators Algorithm).
    Projette y sur l'ensemble des fonctions croissantes.
    """
    n = len(y)
    y_iso = y.copy()
    blocks = list(range(n))  # Chaque point commence dans son propre bloc
    values = y.copy()

    i = 0
    while i < len(blocks) - 1:
        if values[blocks[i]] <= values[blocks[i+1]]:
            i += 1
        else:
            # Fusionner blocs i et i+1
            new_val = (values[blocks[i]] + values[blocks[i+1]]) / 2
            values[blocks[i]] = new_val
            values[blocks[i+1]] = new_val
            blocks.pop(i+1)

    # Remplir y_iso
    for i, b in enumerate(blocks):
        if isinstance(b, int):
            y_iso[b] = values[i]
        else:
            for idx in b:
                y_iso[idx] = values[i]

    # Propager les valeurs moyennes
    # Version plus simple : PAVA standard
    # Implémentation complète ci-dessous
    return _pava(y)


def _pava(y: np.ndarray) -> np.ndarray:
    """Pool Adjacent Violators Algorithm pour régression isotone."""
    n = len(y)
    y = y.copy()

    # Blocs : chaque bloc a (start, end, value)
    blocks = [(i, i, y[i]) for i in range(n)]

    i = 0
    while i < len(blocks) - 1:
        if blocks[i][2] <= blocks[i+1][2]:
            i += 1
        else:
            # Fusionner
            new_val = (blocks[i][2] + blocks[i+1][2]) / 2
            new_block = (blocks[i][0], blocks[i+1][1], new_val)
            blocks.pop(i+1)
            blocks.pop(i)
            blocks.insert(i, new_block)

    # Construire résultat
    result = np.zeros(n)
    for start, end, val in blocks:
        result[start:end+1] = val

    return result


def sensitivity_analysis(x_data: np.ndarray,
                          y_data: np.ndarray,
                          base_pipeline: GiniPipeline,
                          n_perturbations: int = 100,
                          perturbation_scale: float = 0.01) -> Dict:
    """
    Analyse de sensibilité : quelles sources d'erreur dominent ?

    Perturbe indépendamment :
    1. Données y (bruit mesure)
    2. Méthode d'interpolation
    3. Méthode de quadrature

    Returns:
        Dictionnaire avec variance expliquée par chaque facteur
    """
    interp_methods = list(InterpolationMethod)
    quad_methods = list(QuadratureMethod)

    results = []

    for seed in range(n_perturbations):
        # Perturbation données
        np.random.seed(seed)
        y_pert = y_data + np.random.normal(0, perturbation_scale, len(y_data))
        y_pert = np.clip(y_pert, 0, 1)
        y_pert[0] = 0.0
        y_pert[-1] = 1.0
        y_pert = _pava(y_pert)

        for interp in interp_methods:
            for quad in quad_methods:
                try:
                    pipe = GiniPipeline(interpolation=interp, quadrature=quad)
                    res = pipe.fit(x_data, y_pert).compute_gini()
                    results.append({
                        'gini': res.gini,
                        'interp': interp.value,
                        'quad': quad.value,
                        'data_seed': seed
                    })
                except Exception:
                    pass

    # ANOVA simplifiée (sans pandas)
    gini_vals = [r['gini'] for r in results]
    var_total = np.var(gini_vals)

    # Variance expliquée par interpolation
    interp_vals = {}
    for r in results:
        if r['interp'] not in interp_vals:
            interp_vals[r['interp']] = []
        interp_vals[r['interp']].append(r['gini'])
    interp_means = [np.mean(v) for v in interp_vals.values()]
    var_interp = np.var(interp_means)

    # Variance expliquée par quadrature
    quad_vals = {}
    for r in results:
        if r['quad'] not in quad_vals:
            quad_vals[r['quad']] = []
        quad_vals[r['quad']].append(r['gini'])
    quad_means = [np.mean(v) for v in quad_vals.values()]
    var_quad = np.var(quad_means)

    # Variance expliquée par données (bruit)
    data_vals = {}
    for r in results:
        if r['data_seed'] not in data_vals:
            data_vals[r['data_seed']] = []
        data_vals[r['data_seed']].append(r['gini'])
    data_means = [np.mean(v) for v in data_vals.values()]
    var_data = np.var(data_means)

    # Interaction
    var_interaction = var_total - var_interp - var_quad - var_data

    return {
        'var_total': var_total,
        'var_interpolation': var_interp,
        'var_quadrature': var_quad,
        'var_data_noise': var_data,
        'var_interaction': max(0, var_interaction),
        'pct_interpolation': var_interp / var_total * 100 if var_total > 0 else 0,
        'pct_quadrature': var_quad / var_total * 100 if var_total > 0 else 0,
        'pct_data': var_data / var_total * 100 if var_total > 0 else 0,
        'raw_results': results
    }


def error_propagation_analysis(x_data: np.ndarray,
                                y_data: np.ndarray,
                                pipeline: GiniPipeline,
                                n_monte_carlo: int = 10000) -> Dict:
    """
    Propagation d'erreur Monte Carlo complète.

    Modèle : y_obs = y_true + ε, ε ~ N(0, σ²)
    On échantillonne y_true depuis la postérieure et propage jusqu'au Gini.
    """
    # Estimer σ depuis les résidus d'un lissage
    from interpolation.splines import natural_cubic_spline
    smooth = natural_cubic_spline(x_data, y_data)
    residuals = y_data - smooth(x_data)
    sigma = np.std(residuals)

    gini_samples = np.zeros(n_monte_carlo)

    for i in range(n_monte_carlo):
        y_mc = y_data + np.random.normal(0, sigma, len(y_data))
        y_mc = np.clip(y_mc, 0, 1)
        y_mc[0] = 0.0
        y_mc[-1] = 1.0
        y_mc = _pava(y_mc)

        try:
            gini_samples[i] = pipeline.fit(x_data, y_mc).compute_gini().gini
        except Exception:
            gini_samples[i] = np.nan

    gini_samples = gini_samples[~np.isnan(gini_samples)]

    return {
        'mean': np.mean(gini_samples),
        'std': np.std(gini_samples, ddof=1),
        'ci_95': (np.percentile(gini_samples, 2.5), np.percentile(gini_samples, 97.5)),
        'sigma_estimated': sigma,
        'samples': gini_samples
    }


# === Tests et démonstration ===
if __name__ == "__main__":
    print("=== Test Incertitude Gini (Bootstrap) ===\n")

    # Données France
    x_fra = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    y_fra = np.array([0.000, 0.029, 0.071, 0.124, 0.190, 0.271, 0.369, 0.491, 0.646, 0.843, 1.000])
    gini_official = 0.293

    # Pipeline de référence
    pipeline = GiniPipeline(InterpolationMethod.SPLINE_NATURAL, QuadratureMethod.ROMBERG)

    print("--- Bootstrap non-paramétrique (1000 itérations) ---")
    boot_result = bootstrap_gini(x_fra, y_fra, pipeline, n_bootstrap=1000, random_state=42)
    print(boot_result)

    print("\n--- Bootstrap paramétrique (bruit normal σ=0.01) ---")
    param_result = parametric_bootstrap_gini(x_fra, y_fra, pipeline, n_bootstrap=1000, noise_scale=0.01)
    print(param_result)

    print("\n--- Propagation d'erreur Monte Carlo ---")
    mc_result = error_propagation_analysis(x_fra, y_fra, pipeline, n_monte_carlo=5000)
    print(f"  Gini MC mean: {mc_result['mean']:.6f} ± {mc_result['std']:.6f}")
    print(f"  IC 95% MC:    [{mc_result['ci_95'][0]:.6f}, {mc_result['ci_95'][1]:.6f}]")
    print(f"  σ estimé:     {mc_result['sigma_estimated']:.6f}")

    print("\n--- Analyse de sensibilité ---")
    sens = sensitivity_analysis(x_fra, y_fra, pipeline, n_perturbations=50)
    print(f"  Variance totale: {sens['var_total']:.6f}")
    print(f"  Interpolation:   {sens['pct_interpolation']:.1f}%")
    print(f"  Quadrature:      {sens['pct_quadrature']:.1f}%")
    print(f"  Bruit données:   {sens['pct_data']:.1f}%")
    print(f"  Interaction:     {sens['var_interaction']:.6f}")

    # Comparaison multi-pays avec IC
    print("\n--- Bootstrap multi-pays ---")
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

    for code, (x, y, gini_wb) in countries.items():
        pipe = GiniPipeline(InterpolationMethod.SPLINE_NATURAL, QuadratureMethod.ROMBERG)
        boot = bootstrap_gini(x, y, pipe, n_bootstrap=500, random_state=42)
        in_ci = boot.ci_95_percentile[0] <= gini_wb <= boot.ci_95_percentile[1]
        status = "✓" if in_ci else "✗"
        print(f"  {code:3s} : Gini={boot.gini_original:.4f}  IC=[{boot.ci_95_percentile[0]:.4f}, {boot.ci_95_percentile[1]:.4f}]  WB={gini_wb:.3f} {status}")