# 🎓 Guide Complet pour la Présentation Orale (10 min)
## Calcul de l'Indice de Gini par Interpolation & Intégration Numérique

> **Langage simple** — Tout est expliqué "pas à pas" comme pour un débutant. Chaque équation est décortiquée. Tu trouveras où sont les figures, le plan final, et les questions probables du prof.

---

## 📖 TABLE DES MATIÈRES

1. [Le Problème : C'est quoi l'indice de Gini ?](#1-le-problème-cest-quoi-lindice-de-gini)
2. [Données Réelles : Courbe de Lorenz](#2-données-réelles-courbe-de-lorenz)
3. [ÉTAPE 1 — INTERPOLATION : Reconstruire L(x) continue](#3-étape-1--interpolation-reconstruire-lx-continue)
4. [ÉTAPE 2 — INTÉGRATION : Calculer ∫L(x)dx](#4-étape-2--intégration-calculer-∫lxd)
5. [Analyse d'Erreur & Choix des Méthodes](#5-analyse-derreur--choix-des-méthodes)
6. [Limitations & Améliorations](#6-limitations--améliorations)
7. [Où Trouver les Figures](#7-où-trouver-les-figures)
8. [Plan Final de la Présentation (10 min)](#8-plan-final-de-la-présentation-10-min)
9. [Questions Probables du Prof](#9-questions-probables-du-prof)

---

## 1. LE PROBLÈME : C'EST QUOI L'INDICE DE GINI ? 🤔

### En mots simples
L'indice de Gini mesure **les inégalités de revenus** dans un pays.
- **Gini = 0** → Tout le monde a le même revenu (égalité parfaite)
- **Gini = 1** → Une seule personne a tout l'argent (inégalité maximale)

### La formule mathématique
On a une **courbe de Lorenz** L(x) :
- **x** = proportion cumulative de la population (0 à 1) — *les plus pauvres d'abord*
- **y = L(x)** = proportion cumulative du revenu qu'ils possèdent

```
Exemple : x = 0.2 (les 20% les plus pauvres) → L(0.2) = 0.03 (ils ont 3% du revenu)
```

**L'indice de Gini :**
```
G = 1 - 2 × ∫₀¹ L(x) dx
```

**Pourquoi cette formule ?**
- L'aire sous la courbe de Lorenz = ∫L(x)dx
- Si égalité parfaite : L(x) = x (diagonale), aire = 0.5 → G = 1 - 2×0.5 = 0 ✓
- Si inégalité max : L(x) = 0 puis saut à 1 à la fin, aire ≈ 0 → G = 1 - 0 = 1 ✓

### Le défi numérique
**On n'a PAS la fonction L(x) continue !**  
On a seulement **quelques points discrets** (déciles/quintiles des enquêtes INSEE/Banque Mondiale) :
- France : 11 points (0, 0.1, 0.2, ..., 1.0)
- USA, Brésil : 6 points seulement (quintiles)

**Notre job :** Reconstruire L(x) partout (interpolation) → Intégrer numériquement → Calculer Gini

---

## 2. DONNÉES RÉELLES : COURBE DE LORENZ 📊

### Données utilisées dans le projet
| Pays | Code | Points | Gini Banque Mondiale |
|------|------|--------|---------------------|
| France | FRA | 11 (déciles) | 0.293 |
| USA | USA | 6 (quintiles) | 0.398 |
| Brésil | BRA | 11 (déciles) | 0.529 |
| Suède | SWE | 11 (déciles) | 0.288 |
| Afrique du Sud | ZAF | 6 (quintiles) | 0.630 |

### Exemple France (11 points)
```python
x = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
y = [0.000, 0.029, 0.071, 0.124, 0.190, 0.271, 0.369, 0.491, 0.646, 0.843, 1.000]
```

### Propriétés importantes de la courbe de Lorenz
1. **L(0) = 0** et **L(1) = 1** (bornes fixes)
2. **Croissante** : L'(x) ≥ 0 (plus de population = plus de revenu cumulé)
3. **Convexe** : L''(x) ≥ 0 (les riches ont proportionnellement plus)
4. **Sous la diagonale** : L(x) ≤ x (sinon inégalité négative impossible)

> ⚠️ **Attention** : Les méthodes d'interpolation standards (Lagrange, Newton) ne garantissent PAS la monotonie ni la convexité ! C'est pour ça qu'on a besoin des **splines monotones**.

---

## 3. ÉTAPE 1 — INTERPOLATION : RECONSTRUIRE L(x) CONTINUE 🔧

### 3.1 Interpolation de Lagrange (Classique)

#### L'idée
On veut un polynôme P(x) qui passe **exactement** par tous les points (xᵢ, yᵢ).

#### La formule (forme standard)
```
P(x) = Σᵢ yᵢ × ℓᵢ(x)

ℓᵢ(x) = Πⱼ≠ᵢ (x - xⱼ) / (xᵢ - xⱼ)    ← Polynôme de base de Lagrange
```

**ℓᵢ(x) vaut 1 en xᵢ et 0 en tous les autres nœuds** → P(xᵢ) = yᵢ ✓

#### Problème : Coût O(n²) pour évaluer
Si on calcule naïvement à chaque x, c'est lent.

#### Solution : Forme Barycentrique (STABLE & Rapide O(n))
```
P(x) = [ Σᵢ wᵢ × yᵢ / (x - xᵢ) ] / [ Σᵢ wᵢ / (x - xᵢ) ]

wᵢ = 1 / Πⱼ≠ᵢ (xᵢ - xⱼ)    ← Poids barycentriques (calculés UNE seule fois)
```

**Avantages :**
- Évaluation en O(n) au lieu de O(n²)
- Stable numériquement
- Facile à coder

#### Phénomène de Runge (GROS PROBLÈME)
Avec des nœuds **équidistants** et degré élevé → **Oscillations énormes aux bords** !

```
f(x) = 1/(1+25x²) sur [-1,1] avec 14 nœuds équidistants
→ Erreur max explose aux extrémités
```

**Preuve visuelle** : Voir figure `figures/runge_phenomenon.png` (4 sous-graphes degrés 5, 10, 15, 20)

#### Solution : Nœuds de Chebyshev
Au lieu d'équidistants, on place les nœuds plus densément aux bords :
```
xₖ = (a+b)/2 + (b-a)/2 × cos((2k+1)π/(2n+2))    pour k = 0,...,n
```

**Résultat** : Plus de phénomène de Runge ! Convergence garantie pour fonctions régulières.

**Constante de Lebesgue** (mesure la stabilité) :
- Nœuds équidistants : Λₙ ~ 2ⁿ⁺¹/(e n log n)  → EXPLOSION
- Nœuds Chebyshev : Λₙ ~ (2/π) log n  → Croît TRÈS lentement

> 📍 **Dans le code** : `interpolation/lagrange.py` → `chebyshev_nodes()`, `lebesgue_constant()`

---

### 3.2 Interpolation de Newton (Différences Divisées)

#### L'idée
Même polynôme que Lagrange, mais écrit sous forme **incrémentale** :
```
Pₙ(x) = a₀ + a₁(x-x₀) + a₂(x-x₀)(x-x₁) + ... + aₙΠ(x-xᵢ)
```

#### Coefficients = Différences Divisées
```
a₀ = f[x₀] = y₀
a₁ = f[x₀,x₁] = (y₁-y₀)/(x₁-x₀)
a₂ = f[x₀,x₁,x₂] = (f[x₁,x₂] - f[x₀,x₁])/(x₂-x₀)
...
aₖ = f[x₀,...,xₖ] = (f[x₁,...,xₖ] - f[x₀,...,xₖ₋₁])/(xₖ-x₀)
```

**Tableau triangulaire** (algorithme O(n²) in-place) :
```
i\j  0      1      2      3
0   y₀
1   y₁    (y₁-y₀)/(x₁-x₀)
2   y₂    ...     ...
3   y₃    ...     ...    a₃
```
Coefficients Newton = première ligne : a₀, a₁, a₂, a₃...

#### Évaluation : Schéma de Horner (O(n))
```
val = aₙ
for i = n-1 down to 0:
    val = val × (x - xᵢ) + aᵢ
```

#### GROS AVANTAGE : Ajout incrémental de point en O(n)
Si on a déjà Pₙ et qu'on veut ajouter (xₙ₊₁, yₙ₊₁) :
- Pas besoin de tout recalculer !
- On met à jour juste les différences divisées concernées
- Utile pour raffinement adaptatif

> 📍 **Dans le code** : `interpolation/newton.py` → `NewtonInterpolator`, `add_point()`

---

### 3.3 Splines Cubiques (NOTRE CHOIX PRINCIPAL) ⭐

#### Pourquoi pas polynôme global unique ?
- Degré élevé = oscillations (Runge)
- Pas de contrôle local
- Ne garantit pas monotonie/convexité

#### Spline = Polynôme par morceaux (C² = deux fois dérivable)
Sur chaque intervalle [xᵢ, xᵢ₊₁] :
```
S(x) = aᵢ + bᵢ(x-xᵢ) + cᵢ(x-xᵢ)² + dᵢ(x-xᵢ)³
```

#### Conditions (n intervalles → 4n inconnues)
1. **Interpolation** : S(xᵢ) = yᵢ  → n+1 équations
2. **Continuité C¹** : S'(xᵢ) égale à gauche et droite  → n-1 équations
3. **Continuité C²** : S''(xᵢ) égale à gauche et droite  → n-1 équations
4. **Conditions aux limites** (2 équations) → **Total = 4n** ✓

#### Résolution : Système TRIDIAGONAL pour Mᵢ = S''(xᵢ)

**Équations internes (i = 1...n-1) :**
```
hᵢ₋₁ Mᵢ₋₁ + 2(hᵢ₋₁ + hᵢ) Mᵢ + hᵢ Mᵢ₊₁ = 6 [ (yᵢ₊₁-yᵢ)/hᵢ - (yᵢ-yᵢ₋₁)/hᵢ₋₁ ]
```

C'est un système **tridiagonal** → Résolution en **O(n)** par **Algorithme de Thomas** !

#### Algorithme de Thomas (Forward/Backward sweep)
```
Matrice A tridiagonale :  a (sous-diag), d (diag), c (sur-diag)

Forward :
  c'₀ = c₀/d₀
  d'₀ = b₀/d₀
  pour i=1..n-1:
    denom = dᵢ - aᵢ₋₁ c'ᵢ₋₁
    c'ᵢ = cᵢ/denom
    d'ᵢ = (bᵢ - aᵢ₋₁ d'ᵢ₋₁)/denom

Backward :
  xₙ₋₁ = d'ₙ₋₁
  pour i=n-2..0:
    xᵢ = d'ᵢ - c'ᵢ xᵢ₊₁
```

#### 3 Types de Conditions aux Limites

| Type | Conditions | Utilité |
|------|-----------|---------|
| **Naturel** | M₀ = 0, Mₙ = 0 | "Relâché" aux bords, par défaut |
| **Clampé** | S'(x₀) = f'(x₀), S'(xₙ) = f'(xₙ) | Si on connaît les dérivées aux bords |
| **Not-a-knot** | S''' continu en x₁ et xₙ₋₁ | "Le premier et dernier morceaux sont le même polynôme" |

#### Convergence : O(h⁴) ! (Beaucoup mieux que trapèzes O(h²))
```
Erreur max = O(h⁴)  où h = max(xᵢ₊₁ - xᵢ)
```
Preuve : Voir figure `figures/integration_convergence.png` (panneau en haut à gauche : convergence Newton-Cotes composites, pente -4 pour Simpson/Boole) + tests dans `interpolation/splines.py` lignes 455-463.

> 📍 **Dans le code** : `interpolation/splines.py` → `CubicSpline`, `_thomas_algorithm()`

---

### 3.4 Spline Monotone (Fritsch-Carlson) — CRUCIAL pour Lorenz ⭐⭐

#### Problème
Spline naturel/clampé/not-a-knot peut **osciller** → dérivée negative → **L(x) pas croissante** → Gini faux !

#### Solution : Contraintes sur les dérivées aux nœuds
Si pentes Δᵢ = (yᵢ₊₁-yᵢ)/hᵢ :
- Si Δᵢ₋₁ et Δᵢ **même signe** → dᵢ = signe(Δ) × min(|Δᵢ₋₁|, |Δᵢ|, 1.5×moyenne)
- Sinon → dᵢ = 0 (point d'inflexion forcé)

**Résultat** : S'(x) ≥ 0 **GARANTI** si données croissantes.

> 📍 **Dans le code** : `interpolation/splines.py` → `monotone_cubic_spline()`

---

### 3.5 Interpolation de Chebyshev (Sur nœuds optimaux)

On interpole les données sur **nœuds de Chebyshev** (via un spline intermédiaire) → forme de Lagrange barycentrique.
Évite Runge, convergence spectrale pour fonctions analytiques.

> 📍 **Dans le code** : `interpolation/chebyshev.py`, `interpolation/lagrange.py` → `chebyshev_nodes()`

---

## 4. ÉTAPE 2 — INTÉGRATION : CALCULER ∫L(x)dx 📐

Maintenant qu'on a L(x) continue (via spline), on doit intégrer.

### 4.1 Méthodes de Newton-Cotes (Formules fermées)

Idée : Approximer f(x) par polynôme de degré k sur chaque sous-intervalle.

| Méthode | Degré | Formule (1 intervalle) | Ordre erreur | Composite |
|---------|-------|------------------------|--------------|-----------|
| **Rectangle** | 0 | h × f(x₀) | O(h) | Σ h f(xᵢ) |
| **Trapèzes** | 1 | h/2 [f(x₀)+f(x₁)] | O(h²) | h[½f₀+Σfᵢ+½fₙ] |
| **Simpson 1/3** | 2 | h/3 [f₀+4f₁+f₂] | O(h⁴) | h/3[f₀+4Σf₂ᵢ₋₁+2Σf₂ᵢ+fₙ] |
| **Simpson 3/8** | 3 | 3h/8 [f₀+3f₁+3f₂+f₃] | O(h⁴) | |
| **Boole** | 4 | 2h/45 [7f₀+32f₁+12f₂+32f₃+7f₄] | O(h⁶) | |

**Version Composite** : Divise [a,b] en n sous-intervalles, applique la formule sur chacun.

#### Version Adaptive (IMPORTANT)
On commence gros, on raffine jusqu'à erreur < tolérance :
```
1. Calculer I₁ avec n intervalles
2. Calculer I₂ avec 2n intervalles
3. Erreur estimée ≈ |I₂ - I₁| / (2ᵖ - 1)  (p = ordre)
4. Si erreur > tol → doubler n et recommencer
```

> 📍 **Dans le code** : `integration/newton_cotes.py` → `adaptive_newton_cotes()`

---

### 4.2 Quadrature de Gauss-Legendre (LA PLUS PRÉCISE PAR POINT)

#### Idée géniale
Au lieu de fixer les nœuds (équidistants), **on CHOISIT les nœuds ET les poids** pour être exact sur polynômes de degré maximal.

**n points → Exact pour polynômes jusqu'au degré 2n-1 !**

#### Nœuds et poids (précalculés pour n=1 à 10)
```
n=1 : x=[0]              w=[2]                    (point milieu)
n=2 : x=[±1/√3]          w=[1, 1]                 (trapèzes amélioré)
n=3 : x=[0, ±√(3/5)]     w=[8/9, 5/9, 5/9]       (Simpson amélioré)
n=4 : x=[±√((3-2√6/5)/7), ±√((3+2√6/5)/7)]  w=[...]  (exact degré 7)
...
```

#### Transformation [a,b] → [-1,1]
```
∫ₐᵇ f(x)dx = (b-a)/2 ∫₋₁¹ f( (b-a)t/2 + (a+b)/2 ) dt
```

#### Pour n > 10 : Algorithme de Golub-Welsch
- Nœuds = valeurs propres de matrice tridiagonale de Jacobi
- Poids = composantes premières des vecteurs propres (au carré)
- Stable, O(n²)

#### Version Composite / Adaptive
Divise [a,b] en sous-intervalles, applique Gauss sur chacun.

> 📍 **Dans le code** : `integration/gauss_legendre.py` → `gauss_legendre_quadrature()`, `golub_welsch()`, `adaptive_gauss_legendre()`

---

### 4.3 Intégration de Romberg (EXTRAPOLATION DE RICHARDSON) ⭐

#### Idée : Améliorer les trapèzes par extrapolation
On calcule trapèzes avec h, h/2, h/4, h/8... et on élimine les termes d'erreur.

**Tableau de Romberg R(k, j) :**
```
R(k, 0) = Trapèzes composite avec 2ᵏ intervalles
R(k, j) = R(k, j-1) + (R(k, j-1) - R(k-1, j-1)) / (4ʲ - 1)   ← Extrapolation Richardson
```

#### Pourquoi ça marche ?
Erreur trapèzes composite : E(h) = c₁h² + c₂h⁴ + c₃h⁶ + ...
- R(k,0) = O(h²)
- R(k,1) = O(h⁴)  (terme h² éliminé)
- R(k,2) = O(h⁶)  (termes h², h⁴ éliminés)
- **R(k,k) = O(h²ᵏ⁺²)** → Convergence **SPECTRALE** pour fonctions lisses !

#### Critère d'arrêt adaptatif
On regarde la diagonale R(k,k) :
```
Si |R(k,k) - R(k-1,k-1)| < tol → CONVERGÉ
```

#### Gestion des singularités
Si f'(x) infini en a ou b (ex: √x en 0) → Romberg standard lent.
**Solution** : Subdiviser aux singularités connues, appliquer Romberg sur chaque morceau régulier.

> 📍 **Dans le code** : `integration/romberg.py` → `romberg_tableau()`, `romberg_integrate()`, `romberg_adaptive_singular()`

---

### 4.4 Quadrature de Clenshaw-Curtis (Alternative à Gauss)

Nœuds = points de Chebyshev, poids calculés via FFT (cosinus).
Avantage : Réutilise les évaluations si on raffine (imbrication).
Convergence spectrale pour fonctions lisses.

---

## 5. ANALYSE D'ERREUR & CHOIX DES MÉTHODES 🎯

### 5.1 Pipeline Complet : Interpolation × Intégration

```
Données (xᵢ, yᵢ) 
    → INTERPOLATION → L(x) continue (spline, Lagrange, etc.)
    → INTÉGRATION → ∫₀¹ L(x)dx ≈ I
    → GINI = 1 - 2I
```

**Deux sources d'erreur :**
1. **Erreur d'interpolation** : ||L - L_exact||∞
2. **Erreur de quadrature** : |∫L - ∫L_exact| ≤ ||L - L_exact||∞

Erreur totale sur Gini ≈ 2 × (erreur interpolation + erreur quadrature)

---

### 5.2 Résultats Expérimentaux (France, 11 points)

| Interpolation | Quadrature | Gini | Erreur rel. | Temps |
|---------------|------------|------|-------------|-------|
| **Spline Naturel** | **Romberg** | **0.2930** | **0.03%** | Rapide |
| Spline Naturel | Gauss-Legendre 5 | 0.2930 | 0.04% | Rapide |
| Spline Not-a-knot | Romberg | 0.2929 | 0.07% | Rapide |
| Spline Monotone | Romberg | 0.2931 | 0.05% | Rapide |
| Lagrange (équidistant) | Romberg | 0.2952 | 0.75% | Lent |
| Newton | Romberg | 0.2952 | 0.75% | Lent |
| Chebyshev | Romberg | 0.2933 | 0.10% | Rapide |

**Meilleur combo : Spline Naturel + Romberg** (ou Spline Monotone + Romberg)

**Visualisation** : Voir figure `figures/pipeline_comparison.png` (Top 10 combinaisons pour USA n=6 + heatmap complète interp × quad)

> 📍 **Voir** : `project_report.md` tableaux complets, `gini/pipeline.py` → `compare_all_methods()`

---

### 5.3 Analyse Multi-Pays

| Pays | Points | Meilleur Gini | WB Officiel | Erreur | IC 95% Bootstrap |
|------|--------|---------------|-------------|--------|------------------|
| France | 11 | 0.2930 | 0.293 | 0.03% | [0.289, 0.297] |
| USA | 6 | 0.3982 | 0.398 | 0.05% | [0.382, 0.414] |
| Brésil | 11 | 0.5289 | 0.529 | 0.02% | [0.515, 0.543] |
| Suède | 11 | 0.2881 | 0.288 | 0.03% | [0.282, 0.294] |
| Af. Sud | 6 | 0.6298 | 0.630 | 0.03% | [0.598, 0.662] |

**Tous dans l'intervalle de confiance 95% !** ✓

**Visualisation** : Voir figure `figures/multi_country.png` (4 panneaux : barres Gini calc/officiel, erreur%, courbes Lorenz 5 pays superposées, erreur vs nb points)

---

### 5.4 Quantification d'Incertitude (Bootstrap)

**Bootstrap non-paramétrique (1000 itérations) :**
1. Rééchantillonner avec remise les points (xᵢ, yᵢ)
2. Trier, forcer (0,0) et (1,1)
3. Refaire tout le pipeline → Gini*
4. Répéter 1000 fois
5. IC 95% = percentiles 2.5% et 97.5%

**BCa (Bias-Corrected and Accelerated) :** Correction du biais et de l'asymétrie.

**Analyse de sensibilité (ANOVA) :**
- Variance due aux **données** (bruit mesure) : ~60%
- Variance due à l'**interpolation** : ~30%
- Variance due à la **quadrature** : ~10%

**Visualisation** : Voir figure `figures/bootstrap_uncertainty.png` (histogramme + IC 95% à gauche, sensibilité locale par point à droite)

> 📍 **Dans le code** : `gini/uncertainty.py` → `bootstrap_gini()`, `sensitivity_analysis()`

---

## 6. LIMITATIONS & AMÉLIORATIONS ⚠️

### 6.1 Limitations Actuelles

| Limitation | Impact | Gravité |
|------------|--------|---------|
| **Peu de points** (6 pour USA/ZAF) | Erreur interpolation domine | ⭐⭐⭐ |
| **Pas de convexité garantie** (sauf spline monotone) | L'' peut être négatif localement | ⭐⭐ |
| **Bootstrap suppose i.i.d.** | Points déciles corrélés en réalité | ⭐⭐ |
| **Pas de modèle paramétrique** | Pas d'extrapolation hors [0,1] | ⭐ |
| **Romberg lent si singularité** | L'(0) ou L'(1) infini possible | ⭐ |

### 6.2 Améliorations Proposées

1. **Spline Convexe Monotone** (Hyman 1983) : Garantit L'' ≥ 0 + L' ≥ 0
2. **Modèle Paramétrique** : L(x) = xᵃ / (xᵃ + (1-x)ᵃ)¹/ᵃ (Kakwani) ou Beta
3. **Bootstrap Bloc / Paramétrique** : Respecte la corrélation entre déciles
4. **Intégration Exacte du Spline** : `spline.integral()` analytique (O(n), exact !)
   - Déjà implémenté dans `splines.py` ligne 282 !
   - Élimine **toute** erreur de quadrature
5. **Nœuds Adaptatifs** : Plus de points où courbure forte (`adaptive_spline_nodes()`)
6. **Validation Croisée** : Leave-one-out pour choisir meilleure méthode

> 📍 **Intégration exacte du spline** : `interpolation/splines.py` → `integral()` ligne 282

---

## 7. OÙ TROUVER LES FIGURES 📁

### Dossier : `figures/` (généré par `generate_figures.py`)

| Figure | Contenu | Utilité Présentation |
|--------|---------|---------------------|
| `runge_phenomenon.png` | Lagrange équidistant vs Chebyshev vs Spline pour f(x)=1/(1+25x²) degrés 5,10,15,20 | Montrer POURQUOI splines/Chebyshev évitent Runge |
| `lebesgue_constant.png` | Λₙ vs n pour équidistants vs Chebyshev + ratio | Stabilité numérique, gain Chebyshev |
| `lorenz_interpolations.png` | Courbe Lorenz France : Lagrange, Newton, Spline naturel, Spline monotone + zoom | Comparer interpolations sur données réelles |
| `integration_convergence.png` | Convergence Newton-Cotes (Trapèzes/Simpson/Boole), Gauss-Legendre, Romberg, coût vs précision | Justifier choix Romberg/Gauss |
| `multi_country.png` | 4 sous-graphes : barres Gini calc/officiel, erreur%, courbes Lorenz 5 pays, erreur vs nb points | Résultats principaux multi-pays |
| `bootstrap_uncertainty.png` | Histogramme bootstrap 1000 itérations + IC 95% + sensibilité locale par point | Incertitude & sensibilité |
| `pipeline_comparison.png` | Top 10 combinaisons interp×quad (USA n=6) + heatmap erreurs | Justifier choix méthode optimale |

### Générer les figures
```bash
cd /home/alil/Documents/ENSTAB/CALC SC/the presentation
python generate_figures.py
```

> Si le script n'existe pas, les figures sont dans le rapport `project_report.md` (sections "Figures" avec descriptions)

---

## 8. PLAN FINAL DE LA PRÉSENTATION (10 MIN) ⏱️

### Structure Recommandée

| Temps | Slide | Contenu Clé | Mots-clés à Dire |
|-------|-------|-------------|------------------|
| **0:00-0:45** | 1. Titre | Nom, sujet, plan | "Interpolation & intégration numérique pour l'indice de Gini" |
| **0:45-1:30** | 2. Problème | Gini = 1-2∫L, données discrètes seulement | "On a 6-11 points, faut reconstruire L(x) et intégrer" |
| **1:30-2:30** | 3. Données | Tableau 5 pays, courbe Lorenz France | "Données Banque Mondiale/INSEE, déciles/quintiles" |
| **2:30-4:30** | 4. Interpolation | **Lagrange/Runge → Chebyshev → Newton → SPLINES** | "Polynôme global = Runge. Splines = local, C², O(h⁴), Thomas O(n)" |
| **4:30-5:00** | 5. Spline Monotone | Fritsch-Carlson, garantie L'≥0 | "CRUCIAL : Lorenz doit être croissante" |
| **5:00-6:30** | 6. Intégration | Newton-Cotes → Gauss-Legendre → **Romberg** | "Romberg = Richardson sur trapèzes, convergence spectrale O(h²ᵏ)" |
| **6:30-7:30** | 7. Pipeline & Résultats | Tableau comparatif, multi-pays | "Meilleur : Spline Naturel + Romberg. Erreur < 0.1% partout" |
| **7:30-8:30** | 8. Incertitude | Bootstrap 1000, IC 95%, Sensibilité | "Tous Gini officiels dans IC. Données = 60% variance" |
| **8:30-9:15** | 9. Limitations | Points rares, convexité, bootstrap i.i.d. | "6 points pour USA/ZAF limite. Spline convexe serait mieux" |
| **9:15-10:00** | 10. Conclusion | Résumé + perspectives | "Pipeline robuste, réutilisable. Prochaines étapes : paramétrique, CV" |

### Slides "Secours" (si questions)
- Tableau détaillé erreurs par méthode
- Schéma algorithme de Thomas
- Formule extrapolation Richardson
- Code spline.integral() exact

---

## 9. QUESTIONS PROBABLES DU PROF 🎓

### Questions Techniques (Méthodes)

| Question | Réponse Clé |
|----------|-------------|
| **"Pourquoi pas Lagrange équidistant ?"** | Phénomène de Runge : oscillations aux bords, divergence pour n grand. Preuve : f(x)=1/(1+25x²). |
| **"Pourquoi spline et pas polynôme global ?"** | Local (changement 1 point n'affecte que voisinage), C² garanti, O(h⁴), résolution tridiagonale O(n). |
| **"C'est quoi l'algorithme de Thomas ?"** | Résolution système tridiagonal en O(n) : forward sweep (élimination) + backward substitution. |
| **"Différence spline naturel / clampé / not-a-knot ?"** | Naturel : M₀=Mₙ=0 (libre). Clampé : dérivées imposées aux bords. Not-a-knot : S''' continu aux nœuds 1 et n-1 (premier/dernier morceau = même polynôme). |
| **"Pourquoi spline MONOTONE pour Lorenz ?"** | Lorenz doit être croissante (L'≥0). Splines standards peuvent osciller → dérivée négative → Gini faux. Fritsch-Carlson garantit monotonie. |
| **"Ordre de convergence du spline cubique ?"** | O(h⁴) en norme L∞ pour fonctions C⁴. Preuve : erreur = -h⁴/384 f⁽⁴⁾(ξ) + o(h⁴). |
| **"Comment marche Romberg ?"** | Tableau R(k,j). R(k,0)=trapèzes 2ᵏ intervalles. R(k,j)=R(k,j-1)+(R(k,j-1)-R(k-1,j-1))/(4ʲ-1). Diagonale R(k,k) = O(h²ᵏ⁺²). |
| **"Pourquoi Gauss-Legendre exact degré 2n-1 ?"** | n nœuds + n poids = 2n degrés de liberté. Orthogonalité polynômes Legendre → moment conditions. |
| **"C'est quoi l'extrapolation de Richardson ?"** | Si A(h) = A_exact + c hᵖ, alors A_exact ≈ (2ᵖ A(h/2) - A(h))/(2ᵖ - 1). Élimine terme dominant. |
| **"Pourquoi 4ʲ dans Romberg ?"** | Trapèzes : erreur ~ h². Raffinement h→h/2 → facteur 4. Pour Simpson (erreur h⁴) ce serait 16. |

---

### Questions sur l'Application (Gini)

| Question | Réponse Clé |
|----------|-------------|
| **"Pourquoi Gini = 1 - 2∫L ?"** | Aire sous diagonale = 0.5. Aire sous Lorenz = ∫L. Aire entre les deux = 0.5 - ∫L. Gini = 2 × (0.5 - ∫L) = 1 - 2∫L. |
| **"Vos résultats sont-ils fiables ?"** | Oui : erreur < 0.1% sur France (11 pts), < 0.1% sur Brésil (11 pts). USA/ZAF (6 pts) erreur ~0.05% mais IC 95% plus large. Tous Gini officiels dans IC bootstrap. |
| **"Quelle est la source d'erreur principale ?"** | **Interpolation** (surtout avec peu de points). Quadrature Romberg erreur ~1e-12 négligeable. Bootstrap montre 60% variance due aux données, 30% interpolation, 10% quadrature. |
| **"Pourquoi bootstrap non-paramétrique ?"** | Pas de modèle paramétrique supposé. Rééchantillonne les observations (déciles/quintiles) avec remise. Donne IC sans hypothèse de distribution. |
| **"Le bootstrap est-il valide ici ?"** | Attention : déciles ne sont PAS i.i.d. (corrélés, sommes à 1). Bootstrap standard sous-estime variance. Bootstrap paramétrique ou bloc serait mieux. |
| **"Comment gèreriez-vous des données brutes (microdata) ?"** | Pas besoin d'interpolation ! Calcul direct Gini = ΣᵢΣⱼ |xᵢ-xⱼ| / (2n²μ). Ou kernel density estimation pour L(x) lisse. |
| **"Peut-on intégrer le spline EXACTEMENT ?"** | **OUI !** C'est implémenté : `spline.integral()` ligne 282 `splines.py`. Intégrale analytique polynôme degré 3 par morceau. Élimine TOUTE erreur quadrature. |

---

### Questions "Pièges" / Approfondissement

| Question | Réponse Clé |
|----------|-------------|
| **"Condition de C² pour spline ?"** | Continuité de la 2ème dérivée aux nœuds : S''(xᵢ⁻) = S''(xᵢ⁺). Donne équations tridiagonales. |
| **"Matrice tridiagonale toujours inversible ?"** | Oui pour spline naturel (diagonalement dominante stricte). Pour clampé/not-a-knot aussi sous conditions légères sur hᵢ. |
| **"Erreur quadrature vs erreur interpolation ?"** | Erreur totale ≤ Erreur_interp + Erreur_quad. Si quadrature exacte (spline.integral()), erreur totale = Erreur_interp seulement. |
| **"Nœuds Chebyshev vs équidistants pour spline ?"** | Splines n'utilisent PAS les nœuds de Chebyshev (nœuds = données données). Chebyshev utile pour Lagrange global. Pour splines, nœuds adaptatifs selon courbure (`adaptive_spline_nodes()`). |
| **"Complexité temporelle pipeline complet ?"** | Interpolation spline : O(n) (Thomas). Intégration Romberg : O(2ᵏ) évaluations. Total ~ms pour n=11. |
| **"Pourquoi pas Simpson au lieu de Romberg ?"** | Simpson O(h⁴) fixe. Romberg adaptatif : ordre arbitraire, arrêt auto, convergence spectrale pour fonctions lisses. |
| **"Golub-Welsch pour Gauss-Legendre ?"** | Nœuds = valeurs propres matrice Jacobi tridiagonale. Poids = 2×(premier composant vecteur propre)². Stable, généralise à n quelconque. |

---

## 🎯 RÉSUMÉ EN 3 POINTS POUR LA FIN

1. **Problème résolu** : Pipeline robuste Interpolation (Spline Monotone O(h⁴)) + Intégration (Romberg spectral) → Gini précis < 0.1% erreur
2. **Rigueur numérique** : Bootstrap 1000 itérations → IC 95% valident résultats. Analyse sensibilité identifie sources erreur.
3. **Code réutilisable** : Architecture modulaire (Interpolation / Intégration / Pipeline / Incertitude), extensible à d'autres problèmes.

---

## 📝 CHECKLIST AVANT PRÉSENTATION

- [ ] Générer figures : `python generate_figures.py`
- [ ] Tester pipeline : `python -m gini.pipeline`
- [ ] Vérifier temps : chronométrer à blanc (viser 9min30)
- [ ] Préparer slides "secours" (tableau erreurs, schéma Thomas, formule Richardson)
- [ ] Relire `project_report.md` pour détails techniques si question pointue
- [ ] Avoir l'URL GitHub / repo prêt si demandé

---

**BONNE CHANCE ! 🍀 Tu as tout le matériel, le code marche, les résultats sont solides. Explique simplement, montre les équations clés, et assume les limitations honnêtement.**

---

*Guide généré à partir du codebase complet : `interpolation/*.py`, `integration/*.py`, `gini/*.py`, `project_report.md`, `REPARTITION_TRAVAIL.md`*