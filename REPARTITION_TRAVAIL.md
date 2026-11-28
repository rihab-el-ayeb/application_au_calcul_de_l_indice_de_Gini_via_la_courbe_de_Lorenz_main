# Répartition du Travail — Équipe de 4 Étudiants

## Sujet : Calcul de l'Indice de Gini par Interpolation et Intégration Numérique

---

## 🎯 Objectif Global

Construire un pipeline numérique complet :
```
Données réelles (Banque Mondiale/INSEE)
    → Interpolation (Lagrange, Newton, Splines)
    → Intégration (Simpson, Gauss, Romberg)
    → Indice de Gini + Analyse d'erreur + Incertitude (Bootstrap)
```

---

## 👥 Répartition par Rôle

### 📊 **Étudiant 1 — Données & Interpolation Classique**
**Responsabilités :**
- Récupération données réelles (API World Bank, INSEE)
- Implémentation Lagrange (forme standard + barycentrique)
- Implémentation Newton (différences divisées)
- Étude du **phénomène de Runge** sur données Lorenz
- Comparaison nœuds équidistants vs Chebyshev

**Fichiers à créer :**
```
data/fetch_worldbank.py       # API World Bank
interpolation/lagrange.py     # Lagrange + barycentrique
interpolation/newton.py       # Newton différences divisées
analysis/runge_analysis.py    # Démonstration Runge sur Lorenz
```

**Résultats attendus :**
- Tableau comparatif Lagrange/Newton sur 5 pays
- Graphique phénomène de Runge (oscillations aux bornes)
- Erreur vs Gini officiel pour chaque méthode

---

### 📈 **Étudiant 2 — Splines Cubiques & Stabilité**
**Responsabilités :**
- Implémentation splines cubiques (naturel, clampé, not-a-knot)
- Algorithme de Thomas (résolution tridiagonale O(n))
- Nœuds de Chebyshev + constante de Lebesgue
- Splines monotones (Fritsch-Carlson)
- Analyse de stabilité (nombre de condition)

**Fichiers à créer :**
```
interpolation/splines.py          # Splines naturelles, clampées, not-a-knot
interpolation/chebyshev.py        # Nœuds Chebyshev + Lebesgue
interpolation/monotone_spline.py  # Fritsch-Carlson
analysis/stability_analysis.py    # Nombre de condition, convergence
```

**Résultats attendus :**
- Preuve convergence O(h⁴) pour splines
- Comparaison 3 types de conditions aux limites
- Démonstration supériorité splines vs polynômes globaux

---

### 🔢 **Étudiant 3 — Intégration Numérique**
**Responsabilités :**
- Newton-Cotes : Rectangle, Trapèzes, Simpson (composite)
- Gauss-Legendre ordres 1 à 5 (nœuds/poids précalculés)
- **Romberg** : extrapolation de Richardson adaptative
- Clenshaw-Curtis (bonus)
- Étude convergence et comparaison efficacité

**Fichiers à créer :**
```
integration/newton_cotes.py       # Rectangle, Trapèzes, Simpson
integration/gauss_legendre.py     # Gauss-Legendre 1-5
integration/romberg.py            # Tableau Romberg adaptatif
integration/clenshaw_curtis.py    # Clenshaw-Curtis (optionnel)
analysis/integration_convergence.py # Convergence vs ordre
```

**Résultats attendus :**
- Tableau de Romberg complet affiché
- Comparaison erreur vs nb évaluations fonction
- Démonstration ordre 4 (Simpson), 2n+1 (Gauss)

---

### 🔗 **Étudiant 4 — Pipeline Gini, Incertitude & Présentation**
**Responsabilités :**
- Pipeline bout-en-bout : `GiniPipeline` class
- Bootstrap pour IC 95% (1000 itérations)
- Analyse de sensibilité (quelle méthode contribue à l'erreur)
- Comparaison multi-pays (France, USA, Brésil, Suède, ZAF)
- **Présentation orale 10 min** (slides + démo live)
- Rapport final (LaTeX/Markdown → PDF)

**Fichiers à créer :**
```
gini/pipeline.py              # Pipeline complet
gini/uncertainty.py           # Bootstrap + propagation erreur
analysis/sensitivity.py       # ANOVA sur choix méthodes
analysis/multi_country.py     # 5 pays comparaison
presentation/slides.md        # Slides présentation (10 min)
```

**Résultats attendus :**
- Gini France = 0.2935 ± 0.0018 (IC 95% : [0.290, 0.297])
- Tableau sensibilité : interpolation domine (10× intégration)
- Slides : Problème → Méthodes → Résultats → Limites → Améliorations

---

## 📅 Planning Détaillé (J-5 à Lundi)

| Jour | Étudiant 1 | Étudiant 2 | Étudiant 3 | Étudiant 4 | Sync |
|------|------------|------------|------------|------------|------|
| **J-5 (Aujourd'hui)** | API World Bank, données 5 pays | Structure splines, Thomas algo | Newton-Cotes de base | Architecture pipeline, interfaces | **19h** Point données |
| **J-4** | Lagrange + Newton + Runge | Splines 3 types + Chebyshev | Gauss-Legendre + Romberg | Bootstrap + multi-pays | **19h** Interfaces OK |
| **J-3** | Tests + graphiques Runge | Convergence O(h⁴) + stabilité | Tableau Romberg + convergence | Intégration complète pipeline | **19h** Résultats bruts |
| **J-2** | Finalisation interpolation | Finalisation splines | Finalisation intégration | Sensibilité + tableaux finaux | **19h** Tout intégré |
| **J-1** | Relecture croisée code | Relecture croisée code | Relecture croisée code | Slides + répétition orale | **19h** Répétition |
| **Lundi** | **Présentation 10 min + Remise rapport** | | | | |

---

## 🔌 Interfaces Communes (À Définir Aujourd'hui)

```python
# interpolation/__init__.py
def interpolate(x_data, y_data, method='spline_natural'):
    """
    Returns a callable L(x) that evaluates the interpolant.
    Methods: 'lagrange', 'newton', 'spline_natural', 'spline_clamped',
             'spline_notaknot', 'chebyshev'
    """
    pass

# integration/__init__.py
def integrate(f, a=0, b=1, method='romberg', tol=1e-10):
    """
    Returns (integral_value, error_estimate).
    Methods: 'simpson', 'gauss_legendre_4', 'romberg', 'clenshaw_curtis'
    """
    pass

# gini/pipeline.py
class GiniPipeline:
    def __init__(self, interp_method='spline_natural', quad_method='romberg'):
        pass
    def fit(self, x_data, y_data): ...
    def compute_gini(self): ...  # returns (gini, error_est)
```

---

## ✅ Checklist de Validation (Chacun vérifie)

- [ ] **Code** : Fonctionne sur données France (11 points) + Brésil (11) + USA (6)
- [ ] **Tests** : `pytest` passe sur cas connus (polynômes, fonctions test)
- [ ] **Erreurs** : Bornes théoriques respectées (Runge, convergence h⁴, etc.)
- [ ] **Perf** : < 10ms par calcul Gini (spline + Romberg)
- [ ] **Doc** : Docstrings complètes, exemples dans `__main__`

---

## 📝 Livrables Finaux (Lundi Matin)

| Livrable | Format | Responsable |
|----------|--------|-------------|
| **Rapport complet** | PDF (15-20 pages) | Étudiant 4 (tous contribuent) |
| **Présentation orale** | 10 min + 2 min questions | Étudiant 4 (tous présentent) |
| **Code source** | Dossier Git/zip organisé | Tous (propre, commenté) |
| **Notebooks d'analyse** | .ipynb ou .py exécutables | Selon spécialité |

---

## 💡 Conseils pour Briller

1. **Montrez le phénomène de Runge** visuellement (graphique oscillations)
2. **Affichez un tableau de Romberg** complet en live
3. **Comparez 30 combinaisons** (6 interp × 5 int) en heatmap
4. **Bootstrap IC 95%** = incertitude statistique ≈ erreur numérique
5. **Proposez l'amélioration hybride** (spline monotone adaptatif + Clenshaw-Curtis)

---

## 📞 Communication

- **Canal principal** : Discord/WhatsApp groupe
- **Code** : Partage via GitHub/GitLab ou dossier partagé
- **Réunions sync** : 19h chaque soir (15 min max)
- **Urgence** : Appel direct

---

*Bon courage à tous ! L'originalité (Gini réel) + rigueur math (bornes erreur) + code propre = excellente note.*