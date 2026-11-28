# Projet Calcul Scientifique : Interpolation & Intégration
## Application à l'Indice de Gini et la Courbe de Lorenz

**Équipe :** 4 Étudiants (ENSTAB)
**Date :** 30 Novembre 2026
**Enseignante :** Mme Yosra

---

## 1. Introduction & Problématique
- **Objectif :** Estimer l'inégalité des revenus (Indice de Gini) à partir de données discrètes.
- **Données :** Parts cumulées de la population ($x$) et du revenu ($y$) (Banque Mondiale).
- **Problème Mathématique :**
    1. **Interpolation :** Reconstruire la courbe de Lorenz $L(x)$ à partir de points $(x_i, y_i)$.
    2. **Intégration :** Calculer $G = 1 - 2 \int_0^1 L(x) dx$.
- **Contraintes :** Monotonie, convexité, précision numérique.

---

## 2. Méthodes d'Interpolation Étudiées
- **Lagrange & Newton :**
    - Polynômes de haut degré.
    - Problème : Phénomène de Runge (oscillations aux bords).
- **Splines Cubiques (C²) :**
    - Naturel, Clampé, Not-a-Knot.
    - Avantage : Lissage, pas d'oscillations globales.
- **Nœuds de Chebyshev :**
    - Réduction de l'erreur d'interpolation polynomiale.
- **Splines Monotones (Fritsch-Carlson) :**
    - Indispensable pour respecter la physique des données (Lorenz est croissante).

---

## 3. Méthodes d'Intégration Numérique
- **Newton-Cotes (Trapèzes, Simpson, Boole) :**
    - Méthodes composites adaptatives.
    - Étude de l'erreur $O(h^p)$.
- **Quadrature de Gauss-Legendre :**
    - Optimisation des nœuds et des poids.
    - Précision maximale pour un nombre d'évaluations donné.
- **Méthode de Romberg :**
    - Extrapolation de Richardson sur la règle des trapèzes.
    - Convergence très rapide pour les fonctions lisses.

---

## 4. Résultats & Analyse
- **Comparaison :** Spline Cubique + Romberg donne la meilleure précision (< 0.1% d'erreur).
- **Phénomène de Runge :** Visualisation de l'échec de Lagrange pour $n > 10$ sur les quintiles.
- **Stabilité :** Analyse via la constante de Lebesgue (Chebyshev divise $\Lambda_n$ par un facteur important).
- **Incertitude :** Utilisation du **Bootstrap** pour donner un intervalle de confiance à 95% (ex: France [0.28, 0.31]).

---

## 5. Limites et Améliorations
- **Limites :** 
    - Faible nombre de points (quintiles) limite la précision des splines.
    - Sensibilité au bruit des données d'enquête.
- **Améliorations :**
    - Utilisation de modèles paramétriques (Pareto, Kakwani) combinés aux splines.
    - Régression isotone pour traiter les données aberrantes.

---

## 6. Conclusion
- Choix optimal : **Splines Cubiques Monotones**.
- Outil développé : Pipeline Python modulaire et extensible.
- Validation : Cohérence avec les indices officiels de la Banque Mondiale.
