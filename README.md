# Wine Quality : KNN vs SVM vs MLP

Comparaison de trois algorithmes de classification (**KNN**, **SVM**, **réseau de neurones MLP**) pour prédire si un vin blanc est « bon » (note ≥ 7) à partir de 11 mesures physico-chimiques.

Le projet ne s'arrête pas au meilleur score : il cherche **quel modèle choisir selon la situation** (peu de données, mesures bruitées, classe rare, vitesse).

🌐 **Site interactif** : `https://<utilisateur>.github.io/<repo>/` (après activation de GitHub Pages, voir plus bas)

## Contenu

| Dossier / fichier | Rôle |
|---|---|
| `index.html` | Site storytelling interactif : données, pièges, schémas animés (pipeline, KNN, SVM, MLP), labo, jeu humain contre machine, stress tests, verdict. Une seule page, aucune dépendance. |
| `notebook/wine_quality_comparaison.ipynb` | Analyse complète, exécutée : nettoyage, GridSearchCV, métriques, stress tests, conclusion. |
| `apps/interface.py` | Interface Streamlit simple : un bouton par modèle, un réglage, comparaison automatique. |
| `apps/autoadvisor.py` | Auto-Advisor : importe n'importe quel CSV, détecte les pièges, compare les 3 modèles et rédige un verdict + rapport HTML. |
| `apps/app.py` | Démo Streamlit : jeu humain contre IA et stress test en direct. |
| `site_src/` | Scripts qui régénèrent `index.html` à partir des données. |
| `data/jusquality.csv` | Jeu de données (4 898 vins blancs). |

## Installation

```bash
pip install -r requirements.txt
```

## Lancer

```bash
# Notebook
cd notebook
jupyter notebook wine_quality_comparaison.ipynb

# Applications Streamlit (depuis la racine du repo)
streamlit run apps/interface.py
streamlit run apps/autoadvisor.py
streamlit run apps/app.py
```

Le site `index.html` s'ouvre directement dans un navigateur.

## Méthode

1. **Nettoyage** : 937 doublons supprimés (19 %), colonne `quality_raw` supprimée (fuite de données : elle contient la réponse), colonne constante `red_white` retirée. Il reste 3 961 vins.
2. **Découpage** stratifié : 75 % entraînement (2 970), 25 % test (991).
3. **Standardisation** dans un `Pipeline` (apprise sur l'entraînement uniquement).
4. **GridSearchCV** à 5 plis, critère F1 (classes déséquilibrées : 21 % de bons vins).
5. **Évaluation** sur le test : accuracy, précision, recall, F1, ROC-AUC.
6. **Stress tests** : bruit sur les mesures, fraction des données d'entraînement, déséquilibre extrême, vitesse.

## Résultats (jeu de test, 991 vins)

| Modèle | Réglage retenu | Accuracy | F1 | ROC-AUC |
|---|---|---|---|---|
| KNN | k = 3, pondéré par la distance | 0,818 | 0,508 | 0,795 |
| SVM | RBF, C = 20, gamma = 0,3 | 0,810 | 0,497 | 0,785 |
| MLP | couches (64, 32) | **0,838** | **0,514** | **0,842** |
| Règle « alcool > médiane » | 1 variable | 0,672 | 0,496 | 0,779 |

Référence « toujours mauvais » : 79,2 % d'accuracy, F1 = 0.

## Quel modèle selon la situation ?

| Situation | Choix | Pourquoi |
|---|---|---|
| Beaucoup de données, meilleur classement | MLP | ROC-AUC 0,84 |
| Très peu de données (5 %) | KNN | ROC-AUC 0,67 contre 0,57 pour le MLP |
| Prédiction très rapide | MLP | ≈ 1,7 ms pour 1 000 vins (KNN ≈ 32, SVM ≈ 103) |
| Mesures bruitées | KNN ou MLP | le SVM tombe à F1 ≈ 0,19 avec un bruit fort |
| Classe très rare | aucun seul | pondération des classes, SMOTE ou seuil ajusté |

## À retenir

- Le **prétraitement** pèse plus que le choix du modèle : sans standardisation, le SVM tombe à F1 = 0.
- **Aucun modèle ne gagne partout** : la bonne question est « dans quelles conditions ? ».
- Une règle sur l'alcool seule atteint une AUC de 0,78 : les mesures chimiques ne disent pas tout du goût.

Limite : un seul découpage train/test, les petits écarts (ex. F1 de 0,497 à 0,514) ne sont pas significatifs.

## Publier le site avec GitHub Pages

1. Pousser ce repo sur GitHub.
2. *Settings → Pages → Build and deployment → Source : Deploy from a branch*, branche `main`, dossier `/ (root)`.
3. Le site est en ligne après une minute à l'adresse indiquée.

## Régénérer le site

```bash
cd site_src
python precompute.py ../data/jusquality.csv data.json
python build.py ../data/jusquality.csv
cp index.html ../index.html
```

## Données

*Wine Quality* (vins blancs « Vinho Verde »), P. Cortez, A. Cerdeira, F. Almeida, T. Matos, J. Reis, *Modeling wine preferences by data mining from physicochemical properties*, Decision Support Systems, 2009. Disponible sur l'UCI Machine Learning Repository (licence CC BY 4.0).
