# dslr

## Quick Intro.

Pour chaque partie data, un notebook dédié est présent pour tester et visualiser rapidement sans passer par l'invite de commande

## Setup
uv est le package manager utilisé
```bash
uv sync #créer le .venv et installer les dépendances
```

## Data Analysis

### &rarr; notebooks/data_analysis.ipynb ou src/dslr/describe.py

Display toutes les informations des features numerqiues d'un fichier de données .csv

## Data Visualization

### &rarr; notebooks/data_visualization.ipynb

### Histogram &rarr; src/dslr/histogram.py

L'histogramme nous montre la distribution des 4 maisons sur une même matière. Cela permet de représenter visuellement les classes peut discriminantes et donc à faible valeur pour l'apprentissage.

### Scatter Plot &rarr; src/dslr/scatter_plot.py

Le Scatter plot (par pair) compare les matières deux à deux pour repérer celles qui sont similaires pour minimiser la redondance des features.

### Pair plot &rarr; src/dslr/pair_plot.py

Le Pair plot rassemble tous les plots avec les histogrammes en diagonale pour comparer toutes les données et mieux choisir nos futurs features.

## Logistic Regression

On entraîne un classifieur **one-vs-all** : 4 régressions logistiques (une par maison), chacune répond à « cet élève est-il de cette maison ? ». À la prédiction, on garde la maison avec la plus forte probabilité.

Les deux scripts sont **indépendants** : ils ne partagent aucun code, seul le fichier `weights.json` fait le lien entre eux.

### Entraînement &rarr; src/logreg_train.py

```bash
uv run src/logreg_train.py datasets/dataset_train.csv [gd|sgd|minibatch]
```

Lit le dataset, normalise les features (les valeurs manquantes sont remplacées par la moyenne), entraîne les 4 modèles puis affiche la précision sur le train.

Génère **`weights.json`** : les features utilisées, la moyenne et l'écart-type de normalisation, et les thetas de chaque maison.

Trois algos au choix (`gd` par défaut) :
- **gd** – Batch gradient descent : le gradient est calculé sur tous les élèves à chaque pas. Stable mais lent.
- **sgd** – Stochastic gradient descent : on met à jour les poids après chaque élève. Très rapide à converger, plus bruité.
- **minibatch** – Mini-batch gradient descent : mise à jour par paquets de 32 élèves. Le compromis entre les deux.

### Prédiction &rarr; src/logreg_predict.py

```bash
uv run src/logreg_predict.py datasets/dataset_test.csv weights.json
```

Recharge les poids, applique la même normalisation au dataset de test et prédit une maison par élève.

Génère **`houses.csv`** au format `Index,Hogwarts House`.
