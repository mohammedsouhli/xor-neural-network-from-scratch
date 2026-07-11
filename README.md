# XOR Neural Network — From Scratch (NumPy)

Mini réseau de neurones **2 → 3 → 1** implémenté entièrement à partir de zéro
avec NumPy, Matplotlib et SciPy — sans framework de deep learning (pas de
TensorFlow, pas de PyTorch). Le réseau apprend le problème **XOR**, un cas
d'école non linéairement séparable.

Projet final — cours *Python pour l'IA*.

## Contenu

- **`reseau_neurones_xor.py`** — code source complet et commenté :
  - fonctions d'activation (ReLU, Sigmoid, Tanh, Leaky ReLU, Softplus, ELU) et leurs dérivées
  - visualisation comparative des activations
  - forward propagation, fonction de perte (MSE), backpropagation manuelle
  - entraînement sur le XOR "propre" (4 points)
  - génération d'un dataset XOR bruité, séparation train/test
  - évaluation : accuracy, precision, recall, F1, matrice de confusion, courbe ROC/AUC
  - étude de l'influence des hyperparamètres (learning rate, taille de la couche cachée, fonction d'activation)
- **`rapport.pdf`** — rapport complet (introduction, théorie, résultats, analyse)
- **`presentation.pptx`** — support de présentation (5-10 min)
- **`figures/`** — toutes les figures générées par le script
- **`results.json`** — métriques et résultats numériques de la dernière exécution

## Exécuter le projet

```bash
pip install numpy matplotlib scipy
python reseau_neurones_xor.py
```

Le script régénère toutes les figures dans `figures/` et écrit `results.json`
à la racine du projet.

## Résultats clés

| Métrique | Valeur |
|---|---|
| Accuracy (test, XOR bruité) | 0.850 |
| Precision | 0.789 |
| Recall | 0.882 |
| F1-score | 0.833 |
| AUC | 0.909 |

Le XOR propre (4 points) est appris de façon quasi parfaite (loss finale
≈ 0.0002). Sur la version bruitée (σ=0.25, 4% de labels erronés, 400 points,
split 80/20), le modèle généralise correctement malgré le bruit.

## Outils

Python 3, NumPy, Matplotlib, SciPy.
