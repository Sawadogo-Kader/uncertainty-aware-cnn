# Mon modèle sait-il quand il se trompe ?

Quantification de l'incertitude d'un réseau de neurones convolutif (CNN) avec **MC Dropout**, sur Fashion-MNIST.

## Objectif

Un modèle de classification ne devrait pas seulement prédire une classe : il devrait aussi indiquer **à quel point il est sûr**.
Ce projet vérifie que l'incertitude estimée permet de repérer les **erreurs** du modèle et les **données qu'il n'a jamais vues**.

## Méthode

1. **CNN** (2 blocs de convolution, Dropout) entraîné sur Fashion-MNIST : 60 000 images, 10 classes de vêtements.
2. **MC Dropout** : le Dropout reste actif à la prédiction ; 30 passages par image, probabilités moyennées.
3. **Entropie prédictive** comme mesure de l'incertitude (0 = sûr, log 10 ≈ 2,30 = complètement perdu).
4. **Prédiction sélective** : le modèle ne traite que les cas où il est sûr.
5. **Détection hors distribution** : test sur des chiffres manuscrits (MNIST), jamais vus à l'entraînement.

## Résultats

| Indicateur | Valeur |
|---|---|
| Accuracy sur le test (MC Dropout) | **93.2%** |
| Accuracy sur les 80 % de cas les plus sûrs | **98.8%** |
| Accuracy sur les 70 % de cas les plus sûrs | **99.5%** |
| AUROC : l'entropie repère les erreurs | **0.919** |
| AUROC : l'entropie repère les données inconnues | **0.830** |

### 1. Les erreurs sont plus incertaines

Entropie moyenne : **0.18** pour les prédictions justes, contre **0.80** pour les fausses.

![Entropie des prédictions justes et fausses](figures/entropie_justes_fausses.png)

### 2. En s'abstenant sur les cas douteux, le modèle devient plus fiable

En laissant de côté les 20 % de cas les plus incertains, l'accuracy passe de 93.2% à 98.8%.

![Prédiction sélective](figures/prediction_selective.png)

### 3. Niveaux de confiance

| Niveau | Part des cas | Accuracy |
|---|---|---|
| Très sûr | 25% | 100.0% |
| Sûr | 25% | 99.8% |
| Incertain | 25% | 98.2% |
| Très incertain | 25% | 74.8% |

### 4. Où le modèle se trompe

Les confusions portent surtout sur des vêtements visuellement proches :
- Chemise → T-shirt (89 erreurs)
- T-shirt → Chemise (84 erreurs)
- Manteau → Chemise (72 erreurs)

![Matrice de confusion](figures/matrice_confusion.png)
![Exemples](figures/exemples.png)

### 5. L'incertitude augmente sur des données inconnues

Entropie moyenne : **0.22** sur Fashion-MNIST, contre **0.79** sur MNIST.

![Détection hors distribution](figures/hors_distribution.png)

## Conclusion

L'entropie obtenue par MC Dropout distingue les prédictions fiables des prédictions douteuses. Elle permet au modèle de **s'abstenir quand il risque de se tromper** et de **signaler les données qui sortent de son domaine**, deux propriétés essentielles pour une IA digne de confiance.

## Limites et prochaines étapes

- Comparer avec les **Deep Ensembles**.
- Mesurer et corriger la **calibration** (ECE, temperature scaling).
- Tester sur des images en couleur (CIFAR-10).

## Lancer le projet

```bash
pip install tensorflow scikit-learn matplotlib jupyter
jupyter notebook
```

**Stack :** Python · TensorFlow / Keras · NumPy · scikit-learn · Matplotlib
