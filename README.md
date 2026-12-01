# uncertainty-aware-cnn
CNN entraîné sur Fashion-MNIST dont l'incertitude est quantifiée par MC Dropout et entropie prédictive. Le modèle repère ses propres erreurs (AUROC 0,92), atteint 98,7 % d'accuracy sur les 80 % de cas les plus sûrs et devient nettement plus incertain sur des données jamais vues (MNIST). TensorFlow, scikit-learn.
