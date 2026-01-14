# Projet MTH2329 : Génération de données synthétiques

**Auteur :** AFOMALE Komi David Frank
**Module :** Mathématiques pour l'Intelligence Artificielle 3 (MTH2329) - Niveau Master S3
**Année universitaire :** 2025–2026

---

## Contexte et Objectifs

Ce projet explore et compare deux méthodologies pour la génération de données synthétiques à partir d'un jeu de données simulé de courbes gaussiennes. L'objectif est double : réduire la dimensionnalité des données et modéliser leur distribution pour générer de nouveaux échantillons réalistes.

Les deux approches implémentées sont :
1.  **ACP + GMM** : Une approche classique utilisant l'Analyse en Composantes Principales (linéaire) couplée à un Modèle de Mélange Gaussien.
2.  **Autoencodeur + GMM** : Une approche basée sur l'apprentissage profond (non-linéaire) utilisant un Autoencodeur Dense pour l'apprentissage de représentation, également couplé à un GMM.

## Structure du Projet

L'organisation des fichiers suit une structure modulaire pour assurer la lisibilité et la reproductibilité :

```
AFOMALE_David_MTH2329_Projet/
│
├── projet_MTH2329.ipynb        # NOTEBOOK PRINCIPAL - Livrable final contenant l'analyse complète
├── README.md                   # Ce fichier
├── requirements.txt            # Liste des dépendances Python
│
├── data_generation.py          # Script de génération des courbes gaussiennes simulées
├── pca_gmm_pipeline.py         # Implémentation du pipeline ACP + GMM
├── autoencoder_gmm_pipeline.py # Implémentation du pipeline Autoencodeur + GMM (TensorFlow/Keras)
├── evaluation.py               # Métriques d'évaluation (MSE, positivité, stats descriptives)
└── utils.py                    # Fonctions utilitaires pour la visualisation
```

## Installation et Exécution

### Prérequis
Ce projet nécessite Python (testé sur 3.8+) et les bibliothèques listées dans `requirements.txt`.

### Installation
1.  Il est recommandé d'utiliser un environnement virtuel :
    ```bash
    python -m venv venv
    .\venv\Scripts\activate  # Sous Windows
    # source venv/bin/activate # Sous Linux/Mac
    ```

2.  Installez les dépendances :
    ```bash
    pip install -r requirements.txt
    ```

### Lancement
Ouvrez le notebook principal pour visualiser l'étude et exécuter le code :
```bash
jupyter notebook projet_MTH2329.ipynb
```

## Méthodologie

### 1. Génération des Données
Nous simulons un jeu de données de $N=1000$ courbes gaussiennes, chacune définie par une moyenne $\mu$ et un écart-type $\sigma$ tirés aléatoirement selon des lois de probabilité spécifiques.

### 2. Pipelines de Génération
Chaque pipeline suit trois étapes :
*   **Réduction de dimension** : Projection des courbes (vecteurs de dim 400) vers un espace latent réduit (ex: dim 5).
*   **Modélisation de la densité** : Apprentissage de la distribution des points latents via un GMM.
*   **Génération** : Échantillonnage de nouveaux points latents et reconstruction dans l'espace original.

### 3. Comparaison
Les méthodes sont évaluées sur :
*   La qualité visuelle des courbes générées.
*   L'erreur de reconstruction (MSE).
*   La fidélité statistique : respect des distributions de $\mu$ et $\sigma$ et positivité des courbes.

## Résultats Principaux

Une analyse détaillée est disponible dans le notebook `projet_MTH2329.ipynb`. En résumé :
*   L'**ACP** offre une baseline très solide et rapide, particulièrement efficace ici car les variations des courbes gaussiennes sont relativement simples.
*   L'**Autoencodeur** permet une compression potentiellement plus forte et la capture de relations non-linéaires, mais nécessite un réglage plus fin pour éviter des artefacts de reconstruction.
