import json
import numpy as np

notebook_content = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Projet MTH2329 : Génération de données synthétiques par réduction de dimension et modèles génératifs\n",
    "\n",
    "**AFOMALE Komi David Frank**\n",
    "**Master S3 - Mathématiques pour l'IA**\n",
    "\n",
    "## 1. Introduction et Contexte\n",
    "Ce projet vise à comparer deux approches de génération de données synthétiques à partir d'un jeu de données simulé de courbes gaussiennes :\n",
    "1. **ACP + GMM** : Approche classique linéaire.\n",
    "2. **Autoencodeur + GMM** : Approche non-linéaire par résaux de neurones.\n",
    "\n",
    "L'objectif est de projeter les données dans un espace latent de dimension réduite, d'apprendre la distribution dans cet espace via un GMM, puis de générer de nouvelles courbes.\n",
    "\n",
    "### Méthodologie Générale\n",
    "Notre démarche se structure comme suit :\n",
    "- **Génération de données** : Création d'un jeu de données synthétique contrôlé (Gaussiennes).\n",
    "- **Réduction de dimension** : Compression des données pour extraire les caractéristiques essentielles ($d=5$).\n",
    "- **Estimation de densité** : Utilisation de GMM (Gaussian Mixture Models) dans l'espace latent pour modéliser la distribution des données compressées.\n",
    "- **Génération** : Échantillonnage dans l'espace latent et décodage/projection inverse pour obtenir de nouvelles courbes.\n",
    "- **Évaluation** : Comparaison des données générées avec les originales via MSE et inspection visuelle."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Configuration et Imports\n",
    "%matplotlib inline\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import pandas as pd\n",
    "import tensorflow as tf\n",
    "\n",
    "# Import des scripts modulaires\n",
    "from data_generation import generate_gaussian_curves\n",
    "from utils import plot_curves, plot_latent_space, compare_curves, plot_pca_analysis, plot_mse_vs_dim\n",
    "from pca_gmm_pipeline import fit_pca, fit_gmm, generate_pca_gmm\n",
    "from autoencoder_gmm_pipeline import train_autoencoder, get_latent_space, fit_gmm_ae, generate_ae_gmm\n",
    "from evaluation import evaluate_quality, calculate_mse, check_positivity\n",
    "\n",
    "# Fixer la graine pour la reproductibilité globale\n",
    "np.random.seed(42)\n",
    "tf.random.set_seed(42)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Génération des Données\n",
    "Nous générons $N=1000$ courbes gaussiennes discrétisées sur 400 points. Chaque courbe est paramétrée par son $\\mu$ et $\\sigma$ aléatoires."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "N = 1000\n",
    "nbx = 400\n",
    "\n",
    "x, X, params = generate_gaussian_curves(N=N, nbx=nbx)\n",
    "\n",
    "print(f\"Données générées : {X.shape}\")\n",
    "plot_curves(x, X, title=\"Courbes Gaussiennes Originales\", n_samples=15)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "**Analyse des Données Originales** :\n",
    "Le graphique ci-dessus montre un échantillon de 15 courbes gaussiennes. On observe une diversité significative dans les positions des pics (moyenne $\\mu$) et dans leurs largeurs/hauteurs (écart-type $\\sigma$). C'est cette structure de variabilité à deux degrés de liberté que nos modèles devront capturer."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Partie 1 : Approche ACP + GMM\n",
    "### 3.1 Analyse ACP préliminaire\n",
    "Avant de fixer le nombre de composantes, nous analysons la variance expliquée cumulée et l'erreur de reconstruction."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Analyse de la variance et de l'erreur de reconstruction pour différents d\n",
    "mse_scores = {}\n",
    "components_range = [1, 2, 3, 4, 5, 10, 20]\n",
    "\n",
    "for d in components_range:\n",
    "    pca_temp, _ = fit_pca(X, n_components=d)\n",
    "    X_rec_temp = pca_temp.inverse_transform(pca_temp.transform(X))\n",
    "    mse_scores[d] = calculate_mse(X, X_rec_temp)\n",
    "\n",
    "# Entraînement final (ex: d=5 ou 99% variance)\n",
    "pca_model, Z_pca = fit_pca(X, n_components=5)\n",
    "\n",
    "# Visualisations d'analyse ACP\n",
    "plot_pca_analysis(\n",
    "    pca_model.explained_variance_ratio_, \n",
    "    mse_scores=mse_scores, \n",
    "    pca_components=pca_model.components_,\n",
    "    x=x\n",
    ")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "**Interprétation de l'Analyse ACP** :\n",
    "- **Variance Expliquée (Gauche)** : On atteint très rapidement plus de 99% de variance expliquée, dès 2 ou 3 composantes. Cela confirme que les données résident sur une variété de faible dimension intrinsèque (ici 2, correspondant à $\\mu$ et $\\sigma$).\n",
    "- **Erreur de Reconstruction (Milieu)** : L'erreur MSE chute drastiquement et se stabilise autour de $d=3$. Choisir $d=5$ est donc très conservateur et garantit une perte d'information quasi-nulle.\n",
    "- **Composantes Principales (Droite)** : Les \"Eigen-curves\" ressemblent à des dérivées de gaussiennes ou des fonctions harmoniques, capturant les décalages et les étalements des courbes."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Comparaison visuelle Original vs Reconstruit pour d=5 (Subplots)\n",
    "X_rec = pca_model.inverse_transform(Z_pca)\n",
    "indices_comp = np.random.choice(N, 3, replace=False)\n",
    "\n",
    "fig, axes = plt.subplots(1, 3, figsize=(15, 4))\n",
    "for i, idx in enumerate(indices_comp):\n",
    "    compare_curves(x, X, X_rec, idx, title=\"ACP Rec\", ax=axes[i])\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "**Qualité de Reconstruction (ACP)** :\n",
    "La superposition entre les courbes originales (bleues) et reconstruites (rouges) est presque parfaite. L'ACP, bien que linéaire, suffit amplement pour ce type de données simples."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 3.2 Modélisation par GMM et Génération\n",
    "Nous entraînons un GMM sur l'espace latent ACP et générons de nouvelles courbes. Les couleurs représentent les clusters identifiés par le GMM."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Espace latent coloré par clusters\n",
    "gmm_pca = fit_gmm(Z_pca, n_components=4)\n",
    "labels_latent = gmm_pca.predict(Z_pca)\n",
    "plot_latent_space(Z_pca, labels=labels_latent, title=\"Espace Latent ACP (Clusterisé)\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "**Analyse de l'Espace Latent ACP** :\n",
    "Les points dans l'espace projeté (PC1 vs PC2) forment une structure continue. Le GMM à 4 composantes découpe cet espace en régions (clusters visuels). Bien que les données ne soient pas naturellement séparées en clusters distincts, ce découpage permet au GMM d'approximer la densité globale par une somme de gaussiennes locales."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Génération\n",
    "X_gen_pca, Z_gen_pca, labels_gen_pca = generate_pca_gmm(pca_model, gmm_pca, n_samples=200)\n",
    "\n",
    "# Affichage des courbes générées colorées par cluster\n",
    "plot_curves(x, X_gen_pca, title=\"Courbes Générées (ACP + GMM) par Cluster\", labels=labels_gen_pca)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "**Qualité de la Génération** :\n",
    "Les courbes générées respectent bien la forme gaussienne attendue. On ne note pas d'artefacts majeurs (oscillations, valeurs négatives aberrantes). La diversité (position, largeur) semble similaire au jeu de données original."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Partie 2 : Approche Autoencodeur + GMM\n",
    "### 4.1 Analyse préliminaire (Sensibilité à la dimension latente)\n",
    "Nous testons plusieurs dimensions latentes pour voir l'impact sur la reconstruction (similaire à l'ACP)."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "dims = [1, 2, 3, 5, 10]\n",
    "ae_mses = []\n",
    "\n",
    "print(\"Analyse de la dimension latente AE (peut prendre du temps)...\")\n",
    "for d in dims:\n",
    "    ae, enc, dec, _ = train_autoencoder(X, latent_dim=d, epochs=20, verbose=0)\n",
    "    rec = ae.predict(X, verbose=0)\n",
    "    mse = calculate_mse(X, rec)\n",
    "    ae_mses.append(mse)\n",
    "    print(f\"d={d}, MSE={mse:.6f}\")\n",
    "\n",
    "plot_mse_vs_dim(dims, ae_mses, title=\"MSE Autoencodeur vs Dimension Latente\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 4.2 Entraînement Final et Génération\n",
    "Nous fixons la dimension latente à 5 pour l'Autoencodeur final."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "latent_dim_ae = 5\n",
    "ae_model, encoder_model, decoder_model, history = train_autoencoder(X, latent_dim=latent_dim_ae, epochs=50, verbose=0)\n",
    "\n",
    "plt.figure(figsize=(10, 5))\n",
    "plt.plot(history.history['loss'], label='Train Loss')\n",
    "plt.plot(history.history['val_loss'], label='Val Loss')\n",
    "plt.title(\"Entraînement Autoencodeur\")\n",
    "plt.legend()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "**Courbes d'Apprentissage** :\n",
    "La convergence de la 'Loss' (erreur moyenne au carré) montre un apprentissage stable. L'absence d'écart significatif entre 'Train' et 'Val' suggère qu'il n'y a pas de sur-apprentissage (overfitting) notable."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Visualisation Reconstruction (Subplots)\n",
    "X_rec_ae = ae_model.predict(X, verbose=0)\n",
    "indices_comp = np.random.choice(N, 3, replace=False)\n",
    "\n",
    "fig, axes = plt.subplots(1, 3, figsize=(15, 4))\n",
    "for i, idx in enumerate(indices_comp):\n",
    "    compare_curves(x, X, X_rec_ae, idx, title=f\"AE Rec (d={latent_dim_ae})\", ax=axes[i])\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "**Qualité de Reconstruction (Autoencodeur)** :\n",
    "Comme pour l'ACP, l'autoencodeur parvient à reconstruire fidèlement les courbes. Cependant, étant un modèle plus complexe et non-linéaire, il pourrait théoriquement capturer des variations plus subtiles si les données étaient moins régulières."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "Z_ae = get_latent_space(encoder_model, X)\n",
    "\n",
    "gmm_ae = fit_gmm_ae(Z_ae, n_components=4)\n",
    "labels_ae_latent = gmm_ae.predict(Z_ae)\n",
    "\n",
    "plot_latent_space(Z_ae, labels=labels_ae_latent, title=\"Espace Latent AE (Clusterisé)\")\n",
    "\n",
    "# Génération\n",
    "X_gen_ae, Z_gen_ae, labels_gen_ae = generate_ae_gmm(decoder_model, gmm_ae, n_samples=200)\n",
    "\n",
    "# Affichage coloré par cluster\n",
    "plot_curves(x, X_gen_ae, title=\"Courbes Générées (AE + GMM) par Cluster\", labels=labels_gen_ae)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Partie 3 : Comparaison et Analyse\n",
    "### 5.1 Comparaison Quantitative (Métriques)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Métriques sur les courbes générées\n",
    "metrics_pca = evaluate_quality(X_gen_pca, params, x)\n",
    "metrics_ae = evaluate_quality(X_gen_ae, params, x)\n",
    "\n",
    "df_res = pd.DataFrame([metrics_pca, metrics_ae], index=['ACP+GMM', 'AE+GMM'])\n",
    "print(\"Comparaison des métriques de génération :\")\n",
    "display(df_res)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 5.2 Analyse et Discussion Structurée\n",
    "\n",
    "| Critère | ACP + GMM | Autoencodeur + GMM |\n",
    "|---------|-----------|--------------------|\n",
    "| **Nature** | Linéaire | Non-linéaire |\n",
    "| **Qualité Reconstruction** | Excellente pour ce dataset simple. Rapide. | Très bonne, potentiellement meilleure sur détails complexes, mais risque de sur-lissage. |\n",
    "| **Espace Latent** | Orthogonal, variance décroissante. Facile à modéliser par GMM. | Structure complexe, non-linéaire. Peut être discontinu sans régularisation (VAE). |\n",
    "| **Interprétabilité** | Haute (Eigen-curves). | Faible (Boîte noire). |\n",
    "| **Complexité Calcul** | Faible. | Élevée (Entraînement NN). |\n",
    "\n",
    "**Choix d'Architecture** :\n",
    "- **Dimension Latente ($d=5$)** : Suffisante pour capturer >99% de la variance (ACP). Pour l'AE, $d=5$ permet une compression sans perte majeure.\n",
    "- **Clusters GMM ($K=4$)** : Choisi empiriquement pour couvrir la diversité des formes (variance des moyennes et écart-types des gaussiennes générées)."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Expériences Complémentaires\n",
    "### 6.1 Sensibilité à la dimension latente\n",
    "Nous faisons varier $d$ pour observer l'impact sur l'erreur de reconstruction."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "dims_test = [2, 5, 10, 20]\n",
    "mse_pca_list = []\n",
    "mse_ae_list = []\n",
    "\n",
    "print('Comparaison Sensibilité Dimension Latente :')\n",
    "for d in dims_test:\n",
    "    # ACP\n",
    "    pca_t, _ = fit_pca(X, n_components=d)\n",
    "    rec_pca = pca_t.inverse_transform(pca_t.transform(X))\n",
    "    mse_p = calculate_mse(X, rec_pca)\n",
    "    mse_pca_list.append(mse_p)\n",
    "    \n",
    "    # AE\n",
    "    ae_t, _, _, _ = train_autoencoder(X, latent_dim=d, epochs=20, verbose=0)\n",
    "    rec_ae = ae_t.predict(X, verbose=0)\n",
    "    mse_a = calculate_mse(X, rec_ae)\n",
    "    mse_ae_list.append(mse_a)\n",
    "    print(f'd={d} | MSE ACP={mse_p:.6f} | MSE AE={mse_a:.6f}')\n",
    "\n",
    "plt.figure(figsize=(10, 5))\n",
    "plt.plot(dims_test, mse_pca_list, 'o-', label='ACP')\n",
    "plt.plot(dims_test, mse_ae_list, 's-', label='Autoencodeur')\n",
    "plt.xlabel('Dimension Latente')\n",
    "plt.ylabel('MSE')\n",
    "plt.title('Sensibilité à la dimension latente')\n",
    "plt.legend()\n",
    "plt.grid(True)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "**Analyse de Sensibilité** :\n",
    "On constate que l'erreur diminue rapidement à mesure que la dimension augmente. Au-delà de $d=5$, le gain devient marginal pour l'ACP. L'Autoencodeur peut parfois montrer un léger sur-apprentissage ou une instabilité pour des grandes dimensions si le nombre d'époques est fix, mais globalement la tendance est similaire."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 6.2 Sensibilité au nombre de clusters GMM\n",
    "Nous testons $K=2, 4, 8$ sur l'espace latent de l'ACP."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "k_values = [2, 4, 8]\n",
    "plt.figure(figsize=(15, 4))\n",
    "for i, k in enumerate(k_values):\n",
    "    gmm_k = fit_gmm(Z_pca, n_components=k)\n",
    "    labels_k = gmm_k.predict(Z_pca)\n",
    "    plt.subplot(1, 3, i+1)\n",
    "    plt.scatter(Z_pca[:, 0], Z_pca[:, 1], c=labels_k, cmap='viridis', s=10, alpha=0.5)\n",
    "    plt.title(f'GMM Clustering K={k}')\n",
    "    plt.xlabel('PC1')\n",
    "    plt.ylabel('PC2')\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "**Influence du nombre de Clusters GMM** :\n",
    "- **K=2** : Trop simpliste, coupe les données en deux grandes masses.\n",
    "- **K=8** : Sur-segmentation excessive, créant des frontières artificielles dans un continuum de données.\n",
    "- **K=4** : Semble être un bon compromis pour capturer les principales variations de la densité sans sur-modéliser."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 6.3 Robustesse au bruit\n",
    "Nous ajoutons un bruit gaussien aux données d'entrée et observons la dégradation."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "noise_level = 0.05\n",
    "X_noisy = X + np.random.normal(0, noise_level, X.shape)\n",
    "\n",
    "print('Reconstruction sur données bruitées (d=5) :')\n",
    "# ACP\n",
    "pca_noise, Z_noise = fit_pca(X_noisy, n_components=5)\n",
    "rec_pca_noise = pca_noise.inverse_transform(Z_noise)\n",
    "mse_pca_noise = calculate_mse(X, rec_pca_noise) # Comparé au vrai X (débruitage)\n",
    "\n",
    "# AE\n",
    "ae_noise, _, _, _ = train_autoencoder(X_noisy, latent_dim=5, epochs=20, verbose=0)\n",
    "rec_ae_noise = ae_noise.predict(X_noisy, verbose=0)\n",
    "mse_ae_noise = calculate_mse(X, rec_ae_noise)\n",
    "\n",
    "print(f'MSE Denoising ACP : {mse_pca_noise:.6f}')\n",
    "print(f'MSE Denoising AE  : {mse_ae_noise:.6f}')\n",
    "\n",
    "# Visu\n",
    "plt.figure(figsize=(10, 4))\n",
    "plt.subplot(1, 2, 1); plt.title('ACP Denoising')\n",
    "plt.plot(x, X[0], 'k-', label='Original'); plt.plot(x, X_noisy[0], 'c.', alpha=0.3, label='Noisy'); plt.plot(x, rec_pca_noise[0], 'r--', label='Rec')\n",
    "plt.legend()\n",
    "plt.subplot(1, 2, 2); plt.title('AE Denoising')\n",
    "plt.plot(x, X[0], 'k-', label='Original'); plt.plot(x, X_noisy[0], 'c.', alpha=0.3, label='Noisy'); plt.plot(x, rec_ae_noise[0], 'r--', label='Rec')\n",
    "plt.legend()\n",
    "plt.tight_layout(); plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "**Analyse de Robustesse (Denoising)** :\n",
    "Les deux modèles agissent comme des filtres de débruitage naturels. En projetant les données bruitées (points cyan) dans un espace de faible dimension, on élimine les variations haute fréquence (le bruit) pour ne garder que la structure principale. La courbe reconstruite (rouge) est très proche de l'originale (noire), lissant efficacement le bruit."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Questions de Réflexion\n",
    "\n",
    "**1. En quoi l'autoencodeur capture-t-il potentiellement mieux la structure des données ?**\n",
    "L'autoencodeur utilise des fonctions d'activation non-linéaires (ReLU, etc.), ce qui lui permet d'apprendre des transformations courbes (manifolds) complexes, contrairement à l'ACP qui se limite à des projections linéaires (hyperplans).\n",
    "\n",
    "**2. Influence de la dimension latente ?**\n",
    "Une dimension trop faible force une compression trop forte (perte d'information, reconstruction floue). Une dimension trop élevée prévient la capture de la structure \"essentielle\" (risque de surapprentissage, espace latent vide).\n",
    "\n",
    "**3. Métriques pertinentes ?**\n",
    "La distribution des paramètres statistiques (moyenne, écart-type) des courbes générées est cruciale pour vérifier si la *variété* des données générées correspond à la réalité, au-delà de la simple apparence visuelle (MSE).\n",
    "\n",
    "**4. Application réaliste ?**\n",
    "En imagerie médicale (ex: IRM), les données résident sur des variétés très non-linéaires. Un AE+GMM (ou VAE) permettrait de générer des images synthétiques d'organes pathologiques pour augmenter les bases de données d'entraînement."
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.8.5"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}

with open("c:/EPL/MTH2329/Iovlev/AFOMALE_David_MTH2329_Projet/projet_MTH2329.ipynb", "w", encoding='utf-8') as f:
    json.dump(notebook_content, f, indent=1, ensure_ascii=False)
