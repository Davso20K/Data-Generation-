from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
import numpy as np

def fit_pca(X, n_components=0.99):
    """
    Entraîne une ACP sur les données X.
    
    Paramètres:
    - X: (N, nbx) données d'entrée
    - n_components: int (nombre de composantes) ou float [0, 1] (variance expliquée)
    
    Retourne:
    - pca: objet sklearn.decomposition.PCA entraîné
    - Z: (N, n_components) projection dans l'espace latent
    """
    pca = PCA(n_components=n_components)
    Z = pca.fit_transform(X)
    return pca, Z

def fit_gmm(Z, n_components=4, random_state=42):
    """
    Entraîne un GMM sur l'espace latent Z.
    
    Paramètres:
    - Z: (N, d) données latentes
    - n_components: nombre de clusters du GMM
    
    Retourne:
    - gmm: objet sklearn.mixture.GaussianMixture entraîné
    """
    gmm = GaussianMixture(n_components=n_components, covariance_type='full', random_state=random_state)
    gmm.fit(Z)
    return gmm

def generate_pca_gmm(pca, gmm, n_samples=100):
    """
    Génère de nouveaux échantillons.
    1. Echantillonnage z ~ GMM
    2. Reconstruction x ~ PCA_inverse(z)
    
    Retourne:
    - x_rec: (n_samples, nbx) courbes générées
    - z_sample: (n_samples, d) points latents générés
    - labels: (n_samples,) cluster d'origine de chaque point
    """
    z_sample, labels = gmm.sample(n_samples)
    x_rec = pca.inverse_transform(z_sample)
    return x_rec, z_sample, labels
