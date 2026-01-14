import matplotlib.pyplot as plt
import numpy as np

def plot_curves(x, curves, title="Echantillon de courbes", n_samples=10, alpha=0.6, color=None, labels=None):
    """
    Affiche un échantillon aléatoire de courbes.
    
    Paramètres:
    - x: abscisses
    - curves: matrice des courbes (N, nbx)
    - title: titre du graphique
    - n_samples: nombre de courbes à afficher
    - alpha: transparence
    - color: couleur des courbes (si None et labels None, couleurs variées)
    - labels: (optionnel) cluster assignments pour chaque courbe. 
              Si fourni, chaque courbe est colorée selon son cluster.
    """
    plt.figure(figsize=(10, 6))
    
    N = curves.shape[0]
    n_display = min(n_samples, N)
    
    indices = np.random.choice(N, size=n_display, replace=False)
    
    # Configuration des couleurs
    if labels is not None:
        cmap = plt.get_cmap('tab10')
    elif color is None:
        # Pas de couleur imposée -> couleurs variées
        cmap = plt.get_cmap('jet')
        
    for i, idx in enumerate(indices):
        c_plot = color
        
        if labels is not None:
            cluster_id = labels[idx]
            c_plot = cmap(cluster_id % 10)
        elif color is None:
            # Variation de couleur
            c_plot = cmap(i / max(1, n_display - 1))
            
        plt.plot(x, curves[idx], alpha=alpha, color=c_plot)
        
    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("Densité f(x)")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()

def plot_latent_space(Z, labels=None, title="Espace Latent"):
    """
    Affiche les points projetés dans l'espace latent (2 premières composantes).
    """
    plt.figure(figsize=(8, 6))
    
    if Z.shape[1] >= 2:
        scatter = plt.scatter(Z[:, 0], Z[:, 1], c=labels, cmap='viridis', s=10, alpha=0.6)
        plt.xlabel("Composante 1")
        plt.ylabel("Composante 2")
        if labels is not None:
            plt.colorbar(scatter, label="Cluster / Label")
    elif Z.shape[1] == 1:
        # 1D latent space
        scatter = plt.scatter(Z[:, 0], np.zeros_like(Z[:, 0]), c=labels, cmap='viridis', s=10, alpha=0.6)
        plt.xlabel("Composante 1")
        plt.yticks([])
        if labels is not None:
            plt.colorbar(scatter, label="Cluster / Label")
    else:
        print("Dimension latente vide ou invalide")
        
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def compare_curves(x, original, reconstructed, idx, title="Comparaison Original vs Reconstruit", ax=None):
    """
    Compare une courbe originale et sa reconstruction.
    Allows passing an axes object for subplots.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))
        show_plot = True
    else:
        show_plot = False

    ax.plot(x, original[idx], 'b-', label='Original', lw=2)
    ax.plot(x, reconstructed[idx], 'r--', label='Reconstruit', lw=2)
    ax.set_title(f"{title} (Indice {idx})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if show_plot:
        plt.show()

def plot_pca_analysis(explained_variance_ratio, mse_scores=None, pca_components=None, x=None):
    """
    Affiche 3 graphiques d'analyse ACP sur une seule figure (Subplots):
    1. Cumulative explained variance.
    2. Reconstruction error (MSE) vs n_components (si fourni).
    3. First principal components (si fourni).
    """
    n_plots = 1 + (1 if mse_scores is not None else 0) + (1 if (pca_components is not None and x is not None) else 0)
    
    plt.figure(figsize=(5 * n_plots, 5))
    plot_idx = 1
    
    # 1. Cumulative Variance
    plt.subplot(1, n_plots, plot_idx)
    cumulative_variance = np.cumsum(explained_variance_ratio)
    plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o', linestyle='--')
    plt.axhline(y=0.99, color='r', linestyle=':', label='99% Variance')
    plt.xlabel('Nombre de composantes')
    plt.ylabel('Variance expliquée cumulée')
    plt.title('Variance expliquée cumulée')
    plt.legend()
    plt.grid(True)
    plot_idx += 1
    
    # 2. MSE vs Components
    if mse_scores is not None:
        components_range = list(mse_scores.keys())
        mses = list(mse_scores.values())
        
        plt.subplot(1, n_plots, plot_idx)
        plt.plot(components_range, mses, marker='s', color='orange')
        plt.xlabel('Nombre de composantes')
        plt.ylabel('MSE')
        plt.title('Erreur de reconstruction vs d')
        plt.grid(True)
        plot_idx += 1

    # 3. Principal Components
    if pca_components is not None and x is not None:
        plt.subplot(1, n_plots, plot_idx)
        for i in range(min(3, len(pca_components))):
            plt.plot(x, pca_components[i], label=f'PC {i+1}')
        plt.title('Premières composantes (Eigen-curves)')
        plt.xlabel('x')
        plt.legend()
        plt.grid(True)
        plot_idx += 1

    plt.tight_layout()
    plt.show()

def plot_mse_vs_dim(dims, mses, title="MSE vs Dimension Latente"):
    plt.figure(figsize=(8, 5))
    plt.plot(dims, mses, 'o-', color='purple')
    plt.xlabel("Dimension Latente")
    plt.ylabel("MSE")
    plt.title(title)
    plt.grid(True)
    plt.show()
