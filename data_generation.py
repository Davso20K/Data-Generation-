import numpy as np
import scipy.stats

def generate_gaussian_curves(N=1000, xmin=-6, xmax=6, nbx=400,
                             mu_params=(0., 1.), sigma_params=(7.0, 0.2),
                             sd_noise=0.0, seed=42):
    """
    Génère des courbes gaussiennes synthétiques selon les spécifications.
    
    Chaque courbe est définie par:
    f(x|mu, sigma) = (1 / (sigma * sqrt(2*pi))) * exp(-0.5 * ((x - mu) / sigma)^2)
    
    Où:
    - mu ~ Normal(mu_mean, mu_std^2)
    - sigma ~ Gamma(alpha, beta)
    
    Paramètres:
    -----------
    - N: int, nombre de courbes à générer.
    - xmin, xmax: float, bornes de l'intervalle de discrétisation.
    - nbx: int, nombre de points de discrétisation.
    - mu_params: tuple (mean, std), paramètres de la loi Normale pour mu.
    - sigma_params: tuple (alpha, beta) ou (shape, scale), paramètres de la loi Gamma pour sigma.
      Note: scipy.stats.gamma utilise shape (a) et scale (1/beta). 
      Si sigma_params correspond à (ax, bx) du PDF, et scipy attend (a, scale), 
      il faudra vérifier la convention. Ici on suppose (shape, scale) pour simplicité 
      ou on adaptera si l'énoncé implique autre chose.
      L'énoncé dit sigma ~ Gamma(ax, bx).
    - sd_noise: float, écart-type du bruit gaussien additif.
    - seed: int, graine aléatoire.
    
    Retourne:
    ---------
    - x: np.array (nbx,), grille des abscisses.
    - curves: np.array (N, nbx), courbes générées.
    - params: dict, contient les vecteurs 'mu' et 'sigma' générés.
    """
    np.random.seed(seed)
    
    mu_mean, mu_std = mu_params
    sigma_shape, sigma_scale = sigma_params
    
    # Échantillonnage des paramètres latents
    # mu ~ N(mu_x, sigma_x^2)
    mus = np.random.normal(loc=mu_mean, scale=mu_std, size=N)
    
    # sigma ~ Gamma(ax, bx)
    # Attention: np.random.gamma prend (shape, scale). 
    # Si bx est un 'rate' (beta), scale = 1/beta. 
    # Dans le notebook, ils utilisaient np.random.gamma(shape=ax, scale=bx), donc on garde cette convention.
    sigmas = np.random.gamma(shape=sigma_shape, scale=sigma_scale, size=N)
    
    # Sécurité: sigma doit être positif
    sigmas = np.abs(sigmas)

    # Grille des x
    x = np.linspace(xmin, xmax, nbx)
    
    # Vectorisation pour efficacité
    # x: (nbx,) -> (1, nbx)
    # mus: (N,) -> (N, 1)
    # sigmas: (N,) -> (N, 1)
    
    x_grid = x.reshape(1, -1)
    mus_expanded = mus.reshape(-1, 1)
    sigmas_expanded = sigmas.reshape(-1, 1)
    
    # Calcul de la PDF Gaussienne
    prefactor = 1.0 / (sigmas_expanded * np.sqrt(2 * np.pi))
    exponent = -0.5 * ((x_grid - mus_expanded) / sigmas_expanded) ** 2
    
    curves = prefactor * np.exp(exponent)
    
    # Ajout de bruit si demandé
    if sd_noise > 0:
        noise = np.random.normal(loc=0.0, scale=sd_noise, size=curves.shape)
        curves += noise
        
    return x, curves, {'mu': mus, 'sigma': sigmas}

if __name__ == "__main__":
    # Test rapide
    print("Test de génération de données...")
    x, Y, p = generate_gaussian_curves(N=5)
    print(f"Forme de x: {x.shape}")
    print(f"Forme de Y: {Y.shape}")
    print(f"Exemple mu: {p['mu'][0]:.4f}")
    print("Test réussi.")
