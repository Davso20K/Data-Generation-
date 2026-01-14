import numpy as np
from sklearn.metrics import mean_squared_error

def calculate_mse(original, reconstructed):
    """
    Calcule l'erreur quadratique moyenne (MSE) globale.
    """
    return mean_squared_error(original.flatten(), reconstructed.flatten())

def check_positivity(curves):
    """
    Vérifie la proportion de valeurs négatives.
    Les courbes gaussiennes sont > 0. Si le modèle génère du négatif, c'est un défaut.
    
    Retourne:
    - fraction: pourcentage de valeurs < 0 dans l'ensemble.
    """
    negative_count = np.sum(curves < 0)
    total_count = curves.size
    return negative_count / total_count

def estimate_gaussian_params(x, curves):
    """
    Estime mu et sigma pour chaque courbe générée en calculant les moments empiriques.
    Supposons que chaque courbe est une densité de probabilité (nécessite normalisation).
    
    mu = E[X] = sum(x * y) / sum(y)
    sigma^2 = E[X^2] - (E[X])^2
    """
    # Remplacer les valeurs négatives par 0 pour le calcul des moments (robustesse)
    curves_safe = np.maximum(curves, 0)
    
    # Somme (intégrale approximée)
    # dx constant si linspace
    dx = x[1] - x[0]
    area = np.sum(curves_safe, axis=1) * dx
    
    # Éviter la division par zéro
    valid_idx = area > 1e-6
    curves_safe = curves_safe[valid_idx]
    area = area[valid_idx]
    
    # Moyennes pondérées
    # x: (nbx,)
    # curves: (N, nbx)
    
    mus_est = np.sum(curves_safe * x, axis=1) * dx / area
    
    # Second moment centré
    # variance = sum(y * (x - mu)^2) / sum(y)
    
    variance_est = np.sum(curves_safe * ((x - mus_est.reshape(-1, 1))**2), axis=1) * dx / area
    sigmas_est = np.sqrt(variance_est)
    
    return mus_est, sigmas_est, valid_idx

def evaluate_quality(generated_curves, original_params, x):
    """
    Compare les distributions des paramètres estimés sur les courbes générées 
    avec les distributions des paramètres originaux.
    
    Retourne un dictionnaire de métriques.
    """
    mus_est, sigmas_est, valid_idx = estimate_gaussian_params(x, generated_curves)
    
    metrics = {
        "valid_curves_ratio": np.mean(valid_idx),
        "mu_mean_diff": np.mean(mus_est) - np.mean(original_params['mu']),
        "mu_std_diff": np.std(mus_est) - np.std(original_params['mu']),
        "sigma_mean_diff": np.mean(sigmas_est) - np.mean(original_params['sigma']),
        "sigma_std_diff": np.std(sigmas_est) - np.std(original_params['sigma']),
        "positivity_error": check_positivity(generated_curves)
    }
    
    return metrics
