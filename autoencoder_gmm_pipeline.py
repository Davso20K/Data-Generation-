import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, Model, Input
from sklearn.mixture import GaussianMixture

def build_autoencoder(input_dim, latent_dim=2):
    """
    Construit un Autoencodeur (Encodeur + Décodeur).
    Architecture simple: Dense layers.
    """
    # Encoder
    inputs = Input(shape=(input_dim,), name='encoder_input')
    x = layers.Dense(128, activation='relu')(inputs)
    x = layers.Dense(64, activation='relu')(x)
    z = layers.Dense(latent_dim, name='z', activation='linear')(x) # Espace latent linéaire
    
    encoder = Model(inputs, z, name='encoder')
    
    # Decoder
    latent_inputs = Input(shape=(latent_dim,), name='z_sampling')
    x = layers.Dense(64, activation='relu')(latent_inputs)
    x = layers.Dense(128, activation='relu')(x)
    outputs = layers.Dense(input_dim, activation='linear')(x) # Reconstruction
    
    decoder = Model(latent_inputs, outputs, name='decoder')
    
    # Autoencoder complet
    outputs_ae = decoder(encoder(inputs))
    autoencoder = Model(inputs, outputs_ae, name='autoencoder')
    
    autoencoder.compile(optimizer='adam', loss='mse')
    
    return autoencoder, encoder, decoder

def train_autoencoder(X, latent_dim=2, epochs=50, batch_size=32, verbose=0):
    """
    Entraîne l'autoencodeur.
    
    Retourne:
    - autoencoder, encoder, decoder: modèles Keras entraînés
    - history: historique d'entraînement
    """
    input_dim = X.shape[1]
    autoencoder, encoder, decoder = build_autoencoder(input_dim, latent_dim)
    
    # Utilisation de X comme input et target (unsupervised)
    history = autoencoder.fit(X, X, epochs=epochs, batch_size=batch_size, shuffle=True, verbose=verbose, validation_split=0.1)
    
    return autoencoder, encoder, decoder, history

def get_latent_space(encoder, X):
    """Projette X dans l'espace latent."""
    return encoder.predict(X)

def fit_gmm_ae(Z, n_components=4, random_state=42):
    """Entraîne GMM sur l'espace latent de l'AE."""
    gmm = GaussianMixture(n_components=n_components, covariance_type='full', random_state=random_state)
    gmm.fit(Z)
    return gmm

def generate_ae_gmm(decoder, gmm, n_samples=100):
    """Génère de nouvelles données via GMM -> Decoder."""
    z_sample, labels = gmm.sample(n_samples)
    x_rec = decoder.predict(z_sample, verbose=0)
    return x_rec, z_sample, labels
