import scipy.io
import numpy as np
import matplotlib.pyplot as plt

try:
    import cupy as cp
except ImportError:
    cp = None

def get_lib(X):
    if cp is not None and isinstance(X, cp.ndarray):
        return cp
    return np

def lire_alpha_digit(indices):
    path = 'binaryalphadigs.mat'
    mat = scipy.io.loadmat(path)
    dat = mat['dat']
    X = []
    for idx in indices:
        classe_data = dat[idx]
        for img in classe_data:
            X.append(img.flatten())
    return np.array(X)

def init_RBM(p, q):
    rbm = {
        'W': np.random.normal(0, 0.1, (p, q)).astype(np.float32),
        'a': np.zeros(p, dtype=np.float32),
        'b': np.zeros(q, dtype=np.float32)
    }
    return rbm

def entree_sortie_RBM(V, rbm):
    xp = get_lib(V)
    if xp == cp:
        if isinstance(rbm['W'], np.ndarray): rbm['W'] = cp.array(rbm['W'])
        if isinstance(rbm['b'], np.ndarray): rbm['b'] = cp.array(rbm['b'])
    
    activation = xp.dot(V, rbm['W']) + rbm['b']
    return 1 / (1 + xp.exp(-activation))

def sortie_entree_RBM(H, rbm):
    xp = get_lib(H)
    if xp == cp:
        if isinstance(rbm['W'], np.ndarray): rbm['W'] = cp.array(rbm['W'])
        if isinstance(rbm['a'], np.ndarray): rbm['a'] = cp.array(rbm['a'])
        
    activation = xp.dot(H, rbm['W'].T) + rbm['a']
    return 1 / (1 + xp.exp(-activation))

def train_RBM(X, rbm, epochs, learning_rate, batch_size):
    xp = get_lib(X)
    X_train = X.copy()
    n_samples = X_train.shape[0]
    
    if xp == cp:
        rbm['W'] = cp.array(rbm['W'])
        rbm['a'] = cp.array(rbm['a'])
        rbm['b'] = cp.array(rbm['b'])
    
    for epoch in range(epochs):
        indices = xp.random.permutation(n_samples)
        X_train = X_train[indices]
        
        for i in range(0, n_samples, batch_size):
            v0 = X_train[i:i + batch_size]
            m = v0.shape[0]
            
            ph0 = entree_sortie_RBM(v0, rbm)
            h0 = (xp.random.random(ph0.shape) < ph0).astype(float)
            
            pv1 = sortie_entree_RBM(h0, rbm)
            ph1 = entree_sortie_RBM(pv1, rbm)
            
            rbm['W'] += (learning_rate / m) * (xp.dot(v0.T, ph0) - xp.dot(pv1.T, ph1))
            rbm['a'] += (learning_rate / m) * xp.sum(v0 - pv1, axis=0)
            rbm['b'] += (learning_rate / m) * xp.sum(ph0 - ph1, axis=0)
            
    return rbm, []