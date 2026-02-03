from principal_RBM_alpha import init_RBM, train_RBM, entree_sortie_RBM, sortie_entree_RBM, lire_alpha_digit, get_lib
import numpy as np
import matplotlib.pyplot as plt

def init_DBN(tailles):
    dbn = []
    for i in range(len(tailles) - 1):
        dbn.append(init_RBM(tailles[i], tailles[i+1]))
    return dbn

def train_DBN(X, dbn, epochs, learning_rate, batch_size):
    donnees_entree = X.copy()
    for i in range(len(dbn)):
        print(f"Entraînement RBM couche {i+1}")
        dbn[i], _ = train_RBM(donnees_entree, dbn[i], epochs, learning_rate, batch_size)
        donnees_entree = entree_sortie_RBM(donnees_entree, dbn[i])
    return dbn

def generer_image_DBN(dbn, iterations_gibbs, nb_images, titre=""):
    rbm_top = dbn[-1]
    xp = get_lib(rbm_top['W'])
    p_top = rbm_top['W'].shape[0]
    q_top = rbm_top['W'].shape[1]
    images_generees = []

    for _ in range(nb_images):
        v_top = (xp.random.random((1, p_top)) < 0.5).astype(float)
        for _ in range(iterations_gibbs):
            ph = entree_sortie_RBM(v_top, rbm_top)
            h = (xp.random.random(ph.shape) < ph).astype(float)
            pv = sortie_entree_RBM(h, rbm_top)
            v_top = (xp.random.random(pv.shape) < pv).astype(float)
            
        v_current = v_top
        for i in range(len(dbn) - 2, -1, -1):
            v_current = sortie_entree_RBM(v_current, dbn[i])
        
        # Récupération vers CPU pour l'affichage
        if hasattr(v_current, 'get'):
            images_generees.append(v_current.flatten().get())
        else:
            images_generees.append(v_current.flatten())

    plt.figure(figsize=(nb_images * 2, 2))
    plt.suptitle(titre)
    for i in range(nb_images):
        plt.subplot(1, nb_images, i + 1)
        plt.imshow(images_generees[i].reshape(20, 16), cmap='gray')
        plt.axis('off')
    plt.show()
    return np.array(images_generees)