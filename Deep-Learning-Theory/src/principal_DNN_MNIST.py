from principal_DBN_alpha import init_DBN, train_DBN, entree_sortie_RBM
import cupy as cp
import numpy as np
from sklearn.datasets import fetch_openml
import copy
import csv
import matplotlib.pyplot as plt

def binariser(X):
    return (X > 127).astype(cp.float32)

def init_DNN(tailles):
    return init_DBN(tailles)

def pretrain_DNN(X, dnn, epochs, lr, batch_size):
    dnn_hidden = dnn[:-1]
    dnn_hidden = train_DBN(X, dnn_hidden, epochs, lr, batch_size)
    dnn[:-1] = dnn_hidden
    return dnn

def calcul_softmax(X, rbm):
    z = cp.dot(X, rbm['W']) + rbm['b']
    exp_z = cp.exp(z - cp.max(z, axis=1, keepdims=True))
    return exp_z / cp.sum(exp_z, axis=1, keepdims=True)

def entree_sortie_reseau(X, dnn):
    activations = [X]
    current_input = X
    for i in range(len(dnn) - 1):
        current_input = entree_sortie_RBM(current_input, dnn[i])
        activations.append(current_input)
    probas = calcul_softmax(current_input, dnn[-1])
    activations.append(probas)
    return activations

def retropropagation(X, Y, dnn, epochs, lr, batch_size):
    n = X.shape[0]
    for epoch in range(epochs):
        indices = cp.random.permutation(n)
        X_s, Y_s = X[indices], Y[indices]
        for i in range(0, n, batch_size):
            batch_X, batch_Y = X_s[i:i+batch_size], Y_s[i:i+batch_size]
            m = batch_X.shape[0]
            activations = entree_sortie_reseau(batch_X, dnn)
            probas = activations[-1]
            delta = probas - batch_Y
            for layer in range(len(dnn)-1, -1, -1):
                dW = cp.dot(activations[layer].T, delta) / m
                db = cp.mean(delta, axis=0)
                if layer > 0:
                    delta = cp.dot(delta, dnn[layer]['W'].T) * activations[layer] * (1 - activations[layer])
                dnn[layer]['W'] -= lr * dW
                dnn[layer]['b'] -= lr * db
        full_act = entree_sortie_reseau(X, dnn)
        loss = -cp.mean(cp.sum(Y * cp.log(full_act[-1] + 1e-10), axis=1))
        print(f"Epoch {epoch+1}/{epochs} - Loss: {loss:.6f}")
    return dnn

def test_DNN(X, Y, dnn):
    activations = entree_sortie_reseau(X, dnn)
    predictions = cp.argmax(activations[-1], axis=1)
    labels = cp.argmax(Y, axis=1)
    return float(cp.mean(predictions != labels))

def preparer_mnist_gpu():
    mnist = fetch_openml('mnist_784', version=1, as_frame=False)
    X, y = mnist.data, mnist.target.astype(int)
    X_gpu = cp.array(X)
    y_gpu = cp.array(y)
    X_bin = binariser(X_gpu)
    y_one_hot = cp.zeros((y_gpu.size, 10))
    y_one_hot[cp.arange(y_gpu.size), y_gpu] = 1
    x_train, x_test = X_bin[:60000], X_bin[60000:]
    y_train, y_test = y_one_hot[:60000], y_one_hot[60000:]
    return x_train, y_train, x_test, y_test




if __name__ == "__main__":
    x_train, y_train, x_test, y_test = preparer_mnist_gpu()
    
    p, q, n_classes = 784, 200, 10
    lr, batch_size = 0.1, 128
    epochs_rbm, epochs_retro = 100, 200
    
    nb_couches_list = [2, 3, 5, 7, 10]
    erreurs_pre, erreurs_rand = [], []

    for n_couches in nb_couches_list:
        print(f"\nEVALUATION : {n_couches} COUCHES")
        
        tailles = [p] + [q]*(n_couches-1) + [n_classes]
        dnn_initial = init_DNN(tailles)
        
        for layer in dnn_initial:
            layer['W'] = cp.array(layer['W'])
            layer['b'] = cp.array(layer['b'])
            if 'a' in layer: layer['a'] = cp.array(layer['a'])
        
        print(f"Phase : Pre-apprentissage + Retropropagation")
        dnn_pre = [ {k: v.copy() for k, v in layer.items()} for layer in dnn_initial ]
        dnn_pre = pretrain_DNN(x_train, dnn_pre, epochs_rbm, lr, batch_size)
        dnn_pre = retropropagation(x_train, y_train, dnn_pre, epochs_retro, lr, batch_size)
        erreurs_pre.append(test_DNN(x_test, y_test, dnn_pre))
        
        print(f"Phase : Retropropagation seule (Aleatoire)")
        dnn_rand = [ {k: v.copy() for k, v in layer.items()} for layer in dnn_initial ]
        dnn_rand = retropropagation(x_train, y_train, dnn_rand, epochs_retro, lr, batch_size)
        erreurs_rand.append(test_DNN(x_test, y_test, dnn_rand))

    plt.figure(figsize=(10, 6))
    plt.plot(nb_couches_list, erreurs_pre, 'o-', label="Pre-entrainement + Supervise", color='blue')
    plt.plot(nb_couches_list, erreurs_rand, 's-', label="Initialisation Aleatoire", color='red')
    plt.title("Fig 1 : Erreur en fonction du nombre de couches (Profondeur)")
    plt.xlabel("Nombre de couches")
    plt.ylabel("Taux de mauvaises classifications (Test)")
    plt.legend()
    plt.grid(True, linestyle='--')
    plt.show()