"""
TP - Implementation d'un Mini Reseau de Neurones avec NumPy
Projet final - Cours Python pour l'IA

But : implementer et visualiser des fonctions d'activation avec NumPy et
Matplotlib, construire un mini reseau de neurones 2 -> 3 -> 1 entierement
"from scratch" (forward + backpropagation manuels), l'entrainer sur le
probleme XOR, puis evaluer ses performances (accuracy, precision, recall,
F1, matrice de confusion, courbe ROC/AUC) sur une version bruitee du
dataset. On termine par une etude de l'influence des hyperparametres
(learning rate, nombre de neurones caches, fonction d'activation).

Toutes les figures generees sont enregistrees dans le dossier ./figures
pour etre reutilisees dans le rapport et la presentation.
"""

import json
import os

import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate as integr

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)

RESULTS = {}


def savefig(name):
    path = os.path.join(FIG_DIR, name)
    plt.savefig(path, dpi=140, bbox_inches="tight")
    print(f"[figure] {path}")


# ===========================================================================
# 1. Fonctions d'activation et derivees
# ===========================================================================
def relu(z):
    return np.maximum(0, z)


def d_relu_dz(z):
    return (z > 0).astype(float)


def sigmoid(z):
    # Version "naive" : peut overflow pour de grandes valeurs negatives de z
    with np.errstate(over="ignore"):
        return 1 / (1 + np.exp(-z))


def sigmoid_stable(z):
    # Forme stable numeriquement (evite l'overflow de exp)
    return np.where(z > 0, 1 / (1 + np.exp(-z)), np.exp(z) / (1 + np.exp(z)))


def d_sigmoid_dout(out):
    # Valable pour Sigmoid et Sigmoid_stable : sigma'(z) = sigma(z) * (1 - sigma(z))
    return out * (1 - out)


def tanh_act(z):
    return np.tanh(z)


def d_tanh_dout(out):
    return 1 - out ** 2


def leaky_relu(z, a=0.1):
    return np.where(z > 0, z, a * z)


def d_leaky_relu_dz(z, a=0.1):
    return np.where(z > 0, 1.0, a)


def softplus(z):
    # forme stable : log(1+exp(-|z|)) + max(z,0)
    return np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0)


def d_softplus_dz(z):
    return sigmoid_stable(z)


def elu(z, alpha=1.0):
    return np.where(z > 0, z, alpha * (np.exp(z) - 1))


def d_elu_dz(z, alpha=1.0):
    return np.where(z > 0, 1.0, elu(z, alpha) + alpha)


activations = {
    "Relu": relu,
    "Sigmoid": sigmoid,
    "Sigmoid_stable": sigmoid_stable,
    "Tanh": tanh_act,
    "LeakyRelu": leaky_relu,
    "Sofplus": softplus,
    "ELU": elu,
}

# tuple (mode, fonction) : mode = "z"   -> derivee exprimee en fonction de z (pre-activation)
#                          mode = "out" -> derivee exprimee en fonction de out = f(z) (post-activation)
d_activations = {
    "Relu": ("z", d_relu_dz),
    "Sigmoid": ("out", d_sigmoid_dout),
    "Sigmoid_stable": ("out", d_sigmoid_dout),
    "Tanh": ("out", d_tanh_dout),
    "LeakyRelu": ("z", d_leaky_relu_dz),
    "Sofplus": ("z", d_softplus_dz),
    "ELU": ("z", d_elu_dz),
}

couleurs = {
    "Relu": "tab:blue",
    "Sigmoid": "tab:green",
    "Sigmoid_stable": "tab:purple",
    "Tanh": "tab:red",
    "LeakyRelu": "tab:orange",
    "Sofplus": "tab:cyan",
    "ELU": "tab:pink",
}

markers = {
    "Relu": "o",
    "Sigmoid": "s",
    "Sigmoid_stable": "D",
    "Tanh": "^",
    "LeakyRelu": "*",
    "Sofplus": "+",
    "ELU": "x",
}


def apply_derivative(name, z, out):
    """Calcule la derivee de l'activation `name`, en utilisant z ou out selon le mode declare."""
    mode, fn = d_activations[name]
    return fn(out) if mode == "out" else fn(z)


def plot_activations():
    x = np.linspace(-3, 3, 600)

    # --- Trace comparatif sur une seule figure ---
    plt.figure(figsize=(7, 6))
    for name, fn in activations.items():
        plt.plot(x, fn(x), label=name, color=couleurs[name], marker=markers[name], markersize=5, markevery=40)
    plt.title("Comparaison des fonctions d'activation")
    plt.xlabel("X")
    plt.ylabel("Y=f(x)")
    plt.grid(True)
    plt.legend()
    savefig("01_activations_comparatif.png")
    plt.close()

    # --- Grille 2x2 (4 fonctions de base) ---
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True)
    axes = axes.ravel()
    for ax, name in zip(axes, ["Relu", "Sigmoid", "Sigmoid_stable", "Tanh"]):
        fn = activations[name]
        ax.plot(x, fn(x), label=name, color=couleurs[name], marker=markers[name], markersize=5, markevery=40)
        ax.set_title(name)
        ax.set_xlabel("X")
        ax.set_ylabel(f"Y={name}(x)")
        ax.grid(True)
        ax.legend()
    plt.tight_layout()
    savefig("02_activations_grille_2x2.png")
    plt.close()

    # --- Grille 3x2 (6 fonctions, incluant les extensions Softplus/ELU) ---
    fig, axes = plt.subplots(3, 2, figsize=(9, 10), sharex=True)
    axes = axes.ravel()
    noms = list(activations.keys())[:6]
    for ax, name in zip(axes, noms):
        fn = activations[name]
        ax.plot(x, fn(x), label=name, color=couleurs[name], marker=markers[name], markersize=5, markevery=40)
        ax.set_title(name)
        ax.set_xlabel("X")
        ax.set_ylabel(f"Y={name}(x)")
        ax.grid(True)
        ax.legend()
    plt.tight_layout()
    savefig("03_activations_grille_3x2.png")
    plt.close()


# ===========================================================================
# 2. Mini reseau de neurones (2 -> 3 -> 1)
# ===========================================================================
def init_params(input_dim, hidden_dim, output_dim, seed=42, scale=0.5):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, scale, size=(input_dim, hidden_dim))
    b1 = np.zeros((1, hidden_dim))
    W2 = rng.normal(0, scale, size=(hidden_dim, output_dim))
    b2 = np.zeros((1, output_dim))
    return W1, b1, W2, b2


def forward(X, W1, b1, W2, b2, act_hid, act_out):
    Z1 = X @ W1 + b1
    A1 = activations[act_hid](Z1)
    Z2 = A1 @ W2 + b2
    y_hat = activations[act_out](Z2)
    cache = (X, Z1, A1, Z2, y_hat)
    return y_hat, cache


def mse(y_hat, y):
    return np.mean((y_hat - y) ** 2)


def train(X, y, W1, b1, W2, b2, lr=0.8, epochs=2000, f_act_hid="Tanh", f_act_out="Sigmoid_stable", verbose=True):
    """Boucle d'entrainement : forward -> loss -> backprop -> mise a jour (gradient descent)."""
    losses = []
    N = y.shape[0]
    print_every = max(1, epochs // 10)

    for epoch in range(epochs):
        # ---------- Forward ----------
        y_hat, (Xc, Z1, A1, Z2, yhc) = forward(X, W1, b1, W2, b2, f_act_hid, f_act_out)

        # ---------- Loss ----------
        L = mse(y_hat, y)
        losses.append(L)

        # ---------- Backprop ----------
        dY = 2 * (y_hat - y) / N                              # dL/dy_hat            (N,1)
        dZ2 = dY * apply_derivative(f_act_out, Z2, y_hat)      # y_hat = act_out(Z2)  (N,1)

        dW2 = A1.T @ dZ2                                       # (hidden,1)
        db2 = np.sum(dZ2, axis=0, keepdims=True)               # (1,1)

        dA1 = dZ2 @ W2.T                                       # (N,hidden)
        dZ1 = dA1 * apply_derivative(f_act_hid, Z1, A1)         # (N,hidden)

        dW1 = X.T @ dZ1                                        # (input,hidden)
        db1 = np.sum(dZ1, axis=0, keepdims=True)                # (1,hidden)

        # ---------- Update (gradient descent) ----------
        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

        if verbose and epoch % print_every == 0:
            print(f"epoch={epoch:6d}  loss={L:.6f}")

    return W1, b1, W2, b2, losses


# ===========================================================================
# 3. Dataset XOR bruite + separation train / test
# ===========================================================================
def make_noisy_xor(n=50, noise=0.1, flip=0.1, seed=0):
    """Genere un dataset XOR bruite.

    Duplique chaque coin du XOR `n` fois, ajoute un bruit gaussien N(0, noise)
    aux entrees, puis inverse aleatoirement une fraction `flip` des labels.
    """
    rng = np.random.default_rng(seed)

    coins = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    labels = np.array([[0], [1], [1], [0]], dtype=float)

    x = np.repeat(coins, n, axis=0)
    y = np.repeat(labels, n, axis=0)

    x = x + rng.normal(0, noise, x.shape)

    mask = rng.random(len(y)) < flip
    y[mask] = 1 - y[mask]

    return x, y


def split_dataset(X, y, test_ratio=0.2, seed=0):
    rng = np.random.default_rng(seed)
    N = len(X)

    indices = np.arange(N)
    rng.shuffle(indices)
    cut = int((1 - test_ratio) * N)

    train_idx, test_idx = indices[:cut], indices[cut:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


# ===========================================================================
# 4. Evaluation : matrice de confusion, metriques, ROC / AUC
# ===========================================================================
def confusion_matrix(y_true, y_pred):
    y_true = y_true.ravel()
    y_pred = y_pred.ravel()

    TP = int(np.sum((y_true == 1) & (y_pred == 1)))
    TN = int(np.sum((y_true == 0) & (y_pred == 0)))
    FP = int(np.sum((y_true == 0) & (y_pred == 1)))
    FN = int(np.sum((y_true == 1) & (y_pred == 0)))
    return TP, TN, FP, FN


def classification_metrics(TP, TN, FP, FN):
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return accuracy, precision, recall, f1


def roc_curve(y_true, y_score):
    thresholds = np.linspace(1, 0, 200)
    TPR, FPR = [], []

    for t in thresholds:
        y_pred = (y_score >= t).astype(int)
        TP, TN, FP, FN = confusion_matrix(y_true, y_pred)
        TPR.append(TP / (TP + FN) if (TP + FN) > 0 else 0.0)
        FPR.append(FP / (FP + TN) if (FP + TN) > 0 else 0.0)

    return np.array(FPR), np.array(TPR)


# ===========================================================================
# 5. Pipeline principal : XOR propre -> XOR bruite -> evaluation
# ===========================================================================
def run_xor_clean():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[0], [1], [1], [0]], dtype=float)

    plt.figure(figsize=(5, 5))
    sc = plt.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap="viridis", s=200, edgecolors="k")
    plt.colorbar(sc)
    plt.title("Points de Xor")
    plt.xlabel("Attribut x1")
    plt.ylabel("Attribut x2")
    plt.grid(True)
    savefig("04_xor_points.png")
    plt.close()

    act_hid, act_out = "Tanh", "Sigmoid_stable"
    W1, b1, W2, b2 = init_params(2, 3, 1, seed=42)

    y_hat0, _ = forward(X, W1, b1, W2, b2, act_hid, act_out)
    print("Predictions avant entrainement :\n", y_hat0)
    print("Loss initiale :", mse(y_hat0, y))

    W1t, b1t, W2t, b2t, losses = train(X, y, W1.copy(), b1.copy(), W2.copy(), b2.copy(), lr=0.8, epochs=4000)
    y_pred, _ = forward(X, W1t, b1t, W2t, b2t, act_hid, act_out)
    print("Probas finales :\n", y_pred)
    print("Classes finales :\n", (y_pred >= 0.5).astype(int))

    plt.figure(figsize=(7, 5))
    plt.plot(losses)
    plt.title("Convergence de la loss (MSE) - XOR propre")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    savefig("05_xor_convergence.png")
    plt.close()

    RESULTS["xor_clean"] = {
        "loss_initiale": float(mse(y_hat0, y)),
        "loss_finale": float(losses[-1]),
        "probas_finales": y_pred.ravel().tolist(),
        "classes_finales": (y_pred >= 0.5).astype(int).ravel().tolist(),
    }
    return act_hid, act_out


def run_noisy_xor_eval(act_hid, act_out):
    X_noisy, y_noisy = make_noisy_xor(n=100, noise=0.25, flip=0.04, seed=0)

    plt.figure(figsize=(5, 5))
    sc = plt.scatter(X_noisy[:, 0], X_noisy[:, 1], c=y_noisy.ravel(), cmap="viridis", s=15, alpha=0.6)
    plt.colorbar(sc)
    plt.title("Dataset XOR bruite")
    plt.xlabel("Attribut x1")
    plt.ylabel("Attribut x2")
    plt.grid(True)
    savefig("06_xor_bruite_points.png")
    plt.close()

    X_train, X_test, y_train, y_test = split_dataset(X_noisy, y_noisy, test_ratio=0.2, seed=0)
    print("Train size :", X_train.shape, " Test size :", X_test.shape)

    W1b, b1b, W2b, b2b = init_params(2, 3, 1, seed=42)
    W1f, b1f, W2f, b2f, losses_noisy = train(X_train, y_train, W1b, b1b, W2b, b2b, lr=0.5, epochs=20000)

    plt.figure(figsize=(7, 5))
    plt.plot(losses_noisy)
    plt.title("Convergence de la loss (MSE) - XOR bruite")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    savefig("07_xor_bruite_convergence.png")
    plt.close()

    y_score, _ = forward(X_test, W1f, b1f, W2f, b2f, act_hid, act_out)
    y_pred_test = (y_score >= 0.5).astype(int)

    TP, TN, FP, FN = confusion_matrix(y_test, y_pred_test)
    print("TP :", TP, " TN :", TN, " FP :", FP, " FN :", FN)

    cm = np.array([[TP, FN], [FP, TN]])
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues", alpha=0.5)
    plt.title("Matrice de confusion")
    plt.colorbar()
    plt.xticks([0, 1], ["Predit 1", "Predit 0"])
    plt.yticks([0, 1], ["Reel 1", "Reel 0"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12)
    plt.xlabel("Classe predite")
    plt.ylabel("Classe reelle")
    savefig("08_matrice_confusion.png")
    plt.close()

    accuracy, precision, recall, f1 = classification_metrics(TP, TN, FP, FN)
    print(f"Accuracy={accuracy:.4f}  Precision={precision:.4f}  Recall={recall:.4f}  F1={f1:.4f}")

    FPR, TPR = roc_curve(y_test, y_score)
    auc = integr.trapezoid(TPR, FPR)
    print("AUC =", auc)

    plt.figure(figsize=(6, 6))
    plt.plot(FPR, TPR, label=f"ROC (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="tab:orange", label="Random")
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.grid(True)
    plt.legend()
    savefig("09_roc_curve.png")
    plt.close()

    RESULTS["xor_noisy"] = {
        "train_size": list(X_train.shape),
        "test_size": list(X_test.shape),
        "loss_finale": float(losses_noisy[-1]),
        "TP": TP, "TN": TN, "FP": FP, "FN": FN,
        "accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1,
        "auc": float(auc),
    }
    return X_train, y_train, X_test, y_test, act_hid, act_out


# ===========================================================================
# 6. Etude de l'influence des hyperparametres
# ===========================================================================
def study_learning_rate(X_train, y_train, X_test, y_test, act_hid, act_out):
    learning_rates = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0]
    epochs_lr = 5000
    results_lr = []

    plt.figure(figsize=(8, 5))
    for lr in learning_rates:
        W1_, b1_, W2_, b2_ = init_params(2, 3, 1, seed=42)
        W1_, b1_, W2_, b2_, losses_ = train(X_train, y_train, W1_, b1_, W2_, b2_, lr=lr, epochs=epochs_lr, verbose=False)
        plt.plot(losses_, label=f"lr={lr}")

        y_score_, _ = forward(X_test, W1_, b1_, W2_, b2_, act_hid, act_out)
        y_pred_ = (y_score_ >= 0.5).astype(int)
        TP_, TN_, FP_, FN_ = confusion_matrix(y_test, y_pred_)
        acc_, *_ = classification_metrics(TP_, TN_, FP_, FN_)
        results_lr.append({"lr": lr, "loss_finale": float(losses_[-1]), "accuracy_test": acc_})

    plt.title("Influence du learning rate sur la convergence")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.yscale("log")
    plt.grid(True)
    plt.legend()
    savefig("10_influence_learning_rate.png")
    plt.close()

    print("\n-- Influence du learning rate --")
    for r in results_lr:
        print(r)
    RESULTS["influence_lr"] = results_lr


def study_hidden_size(X_train, y_train, X_test, y_test, act_hid, act_out):
    hidden_sizes = [1, 2, 3, 5, 10, 20]
    epochs_hidden = 8000
    results_hidden = []

    for h in hidden_sizes:
        W1_, b1_, W2_, b2_ = init_params(2, h, 1, seed=42)
        W1_, b1_, W2_, b2_, losses_ = train(X_train, y_train, W1_, b1_, W2_, b2_, lr=0.5, epochs=epochs_hidden, verbose=False)
        y_score_, _ = forward(X_test, W1_, b1_, W2_, b2_, act_hid, act_out)
        y_pred_ = (y_score_ >= 0.5).astype(int)
        TP_, TN_, FP_, FN_ = confusion_matrix(y_test, y_pred_)
        acc_, *_ = classification_metrics(TP_, TN_, FP_, FN_)
        results_hidden.append({"hidden": h, "loss_finale": float(losses_[-1]), "accuracy_test": acc_})

    accs_hidden = [r["accuracy_test"] for r in results_hidden]
    plt.figure(figsize=(7, 5))
    plt.plot(hidden_sizes, accs_hidden, marker="o", color="tab:blue")
    plt.title("Influence du nombre de neurones caches sur l'accuracy (test)")
    plt.xlabel("Nombre de neurones caches")
    plt.ylabel("Accuracy (test)")
    plt.grid(True)
    savefig("11_influence_hidden_size.png")
    plt.close()

    print("\n-- Influence du nombre de neurones caches --")
    for r in results_hidden:
        print(r)
    RESULTS["influence_hidden"] = results_hidden


def study_activation_choice(X_train, y_train, X_test, y_test, act_out):
    hidden_activations = ["Tanh", "Relu", "LeakyRelu", "Sigmoid_stable", "Sofplus", "ELU"]
    epochs_act = 8000
    results_act = []

    for name in hidden_activations:
        W1_, b1_, W2_, b2_ = init_params(2, 3, 1, seed=42)
        W1_, b1_, W2_, b2_, losses_ = train(
            X_train, y_train, W1_, b1_, W2_, b2_,
            lr=0.5, epochs=epochs_act, f_act_hid=name, f_act_out=act_out, verbose=False,
        )
        y_score_, _ = forward(X_test, W1_, b1_, W2_, b2_, act_hid=name, act_out=act_out)
        y_pred_ = (y_score_ >= 0.5).astype(int)
        TP_, TN_, FP_, FN_ = confusion_matrix(y_test, y_pred_)
        acc_, *_ = classification_metrics(TP_, TN_, FP_, FN_)
        results_act.append({"activation": name, "loss_finale": float(losses_[-1]), "accuracy_test": acc_})

    accs_act = [r["accuracy_test"] for r in results_act]
    plt.figure(figsize=(8, 5))
    plt.bar(hidden_activations, accs_act, color="tab:green")
    plt.title("Influence de la fonction d'activation cachee sur l'accuracy (test)")
    plt.xlabel("Activation (couche cachee)")
    plt.ylabel("Accuracy (test)")
    plt.grid(True, axis="y")
    savefig("12_influence_activation.png")
    plt.close()

    print("\n-- Influence de la fonction d'activation cachee --")
    for r in results_act:
        print(r)
    RESULTS["influence_activation"] = results_act


# ===========================================================================
# Execution principale
# ===========================================================================
if __name__ == "__main__":
    plot_activations()

    act_hid, act_out = run_xor_clean()
    X_train, y_train, X_test, y_test, act_hid, act_out = run_noisy_xor_eval(act_hid, act_out)

    study_learning_rate(X_train, y_train, X_test, y_test, act_hid, act_out)
    study_hidden_size(X_train, y_train, X_test, y_test, act_hid, act_out)
    study_activation_choice(X_train, y_train, X_test, y_test, act_out)

    results_path = os.path.join(FIG_DIR, "..", "results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, indent=2, ensure_ascii=False)
    print("\nResultats enregistres dans", os.path.abspath(results_path))
