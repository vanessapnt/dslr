import numpy as np
import sys
import json

HOUSES = ["Gryffindor", "Hufflepuff", "Ravenclaw", "Slytherin"]

FEATURES = [
    "Astronomy",
    "Herbology",
    "Divination",
    "Muggle Studies",
    "Ancient Runes",
    "History of Magic",
    "Transfiguration",
    "Potions",
    "Charms",
    "Flying",
]

ALPHA = 0.1
N_ITERS = 2000
EPS = 1e-15
BATCH_SIZE = 32

def load_dataset(path):
    with open(path) as f:
        lines = f.read().splitlines()

    header = lines[0].split(",")
    house_col = header.index("Hogwarts House")

    houses = []
    X_rows = []
    for line in lines[1:]:
        cells = line.split(",")
        houses.append(cells[house_col])
        values = []
        for feature in FEATURES:
            cell = cells[header.index(feature)]
            if cell == "":
                values.append(np.nan)
            else:
                values.append(float(cell))
        X_rows.append(values)
    return np.array(X_rows), np.array(houses)

def compute_mean_std(X_raw):
    mean = np.nanmean(X_raw, axis=0)
    std = np.nanstd(X_raw, axis=0)
    return mean, std

def normalize(X_raw, mean, std):
    X_norm = (X_raw - mean) / std
    X_norm[np.isnan(X_norm)] = 0 # True/False np.array
    return X_norm

def add_x0(X):
    m = X.shape[0]
    ones = np.ones((m, 1))
    return np.concatenate((ones, X), axis=1)

def g(z):
    return 1 / (1 + np.exp(-z))

def h(theta, X):
    return g(np.dot(X, theta))

# erreur sur tous les eleves
def cost_func(theta, X, y):
    m = X.shape[0]
    cost_sum = 0
    for i in range(m):
        h_i = h(theta, X[i])
        h_i = max(h_i, EPS) # pour eviter log(0)
        h_i = min(h_i, 1 - EPS)
        loss_i = -y[i] * np.log(h_i) - (1 - y[i]) * np.log(1 - h_i)
        cost_sum += loss_i
    return cost_sum / m

def gradient(theta, X, y):
    m = X.shape[0]
    errors = h(theta, X) - y
    return np.dot(X.T, errors) / m

def stochastic_gradient(theta, x_i, y_i):
    error = h(theta, x_i) - y_i
    return error * x_i # tous les grads calcules d'un coup

def gradient_descent(X, y, alpha, n_iters, house):
    n_params = X.shape[1]
    theta = np.zeros(n_params)
    for it in range(n_iters):
        grad = gradient(theta, X, y)
        for j in range(n_params):
            theta[j] = theta[j] - alpha * grad[j]

        if it % 500 == 0 or it == n_iters - 1:
            cost = cost_func(theta, X, y)
            print(f"  [{house:10s}] iteration {it:5d} | cost = {cost:.4f}")
    return theta

def stochastic_gradient_descent(X, y, alpha, n_iters, house):
    n_params = X.shape[1]
    m = X.shape[0]
    theta = np.zeros(n_params)
    for it in range(n_iters):
        for k in np.random.permutation(m):
            grad = stochastic_gradient(theta, X[k], y[k]) 
            for j in range(n_params):
                theta[j] = theta[j] - alpha * grad[j]

        if it % 500 == 0 or it == n_iters - 1:
            cost = cost_func(theta, X, y)
            print(f"  [{house:10s}] iteration {it:5d} | cost = {cost:.4f}")
    return theta

def mini_batch_gradient_descent(X, y, alpha, n_iters, house):
    n_params = X.shape[1]
    m = X.shape[0]
    theta = np.zeros(n_params)
    for it in range(n_iters):
        idx = np.random.permutation(m)
        for start in range(0, m, BATCH_SIZE):
            batch = idx[start:start + BATCH_SIZE]
            grad = gradient(theta, X[batch], y[batch])
            for j in range(n_params):
                theta[j] = theta[j] - alpha * grad[j]

        if it % 500 == 0 or it == n_iters - 1:
            cost = cost_func(theta, X, y)
            print(f"  [{house:10s}] iteration {it:5d} | cost = {cost:.4f}")
    return theta

ALGOS = {
    "gd": (gradient_descent, N_ITERS),
    "sgd": (stochastic_gradient_descent, 20),
    "minibatch": (mini_batch_gradient_descent, 100),
}
DEFAULT_ALGO = "gd"

def main():
    if len(sys.argv) not in [2, 3]:
        print(f"Usage : python logreg_train.py dataset_train.csv [{'|'.join(ALGOS)}]")
        return

    algo_name = sys.argv[2] if len(sys.argv) == 3 else DEFAULT_ALGO
    if algo_name not in ALGOS:
        print(f"Algos disponibles : {', '.join(ALGOS)}")
        return
    optimize, n_iters = ALGOS[algo_name]

    try:
        X_raw, houses = load_dataset(sys.argv[1])
    except (OSError, ValueError, IndexError) as e:
        print(f"Erreur : dataset invalide '{sys.argv[1]}' ({e})")
        print(f"Usage : python logreg_train.py dataset_train.csv [{'|'.join(ALGOS)}]")
        return

    keep = np.isin(houses, HOUSES)
    X_raw = X_raw[keep]
    houses = houses[keep]
    if len(houses) == 0:
        print(f"Erreur : aucun eleve avec une maison dans '{sys.argv[1]}' (utiliser dataset_train.csv)")
        return

    mean, std = compute_mean_std(X_raw)
    X = normalize(X_raw, mean, std)
    X = add_x0(X)

    thetas = {}
    for house in HOUSES:
        y = (houses == house).astype(float)
        thetas[house] = optimize(X, y, ALPHA, n_iters, house)

    probas = np.column_stack([h(thetas[house], X) for house in HOUSES])
    predicted = np.array(HOUSES)[np.argmax(probas, axis=1)]
    accuracy = np.mean(predicted == houses)
    print(f"Precision sur le train : {accuracy:.2%}")

    weights = {
        "features": FEATURES,
        "houses": HOUSES,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "thetas": {house: thetas[house].tolist() for house in HOUSES},
    }
    with open("weights.json", "w") as f:
        json.dump(weights, f, indent=2)
    print("Poids sauvegardes dans weights.json")

if __name__ == "__main__":
    main()