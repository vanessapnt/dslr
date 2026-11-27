import numpy as np
import json
import sys

def load_weights(path):
    with open(path) as f:
        w = json.load(f) #-> Python dict
    features = w["features"]
    houses = w["houses"]
    mean = np.array(w["mean"])
    std = np.array(w["std"])
    thetas = {house: np.array(w["thetas"][house]) for house in houses}
    return features, houses, mean, std, thetas

def load_dataset(path, features):
    with open(path) as f:
        lines = f.read().splitlines()

    header = lines[0].split(",")
    index_col = header.index("Index")

    indexes = []
    X_rows = []
    for line in lines[1:]:
        cells = line.split(",")
        indexes.append(int(cells[index_col]))
        values = []
        for feature in features:
            cell = cells[header.index(feature)]
            if cell == "":
                values.append(np.nan)
            else:
                values.append(float(cell))
        X_rows.append(values)
    return indexes, np.array(X_rows)

def normalize(X_raw, mean, std):
    X_norm = (X_raw - mean) / std
    X_norm[np.isnan(X_norm)] = 0 # True/False np.array
    return X_norm

def add_x0(X):
    m = X.shape[0]
    ones = np.ones((m, 1))
    return np.concatenate((ones, X), axis=1)

# le score lineaire pour 1 exemple
# z = theta^T x = theta0 * x0 + theta1 * x1 + ... + thetan * xn
# return entre -infini et +infini
# theta = vecteur de poids géneré par le training
# x = les données d'un seul exemple
def z(theta, x):
    return np.dot(theta, x)

# la fonction sigmoide 
# transforme z en proba entre 0 et 1
def g(z_value):
    return 1 / (1+ np.exp(-z_value))

def h(theta, x):
    return g(z(theta, x))

# thetas = dict avec 4 vecteurs de poids(1 par maison)
def predict(thetas, houses, X):
    m = X.shape[0]
    predictions = []
    for i in range(m): #pour chaque eleve
        best_house = None
        best_proba = -1
        for house in houses:
            proba = h(thetas[house], X[i])
            if proba > best_proba:
                best_proba = proba
                best_house = house
        predictions.append(best_house)
    return predictions

def write_houses(indexes, predictions, path="houses.csv"):
    with open(path, "w") as f:
        f.write("Index,Hogwarts House\n")
        for i in range(len(indexes)):
            f.write(f"{indexes[i]},{predictions[i]}\n")

def main():
    if len(sys.argv) != 3:
        print("Usage : python logreg_predict.py dataset_test.csv weights.json")
        return

    try:
        features, houses, mean, std, thetas = load_weights(sys.argv[2])
    except (OSError, ValueError, KeyError) as e:
        print(f"Erreur : fichier de poids invalide '{sys.argv[2]}' ({e})")
        print("Usage : python logreg_predict.py dataset_test.csv weights.json")
        return
    try:
        indexes, X_raw = load_dataset(sys.argv[1], features)
    except (OSError, ValueError, IndexError) as e:
        print(f"Erreur : dataset invalide '{sys.argv[1]}' ({e})")
        print("Usage : python logreg_predict.py dataset_test.csv weights.json")
        return

    X = normalize(X_raw, mean, std)
    X = add_x0(X)

    predictions = predict(thetas, houses, X)
    write_houses(indexes, predictions)

if __name__ == "__main__":
    main()