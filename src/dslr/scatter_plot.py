import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import sys

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scatter_plot.py <dataset.csv>")
        sys.exit(1)

    df = pd.read_csv(sys.argv[1])
    df = df.drop(['Index'], axis=1)

    cnames = df.select_dtypes(include=[np.number]).columns.tolist()

    paires = []
    nb_cols = 0
    for _ in cnames:
        nb_cols += 1

    for i in range(nb_cols):
        for j in range(i + 1, nb_cols):
            paires.append((cnames[i], cnames[j]))

    nb_paires = 0
    for _ in paires:
        nb_paires += 1

    ncols = 4
    nrows = math.ceil(nb_paires / ncols)

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4.5 * ncols, 3.8 * nrows))
    axes_plats = axes.flatten()

    maisons = {
        "Gryffindor": "red",
        "Slytherin": "green",
        "Ravenclaw": "blue",
        "Hufflepuff": "gold",
    }

    for idx in range(nb_paires):
        ax = axes_plats[idx]
        col_x, col_y = paires[idx]

        sous_df = df[["Hogwarts House", col_x, col_y]].dropna()

        for maison, couleur in maisons.items():
            masque = sous_df["Hogwarts House"] == maison
            ax.scatter(
                sous_df.loc[masque, col_x],
                sous_df.loc[masque, col_y],
                alpha=0.5,
                s=12,
                color=couleur,
                label=maison,
            )

        ax.set_xlabel(col_x, fontsize=8)
        ax.set_ylabel(col_y, fontsize=8)
        ax.tick_params(labelsize=7)

    total_cases = nrows * ncols
    for idx in range(nb_paires, total_cases):
        axes_plats[idx].set_visible(False)

    handles, labels = axes_plats[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=True)

    fig.suptitle("Comparaison des paires de matières (scatter plots)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()
