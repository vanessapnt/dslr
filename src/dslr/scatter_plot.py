import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import sys

from dslr.func import count_


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scatter_plot.py <dataset.csv>")
        sys.exit(1)

    try:
        df = pd.read_csv(sys.argv[1])
    except:
        print("File error.")
        sys.exit(1)
    
    if 'Index' in df.columns:
        df = df.drop(columns=['Index'])
        
    df = df.dropna()

    G = df[df['Hogwarts House'] == 'Gryffindor'].select_dtypes(include=[np.number])
    S = df[df['Hogwarts House'] == 'Slytherin'].select_dtypes(include=[np.number])
    R = df[df['Hogwarts House'] == 'Ravenclaw'].select_dtypes(include=[np.number])
    H = df[df['Hogwarts House'] == 'Hufflepuff'].select_dtypes(include=[np.number])

    cnames = df.select_dtypes(include=[np.number]).columns.tolist()
    count = count_(cnames)

    paires = []
    for i in range(count):
        for j in range(i + 1, count):
            paires.append((cnames[i], cnames[j]))

    nb_paires = count_(paires)
    ncols = 4
    nrows = (nb_paires + ncols - 1) // ncols

    fig, ax = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = ax.flatten()

    for idx in range(nb_paires):
        col_x, col_y = paires[idx]
        current_ax = axes[idx]

        current_ax.scatter(G[col_x], G[col_y], alpha=0.5, label='Gryffindor', color='red', edgecolor='black', linewidth=0.5)
        current_ax.scatter(S[col_x], S[col_y], alpha=0.5, label='Slytherin', color='green', edgecolor='black', linewidth=0.5)
        current_ax.scatter(R[col_x], R[col_y], alpha=0.5, label='Ravenclaw', color='blue', edgecolor='black', linewidth=0.5)
        current_ax.scatter(H[col_x], H[col_y], alpha=0.5, label='Hufflepuff', color='yellow', edgecolor='black', linewidth=0.5)

        current_ax.set_title(f'{col_x} vs {col_y}', fontsize=9)
        current_ax.set_xlabel(col_x, fontsize=8)
        current_ax.set_ylabel(col_y, fontsize=8)
        current_ax.legend(fontsize=7)

    total_cases = nrows * ncols
    for idx in range(nb_paires, total_cases):
        axes[idx].set_visible(False)

    fig.tight_layout()
    plt.show()
