import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dslr.func import count_

import sys

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python pair_plot.py <dataset.csv>")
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

    fig, ax = plt.subplots(count, count, figsize=(3 * count, 3 * count))

    maisons = [
        (G, 'Gryffindor', 'red'),
        (S, 'Slytherin', 'green'),
        (R, 'Ravenclaw', 'blue'),
        (H, 'Hufflepuff', 'yellow'),
    ]

    for i, col_y in enumerate(cnames):
        for j, col_x in enumerate(cnames):
            current_ax = ax[i, j] if count > 1 else ax

            if i == j:
                for maison_df, nom, couleur in maisons:
                    current_ax.hist(
                        maison_df[col_x],
                        bins=20,
                        alpha=0.5,
                        label=nom,
                        color=couleur,
                        edgecolor='black',
                        linewidth=1.2,
                    )
            else:
                for maison_df, nom, couleur in maisons:
                    current_ax.scatter(
                        maison_df[col_x],
                        maison_df[col_y],
                        alpha=0.5,
                        s=15,
                        label=nom,
                        color=couleur,
                        edgecolors='black',
                        linewidths=0.4,
                    )

            if i == 0:
                current_ax.set_title(col_x, fontsize=10)
            if i == count - 1:
                current_ax.set_xlabel(col_x, fontsize=9)
            if j == 0:
                current_ax.set_ylabel(col_y, fontsize=9)

    handles, labels = (ax[0, 0] if count > 1 else ax).get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right')

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    plt.show()