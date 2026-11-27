import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dslr.func import count_

import sys
    
if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python histogram.py <dataset.csv>")
        sys.exit(1)
    
    try:
        df = pd.read_csv(sys.argv[1])
    except:
        print("File error.")
        sys.exit(1)
    
    if 'Index' in df.columns:
        df = df.drop(['Index'], axis=1)
    
    df = df.dropna()

    G = df[df['Hogwarts House'] == 'Gryffindor'].select_dtypes(include=[np.number])
    S = df[df['Hogwarts House'] == 'Slytherin'].select_dtypes(include=[np.number])
    R = df[df['Hogwarts House'] == 'Ravenclaw'].select_dtypes(include=[np.number])
    H = df[df['Hogwarts House'] == 'Hufflepuff'].select_dtypes(include=[np.number])

    cnames = df.select_dtypes(include=[np.number]).columns.tolist()
    count = count_(cnames)

    fig, ax = plt.subplots(count, figsize=(13, 3 * count))

    for i, col in enumerate(cnames):
        ax[i].hist(G[col], bins=20, alpha=0.5, label='Gryffindor', color='red', edgecolor='black', linewidth=1.2)
        ax[i].hist(S[col], bins=20, alpha=0.5, label='Slytherin', color='green', edgecolor='black', linewidth=1.2)
        ax[i].hist(R[col], bins=20, alpha=0.5, label='Ravenclaw', color='blue', edgecolor='black', linewidth=1.2)
        ax[i].hist(H[col], bins=20, alpha=0.5, label='Hufflepuff', color='yellow', edgecolor='black', linewidth=1.2)
        ax[i].set_title(col)
        ax[i].legend()
        ax[i].set_xlabel('Score')
        ax[i].set_ylabel('Nombre d\'étudiants')
    
    plt.show()