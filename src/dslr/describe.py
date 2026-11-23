import pandas as pd
import numpy as np
from dslr.func import *

import sys


def main() -> int:
    df = pd.read_csv(sys.argv[1])
    df = df.drop(['Index'], axis=1)
    df = df.fillna(0)

    df_num = df.select_dtypes(include=[np.number])
    col = [f'Feature {i + 1}' for i in range(len(df_num.columns))]

    cnames = df_num.columns.tolist()


    data = [[count_(df_num[cname]),
            mean_(df_num[cname]),
            std_(df_num[cname]),
            min_(df_num[cname]),
            quantile_(df_num[cname], 0.25),
            quantile_(df_num[cname], 0.5),
            quantile_(df_num[cname], 0.75),
            max_(df_num[cname])] for cname in cnames]


    # print(f'len(data): {len(data)}\nlen(col): {len(col)}\nlen(cnames): {len(cnames)}\ndata shape: {np.array(data).T.shape}')
    describe = pd.DataFrame(np.array(data).T, columns=col, 
                            index=['Count', 'Mean', 'Std', 'Min', '25%', '50%', '75%', 'Max'])

    print(describe)
    return 0
    
    

if __name__ == "__main__":
    main()