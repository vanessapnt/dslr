import pandas as pd
import numpy as np

import sys


def main() -> int:
    df = pd.read_csv(sys.argv[1])
    print(df["Hogwarts House"].count())
    return 0
    data = []
    describe = pd.DataFrame(data, columns=['Feature 1', 'Feature 2', 'Feature 3', 'Feature 4'], 
                            index=['Count', 'Mean', 'Std', 'Min', '25%', '50%', '75%', 'Max'])
    

if __name__ == "__main__":
    main()