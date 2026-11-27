import pandas as pd
import numpy as np
from dslr.func import describe_

import sys


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    if len(args) != 1:
        print("Usage: python describe.py <dataset.csv> [--bonus]")
        return 1
    extended = '--bonus' in sys.argv

    try:
        df = pd.read_csv(args[0])
    except:
        print("File error.")
        return 1
    df = df.drop(columns=['Index'], errors='ignore')
    df = df.select_dtypes(include=[np.number])

    result = pd.DataFrame({c: describe_(df[c], extended) for c in df.columns})
    print(result.to_string())
        
    if not extended:
        print("\nPandas describe() comparison:")
        try:
            pd.testing.assert_frame_equal(result, df.describe(), check_dtype=False, atol=1e-9)
            print("describe.py is equal to describe base function.")
        except:
            print("describe.py is not equal to describe base function.")
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())