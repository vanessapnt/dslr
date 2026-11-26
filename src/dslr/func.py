import numpy as np




def std_(data) -> float:
    """Computes the standard deviation of a list of numbers."""
    if count_(data) == 0:
        return None
    mean = mean_(data)
    variance = mean_((data - mean) ** 2)
    return np.sqrt(variance)


def mean_(data) -> float:
    """Computes the mean of a list of numbers."""
    if count_(data) == 0:
        return None
    somme = 0
    for value in data:
        somme += value
    return somme / count_(data)

def count_(data) -> int:
    """Counts the number of elements in a list."""
    count = 0
    for _ in data:
        count += 1
    return count

def min_(data) -> float:
    """Finds the minimum value in a list of numbers."""
    if count_(data) == 0:
        return None
    min_val = data[0]
    for value in data:
        if value < min_val:
            min_val = value
    return min_val

def max_(data) -> float:
    """Finds the maximum value in a list of numbers."""
    if count_(data) == 0:
        return None
    max_val = data[0]
    for value in data:
        if value > max_val:
            max_val = value
    return max_val

def quantile_(data, q) -> float: 
    """Computes the q-th quantile of a list of numbers."""
    if count_(data) == 0:
        return None
    n = count_(data)
    sorted_data = sorted(data)
    index = int(q * (n - 1))
    return sorted_data[index]

def describe_(data) -> dict:
    """Computes descriptive statistics for a list of numbers."""
    if count_(data) == 0:
        return None
    return {
        'count': count_(data),
        'mean': mean_(data),
        'std': std_(data),
        'min': min_(data),
        '25%': quantile_(data, 0.25),
        '50%': quantile_(data, 0.5),
        '75%': quantile_(data, 0.75),
        'max': max_(data)
    }