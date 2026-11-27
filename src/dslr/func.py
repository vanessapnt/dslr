def var_(data) -> float:
    """Computes the variance of a list of numbers."""
    n = count_(data)
    if n < 2:
        return None
    m = mean_(data)
    total = 0
    for value in data:
        total += (value - m) ** 2
    return total / (n - 1)


def std_(data) -> float:
    """Computes the standard deviation of a list of numbers."""
    v = var_(data)
    return None if v is None else v ** 0.5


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
    min_val = None
    for value in data:
        if min_val is None or value < min_val:
            min_val = value
    return min_val


def max_(data) -> float:
    """Finds the maximum value in a list of numbers."""
    max_val = None
    for value in data:
        if max_val is None or value > max_val:
            max_val = value
    return max_val


def quantile_(data, q) -> float: 
    """Computes the q-th quantile of a list of numbers."""
    n = count_(data)
    if n == 0:
        return None
    sorted_data = sorted(data)
    pos = q * (n - 1)
    low = int(pos)
    high = min(low + 1, n - 1)
    return sorted_data[low] + (sorted_data[high] - sorted_data[low]) * (pos - low)


def outliers_(data, q1, q3) -> int:
    """Counts the number of outliers in a list of numbers based on the IQR method."""
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    count = 0
    for value in data:
        if value < low or value > high:
            count += 1
    return count


def describe_(data, extended=False) -> dict:
    """Computes descriptive statistics for a pandas Series (NaN ignored)."""
    total = count_(data)
    values = data.dropna().tolist()
    n = count_(values)

    q1 = quantile_(values, 0.25)
    q3 = quantile_(values, 0.75)
    result = {
        'count': n,
        'mean': mean_(values),
        'std': std_(values),
        'min': min_(values),
        '25%': q1,
        '50%': quantile_(values, 0.5),
        '75%': q3,
        'max': max_(values),
    }
    if extended:
        result['missing'] = total - n
        result['var'] = var_(values)
        result['outliers'] = outliers_(values, q1, q3) if n else None
    return result
