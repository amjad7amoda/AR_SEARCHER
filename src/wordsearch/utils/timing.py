import time


def measure_execution_time(function, *args, **kwargs):
    start_time = time.perf_counter()
    result = function(*args, **kwargs)
    elapsed_time = (time.perf_counter() - start_time) * 1000

    return result, elapsed_time
