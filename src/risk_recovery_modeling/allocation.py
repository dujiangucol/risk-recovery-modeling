import heapq

import numpy as np


def lagrangian_allocate(recovery: np.ndarray, budget: int, min_calls: int = 1, iterations: int = 60) -> np.ndarray:
    n_accounts, n_choices = recovery.shape
    call_choices = np.arange(n_choices)
    allowed = call_choices >= min_calls
    allowed_choices = call_choices[allowed]
    allowed_recovery = recovery[:, allowed]

    if budget < n_accounts * min_calls:
        raise ValueError("Budget is too small for the requested minimum calls per account.")

    def choose(lambda_penalty: float) -> np.ndarray:
        penalized = allowed_recovery - lambda_penalty * allowed_choices
        return allowed_choices[penalized.argmax(axis=1)]

    low = 0.0
    high = max(float(recovery.max()), 1.0)
    for _ in range(iterations):
        mid = (low + high) / 2
        selected = choose(mid)
        if selected.sum() > budget:
            low = mid
        else:
            high = mid

    selected = choose(high).astype(np.int16)
    remaining = budget - int(selected.sum())
    if remaining <= 0:
        return selected

    heap = []
    for idx, calls in enumerate(selected):
        next_calls = int(calls) + 1
        if next_calls < n_choices:
            gain = recovery[idx, next_calls] - recovery[idx, calls]
            heapq.heappush(heap, (-float(gain), idx))

    while remaining > 0 and heap:
        neg_gain, idx = heapq.heappop(heap)
        gain = -neg_gain
        if gain <= 0:
            break

        selected[idx] += 1
        remaining -= 1
        next_calls = int(selected[idx]) + 1
        if next_calls < n_choices:
            next_gain = recovery[idx, next_calls] - recovery[idx, selected[idx]]
            heapq.heappush(heap, (-float(next_gain), idx))

    return selected

