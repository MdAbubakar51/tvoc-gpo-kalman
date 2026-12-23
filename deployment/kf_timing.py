"""Time the arithmetic of the scalar random-walk Kalman recursion.
Prints the mean time per update (microseconds) over 200,000 synthetic readings."""
import time

import numpy as np

Q, R = 0.0476394, 31.0117
x, P = 300.0, R
y = np.random.default_rng(0).normal(300, 30, 200_000).tolist()

t0 = time.perf_counter_ns()
for yt in y:
    Pm = P + Q
    K = Pm / (Pm + R)
    x = x + K * (yt - x)
    P = (1 - K) * Pm
t1 = time.perf_counter_ns()

print(f"{(t1 - t0) / len(y) / 1000:.3f} us per update")
