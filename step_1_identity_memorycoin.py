import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# Parameters
# -------------------------------
t_max = 300
L = 350
positions = np.arange(-L, L + 1)
dim_pos = len(positions)

m = 3                      # number of coins (change this!)
dim_coin = 2**m            # total coin Hilbert space

# -------------------------------
# Single-coin Hadamard
# -------------------------------
H1 = (1 / np.sqrt(2)) * np.array([[1, 1],
                                  [1, -1]], dtype=complex)

# Full coin operator: act only on coin 0
H_full = np.kron(H1, np.eye(2**(m-1)))

# -------------------------------
# Initial state
# -------------------------------
psi = np.zeros((dim_pos, dim_coin), dtype=complex)

# initial coin state: symmetric on coin 0, rest |0>
coin_init = np.zeros(dim_coin, dtype=complex)
coin_init[0] = 1 / np.sqrt(2)
coin_init[2**(m-1)] = 1j / np.sqrt(2)

psi[L, :] = coin_init

# -------------------------------
# Operators
# -------------------------------
def apply_coin(psi):
    return psi @ H_full.T

def apply_shift(psi):
    new_psi = np.zeros_like(psi)

    for c in range(dim_coin):
        # coin 0 = MSB
        if (c >> (m - 1)) & 1 == 0:
            # |up> -> right
            new_psi[1:, c] = psi[:-1, c]
        else:
            # |down> -> left
            new_psi[:-1, c] = psi[1:, c]

    return new_psi

# -------------------------------
# RMS computation
# -------------------------------
def compute_rms(psi):
    prob = np.sum(np.abs(psi)**2, axis=1)
    mean_x = np.sum(positions * prob)
    mean_x2 = np.sum((positions**2) * prob)
    return np.sqrt(mean_x2 - mean_x**2)

# -------------------------------
# Time evolution
# -------------------------------
rms_values = []

for t in range(1, t_max + 1):
    psi = apply_coin(psi)
    psi = apply_shift(psi)
    rms_values.append(compute_rms(psi))

# -------------------------------
# Fit RMS ~ t^alpha
# -------------------------------
t_vals = np.arange(1, t_max + 1)
log_t = np.log(t_vals)
log_rms = np.log(rms_values)

fit_start = t_max // 2
alpha, intercept = np.polyfit(log_t[fit_start:], log_rms[fit_start:], 1)

# -------------------------------
# Plot
# -------------------------------
plt.figure(figsize=(7, 5))
plt.plot(log_t, log_rms, label="Numerical RMS")
plt.plot(log_t,
         alpha * log_t + intercept,
         '--',
         label=f"Fit slope α = {alpha:.3f}")
plt.xlabel("log(t)")
plt.ylabel("log(RMS)")
plt.title(f"m-Coin DTQW (m={m}, trivial memory)")
plt.legend()
plt.grid(True)
plt.show()

print(f"Extracted RMS scaling exponent α ≈ {alpha:.4f}")
