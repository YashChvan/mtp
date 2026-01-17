import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# Parameters
# -------------------------------
t_max = 1000
L = 1050
positions = np.arange(-L, L + 1)
dim_pos = len(positions)

theta0 = np.pi / 4      # base coin angle
lambda_ff = 1.5       # feedback strength (IMPORTANT)

# -------------------------------
# Initial state (symmetric)
# -------------------------------
psi = np.zeros((dim_pos, 2), dtype=complex)

psi[L, 0] = 1 / np.sqrt(2)
psi[L, 1] = 1j / np.sqrt(2)

# -------------------------------
# Shift operator
# -------------------------------
def apply_shift(psi):
    new_psi = np.zeros_like(psi)
    new_psi[1:, 0] = psi[:-1, 0]     # |up> → right
    new_psi[:-1, 1] = psi[1:, 1]     # |down> → left
    return new_psi

# -------------------------------
# Local feed-forward coin
# -------------------------------
def apply_coin_feedforward(psi, theta0, lambda_ff):
    new_psi = np.zeros_like(psi)

    # local imbalance at each site
    sz_local = np.abs(psi[:, 0])**2 - np.abs(psi[:, 1])**2

    for x in range(len(psi)):
        theta_x = theta0 + lambda_ff * sz_local[x]
        Cx = np.array([[np.cos(theta_x), np.sin(theta_x)],
                       [np.sin(theta_x), -np.cos(theta_x)]],
                      dtype=complex)
        new_psi[x] = psi[x] @ Cx.T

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
    psi = apply_coin_feedforward(psi, theta0, lambda_ff)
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
plt.title(f"Feed-Forward DTQW (local, λ={lambda_ff})")
plt.legend()
plt.grid(True)
plt.show()

print(f"Extracted RMS scaling exponent α ≈ {alpha:.4f}")
