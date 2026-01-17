import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# Parameters
# -------------------------------
t_max = 300
L = 350                 # lattice half-width
positions = np.arange(-L, L + 1)
dim_pos = len(positions)

# Coin basis: |up> = 0, |down> = 1
dim_coin = 2

# -------------------------------
# Coin operator (Hadamard)
# -------------------------------
H = (1 / np.sqrt(2)) * np.array([[1, 1],
                                 [1, -1]], dtype=complex)

# -------------------------------
# Initial state
# -------------------------------
psi = np.zeros((dim_pos, dim_coin), dtype=complex)

# symmetric coin state at x = 0
x0 = L
psi[x0, 0] = 1 / np.sqrt(2)
psi[x0, 1] = 1j / np.sqrt(2)

# -------------------------------
# Evolution operators
# -------------------------------
def apply_coin(psi):
    """Apply coin operator at every position"""
    return psi @ H.T

def apply_shift(psi):
    """Conditional shift"""
    new_psi = np.zeros_like(psi)
    # |up> moves right
    new_psi[1:, 0] = psi[:-1, 0]
    # |down> moves left
    new_psi[:-1, 1] = psi[1:, 1]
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
    rms = compute_rms(psi)
    rms_values.append(rms)

# -------------------------------
# Fit RMS ~ t^alpha
# -------------------------------
t_vals = np.arange(1, t_max + 1)
log_t = np.log(t_vals)
log_rms = np.log(rms_values)

# fit over second half to avoid transients
fit_start = t_max // 2
coeffs = np.polyfit(log_t[fit_start:], log_rms[fit_start:], 1)
alpha = coeffs[0]

# -------------------------------
# Plot
# -------------------------------
plt.figure(figsize=(7, 5))
plt.plot(log_t, log_rms, label="Numerical RMS")
plt.plot(log_t, np.polyval(coeffs, log_t),
         '--', label=f"Fit slope α = {alpha:.3f}")
plt.xlabel("log(t)")
plt.ylabel("log(RMS)")
plt.legend()
plt.title("Standard DTQW: RMS scaling")
plt.grid(True)
plt.show()

print(f"Extracted RMS scaling exponent α ≈ {alpha:.4f}")
