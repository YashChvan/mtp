import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# Global parameters
# -------------------------------
t_max = 500
L = t_max + 50

positions = np.arange(-L, L + 1)
dim_pos = len(positions)
theta0 = np.pi / 4

lambda_values = np.linspace(0.0, 1.5, 10)
alpha_values = []

# store RMS curves for plotting
rms_curves = {}

# -------------------------------
# Shift operator
# -------------------------------
def apply_shift(psi):
    new_psi = np.zeros_like(psi)
    new_psi[1:, 0] = psi[:-1, 0]
    new_psi[:-1, 1] = psi[1:, 1]
    return new_psi

# -------------------------------
# Local feed-forward coin
# -------------------------------
def apply_coin_feedforward(psi, theta0, lambda_ff):
    new_psi = np.zeros_like(psi)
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
# Sweep over lambda
# -------------------------------
t_vals = np.arange(1, t_max + 1)

for lambda_ff in lambda_values:

    # initial state
    psi = np.zeros((dim_pos, 2), dtype=complex)
    psi[L, 0] = 1 / np.sqrt(2)
    psi[L, 1] = 1j / np.sqrt(2)

    rms_values = np.zeros(t_max)

    for t in range(1, t_max + 1):
        psi = apply_coin_feedforward(psi, theta0, lambda_ff)
        psi = apply_shift(psi)
        rms_values[t - 1] = compute_rms(psi)

    rms_curves[lambda_ff] = rms_values

    # fit RMS ~ t^alpha
    log_t = np.log(t_vals)
    log_rms = np.log(rms_values)

    fit_start = t_max // 2
    alpha, _ = np.polyfit(log_t[fit_start:], log_rms[fit_start:], 1)
    alpha_values.append(alpha)

    print(f"λ = {lambda_ff:.2f}, α ≈ {alpha:.3f}")



# -------------------------------
# Plot all RMS curves on one graph
# -------------------------------
plt.figure(figsize=(8, 6))

for lambda_ff, rms_values in rms_curves.items():
    plt.plot(t_vals, rms_values, label=f"λ={lambda_ff:.2f}")

plt.xlabel("t")
plt.ylabel("RMS(t)")
plt.title("RMS(t) for feed-forward DTQW for different λ (all in one plot)")
plt.grid(True)
plt.legend(ncol=2, fontsize=9)
plt.show()

# localized rms 
def local_alpha(rms, t_vals, window=50):
    log_t = np.log(t_vals)
    log_r = np.log(rms)
    a = np.zeros_like(log_r)
    for i in range(window, len(t_vals)):
        a[i] = (log_r[i] - log_r[i-window]) / (log_t[i] - log_t[i-window])
    a[:window] = np.nan
    return a

plt.figure(figsize=(8,6))
for lam, rms in rms_curves.items():
    a_t = local_alpha(rms, t_vals, window=80)
    plt.plot(t_vals, a_t, label=f"λ={lam:.2f}")

plt.xlabel("t")
plt.ylabel("Local slope α(t)")
plt.title("Effective scaling exponent α(t) vs time")
plt.ylim(0, 1.05)
plt.grid(True)
plt.legend(ncol=2, fontsize=9)
plt.show()


# -------------------------------
# Optional: log-log plot (recommended for scaling)
# -------------------------------
plt.figure(figsize=(8, 6))

for lambda_ff, rms_values in rms_curves.items():
    plt.plot(np.log(t_vals), np.log(rms_values), label=f"λ={lambda_ff:.2f}")

plt.xlabel("log(t)")
plt.ylabel("log(RMS(t))")
plt.title("log-log RMS scaling for different λ (all in one plot)")
plt.grid(True)
plt.legend(ncol=2, fontsize=9)
plt.show()

# -------------------------------
# Phase diagram α(λ)
# -------------------------------
plt.figure(figsize=(7, 5))
plt.plot(lambda_values, alpha_values, 'o-', lw=2)
plt.xlabel("Feedback strength λ")
plt.ylabel("RMS scaling exponent α")
plt.title("Phase diagram: α(λ) for feed-forward DTQW")
plt.ylim(0, 1.05)
plt.grid(True)
plt.show()
