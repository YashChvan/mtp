import numpy as np
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor
import os

# ---------------------------------
# Global parameters
# ---------------------------------
T_max = 1000
L = T_max + 50

positions = np.arange(-L, L + 1)
dim_pos = len(positions)

theta0 = np.pi / 4


# ---------------------------------
# Initial state
# ---------------------------------
def initialize_state():
    psi = np.zeros((dim_pos, 2), dtype=complex)
    psi[L,0] = 1/np.sqrt(2)
    psi[L,1] = 1j/np.sqrt(2)
    return psi


# ---------------------------------
# Shift operator
# ---------------------------------
def apply_shift(psi):

    new_psi = np.zeros_like(psi)

    new_psi[1:,0] = psi[:-1,0]
    new_psi[:-1,1] = psi[1:,1]

    return new_psi


# ---------------------------------
# RMS
# ---------------------------------
def compute_rms(psi):

    prob = np.sum(np.abs(psi)**2, axis=1)

    mean_x = np.sum(positions * prob)
    mean_x2 = np.sum((positions**2) * prob)

    return np.sqrt(mean_x2 - mean_x**2)


# ---------------------------------
# Optimized nonlinear coin
# ---------------------------------
def apply_coin_site_memory_fast(psi, lambda_mem, mem_avg):

    sz_local = np.abs(psi[:,0])**2 - np.abs(psi[:,1])**2

    theta_x = theta0 + lambda_mem * (mem_avg + sz_local)

    c = np.cos(theta_x)
    s = np.sin(theta_x)

    new0 = c*psi[:,0] + s*psi[:,1]
    new1 = s*psi[:,0] - c*psi[:,1]

    psi_new = np.empty_like(psi)
    psi_new[:,0] = new0
    psi_new[:,1] = new1

    return psi_new, sz_local


# ---------------------------------
# Simulation
# ---------------------------------
def run_simulation(t_max, lambda_mem, memory_depth):

    psi = initialize_state()

    memory = np.zeros((dim_pos, memory_depth))
    mem_sum = np.zeros(dim_pos)
    ptr = 0

    rms_values = []

    for t in range(t_max):

        mem_avg = mem_sum / min(max(t,1),memory_depth)
        # if(t<memory_depth):
        #     mem_avg = 0
        psi, sz = apply_coin_site_memory_fast(psi, lambda_mem, mem_avg)

        # update memory (circular buffer)
        mem_sum -= memory[:,ptr]
        memory[:,ptr] = sz
        mem_sum += sz
        ptr = (ptr + 1) % memory_depth

        psi = apply_shift(psi)

        rms_values.append(compute_rms(psi))

    t_vals = np.arange(1, t_max+1)

    log_t = np.log(t_vals)
    log_rms = np.log(rms_values)

    fit_start = t_max // 100

    alpha, _ = np.polyfit(
        log_t[fit_start:], log_rms[fit_start:], 1
    )

    return min(1.0, alpha)


# ---------------------------------
# Worker for parallel runs
# ---------------------------------
def simulation_worker(args):

    m, lam = args

    alpha = run_simulation(
        T_max,
        lam,
        m
    )

    # print(f"m={m}, λ={lam:.3f} -> α={alpha:.3f}")

    return m, lam, alpha


# ---------------------------------
# MAIN
# ---------------------------------
if __name__ == "__main__":

    lambda_values = np.linspace(0, 10*np.pi, 1000)
    memory_values = list(range(1,101))

    alpha_grid = np.zeros((len(memory_values), len(lambda_values)))

    tasks = [(m, lam) for m in memory_values for lam in lambda_values]

    print("Using", os.cpu_count(), "CPU cores")

    with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:

        results = list(executor.map(simulation_worker, tasks))

    for m, lam, alpha in results:

        i = memory_values.index(m)
        j = np.where(lambda_values == lam)[0][0]

        alpha_grid[i,j] = alpha

    Lambda, Memory = np.meshgrid(lambda_values, memory_values)

    fig = plt.figure(figsize=(9,6))

    ax = fig.add_subplot(111, projection='3d')

    surf = ax.plot_surface(
        Lambda,
        Memory,
        alpha_grid,
        cmap='viridis',
        edgecolor='k'
    )

    ax.set_xlabel("Nonlinearity λ")
    ax.set_ylabel("Memory depth m")
    ax.set_zlabel("Transport exponent α")

    ax.set_title("Transport exponent α vs Nonlinearity and Memory")

    fig.colorbar(surf, shrink=0.6)

    
    plt.show()
    
    # ---------------------------------
    # Save alpha vs memory plots
    # ---------------------------------

    save_folder = "/Users/yashchavan/Downloads/mtp_non_linear"

    os.makedirs(save_folder, exist_ok=True)
    plt.savefig(os.path.join(save_folder,"3d_plot.png"))
    
    for j, lam in enumerate(lambda_values):

        alpha_vs_memory = alpha_grid[:, j]

        plt.figure(figsize=(7,5))

        plt.plot(
            memory_values,
            alpha_vs_memory,
            marker='o',
            markersize=3,        # smaller points
            linewidth=1.2        # thinner line
        )

        plt.xlabel("Memory depth m")
        plt.ylabel("Transport exponent α")

        plt.title(f"α vs Memory depth (λ = {lam:.2f})")

        plt.grid(True, alpha=0.3)

        # ---- improve y resolution ----
        ymin = np.min(alpha_vs_memory) - 0.01
        ymax = np.max(alpha_vs_memory) + 0.01
        plt.ylim(ymin, ymax)

        plt.yticks(np.linspace(ymin, ymax, 12))   # more tick marks

        filename = f"alpha_vs_memory_lambda_{lam:.2f}.png"

        filepath = os.path.join(save_folder, filename)

        plt.savefig(filepath, dpi=300, bbox_inches='tight')

        plt.close()


    save_freq = 10

    for i, m in enumerate(memory_values):

        if m % save_freq != 0 and m != 1:
            continue

        alpha_vs_lambda = alpha_grid[i, :]

        plt.figure(figsize=(7,5))

        plt.plot(
            lambda_values,
            alpha_vs_lambda,
            marker='o',
            markersize=3,
            linewidth=1.2
        )

        plt.xlabel("Nonlinearity λ")
        plt.ylabel("Transport exponent α")

        plt.title(f"α vs Nonlinearity (m = {m})")

        plt.grid(True, alpha=0.3)

        # ---- improve y resolution ----
        ymin = np.min(alpha_vs_lambda) - 0.01
        ymax = np.max(alpha_vs_lambda) + 0.01
        plt.ylim(ymin, ymax)

        plt.yticks(np.linspace(ymin, ymax, 12))

        filename = f"alpha_vs_lambda_memory_{m}.png"

        filepath = os.path.join(save_folder, filename)

        plt.savefig(filepath, dpi=300, bbox_inches='tight')

        plt.close()