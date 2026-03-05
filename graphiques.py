import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LogNorm
from project_solvers import Heston_2D_FEM
import time

##################################################
#  Ce code a principalement été généré par IA
##################################################

sns.set_style('whitegrid')
plt.rcParams.update({'font.size': 12})

def compute_error_map(SolverClass, S0, K, T, r, sigma, scheme_method, N_S_vals, N_t_vals, exact_func=None, **kwargs):
    """Grille d'erreur L_inf relative sur la région [0.5K, 1.5K]."""
    error_map = np.zeros((len(N_t_vals), len(N_S_vals)))
    for i, nt in enumerate(N_t_vals):
        for j, ns in enumerate(N_S_vals):
            try:
                solver = SolverClass(S0, K, T, r, sigma, N_S=ns, N_t=nt)
                method = getattr(solver, scheme_method)
                S, V = method(option_type='put', **kwargs)
                mask = (S > K*0.5) & (S < K*1.5)
                if not np.any(mask):
                    mask = slice(None)
                if np.isnan(V).any() or np.max(np.abs(V)) > 1e6:
                    error_map[i, j] = np.nan
                    continue
                if exact_func:
                    if 'vol_func' in kwargs and 'sigma_func' not in kwargs:
                        V_ex = exact_func(S, K, T, r, kwargs['vol_func'], 'put')
                    else:
                        V_ex = exact_func(S, K, T, r, sigma, 'put')
                    error_map[i, j] = np.max(np.abs(V[mask] - V_ex[mask])) / K
            except Exception as e:
                print(f"Erreur N_S={ns}, N_t={nt}: {e}")
                error_map[i, j] = np.nan
    return error_map

def compute_time_map(SolverClass, S0, K, T, r, sigma, scheme_method, N_S_vals, N_t_vals, **kwargs):
    """Grille de temps d'exécution moyen (moyenne sur 3 runs)."""
    time_map = np.zeros((len(N_t_vals), len(N_S_vals)))
    for i, nt in enumerate(N_t_vals):
        for j, ns in enumerate(N_S_vals):
            try:
                solver = SolverClass(S0, K, T, r, sigma, N_S=ns, N_t=nt)
                method = getattr(solver, scheme_method)
                start = time.time()
                for _ in range(3):
                    method(option_type='put', **kwargs)
                time_map[i, j] = (time.time() - start) / 3.0
            except Exception as e:
                print(f"Erreur temps N_S={ns}, N_t={nt}: {e}")
                time_map[i, j] = np.nan
    return time_map

def compute_error_map_ref(SolverClass, S0, K, T, r, sigma, scheme_method, N_S_vals, N_t_vals, S_ref, V_ref, **kwargs):
    """Grille d'erreur L_inf par rapport à une solution de référence externe."""
    error_map = np.zeros((len(N_t_vals), len(N_S_vals)))
    for i, nt in enumerate(N_t_vals):
        for j, ns in enumerate(N_S_vals):
            try:
                solver = SolverClass(S0, K, T, r, sigma, N_S=ns, N_t=nt)
                S, V = getattr(solver, scheme_method)(option_type='put', **kwargs)
                V_interp = np.interp(S_ref, S, V)
                mask = (S_ref > K*0.5) & (S_ref < K*1.5)
                error_map[i, j] = np.max(np.abs(V_interp[mask] - V_ref[mask])) / K
            except Exception as e:
                print(f"Erreur ref N_S={ns}, N_t={nt}: {e}")
                error_map[i, j] = np.nan
    return error_map

def measure_execution_time(SolverClass, S0, K, T, r, sigma, scheme_method, N_vals, **kwargs):
    """Temps de calcul moyen (5 runs) pour raffinement simultané N_S=N_t=N."""
    times = []
    for N in N_vals:
        solver = SolverClass(S0, K, T, r, sigma, N_S=N, N_t=N)
        method = getattr(solver, scheme_method)
        start = time.time()
        for _ in range(5):
            method(option_type='put', **kwargs)
        times.append((time.time() - start) / 5.0)
    return times

def plot_heatmap_row(data_list, N_S_vals, N_t_vals, titles, cmap="viridis", log_scale=False, xlabel=None, ylabel=None):
    """Affiche une ligne de heatmaps côte à côte."""
    n = len(data_list)
    fig, axes = plt.subplots(1, n, figsize=(7*n, 6))
    if n == 1:
        axes = [axes]
    for ax, data_map, title in zip(axes, data_list, titles):
        if data_map is None or np.all(np.isnan(data_map)):
            ax.set_title(f"{title} (données NaN)")
            continue
        valid_data = data_map[~np.isnan(data_map)]
        if len(valid_data) == 0:
            continue
        vmin, vmax = np.min(valid_data), np.max(valid_data)
        norm = LogNorm(vmin=max(vmin, 1e-10), vmax=vmax) if (log_scale and vmin > 0) else None
        sns.heatmap(data_map, annot=True, fmt=".1e", cmap=cmap,
                    xticklabels=N_S_vals, yticklabels=N_t_vals,
                    norm=norm, cbar_kws={'label': 'Valeur'}, ax=ax,
                    annot_kws={'size': 7})
        ax.set_xlabel(xlabel if xlabel else '$N_S$')
        ax.set_ylabel(ylabel if ylabel else '$N_t$')
        ax.set_title(title, fontsize=10)
    plt.tight_layout()
    plt.show()

def compute_error_simultaneous(SolverClass, S0, K, T, r, sigma, scheme_method, N_vals, exact_func=None, **kwargs):
    """Erreur L_inf pour raffinement simultané (N_S=N_t=N)."""
    errors = []
    for N in N_vals:
        try:
            solver = SolverClass(S0, K, T, r, sigma, N_S=N, N_t=N)
            S, V = getattr(solver, scheme_method)(option_type='put', **kwargs)
            mask = (S > K*0.5) & (S < K*1.5)
            if not np.any(mask):
                mask = slice(None)
            if exact_func:
                if 'vol_func' in kwargs and 'sigma_func' not in kwargs:
                    V_ex = exact_func(S, K, T, r, kwargs['vol_func'], 'put')
                else:
                    V_ex = exact_func(S, K, T, r, sigma, 'put')
                errors.append(np.max(np.abs(V[mask] - V_ex[mask])) / K)
            else:
                errors.append(np.nan)
        except Exception as e:
            print(f"Erreur simultané N={N}: {e}")
            errors.append(np.nan)
    return np.array(errors)

def compute_error_simultaneous_ref(SolverClass, S0, K, T, r, sigma, scheme_method, N_vals, S_ref, V_ref, **kwargs):
    """Erreur L_inf pour raffinement simultané par rapport à une référence externe."""
    errors = []
    for N in N_vals:
        try:
            solver = SolverClass(S0, K, T, r, sigma, N_S=N, N_t=N)
            S, V = getattr(solver, scheme_method)(option_type='put', **kwargs)
            V_ref_interp = np.interp(S, S_ref, V_ref)
            mask = (S > K*0.5) & (S < K*1.5)
            if not np.any(mask):
                mask = slice(None)
            errors.append(np.max(np.abs(V[mask] - V_ref_interp[mask])) / K)
        except Exception as e:
            print(f"Erreur simultané ref N={N}: {e}")
            errors.append(np.nan)
    return np.array(errors)

def plot_time_and_convergence(time_maps, N_S_vals, N_t_vals, time_titles,
                              error_dict, N_conv, conv_title):
    """Affiche deux heatmaps de temps et une courbe de convergence simultanée."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    for i, (t_map, title) in enumerate(zip(time_maps, time_titles)):
        ax = axes[i]
        mask = ~np.isnan(t_map)
        if np.any(mask):
            valid_data = t_map[mask]
            vmin, vmax = np.min(valid_data), np.max(valid_data)
            norm = LogNorm(vmin=max(vmin, 1e-10), vmax=vmax) if vmin > 0 else None
            sns.heatmap(t_map, annot=True, fmt=".1e", cmap="magma_r",
                        xticklabels=N_S_vals, yticklabels=N_t_vals,
                        norm=norm, cbar_kws={'label': 'Temps (s)'}, ax=ax,
                        annot_kws={'size': 7})
        ax.set_xlabel('$N_S$')
        ax.set_ylabel('$N_t$')
        ax.set_title(title, fontsize=10)
    ax = axes[2]
    for scheme_name, errors in error_dict.items():
        mask = ~np.isnan(errors) & (errors > 0)
        N_valid = np.array(N_conv)[mask]
        err_valid = errors[mask]
        if len(N_valid) > 0:
            ax.plot(N_valid, err_valid, 'o--', label=scheme_name)
            if len(N_valid) >= 2:
                slope, _ = np.polyfit(np.log(N_valid.astype(float)), np.log(err_valid), 1)
                ax.text(N_valid[-1], err_valid[-1]*1.3, f'p={-slope:.2f}', fontsize=9)
        else:
            ax.plot([], [], 'o--', label=scheme_name + ' (NaN)')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('$N$ ($N_S=N_t$)')
    ax.set_ylabel('Erreur relative $L_{\\infty}$')
    ax.set_title(conv_title, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, which='both', ls='-', alpha=0.3)
    plt.tight_layout()
    plt.show()

def compute_V_surface(SolverClass, S0, K, T, r, sigma, scheme_method, N_S, N_t, n_tau=40, **solver_kwargs):
    """Surface V(S,t) obtenue en résolvant pour plusieurs maturités résiduelles."""
    tau_vals = np.linspace(T, T*0.02, n_tau)
    t_vals = T - tau_vals
    S_common = None
    V_mat = []
    for tau in tau_vals:
        try:
            solver = SolverClass(S0, K, tau, r, sigma, N_S=N_S, N_t=max(N_t, 10))
            S_num, V_num = getattr(solver, scheme_method)(option_type='put', **solver_kwargs)
            if S_common is None:
                S_common = S_num.copy()
            V_mat.append(np.interp(S_common, S_num, V_num))
        except Exception:
            if S_common is not None:
                V_mat.append(np.full_like(S_common, np.nan))
            else:
                V_mat.append(None)
    return S_common, t_vals, np.array(V_mat)

def plot_surface_row(title_prefix, SolverClass, S0, K, T, r, sigma, scheme_method,
                     exact_func=None, grids=None, **solver_kwargs):
    """Trace 3 surfaces V(S,t) : grossier, fin, analytique/référence."""
    if grids is None:
        grids = [(50, 50), (100, 100), (300, 1000)]
    fig = plt.figure(figsize=(20, 6))
    all_V, all_S, all_t, labels = [], [], [], []
    for k, (ns, nt) in enumerate(grids):
        if k == 2 and exact_func is not None:
            S_fine = np.linspace(0, 105, 100)
            t_fine = np.linspace(0, T*0.98, 40)
            V_ana = np.zeros((len(t_fine), len(S_fine)))
            for j, t_val in enumerate(t_fine):
                tau = T - t_val
                if tau < 1e-6:
                    V_ana[j, :] = np.maximum(K - S_fine, 0)
                elif 'vol_func' in solver_kwargs:
                    V_ana[j, :] = exact_func(S_fine, K, tau, r, solver_kwargs['vol_func'], 'put')
                else:
                    V_ana[j, :] = exact_func(S_fine, K, tau, r, sigma, 'put')
            all_S.append(S_fine)
            all_t.append(t_fine)
            all_V.append(V_ana)
            labels.append('Analytique')
        else:
            S_g, t_g, V_g = compute_V_surface(SolverClass, S0, K, T, r, sigma, scheme_method, ns, nt, **solver_kwargs)
            all_S.append(S_g)
            all_t.append(t_g)
            all_V.append(V_g)
            labels.append(f'$N_S={ns}, N_t={nt}$')
    for k in range(3):
        ax = fig.add_subplot(1, 3, k+1, projection='3d')
        S_raw, t_raw, V_raw = all_S[k], all_t[k], all_V[k]
        Sg, Tg = np.meshgrid(S_raw, t_raw)
        mask_S = (S_raw <= 100)
        if np.any(mask_S):
            Sg_p, Tg_p, Vg_p = Sg[:, mask_S], Tg[:, mask_S], V_raw[:, mask_S]
            if k < 2:
                ax.plot_surface(Sg_p, Tg_p, Vg_p, cmap='viridis',
                                edgecolor='white', linewidth=0.2, antialiased=True, rstride=1, cstride=1)
            else:
                ax.plot_surface(Sg_p, Tg_p, Vg_p, cmap='viridis',
                                linewidth=0, antialiased=False, rstride=1, cstride=1)
        ax.set_xlabel('S')
        ax.set_ylabel('t')
        ax.set_zlabel('V')
        ax.set_title(f'{title_prefix}: {labels[k]}', fontsize=9)
        ax.view_init(elev=30, azim=-60)
    plt.tight_layout()
    plt.show()

def plot_convergence(time_maps, N_S_vals, N_t_vals, time_titles):
    """Affiche les heatmaps de temps d'exécution."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for i, (t_map, title) in enumerate(zip(time_maps, time_titles)):
        ax = axes[i]
        mask = ~np.isnan(t_map)
        if np.any(mask):
            valid_data = t_map[mask]
            vmin, vmax = np.min(valid_data), np.max(valid_data)
            norm = LogNorm(vmin=max(vmin, 1e-10), vmax=vmax) if vmin > 0 else None
            sns.heatmap(t_map, annot=True, fmt=".1e", cmap="magma_r",
                        xticklabels=N_S_vals, yticklabels=N_t_vals,
                        norm=norm, cbar_kws={'label': 'Temps (s)'}, ax=ax,
                        annot_kws={'size': 7})
        ax.set_xlabel('$N_S$')
        ax.set_ylabel('$N_t$')
        ax.set_title(title, fontsize=10)
    plt.tight_layout()
    plt.show()


def _interp_heston_atm(solver, V, K, v0):
    """Interpolation bilinéaire de V en (S=K, v=v0) sur le maillage non-uniforme."""
    from scipy.interpolate import RegularGridInterpolator
    interp = RegularGridInterpolator((solver.v, solver.S), V,
                                      method='linear', bounds_error=False, fill_value=None)
    return float(interp([[v0, K]])[0])


def compute_heston_fem_ref(K, T, r, kappa, theta, sigma_v, rho, v0,
                           NS_ref=150, Nv_ref=150, Nt_ref=500):
    """Solution FEM de référence (maillage très fin).

    Nt_ref doit être identique au Nt des heatmaps pour isoler l'erreur spatiale.
    """
    print(f"Calcul référence FEM (NS={NS_ref}, Nv={Nv_ref}, Nt={Nt_ref})...")
    solver_ref = Heston_2D_FEM(K, K, T, r, kappa, theta, sigma_v, rho, v0,
                               NS=NS_ref, Nv=Nv_ref, Nt=Nt_ref)
    Sg_ref, vg_ref, V_ref = solver_ref.solve()
    p_atm = _interp_heston_atm(solver_ref, V_ref, K, v0)
    print(f"Prix ATM référence (FEM fin) = {p_atm:.6f}")
    return Sg_ref, vg_ref, V_ref, p_atm


def compute_heston_fem_maps(K, T, r, kappa, theta, sigma_v, rho, v0,
                            NS_vals, Nv_vals, Nt_fixed, p_ref_atm):
    """Heatmaps d'erreur relative et de temps pour Heston FEM."""
    error_map = np.zeros((len(Nv_vals), len(NS_vals)))
    time_map = np.zeros((len(Nv_vals), len(NS_vals)))
    for i, nv in enumerate(Nv_vals):
        for j, ns in enumerate(NS_vals):
            try:
                solver = Heston_2D_FEM(K, K, T, r, kappa, theta, sigma_v, rho, v0,
                                       NS=ns, Nv=nv, Nt=Nt_fixed)
                t0 = time.time()
                S_g, v_g, V = solver.solve()
                dt_solve = time.time() - t0
                fem_price = _interp_heston_atm(solver, V, K, v0)
                if np.isnan(fem_price) or np.abs(fem_price) > 1e6:
                    error_map[i, j] = np.nan
                else:
                    error_map[i, j] = np.abs(fem_price - p_ref_atm) / K
                time_map[i, j] = dt_solve
            except Exception as e:
                print(f"  Erreur NS={ns}, Nv={nv}: {e}")
                error_map[i, j] = np.nan
                time_map[i, j] = np.nan
        print(f"  Nv={nv} terminé")
    return error_map, time_map


def plot_heston_fem_surfaces(K, T, r, kappa, theta, sigma_v, rho, v0,
                             Sg_ref, vg_ref, V_ref, Nt_fixed=500):
    """Trace 3 surfaces V(S,v) Heston FEM : grossier, moyen, référence fine."""
    grids = [(20, 20, 'FEM $N_S=20, N_v=20$'), (80, 80, 'FEM $N_S=80, N_v=80$')]
    fig = plt.figure(figsize=(20, 6))
    for k, (ns, nv, lbl) in enumerate(grids):
        solver = Heston_2D_FEM(K, K, T, r, kappa, theta, sigma_v, rho, v0,
                               NS=ns, Nv=nv, Nt=Nt_fixed)
        Sg, vg, V = solver.solve()
        ax = fig.add_subplot(1, 3, k + 1, projection='3d')
        S_flat, v_flat, V_flat = Sg.ravel(), vg.ravel(), V.ravel()
        mask = (S_flat <= K)
        if np.any(mask):
            ax.plot_trisurf(S_flat[mask], v_flat[mask], V_flat[mask],
                            cmap='viridis', edgecolor='white',
                            linewidth=0.1, alpha=0.9, antialiased=True)
        ax.set_xlabel('S')
        ax.set_ylabel('v')
        ax.set_zlabel('V')
        ax.set_title(f'Heston: {lbl}', fontsize=9)
        ax.view_init(elev=30, azim=-60)
    ax = fig.add_subplot(1, 3, 3, projection='3d')
    S_ax = Sg_ref[0, :]
    mask_idx = np.where(S_ax <= K)[0]
    if len(mask_idx) > 0:
        idx_max = mask_idx[-1] + 1
        ax.plot_surface(Sg_ref[:, :idx_max], vg_ref[:, :idx_max], V_ref[:, :idx_max],
                        cmap='viridis', linewidth=0, antialiased=False, rstride=1, cstride=1)
    ax.set_xlabel('S')
    ax.set_ylabel('v')
    ax.set_zlabel('V')
    ax.set_title('Heston: Référence (FEM fin)', fontsize=9)
    ax.view_init(elev=30, azim=-60)
    plt.tight_layout()
    plt.show()