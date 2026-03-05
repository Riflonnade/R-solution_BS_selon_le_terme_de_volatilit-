import numpy as np
from scipy.sparse import diags, csc_matrix
from scipy.sparse.linalg import splu

def thomas_algorithm(l, d, u, b):
    """Résout Mx = b pour M tridiagonale de diagonales l, d, u (algorithme de Thomas)."""
    n = len(d)
    c_prime = np.zeros(n)
    d_prime = np.zeros(n)

    c_prime[0] = u[0] / d[0]
    d_prime[0] = b[0] / d[0]

    for i in range(1, n):
        temp = d[i] - l[i-1] * c_prime[i-1]
        if i < n-1:
            c_prime[i] = u[i] / temp
        d_prime[i] = (b[i] - l[i-1] * d_prime[i-1]) / temp

    x = np.zeros(n)
    x[-1] = d_prime[-1]

    for i in range(n-2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i+1]

    return x

class BSDiffusionSolver:
    def __init__(self, S0, K, T, r, sigma, N_S=100, N_t=100, S_max_ratio=4.0):
        self.S0 = S0
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.N_S = N_S
        self.N_t = N_t
        self.S_max = S_max_ratio * K

        self.S = np.linspace(0, self.S_max, N_S+1)
        self.ds = self.S[1] - self.S[0]
        self.dt = T / N_t

    def _assemble_matrices(self, sigma_arr, r):
        """Assemble la matrice L (différences centrales) pour coefficients constants."""
        S_i = self.S[1:-1]

        alpha = 0.5 * sigma_arr**2 * S_i**2 / self.ds**2

        beta = self.r * S_i / (2 * self.ds)

        lower = alpha - beta
        diag = -2*alpha - r
        upper = alpha + beta

        return lower, diag, upper

    def _initialize_V_smoothed(self, option_type='put'):
        """Condition initiale lissée par moyennage cellulaire pour restaurer l'ordre 2."""
        V = np.zeros_like(self.S)
        h = self.ds

        if option_type == 'put':
            mask_itm = (self.S + h/2.0) <= self.K
            V[mask_itm] = self.K - self.S[mask_itm]

            mask_cross = (self.S - h/2.0 < self.K) & (self.S + h/2.0 > self.K)
            if np.any(mask_cross):
                S_cross = self.S[mask_cross]
                V[mask_cross] = (0.5 / h) * (self.K - (S_cross - 0.5*h))**2

        else:
            mask_itm = (self.S - h/2.0) >= self.K
            V[mask_itm] = self.S[mask_itm] - self.K

            mask_cross = (self.S - h/2.0 < self.K) & (self.S + h/2.0 > self.K)
            if np.any(mask_cross):
                 S_cross = self.S[mask_cross]
                 V[mask_cross] = (0.5 / h) * (S_cross + 0.5*h - self.K)**2

        return V

class BS_Constant(BSDiffusionSolver):
    def solve_theta(self, theta=0.5, option_type='put', smoothing_steps=0):
        """Schéma theta générique. theta=0: explicite, theta=0.5: CN, theta=1: implicite."""
        V = self._initialize_V_smoothed(option_type)
        V_inner = V[1:-1]

        sigma_arr = np.full(self.N_S-1, self.sigma)
        l, d, u = self._assemble_matrices(sigma_arr, self.r)

        lhs_l = -theta * self.dt * l
        lhs_d = 1.0 - theta * self.dt * d
        lhs_u = -theta * self.dt * u

        rhs_l = (1.0 - theta) * self.dt * l
        rhs_d = 1.0 + (1.0 - theta) * self.dt * d
        rhs_u = (1.0 - theta) * self.dt * u

        A_lhs = diags([lhs_l[1:], lhs_d, lhs_u[:-1]], [-1, 0, 1], shape=(self.N_S-1, self.N_S-1), format='csc')
        solve_op = splu(A_lhs)

        A_rhs = diags([rhs_l[1:], rhs_d, rhs_u[:-1]], [-1, 0, 1], shape=(self.N_S-1, self.N_S-1), format='csr')

        for n in range(self.N_t):
            tau = n * self.dt
            tau_next = (n+1) * self.dt

            if option_type == 'put':
                bc_0 = self.K * np.exp(-self.r * tau)
                bc_N = 0
                bc_0_next = self.K * np.exp(-self.r * tau_next)
                bc_N_next = 0
            else:
                bc_0 = 0
                bc_N = self.S_max - self.K * np.exp(-self.r * tau)
                bc_0_next = 0
                bc_N_next = self.S_max - self.K * np.exp(-self.r * tau_next)

            rhs_vec = A_rhs.dot(V_inner)

            rhs_vec[0] += rhs_l[0] * bc_0
            rhs_vec[-1] += rhs_u[-1] * bc_N

            current_theta = theta
            if smoothing_steps > 0 and n < smoothing_steps:
                 current_theta = 1.0

            if current_theta != theta:
                lhs_l_tmp = -current_theta * self.dt * l
                lhs_d_tmp = 1.0 - current_theta * self.dt * d
                lhs_u_tmp = -current_theta * self.dt * u

                rhs_l_tmp = (1.0 - current_theta) * self.dt * l
                rhs_d_tmp = 1.0 + (1.0 - current_theta) * self.dt * d
                rhs_u_tmp = (1.0 - current_theta) * self.dt * u

                rhs_vec = V_inner.copy()

                rhs_vec[0] -= lhs_l_tmp[0] * bc_0_next
                rhs_vec[-1] -= lhs_u_tmp[-1] * bc_N_next

                V_inner = thomas_algorithm(lhs_l_tmp[1:], lhs_d_tmp, lhs_u_tmp[:-1], rhs_vec)

            else:
                rhs_vec_base = A_rhs.dot(V_inner)

                rhs_vec_base[0] += rhs_l[0] * bc_0
                rhs_vec_base[-1] += rhs_u[-1] * bc_N

                rhs_vec_base[0] -= lhs_l[0] * bc_0_next
                rhs_vec_base[-1] -= lhs_u[-1] * bc_N_next

                V_inner = solve_op.solve(rhs_vec_base)

        V[1:-1] = V_inner
        if option_type == 'put':
            V[0] = bc_0_next
            V[-1] = bc_N_next
        else:
            V[0] = bc_0_next
            V[-1] = bc_N_next

        return self.S, V

    def solve_Explicit(self, option_type='put', smoothing_steps=0):
        return self.solve_theta(theta=0.0, option_type=option_type, smoothing_steps=smoothing_steps)

    def solve_Implicit(self, option_type='put', smoothing_steps=0):
        return self.solve_theta(theta=1.0, option_type=option_type, smoothing_steps=smoothing_steps)

    def solve_CN(self, option_type='put', smoothing_steps=0):
        """Crank-Nicolson (theta=0.5)."""
        return self.solve_theta(theta=0.5, option_type=option_type, smoothing_steps=smoothing_steps)

class BS_TimeDep(BSDiffusionSolver):
    def solve_Explicit(self, vol_func, option_type='put', smoothing_steps=0):
        """Euler explicite pour volatilité dépendante du temps."""
        V = self._initialize_V_smoothed(option_type)
        V_inner = V[1:-1]

        for n in range(self.N_t):
            tau = n * self.dt
            t_params = self.T - tau
            curr_sigma = vol_func(t_params)

            sigma_arr = np.full(self.N_S-1, curr_sigma)
            l, d, u = self._assemble_matrices(sigma_arr, self.r)

            diag_main = 1.0 + self.dt * d
            diag_lower = self.dt * l
            diag_upper = self.dt * u

            A_data = [diag_lower[1:], diag_main, diag_upper[:-1]]
            A_offsets = [-1, 0, 1]
            A = diags(A_data, A_offsets, shape=(self.N_S-1, self.N_S-1), format='csr')

            if option_type == 'put':
                bc_0 = self.K * np.exp(-self.r * tau)
                bc_N = 0
            else:
                bc_0 = 0
                bc_N = self.S_max - self.K * np.exp(-self.r * tau)

            V_next = A.dot(V_inner)
            V_next[0] += self.dt * l[0] * bc_0
            V_next[-1] += self.dt * u[-1] * bc_N

            V_inner = V_next
            if np.max(np.abs(V_inner)) > 1e10:
                V_inner[:] = np.nan
                break

        V[1:-1] = V_inner
        if option_type == 'put':
            V[0] = self.K * np.exp(-self.r * self.T)
        return self.S, V

    def solve_Implicit(self, vol_func, option_type='put', smoothing_steps=0):
        """Euler implicite pour volatilité dépendante du temps."""
        V = self._initialize_V_smoothed(option_type)
        V_inner = V[1:-1]

        for n in range(self.N_t):
            tau_next = (n+1) * self.dt
            t_params = self.T - tau_next
            curr_sigma = vol_func(t_params)

            sigma_arr = np.full(self.N_S-1, curr_sigma)
            l, d, u = self._assemble_matrices(sigma_arr, self.r)

            mat_l = -self.dt * l
            mat_d = 1.0 - self.dt * d
            mat_u = -self.dt * u

            if option_type == 'put':
                bc_0_next = self.K * np.exp(-self.r * tau_next)
                bc_N_next = 0
            else:
                bc_0_next = 0
                bc_N_next = self.S_max - self.K * np.exp(-self.r * tau_next)

            rhs_vec = V_inner.copy()
            rhs_vec[0] -= mat_l[0] * bc_0_next
            rhs_vec[-1] -= mat_u[-1] * bc_N_next

            V_inner = thomas_algorithm(mat_l[1:], mat_d, mat_u[:-1], rhs_vec)

        V[1:-1] = V_inner
        if option_type == 'put':
            V[0] = bc_0_next
        return self.S, V

    def solve_CN(self, vol_func, option_type='put', smoothing_steps=0):
        """Crank-Nicolson pour volatilité dépendante du temps."""
        V = self._initialize_V_smoothed(option_type)
        V_inner = V[1:-1]

        for n in range(self.N_t):
            tau = n * self.dt
            tau_next = (n+1) * self.dt

            is_smoothing = (smoothing_steps > 0 and n < smoothing_steps)
            current_theta = 1.0 if is_smoothing else 0.5

            if is_smoothing:
                 t_params = self.T - tau_next
            else:
                 t_params = self.T - (tau + 0.5*self.dt)

            curr_sigma = vol_func(t_params)
            sigma_arr = np.full(self.N_S-1, curr_sigma)
            l, d, u = self._assemble_matrices(sigma_arr, self.r)

            lhs_l = -current_theta * self.dt * l
            lhs_d = 1.0 - current_theta * self.dt * d
            lhs_u = -current_theta * self.dt * u

            if is_smoothing:
                rhs_l = np.zeros_like(l)
                rhs_d = np.ones_like(d)
                rhs_u = np.zeros_like(u)
            else:
                rhs_l = (1.0 - current_theta) * self.dt * l
                rhs_d = 1.0 + (1.0 - current_theta) * self.dt * d
                rhs_u = (1.0 - current_theta) * self.dt * u

            if option_type == 'put':
                bc_0 = self.K * np.exp(-self.r * tau)
                bc_N = 0
                bc_0_next = self.K * np.exp(-self.r * tau_next)
                bc_N_next = 0
            else:
                bc_0 = 0
                bc_N = self.S_max - self.K * np.exp(-self.r * tau)
                bc_0_next = 0
                bc_N_next = self.S_max - self.K * np.exp(-self.r * tau_next)

            if is_smoothing:
                rhs_vec = V_inner.copy()
            else:
                rhs_vec = np.zeros_like(V_inner)
                rhs_vec[0] = rhs_d[0]*V_inner[0] + rhs_u[0]*V_inner[1] + rhs_l[0]*bc_0
                rhs_vec[1:-1] = rhs_l[1:-1]*V_inner[:-2] + rhs_d[1:-1]*V_inner[1:-1] + rhs_u[1:-1]*V_inner[2:]
                rhs_vec[-1] = rhs_l[-1]*V_inner[-2] + rhs_d[-1]*V_inner[-1] + rhs_u[-1]*bc_N

            rhs_vec[0] -= lhs_l[0] * bc_0_next
            rhs_vec[-1] -= lhs_u[-1] * bc_N_next

            V_inner = thomas_algorithm(lhs_l[1:], lhs_d, lhs_u[:-1], rhs_vec)

        V[1:-1] = V_inner
        if option_type == 'put':
             V[0] = bc_0_next
        else:
             V[0] = bc_0_next
        return self.S, V

class BS_LocalVol(BSDiffusionSolver):
    def _assemble_fem_matrices(self, local_vol_func, t):
        """Assemble les matrices de masse M et de rigidité K pour la FEM P1."""
        N = self.N_S
        h = self.ds
        S = self.S

        M_diag = np.full(N+1, h)
        M_diag[0] = h/2
        M_diag[-1] = h/2
        M = diags([M_diag], [0], shape=(N+1, N+1), format='csr')

        S_mid = S[:-1] + 0.5 * h
        sig = local_vol_func(S_mid, t)

        coeff_diff = (0.5 * sig**2 * S_mid**2) / h

        coeff_conv = self.r * S_mid * 0.5
        dl = coeff_diff - coeff_conv
        du = coeff_diff + coeff_conv

        dm = np.zeros(N+1)
        dm[:-1] -= (coeff_diff + coeff_conv)
        dm[1:] -= (coeff_diff - coeff_conv)
        dm -= self.r * h

        K = diags([dl, dm, du], [-1, 0, 1], shape=(N+1, N+1), format='csr')

        return M, K

    def solve_Implicit(self, local_vol_func, option_type='put', smoothing_steps=0):
        """Euler implicite FEM pour volatilité locale."""
        V = self._initialize_V_smoothed(option_type)
        V_inner = V[1:-1]

        for n in range(self.N_t):
            tau_next = (n+1) * self.dt
            t_params = self.T - tau_next

            M, K = self._assemble_fem_matrices(local_vol_func, t_params)

            K_main = K.diagonal(0)
            K_lower = K.diagonal(-1)
            K_upper = K.diagonal(1)
            M_main = M.diagonal(0)

            lhs_d = M_main[1:-1] - self.dt * K_main[1:-1]
            lhs_l = -self.dt * K_lower[1:]

            lhs_l_inner = -self.dt * K_lower[1:-1]
            lhs_u_inner = -self.dt * K_upper[1:-1]

            rhs_vec = M_main[1:-1] * V_inner

            if option_type == 'put':
                bc_0_next = self.K * np.exp(-self.r * tau_next)
                bc_N_next = 0
            else:
                bc_0_next = 0
                bc_N_next = self.S_max - self.K * np.exp(-self.r * tau_next)

            val_K_1_0 = K_lower[0]
            val_K_Nm1_N = K_upper[-1]

            rhs_vec[0] -= (-self.dt * val_K_1_0) * bc_0_next
            rhs_vec[-1] -= (-self.dt * val_K_Nm1_N) * bc_N_next

            V_inner = thomas_algorithm(lhs_l_inner, lhs_d, lhs_u_inner, rhs_vec)

        V[1:-1] = V_inner
        if option_type == 'put':
            V[0] = bc_0_next
        return self.S, V

    def solve_CN(self, local_vol_func, option_type='put', smoothing_steps=0):
        """Crank-Nicolson FEM avec lissage de Rannacher (volatilité locale)."""
        V = self._initialize_V_smoothed(option_type)
        V_inner = V[1:-1]

        for n in range(self.N_t):
            tau = n * self.dt
            tau_next = (n+1) * self.dt

            is_smoothing = (smoothing_steps > 0 and n < smoothing_steps)
            current_theta = 1.0 if is_smoothing else 0.5

            if is_smoothing:
                 t_params = self.T - tau_next
            else:
                 t_params = self.T - (tau + 0.5*self.dt)

            M, K = self._assemble_fem_matrices(local_vol_func, t_params)

            K_main = K.diagonal(0)
            K_lower = K.diagonal(-1)
            K_upper = K.diagonal(1)
            M_main = M.diagonal(0)

            lhs_d = M_main[1:-1] - current_theta * self.dt * K_main[1:-1]
            lhs_l = -current_theta * self.dt * K_lower[1:-1]
            lhs_u = -current_theta * self.dt * K_upper[1:-1]

            if is_smoothing:
                rhs_vec = M_main[1:-1] * V_inner
            else:
                dt_factor = (1.0 - current_theta) * self.dt
                B_d = M_main[1:-1] + dt_factor * K_main[1:-1]
                B_l = dt_factor * K_lower[1:-1]
                B_u = dt_factor * K_upper[1:-1]

                rhs_vec = B_d * V_inner
                rhs_vec[:-1] += B_u * V_inner[1:]
                rhs_vec[1:] += B_l * V_inner[:-1]

                if option_type == 'put':
                    bc_0 = self.K * np.exp(-self.r * tau)
                    bc_N = 0
                else:
                    bc_0 = 0
                    bc_N = self.S_max - self.K * np.exp(-self.r * tau)

                rhs_vec[0] += (dt_factor * K_lower[0]) * bc_0
                rhs_vec[-1] += (dt_factor * K_upper[-1]) * bc_N

            if option_type == 'put':
                bc_0_next = self.K * np.exp(-self.r * tau_next)
                bc_N_next = 0
            else:
                bc_0_next = 0
                bc_N_next = self.S_max - self.K * np.exp(-self.r * tau_next)

            rhs_vec[0] -= (-current_theta * self.dt * K_lower[0]) * bc_0_next
            rhs_vec[-1] -= (-current_theta * self.dt * K_upper[-1]) * bc_N_next

            V_inner = thomas_algorithm(lhs_l, lhs_d, lhs_u, rhs_vec)

        V[1:-1] = V_inner
        if option_type == 'put':
             V[0] = bc_0_next
        else:
             V[0] = bc_0_next
        return self.S, V

class BS_LocalVol_FDM(BSDiffusionSolver):

    def _assemble_local_fdm(self, local_vol_func, t):
        """Assemble les coefficients tridiagonaux de L (différences finies) au temps t."""
        S_i = self.S[1:-1]
        sig = local_vol_func(S_i, t)

        alpha = 0.5 * sig**2 * S_i**2 / self.ds**2

        beta = self.r * S_i / (2 * self.ds)

        lower = alpha - beta
        diag  = -2 * alpha - self.r
        upper = alpha + beta

        return lower, diag, upper

    def solve_Implicit(self, local_vol_func, option_type='put', smoothing_steps=0):
        """Euler implicite FDM pour volatilité locale."""
        V = self._initialize_V_smoothed(option_type)
        V_inner = V[1:-1]

        for n in range(self.N_t):
            tau_next = (n + 1) * self.dt
            t_params = self.T - tau_next

            l, d, u = self._assemble_local_fdm(local_vol_func, t_params)

            lhs_l = -self.dt * l
            lhs_d = 1.0 - self.dt * d
            lhs_u = -self.dt * u

            if option_type == 'put':
                bc_0_next = self.K * np.exp(-self.r * tau_next)
                bc_N_next = 0
            else:
                bc_0_next = 0
                bc_N_next = self.S_max - self.K * np.exp(-self.r * tau_next)

            rhs_vec = V_inner.copy()
            rhs_vec[0]  -= lhs_l[0]  * bc_0_next
            rhs_vec[-1] -= lhs_u[-1] * bc_N_next

            V_inner = thomas_algorithm(lhs_l[1:], lhs_d, lhs_u[:-1], rhs_vec)

        V[1:-1] = V_inner
        if option_type == 'put':
            V[0] = bc_0_next
            V[-1] = bc_N_next
        else:
            V[0] = bc_0_next
            V[-1] = bc_N_next
        return self.S, V

    def solve_CN(self, local_vol_func, option_type='put', smoothing_steps=0):
        """Crank-Nicolson FDM avec lissage de Rannacher (volatilité locale)."""
        V = self._initialize_V_smoothed(option_type)
        V_inner = V[1:-1]

        for n in range(self.N_t):
            tau     = n * self.dt
            tau_next = (n + 1) * self.dt
            t_now  = self.T - tau
            t_next = self.T - tau_next

            if smoothing_steps > 0 and n < smoothing_steps:
                theta = 1.0
            else:
                theta = 0.5

            l_n, d_n, u_n = self._assemble_local_fdm(local_vol_func, t_now)
            l_np, d_np, u_np = self._assemble_local_fdm(local_vol_func, t_next)

            lhs_l = -theta * self.dt * l_np
            lhs_d = 1.0 - theta * self.dt * d_np
            lhs_u = -theta * self.dt * u_np

            rhs_l = (1.0 - theta) * self.dt * l_n
            rhs_d = 1.0 + (1.0 - theta) * self.dt * d_n
            rhs_u = (1.0 - theta) * self.dt * u_n

            if option_type == 'put':
                bc_0     = self.K * np.exp(-self.r * tau)
                bc_N     = 0
                bc_0_next = self.K * np.exp(-self.r * tau_next)
                bc_N_next = 0
            else:
                bc_0     = 0
                bc_N     = self.S_max - self.K * np.exp(-self.r * tau)
                bc_0_next = 0
                bc_N_next = self.S_max - self.K * np.exp(-self.r * tau_next)

            rhs_vec = np.empty_like(V_inner)
            rhs_vec[0]  = rhs_l[0]  * bc_0 + rhs_d[0]  * V_inner[0]  + rhs_u[0]  * V_inner[1]
            rhs_vec[-1] = rhs_l[-1] * V_inner[-2] + rhs_d[-1] * V_inner[-1] + rhs_u[-1] * bc_N
            for i in range(1, len(V_inner) - 1):
                rhs_vec[i] = rhs_l[i] * V_inner[i-1] + rhs_d[i] * V_inner[i] + rhs_u[i] * V_inner[i+1]

            rhs_vec[0]  -= lhs_l[0]  * bc_0_next
            rhs_vec[-1] -= lhs_u[-1] * bc_N_next

            V_inner = thomas_algorithm(lhs_l[1:], lhs_d, lhs_u[:-1], rhs_vec)

        V[1:-1] = V_inner
        if option_type == 'put':
            V[0] = bc_0_next
            V[-1] = bc_N_next
        else:
            V[0] = bc_0_next
            V[-1] = bc_N_next
        return self.S, V



class Heston_2D_FEM:
    """Résolution de l'EDP de Heston par FEM P1 sur maillage triangulaire structuré, Euler implicite."""

    def __init__(self, S0, K, T, r, kappa, theta, sigma_v, rho, v0, NS=50, Nv=50, Nt=50):
        self.S0 = S0
        self.K = K
        self.T = T
        self.r = r
        self.kappa = kappa
        self.theta = theta
        self.sigma_v = sigma_v
        self.rho = rho
        self.v0 = v0

        self.NS = NS
        self.Nv = Nv
        self.Nt = Nt

        self.S_max = 4.0 * K
        self.v_max = 1.0

        c_S = self.K / 5.0
        min_S = np.arcsinh((0 - self.K) / c_S)
        max_S = np.arcsinh((self.S_max - self.K) / c_S)

        xi_S = np.linspace(min_S, max_S, NS + 1)
        idx_K = np.argmin(np.abs(xi_S))
        xi_S[idx_K] = 0.0
        self.S = self.K + c_S * np.sinh(xi_S)

        c_v = self.v_max / 5.0
        max_v = np.arcsinh((self.v_max - 0) / c_v)

        xi_v = np.linspace(0, max_v, Nv + 1)
        self.v = 0 + c_v * np.sinh(xi_v)

        self.dt = T / Nt

        self.n_nodes = (NS + 1) * (Nv + 1)

    def _node_index(self, i, j):
        """Map grid indices (i in S, j in v) to global node index."""
        return j * (self.NS + 1) + i

    def _assemble(self):
        """Assemble M (masse lumpée diagonale) et K (rigidité) pour l'opérateur de Heston."""
        NS, Nv = self.NS, self.Nv
        n = self.n_nodes

        M_diag = np.zeros(n)

        rows = []
        cols = []
        vals = []

        for jj in range(Nv):
            for ii in range(NS):
                ds_local = self.S[ii + 1] - self.S[ii]
                dv_local = self.v[jj + 1] - self.v[jj]
                tri_area = 0.5 * ds_local * dv_local

                n0 = self._node_index(ii, jj)
                n1 = self._node_index(ii + 1, jj)
                n2 = self._node_index(ii + 1, jj + 1)
                n3 = self._node_index(ii, jj + 1)

                for tri_nodes in [(n0, n1, n2), (n0, n2, n3)]:
                    for nd in tri_nodes:
                        M_diag[nd] += tri_area / 3.0

                    i_arr = [nd % (NS + 1) for nd in tri_nodes]
                    j_arr = [nd // (NS + 1) for nd in tri_nodes]
                    Sc = np.mean([self.S[i] for i in i_arr])
                    vc = np.mean([self.v[j] for j in j_arr])

                    x = np.array([self.S[i_arr[k]] for k in range(3)])
                    y = np.array([self.v[j_arr[k]] for k in range(3)])

                    det = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])
                    if abs(det) < 1e-30:
                        continue

                    dphiS = np.array([y[1] - y[2], y[2] - y[0], y[0] - y[1]]) / det
                    dphiv = np.array([x[2] - x[1], x[0] - x[2], x[1] - x[0]]) / det

                    a11 = 0.5 * vc * Sc**2
                    a12 = 0.5 * self.rho * self.sigma_v * vc * Sc
                    a22 = 0.5 * self.sigma_v**2 * vc

                    div_D1 = vc * Sc + 0.5 * self.rho * self.sigma_v * Sc
                    div_D2 = 0.5 * self.rho * self.sigma_v * vc + 0.5 * self.sigma_v**2

                    b1 = self.r * Sc - div_D1
                    b2 = self.kappa * (self.theta - vc) - div_D2

                    for a in range(3):
                        for b_idx in range(3):
                            na = tri_nodes[a]
                            nb = tri_nodes[b_idx]

                            diff_val = -(a11 * dphiS[b_idx] * dphiS[a]
                                       + a12 * (dphiS[b_idx] * dphiv[a] + dphiv[b_idx] * dphiS[a])
                                       + a22 * dphiv[b_idx] * dphiv[a]) * tri_area

                            conv_val = (tri_area / 3.0) * (b1 * dphiS[b_idx] + b2 * dphiv[b_idx])

                            react_val = (-self.r * tri_area / 3.0) if a == b_idx else 0.0

                            rows.append(na)
                            cols.append(nb)
                            vals.append(diff_val + conv_val + react_val)

        from scipy.sparse import coo_matrix
        K_mat = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
        M_mat = diags([M_diag], [0], shape=(n, n), format='csr')

        return M_mat, K_mat

    def solve(self):
        """Résout l'EDP de Heston. Retourne S_grid, v_grid, V."""
        NS, Nv = self.NS, self.Nv

        M, K = self._assemble()

        A = M - self.dt * K
        A = csc_matrix(A)

        S_grid, v_grid = np.meshgrid(self.S, self.v, indexing='xy')
        V_2d = np.maximum(self.K - S_grid, 0.0)
        V = V_2d.ravel()

        boundary_set = set()
        for j in range(Nv + 1):
            boundary_set.add(self._node_index(0, j))
            boundary_set.add(self._node_index(NS, j))

        interior = np.array(sorted(set(range(self.n_nodes)) - boundary_set))

        A_int = A[np.ix_(interior, interior)]
        A_int_factored = splu(csc_matrix(A_int))

        M_diag = M.diagonal()

        for n_step in range(self.Nt):
            tau = (n_step + 1) * self.dt

            rhs = M_diag * V

            V_bc = np.zeros(self.n_nodes)

            for j in range(Nv + 1):
                idx = self._node_index(0, j)
                V_bc[idx] = self.K * np.exp(-self.r * tau)

            for j in range(Nv + 1):
                idx = self._node_index(NS, j)
                V_bc[idx] = 0.0

            rhs_int = rhs[interior] - A[np.ix_(interior, list(boundary_set))].dot(
                V_bc[list(boundary_set)]
            )

            V_int = A_int_factored.solve(rhs_int)
            V[interior] = V_int

            for idx in boundary_set:
                V[idx] = V_bc[idx]

            for i in range(NS + 1):
                V[self._node_index(i, Nv)] = V[self._node_index(i, Nv - 1)]

            pass

        V_2d = V.reshape((Nv + 1, NS + 1))
        return S_grid, v_grid, V_2d

