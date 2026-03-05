import numpy as np
import math

try:
    from scipy.special import erf
    def norm_cdf(x):
        return 0.5 * (1 + erf(x / np.sqrt(2.0)))
except ImportError:
    import math
    def norm_cdf(x):
        return 0.5 * (1 + math.erf(x / math.sqrt(2.0)))

class AnalyticSolver:
    @staticmethod
    def price_constant_vol(S0, K, T, r, sigma, option_type='put'):
        # Handle array input for S0
        S = np.atleast_1d(S0)
        # Avoid log(0)
        S_safe = np.where(S == 0, 1e-10, S)
        
        d1 = (np.log(S_safe / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        if option_type == 'call':
            val = S_safe * norm_cdf(d1) - K * np.exp(-r * T) * norm_cdf(d2)
        else:
            val = K * np.exp(-r * T) * norm_cdf(-d2) - S_safe * norm_cdf(-d1)
            
        # Correct S=0 case manually if needed (Call=0, Put=K*exp(-rT))
        # But formula above gives approx correct for Put if S->0, d1->-inf, N(-d1)->1.
        # Put -> K*exp(-rT)*1 - 0 = K*exp(-rT). Correct.
        # Call -> 0 - 0 = 0. Correct.
        
        if np.ndim(S0) == 0:
            return val.item()
        return val

    @staticmethod
    def price_time_dep_vol(S0, K, T, r, sigma_func, option_type='put'):
        """
        Computes exact BS price for time-dependent volatility
        using RMS average: sigma_bar^2 = (1/T) * int_0^T sigma(t)^2 dt
        """
        # Numerical integration for RMS
        # Numerical integration for RMS
        times = np.linspace(0, T, 1000)
        dt = T / (len(times) - 1)
        sig_vals = sigma_func(times)
        
        # NumPy 2.0 compatibility: np.trapz is removed, use np.trapezoid
        if hasattr(np, 'trapezoid'):
            variance = np.trapezoid(sig_vals**2, times) / T
        elif hasattr(np, 'trapz'):
            variance = np.trapz(sig_vals**2, times) / T
        else:
             # Manual Trapezoidal Rule
             variance = np.sum(0.5 * (sig_vals[:-1]**2 + sig_vals[1:]**2) * dt) / T
             
        sigma_bar = np.sqrt(variance)
        
        return AnalyticSolver.price_constant_vol(S0, K, T, r, sigma_bar, option_type)

