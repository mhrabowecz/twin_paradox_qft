import numpy as np
import pandas as pd
from scipy.integrate import quad, nquad, dblquad
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
from scipy.stats import qmc
from numpy.polynomial.legendre import leggauss


def Pinertial(sigma, T, Omega, epsabs=1e-12, epsrel=1e-10, max_subdivisions=100):


    def integrand(omega):

        arg_sinc = (omega - Omega)*T/2
        numerator   = np.exp(- (sigma * omega) ** 2) * omega * np.sinc(arg_sinc/np.pi) ** 2
        prefacor = (T/(2*np.pi))**2
        
        return prefacor*numerator
    
    result, error = quad(
        integrand,
        0,
        np.inf,
        epsabs=epsabs,
        epsrel=epsrel,
        limit=max_subdivisions
    )
    return result, error




def PAlice(sigma, T, a, Omega, epsabs=1e-12, epsrel=1e-10, max_subdivisions=100):
   

    def integrand(omega):

        arg_sinc = 2*(omega - Omega)*np.sinh(a*T/4)/a
        numerator   = np.exp(- (sigma * omega) ** 2) * omega * np.sinc(arg_sinc/np.pi) ** 2
        prefacor = (2*np.sinh(a*T/4)/(a*np.pi))**2
        
        return prefacor*numerator
    
    result, error = quad(
        integrand,
        0,
        np.inf,
        epsabs=epsabs,
        epsrel=epsrel,
        limit=max_subdivisions
    )
    return result, error




def f11_vec(tau, tau_p, theta, omega, T, Omega, a, sigma):

    c  = np.cos
    s  = np.sin
    ch = np.cosh
    sh = np.sinh
    j  = 1j

    inner = (
        -8*j * c(theta) * ch(a * tau)
        + 4*a*sigma**2 * omega * (c(theta)**2) * (ch(a * tau)**2)
        + 8*j * (c(theta) * ch(a * tau_p) + sh(a * tau) - sh(a * tau_p))
        + a*sigma**2 * omega * (
            2*ch(2*a*tau)
            + (3 + c(2*theta)) * ch(2*a*tau_p)
            - 4*c(theta) * (sh(2*a*tau) + sh(2*a*tau_p))
        )
    )

    exp_arg = (
        -sigma**2 * omega**2
        + 8*j*(tau - tau_p)*Omega
        + 3*sigma**2 * omega**2 * c(2*theta)
        - (omega/a) * inner
    ) / 8.0

    pref = 1.0 / (8.0 * np.pi**2)
    return pref * np.exp(exp_arg) * omega * s(theta)


def P11(T, Omega, a, sigma, n_omega=64, n_theta=32, n_tau=16, n_taup=16, block_tau=False):
    """
    Compute ∫_{tau in (0,T/4)} ∫_{tau' in (0,T/4)} ∫_{theta in (0,π)} ∫_{omega in (0,∞)} f11
    using vectorized Gauss–Legendre after mapping omega∈(0,∞) to x∈(0,1) with ω=x/(1-x).

    Parameters
    ----------
    T, Omega, a, sigma : float
        Physical parameters.
    n_omega, n_theta, n_tau, n_taup : int
        Gauss–Legendre orders for each dimension.
        Increase for higher accuracy; reduce for speed.
    block_tau : bool
        If True, integrate in a loop over tau nodes to reduce peak memory
        (slower but more memory-friendly for large orders).

    Returns
    -------
    complex
        The 4D integral value.
    """
    # Gauss–Legendre nodes (ξ) and weights (w) on (-1,1)
    
    xi_w, wi_w   = leggauss(n_omega)
    xi_th, wi_th = leggauss(n_theta)
    xi_t, wi_t   = leggauss(n_tau)
    xi_tp, wi_tp = leggauss(n_taup)

    # Affine maps from (-1,1) to the desired intervals
    # theta ∈ (0, π)
    theta = 0.5 * (xi_th + 1.0) * np.pi
    w_theta = 0.5 * np.pi * wi_th

    # tau, tau' ∈ (0, T/4)
    tau  = 0.5 * (xi_t  + 1.0) * (T/4.0)
    w_tau = 0.5 * (T/4.0) * wi_t

    tau_p  = 0.5 * (xi_tp + 1.0) * (T/4.0)
    w_taup = 0.5 * (T/4.0) * wi_tp

    # ω ∈ (0, ∞): use ω = x/(1-x), x ∈ (0,1)
    # First map (-1,1) -> (0,1): x = (ξ+1)/2
    x = 0.5 * (xi_w + 1.0)
    # Then ω(x) and Jacobian dω = dx / (1-x)^2, and dx = 0.5 dξ
    omega = x / (1.0 - x)
    w_omega = wi_w * (0.5) * (1.0 / (1.0 - x)**2)

   
    if block_tau:
        total = 0.0 + 0.0j
        for i_t, (tval, wt) in enumerate(zip(tau, w_tau)):
            # Broadcast over tau' x theta x omega
            tp = tau_p[:, None, None]             # (n_taup, 1, 1)
            th = theta[None, :, None]             # (1, n_theta, 1)
            om = omega[None, None, :]             # (1, 1, n_omega)

            vals = f11_vec(tval, tp, th, om, T, Omega, a, sigma)  # (n_taup, n_theta, n_omega)

            # Weight product for these three dims
            W = (w_taup[:, None, None]) * (w_theta[None, :, None]) * (w_omega[None, None, :])
            subtotal = np.sum(vals * W)

            total += wt * subtotal
        return total

    else:
 
        t  = tau[:, None, None, None]      # (n_tau, 1, 1, 1)
        tp = tau_p[None, :, None, None]    # (1, n_taup, 1, 1)
        th = theta[None, None, :, None]    # (1, 1, n_theta, 1)
        om = omega[None, None, None, :]    # (1, 1, 1, n_omega)

        vals = f11_vec(t, tp, th, om, T, Omega, a, sigma)  # (n_tau, n_taup, n_theta, n_omega)

        Wt  = w_tau[:, None, None, None]
        Wtp = w_taup[None, :, None, None]
        Wth = w_theta[None, None, :, None]
        Wow = w_omega[None, None, None, :]

        return np.sum(vals * Wt * Wtp * Wth * Wow)
    


def P11_err(T, Omega, a, sigma, n_omega=64, n_theta=32, n_tau=16, n_taup=16, block_tau=False):
    """
    Compute the fast GL integral AND an error estimate by staged refinements:
    1) base:        (nω, nθ, nτ, nτ')
    2) refine ω:    (2nω, nθ, nτ, nτ')
    3) refine θ:    (2nω, 2nθ, nτ, nτ')
    4) refine τ:    (2nω, 2nθ, 2nτ, nτ')
    5) refine τ':   (2nω, 2nθ, 2nτ, 2nτ')

    The absolute error is RSS of successive deltas; relative error = abs_err/|final|.

    Returns
    -------
    value : complex
        Final refined value (step 5).
    abs_err : float
        RSS error estimate.
    rel_err : float
        abs_err / max(|value|, tiny)
    details : dict
        All intermediate values and per-step deltas.
    """
    tiny = 1e-300

    I0 = P11(T, Omega, a, sigma,
                            n_omega=n_omega, n_theta=n_theta,
                            n_tau=n_tau, n_taup=n_taup,
                            block_tau=block_tau)

    Iw = P11(T, Omega, a, sigma,
                            n_omega=2*n_omega, n_theta=n_theta,
                            n_tau=n_tau, n_taup=n_taup,
                            block_tau=block_tau)
    d_w = abs(Iw - I0)

    Ith = P11(T, Omega, a, sigma,
                             n_omega=2*n_omega, n_theta=2*n_theta,
                             n_tau=n_tau, n_taup=n_taup,
                             block_tau=block_tau)
    d_th = abs(Ith - Iw)

    It = P11(T, Omega, a, sigma,
                            n_omega=2*n_omega, n_theta=2*n_theta,
                            n_tau=2*n_tau, n_taup=n_taup,
                            block_tau=True if block_tau else False)
    d_t = abs(It - Ith)


    Ifin = P11(T, Omega, a, sigma,
                              n_omega=2*n_omega, n_theta=2*n_theta,
                              n_tau=2*n_tau, n_taup=2*n_taup,
                              block_tau=True if block_tau else False)
    d_tp = abs(Ifin - It)


    abs_err = float(np.sqrt(d_w**2 + d_th**2 + d_t**2 + d_tp**2))
    rel_err = abs_err / max(abs(Ifin), tiny)

    details = {
        "I_base": I0, "I_w": Iw, "I_theta": Ith, "I_tau": It, "I_final": Ifin,
        "delta_w": d_w, "delta_theta": d_th, "delta_tau": d_t, "delta_taup": d_tp,
        "orders_base":   (n_omega, n_theta, n_tau, n_taup),
        "orders_final":  (2*n_omega, 2*n_theta, 2*n_tau, 2*n_taup),
    }
    return Ifin, abs_err, rel_err, details



def _f22_vec(tau, tau_p, theta, omega, T, Omega, a, sigma):
    """
    Vectorized version of the given expression for P22.
    """
    c  = np.cos; s = np.sin; ch = np.cosh; sh = np.sinh; j = 1j
    half = 0.5

    A = -8*j*c(theta)*ch(half*a*(T - 2*tau))
    B =  8*j*( c(theta)*ch(half*a*(T - 2*tau_p))
               + sh(half*a*(T - 2*tau)) - sh(half*a*(T - 2*tau_p)) )
    Cbr = (3 + c(2*theta))*( ch(a*(T - 2*tau)) + ch(a*(T - 2*tau_p)) ) \
          + 4*s(theta)**2 \
          - 4*c(theta)*( sh(a*(T - 2*tau)) + sh(a*(T - 2*tau_p)) )
    C = - a * (sigma**2) * omega * Cbr

    exp_arg = 1j*(tau - tau_p)*Omega + (omega/(8.0*a))*(A + B + C)

    pref = 1.0/(8.0*np.pi**2)
    return pref * np.exp(exp_arg) * omega * s(theta)



def P22(T, Omega, a, sigma,
        n_omega=64, n_theta=32, n_tau=16, n_taup=16,
        block_tau=False):
    """
    Compute P22 = ∫_{τ=T/4}^{3T/4} ∫_{τ'=T/4}^{3T/4} ∫_{θ=0}^{π} ∫_{ω=0}^{∞} f22(...)
    using Gauss–Legendre quadrature after mapping ω∈(0,∞) to x∈(0,1).
    """
    # Gauss-Legendre nodes & weights on (-1,1)
    xi_w, wi_w   = leggauss(n_omega)
    xi_th, wi_th = leggauss(n_theta)
    xi_t, wi_t   = leggauss(n_tau)
    xi_tp, wi_tp = leggauss(n_taup)

    # θ ∈ (0, π)
    theta   = 0.5*(xi_th + 1.0)*np.pi
    w_theta = 0.5*np.pi*wi_th

    # τ, τ' ∈ (T/4, 3T/4)
    a0, b0 = T/4.0, 3*T/4.0
    tau    = 0.5*(xi_t + 1.0)*(b0 - a0) + a0
    w_tau  = 0.5*(b0 - a0)*wi_t

    tau_p   = 0.5*(xi_tp + 1.0)*(b0 - a0) + a0
    w_taup  = 0.5*(b0 - a0)*wi_tp

    # ω ∈ (0,∞): x ∈ (0,1), ω = x/(1-x), dω = dx/(1-x)^2, dx = 0.5 dξ
    x       = 0.5*(xi_w + 1.0)
    omega   = x/(1.0 - x)
    w_omega = wi_w * 0.5 * (1.0/(1.0 - x)**2)

    if block_tau:
        total = 0.0 + 0.0j
        for t, wt in zip(tau, w_tau):
            tp = tau_p[:, None, None]
            th = theta[None, :, None]
            om = omega[None, None, :]
            vals = _f22_vec(t, tp, th, om, T, Omega, a, sigma)
            W = (w_taup[:, None, None]) * (w_theta[None, :, None]) * (w_omega[None, None, :])
            total += wt * np.sum(vals * W)
        return total

    # Fully vectorized
    t  = tau[:,  None, None, None]
    tp = tau_p[None, :,  None, None]
    th = theta[None, None, :,  None]
    om = omega[None, None, None, :]

    vals = _f22_vec(t, tp, th, om, T, Omega, a, sigma)
    return np.sum(vals
                  * w_tau[:,  None, None, None]
                  * w_taup[None, :,  None, None]
                  * w_theta[None, None, :,  None]
                  * w_omega[None, None, None, :])



def P22_err(T, Omega, a, sigma,
            n_omega=64, n_theta=32, n_tau=16, n_taup=16,
            block_tau=False):
    """
    Compute P22 with an a-posteriori error estimate by refining quadrature orders per dimension.
    Returns (value, abs_err, rel_err, details).
    """
    tiny = 1e-300

    I0 = P22(T, Omega, a, sigma, n_omega,   n_theta,   n_tau,   n_taup,   block_tau)
    Iw = P22(T, Omega, a, sigma, 2*n_omega, n_theta,   n_tau,   n_taup,   block_tau); d_w  = abs(Iw  - I0)
    Ith= P22(T, Omega, a, sigma, 2*n_omega, 2*n_theta, n_tau,   n_taup,   block_tau); d_th = abs(Ith - Iw)
    It = P22(T, Omega, a, sigma, 2*n_omega, 2*n_theta, 2*n_tau, n_taup,   True if block_tau else False); d_t = abs(It - Ith)
    If = P22(T, Omega, a, sigma, 2*n_omega, 2*n_theta, 2*n_tau, 2*n_taup, True if block_tau else False); d_tp= abs(If - It)

    abs_err = float(np.sqrt(d_w**2 + d_th**2 + d_t**2 + d_tp**2))
    rel_err = abs_err / max(abs(If), tiny)

    details = {
        "I_base": I0, "I_w": Iw, "I_theta": Ith, "I_tau": It, "I_final": If,
        "delta_w": d_w, "delta_theta": d_th, "delta_tau": d_t, "delta_taup": d_tp,
        "orders_base":  (n_omega, n_theta, n_tau, n_taup),
        "orders_final": (2*n_omega, 2*n_theta, 2*n_tau, 2*n_taup),
    }
    return If, abs_err, rel_err, details


def _f33_vec(tau, tau_p, theta, omega, T, Omega, a, sigma):
    """
    Vectorized version of the given expression for P33.
    Returns complex array (supports NumPy broadcasting).
    """
    c  = np.cos; s = np.sin; ch = np.cosh; sh = np.sinh; j = 1j

    # Big damping bracket (>= ~O(1) typically due to cosh and sin^2 terms)
    big = (
        (3 + c(2*theta)) * ch(2*a*(T - tau))
        + (3 + c(2*theta)) * ch(2*a*( -T + tau_p))
        + 4 * ( s(theta)**2
                + c(theta) * ( sh(2*a*(T - tau)) + sh(2*a*(T - tau_p)) ) )
    )

    # Linear-in-omega imaginary term
    small = (
        c(theta) * ( ch(a*(-T + tau)) - ch(a*(-T + tau_p)) )
        + sh(a*(T - tau))
        + sh(a*(-T + tau_p))
    )

    exp_arg = (
        j*(tau - tau_p)*Omega
        - (sigma**2 * omega**2 / 8.0) * big
        + (j * omega / a) * small
    )

    pref = 1.0 / (8.0 * np.pi**2)
    return pref * np.exp(exp_arg) * omega * s(theta)



def P33(T, Omega, a, sigma,
        n_omega=64, n_theta=32, n_tau=16, n_taup=16,
        block_tau=False):
    """
    Compute P33 = ∫_{τ=3T/4}^{T} ∫_{τ'=3T/4}^{T} ∫_{θ=0}^{π} ∫_{ω=0}^{∞} f33(...)
    using Gauss–Legendre quadrature after mapping ω∈(0,∞) to x∈(0,1).
    """
    # Gauss–Legendre nodes & weights on (-1,1)
    xi_w,  wi_w  = leggauss(n_omega)
    xi_th, wi_th = leggauss(n_theta)
    xi_t,  wi_t  = leggauss(n_tau)
    xi_tp, wi_tp = leggauss(n_taup)

    # θ ∈ (0, π)
    theta   = 0.5*(xi_th + 1.0)*np.pi
    w_theta = 0.5*np.pi*wi_th

    # τ, τ' ∈ (3T/4, T)
    a0, b0 = 3.0*T/4.0, T
    tau    = 0.5*(xi_t  + 1.0)*(b0 - a0) + a0
    w_tau  = 0.5*(b0 - a0)*wi_t

    tau_p   = 0.5*(xi_tp + 1.0)*(b0 - a0) + a0
    w_taup  = 0.5*(b0 - a0)*wi_tp

    # ω ∈ (0,∞): x ∈ (0,1), ω = x/(1-x), dω = dx/(1-x)^2, dx = 0.5 dξ
    x       = 0.5*(xi_w + 1.0)
    omega   = x/(1.0 - x)
    w_omega = wi_w * 0.5 * (1.0/(1.0 - x)**2)

    if block_tau:
        total = 0.0 + 0.0j
        for t, wt in zip(tau, w_tau):
            tp = tau_p[:, None, None]
            th = theta[None, :, None]
            om = omega[None, None, :]
            vals = _f33_vec(t, tp, th, om, T, Omega, a, sigma)
            W = (w_taup[:, None, None]) * (w_theta[None, :, None]) * (w_omega[None, None, :])
            total += wt * np.sum(vals * W)
        return total

    # Fully vectorized (fastest)
    t  = tau[:,  None, None, None]
    tp = tau_p[None, :,  None, None]
    th = theta[None, None, :,  None]
    om = omega[None, None, None, :]

    vals = _f33_vec(t, tp, th, om, T, Omega, a, sigma)
    return np.sum(vals
                  * w_tau[:,  None, None, None]
                  * w_taup[None, :,  None, None]
                  * w_theta[None, None, :,  None]
                  * w_omega[None, None, None, :])


def P33_err(T, Omega, a, sigma,
            n_omega=64, n_theta=32, n_tau=16, n_taup=16,
            block_tau=False):
    """
    Compute P33 and an a-posteriori error estimate by doubling quadrature orders
    one dimension at a time (ω → θ → τ → τ′).
    Returns (value, abs_err, rel_err, details).
    """
    tiny = 1e-300

    I0  = P33(T, Omega, a, sigma, n_omega,   n_theta,   n_tau,   n_taup,   block_tau)
    Iw  = P33(T, Omega, a, sigma, 2*n_omega, n_theta,   n_tau,   n_taup,   block_tau); d_w  = abs(Iw  - I0)
    Ith = P33(T, Omega, a, sigma, 2*n_omega, 2*n_theta, n_tau,   n_taup,   block_tau); d_th = abs(Ith - Iw)
    It  = P33(T, Omega, a, sigma, 2*n_omega, 2*n_theta, 2*n_tau, n_taup,   True if block_tau else False); d_t  = abs(It - Ith)
    If  = P33(T, Omega, a, sigma, 2*n_omega, 2*n_theta, 2*n_tau, 2*n_taup, True if block_tau else False); d_tp = abs(If - It)

    abs_err = float(np.sqrt(d_w**2 + d_th**2 + d_t**2 + d_tp**2))
    rel_err = abs_err / max(abs(If), tiny)

    details = {
        "I_base": I0, "I_w": Iw, "I_theta": Ith, "I_tau": It, "I_final": If,
        "delta_w": d_w, "delta_theta": d_th, "delta_tau": d_t, "delta_taup": d_tp,
        "orders_base":  (n_omega, n_theta, n_tau, n_taup),
        "orders_final": (2*n_omega, 2*n_theta, 2*n_tau, 2*n_taup),
    }
    return If, abs_err, rel_err, details


def _f12_vec(tau, tau_p, theta, omega, T, Omega, a, sigma):
    """
    Vectorized version of the given expression for P12:
    (1/(8π^2)) * exp{ (1/8)[ -2σ^2 ω^2 + 8i(τ-τ')Ω + 2σ^2 ω^2 cos(2θ)
                             + (ω/a)*( ... ) ] } * ω * sinθ
    with inner (...) exactly matching your expression.
    """
    c  = np.cos; s = np.sin; ch = np.cosh; sh = np.sinh; j = 1j
    half = 0.5

    inner = (
        -a * (sigma**2) * omega * (3 + c(2*theta)) * ( ch(2*a*tau) + ch(a*(T - 2*tau_p)) )
        + 8*j * ( 2*sh(a*T/4) - sh(a*tau) - sh(half*a*(T - 2*tau_p)) )
        + 4*c(theta) * (
            -4*j*ch(a*T/4) + 2*j*ch(a*tau) + 2*j*ch(half*a*(T - 2*tau_p))
            + a*(sigma**2)*omega * ( sh(2*a*tau) + sh(a*(T - 2*tau_p)) )
        )
    )

    exp_arg = (
        -2*(sigma**2)*omega**2
        + 8*j*(tau - tau_p)*Omega
        + 2*(sigma**2)*omega**2*c(2*theta)
        + (omega/a)*inner
    ) / 8.0

    pref = 1.0/(8.0*np.pi**2)
    return pref * np.exp(exp_arg) * omega * s(theta)


def P12(T, Omega, a, sigma,
        n_omega=64, n_theta=32, n_tau=16, n_taup=16,
        block_tau=False):
    """
    Compute P12 = ∫_{τ=0}^{T/4} ∫_{τ'=T/4}^{3T/4} ∫_{θ=0}^{π} ∫_{ω=0}^{∞} f12(...)
    using Gauss–Legendre quadrature after mapping ω∈(0,∞) to x∈(0,1) with ω=x/(1-x).
    """
    # Gauss–Legendre nodes & weights on (-1,1)
    xi_w,  wi_w  = leggauss(n_omega)
    xi_th, wi_th = leggauss(n_theta)
    xi_t,  wi_t  = leggauss(n_tau)
    xi_tp, wi_tp = leggauss(n_taup)

    # θ ∈ (0, π)
    theta   = 0.5*(xi_th + 1.0)*np.pi
    w_theta = 0.5*np.pi*wi_th

    # τ ∈ (0, T/4)
    a_tau, b_tau = 0.0, T/4.0
    tau   = 0.5*(xi_t + 1.0)*(b_tau - a_tau) + a_tau
    w_tau = 0.5*(b_tau - a_tau)*wi_t

    # τ' ∈ (T/4, 3T/4)
    a_tp, b_tp = T/4.0, 3.0*T/4.0
    tau_p   = 0.5*(xi_tp + 1.0)*(b_tp - a_tp) + a_tp
    w_taup  = 0.5*(b_tp - a_tp)*wi_tp

    # ω ∈ (0,∞): map x∈(0,1) -> ω=x/(1-x), dω = dx/(1-x)^2, dx = 0.5 dξ
    x       = 0.5*(xi_w + 1.0)
    omega   = x/(1.0 - x)
    w_omega = wi_w * 0.5 * (1.0/(1.0 - x)**2)

    if block_tau:
        total = 0.0 + 0.0j
        for t, wt in zip(tau, w_tau):
            tp = tau_p[:, None, None]
            th = theta[None, :, None]
            om = omega[None, None, :]
            vals = _f12_vec(t, tp, th, om, T, Omega, a, sigma)
            W = (w_taup[:, None, None]) * (w_theta[None, :, None]) * (w_omega[None, None, :])
            total += wt * np.sum(vals * W)
        return total

    # Fully vectorized (fastest)
    t  = tau[:,  None, None, None]
    tp = tau_p[None, :,  None, None]
    th = theta[None, None, :,  None]
    om = omega[None, None, None, :]

    vals = _f12_vec(t, tp, th, om, T, Omega, a, sigma)
    return np.sum(vals
                  * w_tau[:,  None, None, None]
                  * w_taup[None, :,  None, None]
                  * w_theta[None, None, :,  None]
                  * w_omega[None, None, None, :])


def P12_err(T, Omega, a, sigma,
            n_omega=64, n_theta=32, n_tau=16, n_taup=16,
            block_tau=False):
    """
    Compute P12 and an a-posteriori error estimate by doubling quadrature orders
    one dimension at a time (ω → θ → τ → τ′).
    Returns (value, abs_err, rel_err, details).
    """
    tiny = 1e-300

    I0  = P12(T, Omega, a, sigma, n_omega,   n_theta,   n_tau,   n_taup,   block_tau)
    Iw  = P12(T, Omega, a, sigma, 2*n_omega, n_theta,   n_tau,   n_taup,   block_tau); d_w  = abs(Iw  - I0)
    Ith = P12(T, Omega, a, sigma, 2*n_omega, 2*n_theta, n_tau,   n_taup,   block_tau); d_th = abs(Ith - Iw)
    It  = P12(T, Omega, a, sigma, 2*n_omega, 2*n_theta, 2*n_tau, n_taup,   True if block_tau else False); d_t  = abs(It - Ith)
    If  = P12(T, Omega, a, sigma, 2*n_omega, 2*n_theta, 2*n_tau, 2*n_taup, True if block_tau else False); d_tp = abs(If - It)

    abs_err = float(np.sqrt(d_w**2 + d_th**2 + d_t**2 + d_tp**2))
    rel_err = abs_err / max(abs(If), tiny)

    details = {
        "I_base": I0, "I_w": Iw, "I_theta": Ith, "I_tau": It, "I_final": If,
        "delta_w": d_w, "delta_theta": d_th, "delta_tau": d_t, "delta_taup": d_tp,
        "orders_base":  (n_omega, n_theta, n_tau, n_taup),
        "orders_final": (2*n_omega, 2*n_theta, 2*n_tau, 2*n_taup),
    }
    return If, abs_err, rel_err, details



def _f13_vec(tau, tau_p, theta, omega, T, Omega, a, sigma):
    """
    Vectorized translation of your Mathematica kernel (f13-type).
    Supports NumPy broadcasting. Returns complex array.
    """
    c, s, ch, sh, j = np.cos, np.sin, np.cosh, np.sinh, 1j

    inner = (
        -8*j * c(theta) * ch(a * tau)
        + 4*a*sigma**2 * omega * (c(theta)**2) * (ch(a * tau)**2)
        + 8*j * (
            c(theta) * ch(a * (-T + tau_p))
            - 4 * sh(a * T / 4)
            + sh(a * tau)
            + sh(a * (T - tau_p))
        )
        + a*sigma**2 * omega * (
            2 * ch(2 * a * tau)
            + (3 + c(2 * theta)) * ch(2 * a * (-T + tau_p))
            - 4 * c(theta) * (sh(2 * a * tau) + sh(2 * a * (-T + tau_p)))
        )
    )

    exp_arg = (
        - sigma**2 * omega**2
        + 8*j * (tau - tau_p) * Omega
        + 3 * sigma**2 * omega**2 * c(2 * theta)
        - (omega / a) * inner
    ) / 8.0

    pref = 1.0 / (8.0 * np.pi**2)
    return pref * np.exp(exp_arg) * omega * s(theta)


def P13(T, Omega, a, sigma,
        n_omega=64, n_theta=32, n_tau=16, n_taup=16,
        block_tau=False):
    """
    Compute P13 = ∫_{τ=0}^{T/4} ∫_{τ'=3T/4}^{T} ∫_{θ=0}^{π} ∫_{ω=0}^{∞} f13(...)
    using Gauss–Legendre quadrature with ω = x/(1-x), x∈(0,1).
    """
    # Gauss–Legendre nodes & weights on (-1,1)
    xi_w,  wi_w  = leggauss(n_omega)
    xi_th, wi_th = leggauss(n_theta)
    xi_t,  wi_t  = leggauss(n_tau)
    xi_tp, wi_tp = leggauss(n_taup)

    # θ ∈ (0, π)
    theta   = 0.5*(xi_th + 1.0)*np.pi
    w_theta = 0.5*np.pi*wi_th

    # τ ∈ (0, T/4)
    a_tau, b_tau = 0.0, T/4.0
    tau   = 0.5*(xi_t + 1.0)*(b_tau - a_tau) + a_tau
    w_tau = 0.5*(b_tau - a_tau)*wi_t

    # τ' ∈ (3T/4, T)
    a_tp, b_tp = 3.0*T/4.0, T
    tau_p   = 0.5*(xi_tp + 1.0)*(b_tp - a_tp) + a_tp
    w_taup  = 0.5*(b_tp - a_tp)*wi_tp

    # ω ∈ (0,∞): map x∈(0,1) -> ω=x/(1-x); dω = dx/(1-x)^2, dx = 0.5 dξ
    x       = 0.5*(xi_w + 1.0)
    omega   = x/(1.0 - x)
    w_omega = wi_w * 0.5 * (1.0/(1.0 - x)**2)

    if block_tau:
        total = 0.0 + 0.0j
        for t, wt in zip(tau, w_tau):
            tp = tau_p[:, None, None]
            th = theta[None, :, None]
            om = omega[None, None, :]
            vals = _f13_vec(t, tp, th, om, T, Omega, a, sigma)
            W = (w_taup[:, None, None]) * (w_theta[None, :, None]) * (w_omega[None, None, :])
            total += wt * np.sum(vals * W)
        return total

    # Fully vectorized (fastest)
    t  = tau[:,  None, None, None]
    tp = tau_p[None, :,  None, None]
    th = theta[None, None, :,  None]
    om = omega[None, None, None, :]

    vals = _f13_vec(t, tp, th, om, T, Omega, a, sigma)
    return np.sum(vals
                  * w_tau[:,  None, None, None]
                  * w_taup[None, :,  None, None]
                  * w_theta[None, None, :,  None]
                  * w_omega[None, None, None, :])


def P13_err(T, Omega, a, sigma,
            n_omega=64, n_theta=32, n_tau=16, n_taup=16,
            block_tau=False):
    """
    Compute P13 and an a-posteriori error estimate by doubling quadrature orders
    one dimension at a time (ω → θ → τ → τ′).
    Returns (value, abs_err, rel_err, details).
    """
    tiny = 1e-300

    I0  = P13(T, Omega, a, sigma, n_omega,   n_theta,   n_tau,   n_taup,   block_tau)
    Iw  = P13(T, Omega, a, sigma, 2*n_omega, n_theta,   n_tau,   n_taup,   block_tau); d_w  = abs(Iw  - I0)
    Ith = P13(T, Omega, a, sigma, 2*n_omega, 2*n_theta, n_tau,   n_taup,   block_tau); d_th = abs(Ith - Iw)
    It  = P13(T, Omega, a, sigma, 2*n_omega, 2*n_theta, 2*n_tau, n_taup,   True if block_tau else False); d_t  = abs(It - Ith)
    If  = P13(T, Omega, a, sigma, 2*n_omega, 2*n_theta, 2*n_tau, 2*n_taup, True if block_tau else False); d_tp = abs(If - It)

    abs_err = float(np.sqrt(d_w**2 + d_th**2 + d_t**2 + d_tp**2))
    rel_err = abs_err / max(abs(If), tiny)

    details = {
        "I_base": I0, "I_w": Iw, "I_theta": Ith, "I_tau": It, "I_final": If,
        "delta_w": d_w, "delta_theta": d_th, "delta_tau": d_t, "delta_taup": d_tp,
        "orders_base":  (n_omega, n_theta, n_tau, n_taup),
        "orders_final": (2*n_omega, 2*n_theta, 2*n_tau, 2*n_taup),
    }
    return If, abs_err, rel_err, details


def _f23_vec(tau, tau_p, theta, omega, T, Omega, a, sigma):
    """
    Vectorized translation of your Mathematica kernel (f23-type).
    Supports NumPy broadcasting. Returns complex array.
    """
    c, s, ch, sh, j = np.cos, np.sin, np.cosh, np.sinh, 1j
    half = 0.5

    inner = (
        -a * (sigma**2) * omega * (3 + c(2*theta)) * (
            ch(a * (T - 2*tau)) + ch(2*a * (-T + tau_p))
        )
        + 8*j * (
            2*sh(a*T/4) + sh(half*a*(T - 2*tau)) + sh(a * (-T + tau_p))
        )
        + 4*c(theta) * (
            4*j*ch(a*T/4)
            - 2*j*ch(half*a*(T - 2*tau))
            - 2*j*ch(a * (-T + tau_p))
            + a*(sigma**2)*omega * (
                sh(a*(T - 2*tau)) + sh(2*a*(-T + tau_p))
            )
        )
    )

    exp_arg = (
        -2*sigma**2 * omega**2
        + 8*j*(tau - tau_p)*Omega
        + 2*sigma**2 * omega**2 * c(2*theta)
        + (omega / a) * inner
    ) / 8.0

    pref = 1.0 / (8.0 * np.pi**2)
    return pref * np.exp(exp_arg) * omega * s(theta)


def P23(T, Omega, a, sigma,
        n_omega=64, n_theta=32, n_tau=16, n_taup=16,
        block_tau=False):
    """
    Compute P23 = ∫_{τ=T/4}^{3T/4} ∫_{τ'=3T/4}^{T} ∫_{θ=0}^{π} ∫_{ω=0}^{∞} f23(...)
    using Gauss–Legendre quadrature with ω = x/(1-x), x∈(0,1).
    """
    # Gauss–Legendre nodes & weights on (-1,1)
    xi_w,  wi_w  = leggauss(n_omega)
    xi_th, wi_th = leggauss(n_theta)
    xi_t,  wi_t  = leggauss(n_tau)
    xi_tp, wi_tp = leggauss(n_taup)

    # θ ∈ (0, π)
    theta   = 0.5*(xi_th + 1.0)*np.pi
    w_theta = 0.5*np.pi*wi_th

    # τ ∈ (T/4, 3T/4)
    a_tau, b_tau = T/4.0, 3.0*T/4.0
    tau   = 0.5*(xi_t + 1.0)*(b_tau - a_tau) + a_tau
    w_tau = 0.5*(b_tau - a_tau)*wi_t

    # τ' ∈ (3T/4, T)
    a_tp, b_tp = 3.0*T/4.0, T
    tau_p   = 0.5*(xi_tp + 1.0)*(b_tp - a_tp) + a_tp
    w_taup  = 0.5*(b_tp - a_tp)*wi_tp

    # ω ∈ (0,∞): map x∈(0,1) -> ω=x/(1-x); dω = dx/(1-x)^2, dx = 0.5 dξ
    x       = 0.5*(xi_w + 1.0)
    omega   = x/(1.0 - x)
    w_omega = wi_w * 0.5 * (1.0/(1.0 - x)**2)

    if block_tau:
        total = 0.0 + 0.0j
        for t, wt in zip(tau, w_tau):
            tp = tau_p[:, None, None]
            th = theta[None, :, None]
            om = omega[None, None, :]
            vals = _f23_vec(t, tp, th, om, T, Omega, a, sigma)
            W = (w_taup[:, None, None]) * (w_theta[None, :, None]) * (w_omega[None, None, :])
            total += wt * np.sum(vals * W)
        return total

    # Fully vectorized (fastest)
    t  = tau[:,  None, None, None]
    tp = tau_p[None, :,  None, None]
    th = theta[None, None, :,  None]
    om = omega[None, None, None, :]

    vals = _f23_vec(t, tp, th, om, T, Omega, a, sigma)
    return np.sum(vals
                  * w_tau[:,  None, None, None]
                  * w_taup[None, :,  None, None]
                  * w_theta[None, None, :,  None]
                  * w_omega[None, None, None, :])



def P23_err(T, Omega, a, sigma,
            n_omega=64, n_theta=32, n_tau=16, n_taup=16,
            block_tau=False):
    """
    Compute P23 and an a-posteriori error estimate by doubling quadrature orders
    one dimension at a time (ω → θ → τ → τ′).
    Returns (value, abs_err, rel_err, details).
    """
    tiny = 1e-300

    I0  = P23(T, Omega, a, sigma, n_omega,   n_theta,   n_tau,   n_taup,   block_tau)
    Iw  = P23(T, Omega, a, sigma, 2*n_omega, n_theta,   n_tau,   n_taup,   block_tau); d_w  = abs(Iw  - I0)
    Ith = P23(T, Omega, a, sigma, 2*n_omega, 2*n_theta, n_tau,   n_taup,   block_tau); d_th = abs(Ith - Iw)
    It  = P23(T, Omega, a, sigma, 2*n_omega, 2*n_theta, 2*n_tau, n_taup,   True if block_tau else False); d_t  = abs(It - Ith)
    If  = P23(T, Omega, a, sigma, 2*n_omega, 2*n_theta, 2*n_tau, 2*n_taup, True if block_tau else False); d_tp = abs(If - It)

    abs_err = float(np.sqrt(d_w**2 + d_th**2 + d_t**2 + d_tp**2))
    rel_err = abs_err / max(abs(If), tiny)

    details = {
        "I_base": I0, "I_w": Iw, "I_theta": Ith, "I_tau": It, "I_final": If,
        "delta_w": d_w, "delta_theta": d_th, "delta_tau": d_t, "delta_taup": d_tp,
        "orders_base":  (n_omega, n_theta, n_tau, n_taup),
        "orders_final": (2*n_omega, 2*n_theta, 2*n_tau, 2*n_taup),
    }
    return If, abs_err, rel_err, details



def Pb(T, Omega, a, sigma,
       n_omega=64, n_theta=32, n_tau=16, n_taup=16,
       block_tau=False, return_parts=False):
    """
    Compute P_b = P11 + P22 + P33 + 2*(Re P12 + Re P13 + Re P23)

    Parameters mirror the quadrature controls used by your Pij functions.
    If `return_parts=True`, also returns a dict with individual components.
    """
    # Core blocks
    P11_val = P11(T, Omega, a, sigma, n_omega, n_theta, n_tau, n_taup, block_tau)
    P22_val = P22(T, Omega, a, sigma, n_omega, n_theta, n_tau, n_taup, block_tau)
    P33_val = P33(T, Omega, a, sigma, n_omega, n_theta, n_tau, n_taup, block_tau)

    # Cross terms (take real parts)
    P12_val = P12(T, Omega, a, sigma, n_omega, n_theta, n_tau, n_taup, block_tau)
    P13_val = P13(T, Omega, a, sigma, n_omega, n_theta, n_tau, n_taup, block_tau)
    P23_val = P23(T, Omega, a, sigma, n_omega, n_theta, n_tau, n_taup, block_tau)

    cross = 2.0 * (np.real(P12_val) + np.real(P13_val) + np.real(P23_val))
    Pb_val = (P11_val + P22_val + P33_val) + cross

    if return_parts:
        parts = dict(
            P11=P11_val, P22=P22_val, P33=P33_val,
            P12=P12_val, P13=P13_val, P23=P23_val,
            cross=cross
        )
        return Pb_val, parts
    return Pb_val


def Pbob_full(T, Omega, a, sigma,
           n_omega=64, n_theta=32, n_tau=16, n_taup=16,
           block_tau=False, return_parts=False):
    """
    Compute P_b and an error estimate using the *_err integrators.
    Error propagation assumes independence and uses RSS:
        err(P_b)^2 = err(P11)^2 + err(P22)^2 + err(P33)^2
                     + (2*err(Re P12))^2 + (2*err(Re P13))^2 + (2*err(Re P23))^2

    Returns
    -------
    Pb_value : complex (should be ~real by construction; use np.real_if_close)
    abs_err  : float
    rel_err  : float
    details  : dict with components and per-term errors (if return_parts=True)
    """
    tiny = 1e-300

    # Core blocks
    P11_val, e11, _, d11 = P11_err(T, Omega, a, sigma, n_omega, n_theta, n_tau, n_taup, block_tau)
    P22_val, e22, _, d22 = P22_err(T, Omega, a, sigma, n_omega, n_theta, n_tau, n_taup, block_tau)
    P33_val, e33, _, d33 = P33_err(T, Omega, a, sigma, n_omega, n_theta, n_tau, n_taup, block_tau)

    # Cross terms
    P12_val, e12, _, d12 = P12_err(T, Omega, a, sigma, n_omega, n_theta, n_tau, n_taup, block_tau)
    P13_val, e13, _, d13 = P13_err(T, Omega, a, sigma, n_omega, n_theta, n_tau, n_taup, block_tau)
    P23_val, e23, _, d23 = P23_err(T, Omega, a, sigma, n_omega, n_theta, n_tau, n_taup, block_tau)

    # Assemble value
    cross = 2.0 * (np.real(P12_val) + np.real(P13_val) + np.real(P23_val))
    Pb_val = (P11_val + P22_val + P33_val) + cross

    # Error propagation (use absolute errors on the real parts for cross terms)
    err_sq = (e11**2 + e22**2 + e33**2
              + (2.0*e12)**2 + (2.0*e13)**2 + (2.0*e23)**2)
    abs_err = float(np.sqrt(err_sq))
    rel_err = abs_err / max(abs(Pb_val), tiny)

    if return_parts:
        details = dict(
            P11=P11_val, err11=e11, info11=d11,
            P22=P22_val, err22=e22, info22=d22,
            P33=P33_val, err33=e33, info33=d33,
            P12=P12_val, err12=e12, info12=d12,
            P13=P13_val, err13=e13, info13=d13,
            P23=P23_val, err23=e23, info23=d23,
            cross=cross
        )
        return np.real_if_close(Pb_val), abs_err, rel_err, details
    return np.real_if_close(Pb_val), abs_err, rel_err



############## CODE EXECUTION ##############


EXECUTE = False

# Parameters
max_T = 10.0
Omega = 1.0
a = 0.01
sigma = 0.5


time_range_bob = np.linspace(0.5, max_T, 30)



if EXECUTE:

    for n in [64, 128]:

        alice_results = []
        time_range_alice = []
        bob_results = []
        alice_errors = []
        bob_abs_errors = []
        bob_rel_errors = []

        n_omega = n
        n_theta = n // 2
        n_tau = n // 4
        n_taup = n // 4

        for T in time_range_bob:

            #a = a_eff/T
            a_eff = a * T
            TA = (4/a)*np.sinh(a_eff/4)
            time_range_alice.append(TA)

            PA, err_alice = PAlice(sigma, T, a, Omega)
            PB, abs_err_bob, rel_err_bob = Pbob_full(T, Omega, a, sigma, n_omega=n_omega, n_theta=n_theta, n_tau=n_tau,
                                                        n_taup=n_taup)

            alice_results.append(PA)
            bob_results.append(PB)
            alice_errors.append(err_alice)
            bob_abs_errors.append(abs_err_bob)
            bob_rel_errors.append(rel_err_bob)

            print(f"Progress: T={T:.2f}")



        df = pd.DataFrame({
            "TB": time_range_bob,
            "TA": time_range_alice,
            "PB": bob_results,
            "PA": alice_results,
            "err_alice": alice_errors,
            "abs_err_bob": bob_abs_errors,
            "rel_err_bob": bob_rel_errors,
        })

        #file_name = f"datasets/sigma={sigma}_Omega={Omega}_a_eff={a_eff}_n_quadrature={n}.csv"
        file_name = f"datasets/sigma={sigma}_Omega={Omega}_a={a}_n_quadrature={n}_SANITY_CHECK_SMALL_accelration.csv"
        df.to_csv(file_name, index=False)





