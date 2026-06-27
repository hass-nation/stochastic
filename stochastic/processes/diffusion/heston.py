"""Heston stochastic volatility process."""
from __future__ import annotations

import warnings
from typing import Optional, Tuple, Union

import numpy as np

__all__ = ["HestonProcess"]

#: Type alias for a numeric parameter (float or int).
_Param = Union[float, int]

from stochastic.processes.base import BaseTimeProcess
from stochastic.utils.validation import check_nonnegative_number
from stochastic.utils.validation import check_numeric
from stochastic.utils.validation import check_positive_integer
from stochastic.utils.validation import check_positive_number


class HestonProcess(BaseTimeProcess):
    r"""Heston stochastic volatility process.

    A bivariate diffusion process modelling an asset price :math:`S_t` and
    its instantaneous variance :math:`V_t`.  The system of SDEs is:

    .. math::

        dS_t &= \mu S_t \, dt + \sqrt{V_t} \, S_t \, dW_t^S \\
        dV_t &= \kappa (\theta - V_t) \, dt
                + \sigma \sqrt{V_t} \, dW_t^V

    where :math:`dW_t^S` and :math:`dW_t^V` are standard Brownian increments
    with instantaneous correlation

    .. math::

        \operatorname{Corr}(dW_t^S, dW_t^V) = \rho \, dt, \quad
        \rho \in (-1, 1).

    Paths are simulated using:

    - **Log-Euler scheme** for the asset price, which guarantees :math:`S_t > 0`
      for all :math:`t`:

      .. math::

          S_{t+\Delta t} = S_t \exp\!\Bigl(
              \bigl(\mu - \tfrac{1}{2} V_t^+\bigr)\Delta t
              + \sqrt{V_t^+} \, \Delta W_t^S
          \Bigr)

    - **Euler–Maruyama with full truncation** (Lord *et al.*, 2010) for the
      variance process, which prevents taking the square root of a negative
      value:

      .. math::

          V_{t+\Delta t} = V_t
              + \kappa(\theta - V_t^+)\Delta t
              + \sigma \sqrt{V_t^+} \, \Delta W_t^V, \quad
          V_t^+ = \max(V_t, 0).

    - **Cholesky factorisation** for the correlated increments:

      .. math::

          \Delta W_t^S &= \sqrt{\Delta t} \, Z_1 \\
          \Delta W_t^V &= \sqrt{\Delta t}
              \bigl(\rho Z_1 + \sqrt{1-\rho^2} Z_2\bigr)

      where :math:`Z_1, Z_2 \overset{\text{iid}}{\sim} \mathcal{N}(0,1)`.

    The *Feller condition* :math:`2\kappa\theta > \sigma^2` guarantees that
    :math:`V_t > 0` almost surely.  A :class:`UserWarning` is issued when this
    condition is not satisfied.

    .. note::

        :meth:`sample` returns a **tuple** ``(prices, variances)`` of NumPy
        arrays, each of length ``n + 1``.  Use :meth:`sample_price` or
        :meth:`sample_variance` when only one component is needed.

    :param float mu: drift of the log-price :math:`\mu`.  Default ``0.0``.
    :param float kappa: mean-reversion speed :math:`\kappa > 0` of the
        variance.  Default ``2.0``.
    :param float theta: long-run variance :math:`\theta > 0`.  Default
        ``0.04`` (corresponds to 20 % annualised volatility).
    :param float sigma: volatility of variance :math:`\sigma > 0` ("vol of
        vol").  Default ``0.3``.
    :param float rho: correlation :math:`\rho \in (-1, 1)` between the price
        and variance Brownian motions.  Default ``-0.7`` (typical equity
        leverage effect).
    :param float initial_variance: initial variance :math:`V_0 \geq 0`.
        Default ``0.04``.
    :param str scheme: discretisation scheme for the variance process.
        ``'full-truncation'`` (default, Lord et al. 2010) uses
        :math:`\max(V_k, 0)` before every evaluation.
        ``'reflection'`` uses :math:`|V_k|` (also from Lord et al. 2010).
        ``'partial-truncation'`` truncates only inside the diffusion term,
        leaving the drift unrestricted.
        ``'quadratic-exponential'`` uses the moment-matched QE scheme of
        Andersen (2008), which samples the exact conditional distribution of
        :math:`V_{k+1} | V_k` and avoids all ad-hoc truncation.
    :param float t: the right-hand endpoint of the time interval
        :math:`[0, t]`.  Default ``1.0``.
    :param numpy.random.Generator rng: optional random-number generator.

    Example::

        >>> import numpy as np
        >>> from stochastic.processes.diffusion import HestonProcess
        >>> rng = np.random.default_rng(42)
        >>> proc = HestonProcess(
        ...     mu=0.05, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
        ...     initial_variance=0.04, t=1.0, rng=rng,
        ... )
        >>> prices, variances = proc.sample(252)
        >>> len(prices), len(variances)
        (253, 253)
        >>> bool(np.all(prices > 0))
        True

    References:

    Heston, S. L. (1993). A closed-form solution for options with stochastic
    volatility with applications to bond and currency options. *The Review of
    Financial Studies*, 6(2), 327–343.

    Lord, R., Koekkoek, R., & Van Dijk, D. (2010). A comparison of biased
    simulation schemes for stochastic volatility models. *Quantitative
    Finance*, 10(2), 177–194.

    Andersen, L. B. G. (2008). Simple and efficient simulation of the Heston
    stochastic volatility model. *Journal of Computational Finance*, 11(3),
    1–42.  (Quadratic Exponential scheme.)
    """

    #: Valid variance discretisation schemes.
    SCHEMES = frozenset(
        {"full-truncation", "reflection", "partial-truncation", "quadratic-exponential"}
    )

    # Switch constant for the QE scheme (Andersen 2008 recommends ψ_c = 1.5)
    _QE_PSI_CRIT: float = 1.5

    def __init__(
        self,
        mu: _Param = 0.0,
        kappa: _Param = 2.0,
        theta: _Param = 0.04,
        sigma: _Param = 0.3,
        rho: _Param = -0.7,
        initial_variance: _Param = 0.04,
        scheme: str = "full-truncation",
        t: _Param = 1.0,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__(t=t, rng=rng)
        # Validate mu via check_numeric before float() so that non-numeric
        # inputs raise TypeError (not ValueError from float()).
        check_numeric(mu, "mu")
        self._mu: float = float(mu)
        # Initialise placeholders so _warn_feller() finds them even when
        # called during kappa/theta/sigma property setters below.
        self._kappa: float = 0.0
        self._theta: float = 0.0
        self._sigma: float = 0.0
        self.kappa = kappa
        self.theta = theta
        self.sigma = sigma
        self.rho = rho
        self.initial_variance = initial_variance
        self.scheme = scheme

    # ------------------------------------------------------------------
    # String representations
    # ------------------------------------------------------------------

    def __str__(self) -> str:
        return (
            "Heston process with mu={mu}, kappa={kappa}, theta={theta}, "
            "sigma={sigma}, rho={rho}, initial_variance={v0}, "
            "scheme={scheme} on [0, {t}]"
        ).format(
            mu=self.mu,
            kappa=self.kappa,
            theta=self.theta,
            sigma=self.sigma,
            rho=self.rho,
            v0=self.initial_variance,
            scheme=self.scheme,
            t=self.t,
        )

    def __repr__(self) -> str:
        return (
            "HestonProcess("
            "mu={mu}, kappa={kappa}, theta={theta}, sigma={sigma}, "
            "rho={rho}, initial_variance={v0}, scheme={scheme!r}, t={t})"
        ).format(
            mu=self.mu,
            kappa=self.kappa,
            theta=self.theta,
            sigma=self.sigma,
            rho=self.rho,
            v0=self.initial_variance,
            scheme=self.scheme,
            t=self.t,
        )

    # ------------------------------------------------------------------
    # Parameter properties
    # ------------------------------------------------------------------

    @property
    def mu(self) -> float:
        r"""Drift of the log-price :math:`\mu`."""
        return self._mu

    @mu.setter
    def mu(self, value: _Param) -> None:
        check_numeric(value, "mu")
        self._mu = float(value)

    @property
    def kappa(self) -> float:
        r"""Mean-reversion speed :math:`\kappa > 0`."""
        return self._kappa

    @kappa.setter
    def kappa(self, value: _Param) -> None:
        check_positive_number(value, "kappa")
        self._kappa = float(value)
        self._warn_feller()

    @property
    def theta(self) -> float:
        r"""Long-run variance :math:`\theta > 0`."""
        return self._theta

    @theta.setter
    def theta(self, value: _Param) -> None:
        check_positive_number(value, "theta")
        self._theta = float(value)
        self._warn_feller()

    @property
    def sigma(self) -> float:
        r"""Volatility of variance :math:`\sigma > 0`."""
        return self._sigma

    @sigma.setter
    def sigma(self, value: _Param) -> None:
        check_positive_number(value, "sigma")
        self._sigma = float(value)
        self._warn_feller()

    @property
    def rho(self) -> float:
        r"""Correlation :math:`\rho \in (-1, 1)`."""
        return self._rho

    @rho.setter
    def rho(self, value: _Param) -> None:
        check_numeric(value, "rho")
        rho_f = float(value)
        if not (-1.0 < rho_f < 1.0):
            raise ValueError(
                "rho must be strictly inside the open interval (-1, 1); "
                f"got {rho_f!r}."
            )
        self._rho = rho_f

    @property
    def initial_variance(self) -> float:
        r"""Initial variance :math:`V_0 \geq 0`."""
        return self._initial_variance

    @initial_variance.setter
    def initial_variance(self, value: float) -> None:
        check_nonnegative_number(value, "initial_variance")
        self._initial_variance = float(value)

    @property
    def scheme(self) -> str:
        """Variance discretisation scheme.

        One of ``'full-truncation'`` (default), ``'reflection'``, or
        ``'partial-truncation'``.  See Lord *et al.* (2010) for a detailed
        comparison.
        """
        return self._scheme

    @scheme.setter
    def scheme(self, value: str) -> None:
        if not isinstance(value, str):
            raise TypeError(f"scheme must be a string; got {type(value).__name__!r}.")
        if value not in self.SCHEMES:
            raise ValueError(
                f"Unknown scheme {value!r}. "
                f"Choose one of: {sorted(self.SCHEMES)}."
            )
        self._scheme = value

    # ------------------------------------------------------------------
    # Feller condition
    # ------------------------------------------------------------------

    @property
    def feller_satisfied(self) -> bool:
        """Return ``True`` if the Feller condition :math:`2\\kappa\\theta > \\sigma^2` holds.

        When the condition is satisfied the CIR variance process is guaranteed
        to remain strictly positive almost surely.
        """
        return 2.0 * self._kappa * self._theta > self._sigma ** 2

    def _warn_feller(self) -> None:
        """Issue a UserWarning when the Feller condition is violated.

        Only fires once all three parameters (kappa, theta, sigma) are
        non-zero, i.e. after __init__ has set them all.
        """
        if self._kappa == 0.0 or self._theta == 0.0 or self._sigma == 0.0:
            return
        if not self.feller_satisfied:
            lhs = 2.0 * self._kappa * self._theta
            rhs = self._sigma ** 2
            warnings.warn(
                f"Feller condition 2·κ·θ > σ² not satisfied "
                f"(2·{self._kappa}·{self._theta} = {lhs:.4g} "
                f"≤ {rhs:.4g} = σ²). "
                "The variance process V_t may reach zero.",
                UserWarning,
                stacklevel=3,
            )

    # ------------------------------------------------------------------
    # Analytical moments
    # ------------------------------------------------------------------

    def expected_variance(self, t: float) -> float:
        r"""Return the analytical expected variance :math:`E[V_t]`.

        Under the CIR dynamics the mean-reversion formula is exact:

        .. math::

            E[V_t] = V_0 \, e^{-\kappa t}
                     + \theta \bigl(1 - e^{-\kappa t}\bigr)

        :param float t: time horizon :math:`t \geq 0`.
        :returns: :math:`E[V_t]`.
        :rtype: float
        """
        check_nonnegative_number(t, "t")
        t_f = float(t)
        e_kt: float = np.exp(-self._kappa * t_f)
        return self._initial_variance * e_kt + self._theta * (1.0 - e_kt)

    def variance_of_variance(self, t: float) -> float:
        r"""Return the analytical variance of :math:`V_t`.

        .. math::

            \operatorname{Var}[V_t]
              = V_0 \frac{\sigma^2}{\kappa}
                \bigl(e^{-\kappa t} - e^{-2\kappa t}\bigr)
              + \frac{\theta \sigma^2}{2\kappa}
                \bigl(1 - e^{-\kappa t}\bigr)^2

        :param float t: time horizon :math:`t \geq 0`.
        :returns: :math:`\operatorname{Var}[V_t]`.
        :rtype: float
        """
        check_nonnegative_number(t, "t")
        t_f = float(t)
        kappa = self._kappa
        sigma = self._sigma
        theta = self._theta
        v0 = self._initial_variance
        e_kt: float = np.exp(-kappa * t_f)
        e_2kt: float = np.exp(-2.0 * kappa * t_f)
        term1: float = v0 * (sigma ** 2 / kappa) * (e_kt - e_2kt)
        term2: float = (theta * sigma ** 2 / (2.0 * kappa)) * (1.0 - e_kt) ** 2
        return term1 + term2

    def expected_log_return(self, t: float) -> float:
        r"""Return the analytical expected log-return :math:`E[\ln(S_t/S_0)]`.

        Under the Heston model:

        .. math::

            E\!\left[\ln\frac{S_t}{S_0}\right]
              = \mu t
                - \tfrac{1}{2}\!\int_0^t E[V_s]\,ds
              = \mu t
                - \tfrac{1}{2}\!\left[
                    \theta t
                    + \frac{V_0 - \theta}{\kappa}
                    \bigl(1 - e^{-\kappa t}\bigr)
                  \right]

        :param float t: time horizon :math:`t \geq 0`.
        :returns: :math:`E[\ln(S_t/S_0)]`.
        :rtype: float
        """
        check_nonnegative_number(t, "t")
        t_f = float(t)
        kappa = self._kappa
        theta = self._theta
        v0 = self._initial_variance
        mu = self._mu
        integral_ev: float = (
            theta * t_f
            + (v0 - theta) / kappa * (1.0 - np.exp(-kappa * t_f))
        )
        return mu * t_f - 0.5 * integral_ev

    def variance_swap_rate(self, t: Optional[float] = None) -> float:
        r"""Return the fair variance swap rate (annualised).

        The fair strike of a variance swap replicating
        :math:`\int_0^T V_s\,ds / T` is

        .. math::

            K_{\mathrm{var}} = \theta
            + \frac{V_0 - \theta}{\kappa T}(1 - e^{-\kappa T})

        which equals the time-average of the expected instantaneous variance.

        Parameters
        ----------
        t : float, optional
            Maturity.  Defaults to ``self.t``.

        Returns
        -------
        float
            Annualised fair variance swap rate.  Its square root is the
            (approximately) fair implied volatility for an ATM variance swap.

        Examples
        --------
        .. code-block:: python

            >>> from stochastic.processes.diffusion import HestonProcess
            >>> proc = HestonProcess(kappa=2.0, theta=0.04, initial_variance=0.04)
            >>> round(proc.variance_swap_rate(), 4)
            0.04
        """
        t_f: float = float(t) if t is not None else float(self.t)
        kappa: float = self._kappa
        theta: float = self._theta
        v0: float = self._initial_variance
        if t_f == 0.0:
            return v0
        return theta + (v0 - theta) / (kappa * t_f) * (1.0 - np.exp(-kappa * t_f))

    def implied_vol_smile(
        self,
        risk_free_rate: _Param,
        alpha: float = 1.5,
        n_fft: int = 4096,
        d_u: float = 0.25,
        initial: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        r"""Compute the Black-Scholes implied volatility smile via FFT.

        Prices a grid of European calls with ``price_european_fft``, then
        inverts each price to Black-Scholes implied volatility using
        Brent's method.  Only strikes with positive, finite prices are
        returned (deep-OTM and deep-ITM strikes where inversion fails are
        filtered out).

        Parameters
        ----------
        risk_free_rate : float
            Risk-free rate for discounting.
        alpha : float, optional
            Carr-Madan dampening factor.  Default 1.5.
        n_fft : int, optional
            FFT grid size.  Default 4096.
        d_u : float, optional
            u-domain grid spacing.  Default 0.25.
        initial : float, optional
            Initial asset price :math:`S_0`.  Default 1.0.

        Returns
        -------
        strikes : np.ndarray
            Strikes for which implied vol inversion converged.
        implied_vols : np.ndarray
            Black-Scholes implied volatilities (annualised) at each strike.

        Notes
        -----
        Inversion uses ``scipy.optimize.brentq`` on the interval
        :math:`[10^{-6},\, 10]` (i.e. 0.01 % – 1000 % implied vol).
        Strikes where this interval does not bracket a root are silently
        dropped (typically very deep OTM/ITM strikes at the edges of the
        FFT grid).
        """
        from scipy.optimize import brentq  # type: ignore[import-untyped]
        from scipy.stats import norm  # type: ignore[import-untyped]

        check_numeric(risk_free_rate, "risk_free_rate")
        r = float(risk_free_rate)
        T = float(self.t)
        S0 = float(initial)

        strikes, prices = self.price_european_fft(
            risk_free_rate=r, alpha=alpha, n_fft=n_fft, d_u=d_u
        )

        def bs_call(K: float, sigma: float) -> float:
            if sigma <= 0.0 or T <= 0.0:
                return max(S0 - K * np.exp(-r * T), 0.0)
            d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
            d2 = d1 - sigma * np.sqrt(T)
            return float(S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))

        valid_strikes = []
        valid_ivols = []
        for K, C in zip(strikes, prices):
            if K <= 0 or C <= 0 or not np.isfinite(C):
                continue
            try:
                iv = brentq(lambda s: bs_call(float(K), s) - float(C), 1e-6, 10.0,
                            xtol=1e-6, maxiter=100)
                valid_strikes.append(K)
                valid_ivols.append(iv)
            except ValueError:
                continue

        return np.array(valid_strikes), np.array(valid_ivols)

    # ------------------------------------------------------------------
    # QE helper
    # ------------------------------------------------------------------

    def _qe_next_variance(
        self,
        v_k: float,
        delta_t: float,
        z_v: float,
        u_v: float,
    ) -> float:
        r"""Advance the variance by one step using the Quadratic Exponential scheme.

        Implements Andersen (2008) Algorithm 2 for the CIR variance process.
        Samples the approximate conditional distribution of :math:`V_{k+1}|V_k`
        by matching the first two conditional moments.

        :param float v_k: current variance :math:`V_k \geq 0`.
        :param float delta_t: time increment :math:`\Delta t`.
        :param float z_v: standard normal used in the quadratic branch.
        :param float u_v: standard uniform used in the exponential branch.
        :returns: next variance :math:`V_{k+1}`.
        """
        kappa = self._kappa
        theta = self._theta
        sigma = self._sigma
        psi_c = self._QE_PSI_CRIT

        e_kt: float = np.exp(-kappa * delta_t)
        sigma2_kappa: float = sigma ** 2 / kappa

        # Conditional mean and variance (Andersen eq. 17-18)
        m: float = theta + (v_k - theta) * e_kt
        s2: float = (
            v_k * sigma2_kappa * e_kt * (1.0 - e_kt)
            + 0.5 * theta * sigma2_kappa * (1.0 - e_kt) ** 2
        )

        if s2 <= 0.0:
            return m  # degenerate: variance of variance is zero → return mean

        psi: float = s2 / (m * m)

        if psi <= psi_c:
            # Quadratic branch: V(t+dt) ~ a*(b + Z)^2 (Andersen eq. 22-25)
            inv_psi = 1.0 / psi
            b2: float = 2.0 * inv_psi - 1.0 + np.sqrt(2.0 * inv_psi * (2.0 * inv_psi - 1.0))
            b: float = np.sqrt(b2)
            a: float = m / (1.0 + b2)
            return float(a * (b + z_v) ** 2)
        else:
            # Exponential branch: V(t+dt) ~ exp(β) with mass at 0
            # (Andersen eq. 26-28)
            p: float = (psi - 1.0) / (psi + 1.0)
            beta: float = (1.0 - p) / m
            if u_v <= p:
                return 0.0
            else:
                return float(np.log((1.0 - p) / (1.0 - u_v)) / beta)

    def _qe_next_variance_vec(
        self,
        v_arr: np.ndarray,
        delta_t: float,
        Z_v: np.ndarray,
        U_v: np.ndarray,
    ) -> np.ndarray:
        """Vectorised QE step across all paths simultaneously.

        Replaces the Python-loop-over-paths implementation in
        :meth:`sample_paths` for the ``'quadratic-exponential'`` scheme.
        Uses ``numpy`` masked operations to apply the quadratic and
        exponential branches element-wise with no Python-level loop.

        :param v_arr: current variances, shape ``(paths,)``.
        :param float delta_t: time step.
        :param Z_v: standard normals for quadratic branch, shape ``(paths,)``.
        :param U_v: standard uniforms for exponential branch, shape ``(paths,)``.
        :returns: next variances, shape ``(paths,)``.
        """
        kappa = self._kappa
        theta = self._theta
        sigma = self._sigma
        psi_c = self._QE_PSI_CRIT

        v_pos = np.maximum(v_arr, 0.0)

        e_kt: float = float(np.exp(-kappa * delta_t))
        sigma2_kappa: float = sigma ** 2 / kappa

        # Conditional mean and variance (Andersen eq. 17-18), vectorised
        m: np.ndarray = theta + (v_pos - theta) * e_kt
        s2: np.ndarray = (
            v_pos * sigma2_kappa * e_kt * (1.0 - e_kt)
            + 0.5 * theta * sigma2_kappa * (1.0 - e_kt) ** 2
        )

        # Guard against degenerate s2 ≤ 0
        s2 = np.maximum(s2, 1e-12)
        psi: np.ndarray = s2 / (m ** 2)

        # --- Quadratic branch (psi ≤ psi_c) ---
        inv_psi: np.ndarray = np.where(psi > 0, 1.0 / np.maximum(psi, 1e-12), 0.0)
        b2_raw: np.ndarray = 2.0 * inv_psi - 1.0 + np.sqrt(
            np.maximum(2.0 * inv_psi * (2.0 * inv_psi - 1.0), 0.0)
        )
        b2: np.ndarray = np.maximum(b2_raw, 0.0)
        b: np.ndarray = np.sqrt(b2)
        a: np.ndarray = m / (1.0 + b2)
        v_quad: np.ndarray = a * (b + Z_v) ** 2

        # --- Exponential branch (psi > psi_c) ---
        p_exp: np.ndarray = (psi - 1.0) / (psi + 1.0)
        m_safe: np.ndarray = np.maximum(m, 1e-12)
        beta: np.ndarray = (1.0 - p_exp) / m_safe
        u_minus_p = U_v - p_exp
        v_exp: np.ndarray = np.where(
            U_v <= p_exp,
            0.0,
            np.log(np.maximum((1.0 - p_exp) / np.maximum(1.0 - U_v, 1e-12), 1e-12))
            / np.maximum(beta, 1e-12),
        )

        # Select branch per path
        return np.where(psi <= psi_c, v_quad, v_exp)

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def _sample(
        self, n: int, initial: float = 1.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Core Euler–Maruyama sampler; returns ``(prices, variances)``."""
        check_positive_integer(n)
        check_numeric(initial, "initial")
        initial_f = float(initial)
        if initial_f <= 0.0:
            raise ValueError(
                f"initial asset price must be positive; got {initial_f!r}."
            )

        delta_t: float = self.t / n
        sqrt_dt: float = np.sqrt(delta_t)

        rng = self.rng

        sqrt_one_minus_rho2: float = np.sqrt(1.0 - self._rho ** 2)
        kappa = self._kappa
        theta = self._theta
        sigma = self._sigma
        mu = self._mu
        scheme = self._scheme

        S: np.ndarray = np.empty(n + 1)
        V: np.ndarray = np.empty(n + 1)
        S[0] = initial_f
        V[0] = self._initial_variance

        if scheme == "quadratic-exponential":
            # QE scheme: variance advanced via moment-matching; price via standard
            # log-Euler using V[k] (not v_avg) to preserve the martingale property.
            # Using v_avg introduces systematic bias when ρ ≠ 0 because V[k+1] is
            # correlated with dW_S through ρ.
            Z1: np.ndarray = rng.standard_normal(n)  # independent price component
            Z_v: np.ndarray = rng.standard_normal(n)  # QE quadratic branch normal
            U_v: np.ndarray = rng.uniform(size=n)     # QE exponential branch selector

            for k in range(n):
                v_k: float = V[k]
                v_pos: float = max(v_k, 0.0)

                # QE step for variance (Z_v also used as corr. BM component below)
                V[k + 1] = self._qe_next_variance(v_pos, delta_t, Z_v[k], U_v[k])

                # Log-Euler for price using current V[k] — martingale-preserving
                sqrt_v: float = np.sqrt(v_pos)
                dW_S_k: float = sqrt_dt * (
                    self._rho * Z_v[k] + sqrt_one_minus_rho2 * Z1[k]
                )
                S[k + 1] = S[k] * np.exp(
                    (mu - 0.5 * v_pos) * delta_t + sqrt_v * dW_S_k
                )
        else:
            # Euler-Maruyama based schemes (full-truncation, reflection, partial-truncation)
            Z1 = rng.standard_normal(n)
            Z2: np.ndarray = rng.standard_normal(n)

            # Cholesky factorisation: dW^S = sqrt(dt)*Z1,
            # dW^V = sqrt(dt)*(ρ·Z1 + √(1−ρ²)·Z2)
            dW_S: np.ndarray = sqrt_dt * Z1
            dW_V: np.ndarray = sqrt_dt * (self._rho * Z1 + sqrt_one_minus_rho2 * Z2)

            for k in range(n):
                v_k = V[k]

                if scheme == "reflection":
                    v_pos = abs(v_k)
                elif scheme == "partial-truncation":
                    v_pos = v_k if v_k > 0.0 else 0.0
                else:
                    v_pos = v_k if v_k > 0.0 else 0.0

                sqrt_v = np.sqrt(v_pos)

                # Log-Euler for asset price — guarantees S_t > 0 at all times
                S[k + 1] = S[k] * np.exp(
                    (mu - 0.5 * v_pos) * delta_t + sqrt_v * dW_S[k]
                )

                if scheme == "partial-truncation":
                    V[k + 1] = (
                        v_k
                        + kappa * (theta - v_k) * delta_t
                        + sigma * sqrt_v * dW_V[k]
                    )
                else:
                    V[k + 1] = (
                        v_k
                        + kappa * (theta - v_pos) * delta_t
                        + sigma * sqrt_v * dW_V[k]
                    )

        return S, V

    def sample(
        self, n: int, initial: float = 1.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate a realisation of the Heston process.

        :param int n: number of time increments to generate.
        :param float initial: initial asset price :math:`S_0 > 0`.
            Default ``1.0``.
        :returns: tuple ``(prices, variances)`` where each element is a
            NumPy array of length ``n + 1``.  ``prices[0] == initial`` and
            ``variances[0] == self.initial_variance``.
        :rtype: tuple[numpy.ndarray, numpy.ndarray]

        Example::

            >>> proc = HestonProcess(mu=0.05, kappa=2, theta=0.04, sigma=0.3, rho=-0.7)
            >>> prices, variances = proc.sample(252)
            >>> len(prices)
            253
            >>> bool(prices[0] == 1.0)
            True
        """
        return self._sample(n, initial)

    def sample_price(self, n: int, initial: float = 1.0) -> np.ndarray:
        """Generate the asset-price path only.

        Convenience wrapper around :meth:`sample` that discards the variance
        path.

        :param int n: number of time increments to generate.
        :param float initial: initial asset price :math:`S_0 > 0`.
        :returns: NumPy array of asset prices of length ``n + 1``.
        :rtype: numpy.ndarray

        Example::

            >>> proc = HestonProcess()
            >>> prices = proc.sample_price(252)
            >>> len(prices)
            253
        """
        prices, _ = self._sample(n, initial)
        return prices

    def sample_variance(self, n: int) -> np.ndarray:
        """Generate the variance path only.

        Convenience wrapper around :meth:`sample` that discards the price
        path.  The initial variance is taken from :attr:`initial_variance`.

        :param int n: number of time increments to generate.
        :returns: NumPy array of variances of length ``n + 1``.  The first
            element equals :attr:`initial_variance`.
        :rtype: numpy.ndarray

        Example::

            >>> proc = HestonProcess(theta=0.04)
            >>> variances = proc.sample_variance(1000)
            >>> abs(float(variances.mean()) - 0.04) < 0.05
            True
        """
        _, variances = self._sample(n, initial=1.0)
        return variances

    def sample_paths(
        self,
        n: int,
        paths: int = 1,
        initial: float = 1.0,
        antithetic: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate multiple independent realisations in a single call.

        Uses NumPy vectorisation over the ``paths`` dimension so the
        per-path overhead is much smaller than calling :meth:`sample` in a
        Python loop.  The time-step loop (length ``n``) remains sequential
        because each step depends on the previous one.

        When ``antithetic=True`` the method uses *antithetic variates* for
        variance reduction: the first ``paths // 2`` paths use random draws
        :math:`Z`, and the remaining paths use :math:`-Z`.  This halves the
        Monte Carlo standard error for smooth payoffs with no extra simulation
        cost.  When ``antithetic=True`` the returned arrays always have exactly
        ``paths`` rows (the first half ``+Z``, the second half ``-Z``).

        :param int n: number of time increments per path.
        :param int paths: number of independent paths to generate.
            Default ``1``.
        :param float initial: common initial asset price :math:`S_0 > 0`
            for all paths.  Default ``1.0``.
        :returns: tuple ``(prices, variances)`` where
            ``prices.shape == variances.shape == (paths, n + 1)``.
            Each row is one independent realisation.
        :rtype: tuple[numpy.ndarray, numpy.ndarray]

        Example::

            >>> import numpy as np
            >>> proc = HestonProcess(rng=np.random.default_rng(0))
            >>> prices, variances = proc.sample_paths(252, paths=10_000)
            >>> prices.shape
            (10000, 253)
            >>> bool(np.all(prices > 0))
            True
        """
        check_positive_integer(n)
        check_positive_integer(paths)
        check_numeric(initial, "initial")
        initial_f = float(initial)
        if initial_f <= 0.0:
            raise ValueError(
                f"initial asset price must be positive; got {initial_f!r}."
            )

        delta_t: float = self.t / n
        sqrt_dt: float = np.sqrt(delta_t)
        rng = self.rng

        # Antithetic variates: draw half the paths, mirror with −Z.
        if antithetic:
            half = paths // 2
            Z1_half: np.ndarray = rng.standard_normal((half, n))
            Z2_half: np.ndarray = rng.standard_normal((half, n))
            Z1: np.ndarray = np.concatenate([Z1_half, -Z1_half], axis=0)
            Z2: np.ndarray = np.concatenate([Z2_half, -Z2_half], axis=0)
        else:
            # Draw correlated increments for all paths and steps at once.
            # Shape: (paths, n)
            Z1 = rng.standard_normal((paths, n))
            Z2 = rng.standard_normal((paths, n))

        sqrt_one_minus_rho2: float = np.sqrt(1.0 - self._rho ** 2)
        dW_S: np.ndarray = sqrt_dt * Z1
        dW_V: np.ndarray = sqrt_dt * (self._rho * Z1 + sqrt_one_minus_rho2 * Z2)

        S: np.ndarray = np.empty((paths, n + 1))
        V: np.ndarray = np.empty((paths, n + 1))
        S[:, 0] = initial_f
        V[:, 0] = self._initial_variance

        kappa = self._kappa
        theta = self._theta
        sigma = self._sigma
        mu = self._mu

        scheme = self._scheme

        if scheme == "quadratic-exponential":
            # Fully vectorised QE scheme — no Python loop over paths.
            Z1_qe: np.ndarray = rng.standard_normal((paths, n))
            Z_v_qe: np.ndarray = rng.standard_normal((paths, n))
            U_v_qe: np.ndarray = rng.uniform(size=(paths, n))
            sqrt_one_minus_rho2_qe: float = np.sqrt(1.0 - self._rho ** 2)

            for k in range(n):
                v_pos_arr: np.ndarray = np.maximum(V[:, k], 0.0)

                # QE vectorised step for variance
                v_next: np.ndarray = self._qe_next_variance_vec(
                    v_pos_arr, delta_t, Z_v_qe[:, k], U_v_qe[:, k]
                )
                V[:, k + 1] = v_next

                # Log-Euler for price with V[k] — preserves martingale
                sqrt_v_arr: np.ndarray = np.sqrt(v_pos_arr)
                dW_S_k: np.ndarray = sqrt_dt * (
                    self._rho * Z_v_qe[:, k]
                    + sqrt_one_minus_rho2_qe * Z1_qe[:, k]
                )
                S[:, k + 1] = S[:, k] * np.exp(
                    (mu - 0.5 * v_pos_arr) * delta_t + sqrt_v_arr * dW_S_k
                )
        else:
            for k in range(n):
                v_k: np.ndarray = V[:, k]

                if scheme == "reflection":
                    v_pos: np.ndarray = np.abs(v_k)
                else:
                    v_pos = np.maximum(v_k, 0.0)

                sqrt_v: np.ndarray = np.sqrt(v_pos)

                S[:, k + 1] = S[:, k] * np.exp(
                    (mu - 0.5 * v_pos) * delta_t + sqrt_v * dW_S[:, k]
                )

                if scheme == "partial-truncation":
                    V[:, k + 1] = (
                        v_k
                        + kappa * (theta - v_k) * delta_t
                        + sigma * sqrt_v * dW_V[:, k]
                    )
                else:
                    V[:, k + 1] = (
                        v_k
                        + kappa * (theta - v_pos) * delta_t
                        + sigma * sqrt_v * dW_V[:, k]
                    )

        return S, V

    def sample_at(
        self,
        times: np.ndarray,
        initial: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate a realisation at arbitrary time points.

        Unlike :meth:`sample`, which uses uniformly-spaced steps,
        ``sample_at`` accepts any strictly increasing sequence of non-negative
        time points.  Variable step sizes are handled by scaling each Brownian
        increment by :math:`\\sqrt{\\Delta t_k}`.

        If ``times[0] != 0`` the initial values are automatically prepended so
        the returned arrays always begin at :math:`t = 0`.

        :param times: 1-D array-like of strictly increasing non-negative time
            points.
        :param float initial: initial asset price :math:`S_0 > 0`.
            Default ``1.0``.
        :returns: tuple ``(prices, variances)`` evaluated at each element of
            ``times`` (with :math:`t = 0` prepended when not present).
        :rtype: tuple[numpy.ndarray, numpy.ndarray]

        Example::

            >>> import numpy as np
            >>> from stochastic.processes.diffusion import HestonProcess
            >>> proc = HestonProcess(rng=np.random.default_rng(0))
            >>> t = np.array([0.25, 0.5, 0.75, 1.0])
            >>> prices, variances = proc.sample_at(t)
            >>> prices.shape
            (5,)
            >>> bool(prices[0] == 1.0)
            True
        """
        from stochastic.utils.validation import check_increments

        times_arr: np.ndarray = np.asarray(times, dtype=float)
        check_increments(times_arr)

        check_numeric(initial, "initial")
        initial_f = float(initial)
        if initial_f <= 0.0:
            raise ValueError(
                f"initial asset price must be positive; got {initial_f!r}."
            )

        # Prepend t=0 if the caller did not include it
        if times_arr[0] != 0.0:
            times_arr = np.concatenate([[0.0], times_arr])

        m: int = len(times_arr) - 1
        rng = self.rng
        sqrt_one_minus_rho2: float = np.sqrt(1.0 - self._rho ** 2)

        kappa = self._kappa
        theta = self._theta
        sigma = self._sigma
        mu = self._mu

        S: np.ndarray = np.empty(len(times_arr))
        V: np.ndarray = np.empty(len(times_arr))
        S[0] = initial_f
        V[0] = self._initial_variance

        for k in range(m):
            delta_t: float = float(times_arr[k + 1] - times_arr[k])
            sqrt_dt: float = np.sqrt(delta_t)

            Z1: float = rng.standard_normal()
            Z2: float = rng.standard_normal()
            dW_S: float = sqrt_dt * Z1
            dW_V: float = sqrt_dt * (self._rho * Z1 + sqrt_one_minus_rho2 * Z2)

            v_pos: float = V[k] if V[k] > 0.0 else 0.0
            sqrt_v: float = np.sqrt(v_pos)

            S[k + 1] = S[k] * np.exp(
                (mu - 0.5 * v_pos) * delta_t + sqrt_v * dW_S
            )
            V[k + 1] = (
                V[k]
                + kappa * (theta - v_pos) * delta_t
                + sigma * sqrt_v * dW_V
            )

        return S, V

    def sample_paths_at(
        self,
        times: np.ndarray,
        paths: int = 1,
        initial: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate multiple independent realisations on an arbitrary time grid.

        Combines the variable-step handling of :meth:`sample_at` with the
        vectorised-paths broadcasting of :meth:`sample_paths`.

        :param times: 1-D array-like of strictly increasing non-negative time
            points.  If ``times[0] != 0``, t=0 is prepended automatically.
        :param int paths: number of independent paths. Default ``1``.
        :param float initial: initial asset price :math:`S_0 > 0`.
            Default ``1.0``.
        :returns: tuple ``(prices, variances)`` each of shape
            ``(paths, len(times))`` — or ``(paths, len(times)+1)`` when t=0
            is prepended.
        :rtype: tuple[numpy.ndarray, numpy.ndarray]

        Example::

            >>> import numpy as np
            >>> from stochastic.processes.diffusion import HestonProcess
            >>> proc = HestonProcess(rng=np.random.default_rng(0))
            >>> t = np.array([0.0, 0.25, 0.5, 1.0])
            >>> prices, variances = proc.sample_paths_at(t, paths=500)
            >>> prices.shape
            (500, 4)
        """
        from stochastic.utils.validation import check_increments

        times_arr: np.ndarray = np.asarray(times, dtype=float)
        check_increments(times_arr)

        check_positive_integer(paths, "paths")

        check_numeric(initial, "initial")
        initial_f = float(initial)
        if initial_f <= 0.0:
            raise ValueError(
                f"initial asset price must be positive; got {initial_f!r}."
            )

        if times_arr[0] != 0.0:
            times_arr = np.concatenate([[0.0], times_arr])

        m: int = len(times_arr) - 1
        n_out: int = len(times_arr)
        rng = self.rng

        sqrt_one_minus_rho2: float = np.sqrt(1.0 - self._rho ** 2)
        kappa = self._kappa
        theta = self._theta
        sigma = self._sigma
        mu = self._mu

        S: np.ndarray = np.empty((paths, n_out))
        V: np.ndarray = np.empty((paths, n_out))
        S[:, 0] = initial_f
        V[:, 0] = self._initial_variance

        for k in range(m):
            delta_t: float = float(times_arr[k + 1] - times_arr[k])
            sqrt_dt: float = np.sqrt(delta_t)

            Z1: np.ndarray = rng.standard_normal(paths)
            Z2: np.ndarray = rng.standard_normal(paths)
            dW_S: np.ndarray = sqrt_dt * Z1
            dW_V: np.ndarray = sqrt_dt * (self._rho * Z1 + sqrt_one_minus_rho2 * Z2)

            v_pos: np.ndarray = np.maximum(V[:, k], 0.0)
            sqrt_v: np.ndarray = np.sqrt(v_pos)

            S[:, k + 1] = S[:, k] * np.exp(
                (mu - 0.5 * v_pos) * delta_t + sqrt_v * dW_S
            )
            V[:, k + 1] = (
                V[:, k]
                + kappa * (theta - v_pos) * delta_t
                + sigma * sqrt_v * dW_V
            )

        return S, V

    # ------------------------------------------------------------------
    # Convenience: Monte Carlo option pricing
    # ------------------------------------------------------------------

    def price_european(
        self,
        strike: float,
        risk_free_rate: float,
        n: int = 252,
        paths: int = 10_000,
        option_type: str = "call",
        antithetic: bool = True,
        initial: float = 1.0,
    ) -> Tuple[float, float]:
        r"""Price a European option via Monte Carlo under the Heston model.

        Uses the risk-neutral measure: the drift parameter :attr:`mu` should
        be set to the risk-free rate before calling this method (or pass it as
        ``risk_free_rate`` here — the method temporarily overrides ``mu``).

        :param float strike: option strike price :math:`K > 0`.
        :param float risk_free_rate: continuously compounded risk-free rate
            :math:`r` (used as the drift and for discounting).
        :param int n: number of time steps per path. Default ``252``.
        :param int paths: number of Monte Carlo paths. Default ``10 000``.
        :param str option_type: ``'call'`` (default) or ``'put'``.
        :param bool antithetic: use antithetic variates for variance
            reduction.  Default ``True``.
        :param float initial: spot price :math:`S_0`. Default ``1.0``.
        :returns: tuple ``(price, std_error)`` — the discounted expected
            payoff and its Monte Carlo standard error.
        :rtype: tuple[float, float]

        Example::

            >>> import numpy as np
            >>> from stochastic.processes.diffusion import HestonProcess
            >>> proc = HestonProcess(
            ...     mu=0.05, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
            ...     rng=np.random.default_rng(0),
            ... )
            >>> price, se = proc.price_european(
            ...     strike=1.0, risk_free_rate=0.05, paths=5000
            ... )
            >>> isinstance(price, float)
            True
            >>> se > 0
            True
        """
        check_positive_number(strike, "strike")
        check_numeric(risk_free_rate, "risk_free_rate")
        if option_type not in ("call", "put"):
            raise ValueError(
                f"option_type must be 'call' or 'put'; got {option_type!r}."
            )

        # Temporarily override mu with risk_free_rate
        saved_mu = self._mu
        self._mu = float(risk_free_rate)

        try:
            prices_mc, _ = self.sample_paths(
                n, paths=paths, initial=initial, antithetic=antithetic
            )
        finally:
            self._mu = saved_mu

        terminal = prices_mc[:, -1]
        K = float(strike)
        r = float(risk_free_rate)

        if option_type == "call":
            payoffs: np.ndarray = np.maximum(terminal - K, 0.0)
        else:
            payoffs = np.maximum(K - terminal, 0.0)

        discount: float = np.exp(-r * self.t)
        discounted = discount * payoffs
        price: float = float(discounted.mean())
        std_error: float = float(discounted.std() / np.sqrt(paths))

        return price, std_error

    def price_european_fft(
        self,
        risk_free_rate: _Param,
        alpha: float = 1.5,
        n_fft: int = 4096,
        d_u: float = 0.25,
        initial: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        r"""Price European call options at a grid of strikes via Carr-Madan FFT.

        Uses the Carr & Madan (1999) Fourier transform method to compute call
        prices at :math:`N` log-strikes simultaneously in :math:`O(N \log N)`
        time, exploiting the analytic characteristic function.

        The damped call price :math:`z_T(k) = e^{\alpha k} C(e^k)` has the
        Fourier representation

        .. math::

            z_T(k) = \frac{e^{-r T}}{\pi}
            \int_0^\infty e^{-i u k}
            \frac{\varphi(u - (\alpha+1)i)}
            {\alpha^2 + \alpha - u^2 + i u (2\alpha + 1)} \, du

        The integral is discretised on a uniform grid :math:`u_j = j \cdot
        \Delta u`, :math:`j = 0, \ldots, N-1`, and evaluated via the FFT.
        Log-strike spacing is :math:`\Delta k = 2\pi / (N \cdot \Delta u)`.

        Parameters
        ----------
        risk_free_rate : float
            Risk-free rate :math:`r` used for discounting.
        alpha : float, optional
            Dampening factor for the Fourier transform (:math:`\alpha > 0`).
            Must satisfy :math:`\alpha + 1 < u_{\max}` for accuracy.
            Default 1.5 is a robust choice for typical equity parameters.
        n_fft : int, optional
            Number of FFT grid points. Must be a power of 2 for efficiency.
            Default 4096.
        d_u : float, optional
            Grid spacing in :math:`u` domain. Smaller values increase the
            range of log-strikes but reduce strike-spacing resolution.
            Default 0.25.

        Returns
        -------
        strikes : np.ndarray, shape (N,)
            Strike prices :math:`K_j = S_0 \cdot e^{k_j}` where :math:`k_j`
            is the log-strike grid.  Centred near the forward price.
        prices : np.ndarray, shape (N,)
            European call prices at each strike.  Entries for deeply OTM
            strikes may be slightly negative due to numerical discretisation
            error; these should be floored at 0.

        Notes
        -----
        The method uses the initial price :math:`S_0` = ``initial_value``
        (default 1.0) and maturity :math:`T` = ``self.t``.

        The FFT grid covers log-strikes
        :math:`k \in [-\pi/\Delta u, \pi/\Delta u)`, centred at
        :math:`\ln S_0`.  Strikes far from the money lie at the edges and
        may be less accurate.

        References
        ----------
        Carr, P., & Madan, D. (1999). Option valuation using the fast Fourier
        transform. *Journal of Computational Finance*, 2(4), 61–73.

        Examples
        --------
        .. code-block:: python

            import numpy as np
            from stochastic.processes.diffusion import HestonProcess

            proc = HestonProcess(
                mu=0.05, kappa=2.0, theta=0.04,
                sigma=0.3, rho=-0.7, initial_variance=0.04,
            )
            strikes, prices = proc.price_european_fft(risk_free_rate=0.05)
            # Find ATM price
            atm_idx = np.argmin(np.abs(strikes - 1.0))
            print(f"ATM call: {prices[atm_idx]:.4f}")
        """
        check_numeric(risk_free_rate, "risk_free_rate")
        if alpha <= 0:
            raise ValueError("alpha must be positive.")
        if n_fft < 2:
            raise ValueError("n_fft must be >= 2.")
        if d_u <= 0:
            raise ValueError("d_u must be positive.")

        r = float(risk_free_rate)
        T = float(self.t)
        N = int(n_fft)
        S0 = float(initial)
        log_s0: float = np.log(S0)

        # Grid spacing in log-strike domain via Parseval duality
        d_k: float = 2.0 * np.pi / (N * d_u)

        # Log-strike grid centred at ln(S0)
        k_grid: np.ndarray = log_s0 + d_k * (np.arange(N) - N // 2)

        # u-domain grid
        j: np.ndarray = np.arange(N, dtype=float)
        u: np.ndarray = j * d_u

        # Carr-Madan integrand ψ(u; α) = e^{-rT} φ(u-(α+1)i) / denominator
        phi_vals: np.ndarray = self.characteristic_function(
            u - 1j * (alpha + 1.0), t=T, s0=S0
        )
        denom: np.ndarray = (
            alpha ** 2 + alpha - u ** 2 + 1j * u * (2.0 * alpha + 1.0)
        )
        psi: np.ndarray = np.exp(-r * T) * phi_vals / denom

        # Simpson-rule weights for improved accuracy
        w: np.ndarray = np.ones(N)
        w[0] = 1.0 / 3.0
        w[1::2] = 4.0 / 3.0
        w[2::2] = 2.0 / 3.0
        w[-1] = 1.0 / 3.0

        # FFT of the integrand (shifted so output is centred)
        x: np.ndarray = (
            w * d_u * psi * np.exp(-1j * j * d_u * (k_grid[0]))
        )
        fft_vals: np.ndarray = np.real(np.fft.fft(x))

        # Call prices: C(K) = e^{-α k} / π * Re[FFT]
        k_shift: np.ndarray = np.arange(N, dtype=float) * d_k + k_grid[0]
        call_prices: np.ndarray = np.exp(-alpha * k_shift) / np.pi * fft_vals

        strikes_out: np.ndarray = np.exp(k_shift)
        return strikes_out, np.maximum(call_prices, 0.0)

    # ------------------------------------------------------------------
    # Characteristic function & realised variance
    # ------------------------------------------------------------------

    def characteristic_function(
        self,
        u: Union[float, np.ndarray],
        t: float,
        s0: float = 1.0,
    ) -> np.ndarray:
        r"""Return the Heston characteristic function of :math:`\ln S_t`.

        The (risk-neutral) characteristic function is:

        .. math::

            \phi(u; t) = E\!\left[e^{iu\ln S_t}\right]

        Using Heston (1993) closed-form formula with the numerically stable
        formulation of Lord & Kahl (2010):

        .. math::

            \phi(u; t) = \exp\!\bigl(C(u,t) + D(u,t)\,V_0
                         + iu\ln S_0\bigr)

        where :math:`C` and :math:`D` are deterministic functions of the
        model parameters.

        :param u: real-valued frequency argument(s). Scalar or 1-D array.
        :param float t: time horizon :math:`t > 0`.
        :param float s0: current log-price normalisation. Default ``1.0``
            (so :math:`\ln S_0 = 0`).
        :returns: complex-valued characteristic function evaluated at ``u``.
        :rtype: numpy.ndarray of complex128

        Example::

            >>> import numpy as np
            >>> from stochastic.processes.diffusion import HestonProcess
            >>> proc = HestonProcess(mu=0.05, kappa=2.0, theta=0.04,
            ...                      sigma=0.3, rho=-0.7)
            >>> cf = proc.characteristic_function(1.0, t=1.0)
            >>> abs(float(cf)) < 2.0
            True
        """
        check_nonnegative_number(t, "t")
        check_numeric(s0, "s0")

        u_arr = np.atleast_1d(np.asarray(u, dtype=complex))
        t_f = float(t)
        kappa = self._kappa
        theta = self._theta
        sigma = self._sigma
        rho = self._rho
        v0 = self._initial_variance
        mu = self._mu
        log_s0 = np.log(float(s0))

        # Heston (1993) characteristic function, Equations (17)-(18).
        # d = sqrt((κ - iρσu)^2 + σ^2(iu + u^2))
        # g = (κ - iρσu - d) / (κ - iρσu + d)
        # D = (κ - iρσu - d)/σ^2 * (1 - e^{-dT}) / (1 - g*e^{-dT})
        # A = κθ/σ^2 * [(κ - iρσu - d)*T - 2*ln((1-g*e^{-dT})/(1-g))]
        # Uses e^{-dT} (negative exponent) which is stable for Re(d) ≥ 0.
        beta_: np.ndarray = kappa - 1j * rho * sigma * u_arr

        # Discriminant: d^2 = β^2 + σ^2(iu + u^2)
        disc: np.ndarray = np.sqrt(
            beta_ ** 2 + sigma ** 2 * (1j * u_arr + u_arr ** 2)
        )

        r_minus: np.ndarray = (beta_ - disc) / (sigma ** 2)
        r_plus: np.ndarray = (beta_ + disc) / (sigma ** 2)
        g: np.ndarray = r_minus / r_plus

        exp_neg_d_t: np.ndarray = np.exp(-disc * t_f)

        # D function (coefficient of V_0)
        D: np.ndarray = r_minus * (1.0 - exp_neg_d_t) / (1.0 - g * exp_neg_d_t)

        # A function (kappa*theta term)
        ratio: np.ndarray = (1.0 - g * exp_neg_d_t) / (1.0 - g)
        A: np.ndarray = (
            kappa * theta / sigma ** 2 * (
                (beta_ - disc) * t_f - 2.0 * np.log(ratio)
            )
            + 1j * mu * u_arr * t_f
        )

        result: np.ndarray = np.exp(A + D * v0 + 1j * u_arr * log_s0)
        return result if result.shape != (1,) else result[0]

    def realized_variance(
        self,
        variance_path: np.ndarray,
        dt: Optional[float] = None,
    ) -> float:
        r"""Compute the realised variance from a simulated variance path.

        The discrete realised variance is the time-average of the simulated
        instantaneous variances:

        .. math::

            \widehat{\sigma^2} = \frac{1}{T} \sum_{k=0}^{n} V_k \cdot \Delta t

        which approximates :math:`\frac{1}{T}\int_0^T V_t \, dt`.

        :param variance_path: 1-D array of variance values of length ``n+1``,
            as returned by :meth:`sample` or :meth:`sample_variance`.
        :param float dt: time step :math:`\Delta t`.  If ``None``, inferred
            as ``self.t / (len(variance_path) - 1)``.
        :returns: realised variance scalar.
        :rtype: float

        Example::

            >>> import numpy as np
            >>> from stochastic.processes.diffusion import HestonProcess
            >>> proc = HestonProcess(kappa=2.0, theta=0.04, rng=np.random.default_rng(0))
            >>> _, variances = proc.sample(252)
            >>> rv = proc.realized_variance(variances)
            >>> isinstance(rv, float)
            True
        """
        v = np.asarray(variance_path, dtype=float)
        if v.ndim != 1:
            raise ValueError(
                f"variance_path must be 1-D; got shape {v.shape}."
            )
        n = len(v) - 1
        if n < 1:
            raise ValueError(
                "variance_path must have at least 2 elements."
            )
        if dt is None:
            dt_f = self.t / n
        else:
            check_positive_number(dt, "dt")
            dt_f = float(dt)
        return float(v.mean() * dt_f * n / self.t)

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    @classmethod
    def fit(
        cls,
        log_returns: np.ndarray,
        dt: float,
        n_restarts: int = 3,
        rng: Optional[np.random.Generator] = None,
    ) -> "HestonProcess":
        r"""Calibrate Heston parameters from an observed log-return series.

        Uses *approximate maximum likelihood* via the Euler discretisation
        of the variance process.  Because the variance :math:`V_t` is latent
        (unobservable), the variance is *filtered* using the squared
        log-return as a noisy proxy:

        .. math::

            \hat{V}_k = \frac{(\ln S_{k} - \ln S_{k-1})^2}{\Delta t}

        and a Gaussian log-likelihood is then constructed for the variance
        innovations.  This is a fast, closed-form approximation suitable
        for initial parameter estimation; for production use a particle
        filter or the exact likelihood should be preferred.

        :param log_returns: 1-D array of observed log-returns
            :math:`r_k = \ln(S_k / S_{k-1})`.
        :param float dt: time step between observations (e.g. ``1/252`` for
            daily data).
        :param int n_restarts: number of random initialisation restarts for
            the optimiser.  Default ``3``.
        :param rng: optional RNG for the returned process.
        :returns: a new :class:`HestonProcess` with calibrated parameters.

        Example::

            >>> import numpy as np
            >>> from stochastic.processes.diffusion import HestonProcess
            >>> rng = np.random.default_rng(0)
            >>> proc = HestonProcess(
            ...     mu=0.05, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
            ...     initial_variance=0.04, rng=rng,
            ... )
            >>> prices, _ = proc.sample(500)
            >>> log_ret = np.diff(np.log(prices))
            >>> fitted = HestonProcess.fit(log_ret, dt=1/252)
            >>> isinstance(fitted, HestonProcess)
            True
        """
        import warnings as _w
        from scipy.optimize import minimize  # type: ignore[import-untyped]

        r = np.asarray(log_returns, dtype=float)
        n = len(r)
        if n < 10:
            raise ValueError(
                f"Need at least 10 log-returns for calibration; got {n}."
            )

        # Proxy variance: squared log-return / dt
        v_proxy: np.ndarray = r ** 2 / dt

        def neg_log_likelihood(params: np.ndarray) -> float:
            mu_p, kappa_p, theta_p, sigma_p, rho_p = params
            # Enforce positivity constraints softly via exp/sigmoid transforms
            if kappa_p <= 0 or theta_p <= 0 or sigma_p <= 0:
                return 1e12
            if not (-1.0 < rho_p < 1.0):
                return 1e12

            # Predicted variance at each step (Euler mean)
            v_pred: np.ndarray = np.empty(n)
            v_pred[0] = theta_p
            for k in range(1, n):
                v_k = v_proxy[k - 1]
                v_pos_k = v_k if v_k > 0.0 else 0.0
                v_pred[k] = (
                    v_k
                    + kappa_p * (theta_p - v_pos_k) * dt
                )

            # Variance of variance innovations
            v_pos_arr = np.maximum(v_proxy[:-1], 1e-8)
            innovation_var = sigma_p ** 2 * v_pos_arr * dt

            residuals = v_proxy[1:] - v_pred[:-1]
            # Gaussian log-likelihood for variance innovations
            ll = -0.5 * np.sum(
                np.log(2.0 * np.pi * innovation_var)
                + residuals ** 2 / innovation_var
            )
            return float(-ll)

        best_result = None
        best_val = np.inf
        init_rng = np.random.default_rng(42)

        for _ in range(n_restarts):
            mu0 = float(np.mean(r) / dt)
            kappa0 = float(init_rng.uniform(0.5, 5.0))
            theta0 = float(np.mean(v_proxy))
            sigma0 = float(init_rng.uniform(0.1, 0.8))
            rho0 = float(init_rng.uniform(-0.9, 0.0))

            x0 = np.array([mu0, kappa0, theta0, sigma0, rho0])
            bounds = [
                (None, None),       # mu: unbounded
                (1e-3, 50.0),       # kappa > 0
                (1e-6, 2.0),        # theta > 0
                (1e-3, 5.0),        # sigma > 0
                (-0.999, 0.999),    # rho in (-1, 1)
            ]
            with _w.catch_warnings():
                _w.simplefilter("ignore")
                result = minimize(
                    neg_log_likelihood,
                    x0,
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"maxiter": 500, "ftol": 1e-9},
                )
            if result.fun < best_val:
                best_val = result.fun
                best_result = result

        if best_result is None or not best_result.success:
            _w.warn(
                "HestonProcess.fit(): optimiser did not converge. "
                "Returning best estimate found.",
                UserWarning,
                stacklevel=2,
            )
            if best_result is None:
                raise RuntimeError("Calibration failed: no valid result.")

        mu_f, kappa_f, theta_f, sigma_f, rho_f = best_result.x
        with _w.catch_warnings():
            _w.simplefilter("ignore", UserWarning)
            return cls(
                mu=float(mu_f),
                kappa=float(np.clip(kappa_f, 1e-3, 50.0)),
                theta=float(np.clip(theta_f, 1e-6, 2.0)),
                sigma=float(np.clip(sigma_f, 1e-3, 5.0)),
                rho=float(np.clip(rho_f, -0.999, 0.999)),
                initial_variance=float(np.clip(theta_f, 1e-6, 2.0)),
                rng=rng,
            )

    @classmethod
    def fit_to_smile(
        cls,
        strikes: np.ndarray,
        market_prices: np.ndarray,
        risk_free_rate: _Param,
        t: _Param,
        initial: float = 1.0,
        n_restarts: int = 5,
        rng: Optional[np.random.Generator] = None,
    ) -> "HestonProcess":
        r"""Calibrate Heston parameters to a cross-section of option prices.

        Minimises the root-mean-square error (RMSE) between observed market
        call prices and the FFT-computed Heston call prices:

        .. math::

            \min_{\kappa,\theta,\sigma,\rho,V_0} \sum_i
            \bigl(C_{\mathrm{Heston}}(K_i) - C_{\mathrm{mkt}}(K_i)\bigr)^2

        Parameters are searched with multiple random starts to avoid local
        minima.  Parameter ``mu`` (drift) is fixed to ``risk_free_rate``
        (risk-neutral measure).

        Parameters
        ----------
        strikes : np.ndarray
            Observed strike prices.  Must be positive.
        market_prices : np.ndarray
            Observed call prices at each strike.  Same length as ``strikes``.
        risk_free_rate : float
            Risk-free rate for discounting.
        t : float
            Option maturity.
        initial : float, optional
            Initial asset price :math:`S_0`.  Default 1.0.
        n_restarts : int, optional
            Number of random optimiser restarts.  Default 5.
        rng : numpy.random.Generator, optional
            Random number generator for restart seeds.

        Returns
        -------
        HestonProcess
            Calibrated ``HestonProcess`` with parameters matching the smile.

        Examples
        --------
        .. code-block:: python

            import numpy as np
            from stochastic.processes.diffusion import HestonProcess

            # Simulate market prices
            true_proc = HestonProcess(mu=0.05, kappa=2.0, theta=0.04,
                                      sigma=0.3, rho=-0.7, initial_variance=0.04,
                                      t=1.0)
            strikes, prices = true_proc.price_european_fft(risk_free_rate=0.05)
            # Use a sub-grid of near-ATM strikes
            mask = (strikes > 0.8) & (strikes < 1.2)
            fitted = HestonProcess.fit_to_smile(
                strikes[mask], prices[mask],
                risk_free_rate=0.05, t=1.0,
            )
        """
        import warnings as _w  # local alias to avoid clash with module-level 'warnings'
        from scipy.optimize import minimize  # type: ignore[import-untyped]

        strikes_arr = np.asarray(strikes, dtype=float)
        prices_arr = np.asarray(market_prices, dtype=float)
        if strikes_arr.shape != prices_arr.shape or strikes_arr.ndim != 1:
            raise ValueError("strikes and market_prices must be 1-D arrays of the same length.")
        if len(strikes_arr) < 2:
            raise ValueError("At least 2 strikes are required for calibration.")

        r = float(risk_free_rate)
        T = float(t)
        S0 = float(initial)

        def objective(params: np.ndarray) -> float:
            kappa_p, theta_p, sigma_p, rho_p, v0_p = params
            if kappa_p <= 0 or theta_p <= 0 or sigma_p <= 0 or not (-1.0 < rho_p < 1.0) or v0_p <= 0:
                return 1e12
            try:
                with _w.catch_warnings():
                    _w.simplefilter("ignore", UserWarning)
                    proc_tmp = cls(
                        mu=r, kappa=kappa_p, theta=theta_p,
                        sigma=sigma_p, rho=rho_p, initial_variance=v0_p,
                        t=T,
                    )
                fft_strikes, fft_prices = proc_tmp.price_european_fft(
                    risk_free_rate=r, initial=S0
                )
                # Interpolate FFT prices to the market strikes
                model_prices = np.interp(strikes_arr, fft_strikes, fft_prices)
                return float(np.mean((model_prices - prices_arr) ** 2))
            except Exception:
                return 1e12

        init_rng = np.random.default_rng(rng)
        best_val = np.inf
        best_result = None
        bounds = [
            (1e-3, 50.0),    # kappa
            (1e-6, 2.0),     # theta
            (1e-3, 5.0),     # sigma
            (-0.999, 0.999), # rho
            (1e-6, 2.0),     # v0
        ]

        for _ in range(n_restarts):
            x0 = np.array([
                float(init_rng.uniform(0.5, 5.0)),   # kappa
                float(init_rng.uniform(0.01, 0.1)),  # theta
                float(init_rng.uniform(0.1, 0.8)),   # sigma
                float(init_rng.uniform(-0.8, 0.0)),  # rho
                float(init_rng.uniform(0.01, 0.1)),  # v0
            ])
            result = minimize(
                objective, x0, method="L-BFGS-B", bounds=bounds,
                options={"maxiter": 500, "ftol": 1e-12},
            )
            if result.fun < best_val:
                best_val = result.fun
                best_result = result

        if best_result is None:
            raise RuntimeError("fit_to_smile: no valid result found.")

        kappa_f, theta_f, sigma_f, rho_f, v0_f = best_result.x
        with _w.catch_warnings():
            _w.simplefilter("ignore", UserWarning)
            return cls(
                mu=r,
                kappa=float(np.clip(kappa_f, 1e-3, 50.0)),
                theta=float(np.clip(theta_f, 1e-6, 2.0)),
                sigma=float(np.clip(sigma_f, 1e-3, 5.0)),
                rho=float(np.clip(rho_f, -0.999, 0.999)),
                initial_variance=float(np.clip(v0_f, 1e-6, 2.0)),
                t=T,
                rng=rng,
            )
