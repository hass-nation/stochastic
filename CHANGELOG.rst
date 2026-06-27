Release Changelog
-----------------

0.8.0 (unreleased)
~~~~~~~~~~~~~~~~~~~

* Add ``HestonProcess``: Heston (1993) stochastic volatility model — a
  bivariate diffusion for joint simulation of asset price and variance.
  Implements the log-Euler scheme for the price and Euler–Maruyama with
  full truncation (Lord *et al.*, 2010) for the variance.
* Add ``HestonProcess.sample_paths(n, paths, initial, antithetic)`` for
  vectorised Monte Carlo simulation (~31× faster than serial calls).
  Antithetic variates (``antithetic=True``) reduce Monte Carlo variance
  at no additional simulation cost.
* Add ``HestonProcess.sample_at(times, initial)`` for simulation on
  arbitrary non-uniform time grids, consistent with the library-wide API.
* Add ``HestonProcess.sample_paths_at(times, paths, initial)`` — the
  vectorised counterpart of ``sample_at``.
* Add ``scheme`` parameter to ``HestonProcess`` supporting four variance
  discretisation schemes: ``'full-truncation'`` (default), ``'reflection'``,
  ``'partial-truncation'`` (all from Lord *et al.*, 2010), and
  ``'quadratic-exponential'`` (Andersen, 2008) which samples the exact
  conditional distribution of :math:`V_{t+\Delta t}|V_t`.
* Add analytical moment methods: ``expected_variance(t)``,
  ``variance_of_variance(t)``, and ``expected_log_return(t)``.
* Add ``HestonProcess.price_european(strike, risk_free_rate, ...)`` —
  convenience Monte Carlo European option pricer with put-call parity.
* Add ``HestonProcess.price_european_fft(risk_free_rate, ...)`` —
  Carr–Madan (1999) FFT option pricer: prices a full strike grid of N=4096
  options simultaneously in ~0.5 ms, using the analytic characteristic
  function; accuracy matches Gil–Pelaez quadrature to 4 decimal places.
* Add ``HestonProcess.variance_swap_rate(t)`` — closed-form fair strike
  of a variance swap: :math:`K_{\mathrm{var}}=\theta+(V_0-\theta)(1-e^{-\kappa T})/(\kappa T)`.
* Add ``HestonProcess.implied_vol_smile(risk_free_rate, ...)`` — Black-Scholes
  implied volatility surface extracted from the FFT option prices via
  Brent's method inversion; returns (strikes, implied_vols) arrays.
* Add ``HestonProcess.fit(log_returns, dt)`` — MLE calibration from
  observed log-return series.
* Add ``HestonProcess.fit_to_smile(strikes, market_prices, risk_free_rate, t)`` —
  calibrate Heston parameters to a cross-section of observed call prices via
  L-BFGS-B minimisation of the in-sample RMSE; uses the FFT pricer internally
  so calibration is numerically cheap (~0.5 ms per function evaluation).
* Add Python type annotations to all files in
  ``stochastic.processes.diffusion``.
* Add ``HestonProcess`` to ``stochastic.processes.diffusion.__all__``.

0.7.0 (2022-07-11)
~~~~~~~~~~~~~~~~~~

* Don't install meta assets to ``site-packages`` folder
* Pass GBM ``rng`` to underlying BrownianMotion
* Update dependencies, and support Python 3.8+

0.6.0 (2020-11-02)
~~~~~~~~~~~~~~~~~~

* Removes zero args for dropping first sample vector value (breaking)
* Changes to diffusion process classes to align with common definitions (breaking)
* Refactor into processes and utils subpackages (breaking)
* Move base class checks into utils.validation and create abstract base classes for processes
* Provide RNG control and seeding functionality per instance and globally
* Add Dirichlet process
* Add generalized Diffusion process

0.5.0 (2020-09-22)
~~~~~~~~~~~~~~~~~~

* Fixed a bug with missing drift when sampling Brownian motion at specific times (thanks to `MichaelHogervorst <https://github.com/MichaelHogervorst>`_)
* Fixed implementation of fractional Brownian motion (thanks to `Antony Lee <https://github.com/anntzer>`_)
* Fixed a bug with Bernoulli process success probability

0.4.0 (2018-08-19)
~~~~~~~~~~~~~~~~~~

* Added a MixedPoissonProcess (thanks to `Gabinou <https://github.com/Gabinou>`_)

0.3.0 (2018-07-22)
~~~~~~~~~~~~~~~~~~

* Introduced breaking changes that move the t argument of all processes to the end of the __init__ signature
* Added support for inverse Gaussian process

0.2.0 (2018-07-11)
~~~~~~~~~~~~~~~~~~

* Added support for colored noise processes (generalized power law, violet, blue, white, pink, red/Brownian)
* Added support for multifractional brownian motion
* Added more citations and bibliographical source page to docs

0.1.0 (2018-01-04)
~~~~~~~~~~~~~~~~~~

* First release.
* Support for multiple continuous-time, discrete-time, diffusion, and noise
  processes.
