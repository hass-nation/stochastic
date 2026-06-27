"""Generalized diffusion process."""
from __future__ import annotations

from typing import Callable, Optional, Union

import numpy as np

from stochastic.processes.noise import GaussianNoise
from stochastic.utils import ensure_single_arg_constant_function
from stochastic.utils.validation import check_numeric
from stochastic.utils.validation import check_numeric_or_single_arg_callable
from stochastic.utils.validation import check_positive_integer

# A parameter can be a numeric constant or a single-argument callable t -> value.
_Param = Union[float, int, Callable[[float], float]]


class DiffusionProcess(GaussianNoise):
    r"""Generalized diffusion process.

    A base class for more specific diffusion processes.

    The process :math:`X_t` satisfies the stochastic differential equation
    with Wiener process :math:`W_t`:

    .. math::

        dX_t = \theta_t (\mu_t - X_t) \, dt
               + \sigma_t \, X_t^{\gamma_t} \, dW_t

    Realisations are generated using the Euler–Maruyama method.

    .. note::

        Since the family of diffusion processes have parameters which
        generalise to functions of ``t``, parameter attributes are returned
        as callables, even when initialised as constants.  For example, a
        ``speed`` parameter of ``1`` accessed via the instance attribute
        returns a function that accepts a single argument and always returns
        ``1``.

    :param speed: the speed of reversion :math:`\theta_t`; a numeric constant
        or a single-argument callable.
    :param mean: the long-run mean :math:`\mu_t`; a numeric constant or a
        single-argument callable.
    :param vol: the volatility coefficient :math:`\sigma_t`; a numeric
        constant or a single-argument callable.
    :param volexp: the volatility-price exponent :math:`\gamma_t`; a numeric
        constant or a single-argument callable.  Default ``0``.
    :param float t: the right-hand endpoint of the time interval
        :math:`[0, t]`.
    :param numpy.random.Generator rng: a custom random-number generator.
    """

    def __init__(
        self,
        speed: _Param = 1,
        mean: _Param = 0,
        vol: _Param = 1,
        volexp: _Param = 0,
        t: float = 1,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__(t=t, rng=rng)
        self.speed = speed
        self.mean = mean
        self.vol = vol
        self.volexp = volexp

    def __str__(self) -> str:
        return (
            "Diffusion process with speed={s}, mean={m}, vol={v}, "
            "volexp={e} on [0, {t}]"
        ).format(
            s=str(self.speed),
            m=str(self.mean),
            v=str(self.vol),
            e=str(self.volexp),
            t=str(self.t),
        )

    def __repr__(self) -> str:
        return (
            "Diffusion(speed={s}, mean={m}, vol={v}, volexp={e} t={t})"
        ).format(
            s=str(self.speed),
            m=str(self.mean),
            v=str(self.vol),
            e=str(self.volexp),
            t=str(self.t),
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def speed(self) -> Callable[[float], float]:
        r"""Speed of reversion :math:`\theta_t` (callable)."""
        return self._speed

    @speed.setter
    def speed(self, value: _Param) -> None:
        check_numeric_or_single_arg_callable(value, "speed")
        self._speed: Callable[[float], float] = ensure_single_arg_constant_function(
            value
        )

    @property
    def mean(self) -> Callable[[float], float]:
        r"""Long-run mean :math:`\mu_t` (callable)."""
        return self._mean

    @mean.setter
    def mean(self, value: _Param) -> None:
        check_numeric_or_single_arg_callable(value, "mean")
        self._mean: Callable[[float], float] = ensure_single_arg_constant_function(
            value
        )

    @property
    def vol(self) -> Callable[[float], float]:
        r"""Volatility coefficient :math:`\sigma_t` (callable)."""
        return self._vol

    @vol.setter
    def vol(self, value: _Param) -> None:
        check_numeric_or_single_arg_callable(value, "vol")
        self._vol: Callable[[float], float] = ensure_single_arg_constant_function(
            value
        )

    @property
    def volexp(self) -> Callable[[float], float]:
        r"""Volatility-price exponent :math:`\gamma_t` (callable)."""
        return self._volexp

    @volexp.setter
    def volexp(self, value: _Param) -> None:
        check_numeric_or_single_arg_callable(value, "volexp")
        self._volexp: Callable[[float], float] = ensure_single_arg_constant_function(
            value
        )

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def _sample(self, n: int, initial: float = 1.0) -> np.ndarray:
        """Generate a realisation using the Euler–Maruyama method."""
        check_positive_integer(n)
        check_numeric(initial, "Initial")

        delta_t: float = 1.0 * self.t / n
        gns: np.ndarray = self._sample_gaussian_noise(n)
        s = [initial]
        t: float = 0.0

        for k in range(n):
            t += delta_t
            initial = initial + (
                self._speed(t) * (self._mean(t) - initial) * delta_t
                + self._vol(t) * initial ** self._volexp(initial) * gns[k]
            )
            s.append(initial)

        return np.array(s)

    def sample(self, n: int, initial: float = 1.0) -> np.ndarray:
        """Generate a realisation of the diffusion process.

        :param int n: the number of increments to generate.
        :param float initial: the initial value of the process.
        :returns: NumPy array of length ``n + 1``.
        :rtype: numpy.ndarray
        """
        return self._sample(n, initial)
