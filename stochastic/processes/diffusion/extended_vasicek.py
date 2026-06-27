"""Extended Vasicek process."""
from __future__ import annotations

from typing import Callable, Optional, Union

import numpy as np

from stochastic.processes.diffusion.diffusion import DiffusionProcess

_Param = Union[float, int, Callable[[float], float]]


class ExtendedVasicekProcess(DiffusionProcess):
    r"""Extended Vasicek process.

    A model for future interest rates.

    .. image:: _static/extended_vasicek_process.png
        :scale: 50%

    The process :math:`X_t` satisfies the stochastic differential equation
    with Wiener process :math:`W_t`:

    .. math::

        dX_t = \theta_t (\mu_t - X_t) \, dt + \sigma_t \, dW_t

    Realisations are generated using the Euler–Maruyama method.

    .. note::

        Since the family of diffusion processes have parameters which
        generalise to functions of ``t``, parameter attributes are returned
        as callables, even when initialised as constants.  For example, a
        ``speed`` parameter of ``1`` returns a function that always returns
        ``1``.

    :param speed: the speed of reversion :math:`\theta_t`; a numeric constant
        or a single-argument callable.
    :param mean: the long-run mean :math:`\mu_t`; a numeric constant or a
        single-argument callable.
    :param vol: the volatility coefficient :math:`\sigma_t`; a numeric
        constant or a single-argument callable.
    :param float t: the right-hand endpoint of the time interval
        :math:`[0, t]`.
    :param numpy.random.Generator rng: a custom random-number generator.
    """

    def __init__(
        self,
        speed: _Param = 1,
        mean: _Param = 0,
        vol: _Param = 1,
        t: float = 1,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__(speed=speed, mean=mean, vol=vol, volexp=0, t=t, rng=rng)

    def __str__(self) -> str:
        return (
            "Extended Vasicek process with speed={s}, mean={m}, vol={v} "
            "on [0, {t}]"
        ).format(
            s=str(self.speed),
            m=str(self.mean),
            v=str(self.vol),
            t=str(self.t),
        )

    def __repr__(self) -> str:
        return (
            "ExtendedVasicekProcess(speed={s}, mean={m}, vol={v}, t={t})"
        ).format(
            s=str(self.speed),
            m=str(self.mean),
            v=str(self.vol),
            t=str(self.t),
        )
