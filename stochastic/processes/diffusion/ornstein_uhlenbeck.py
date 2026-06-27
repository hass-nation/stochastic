"""Ornstein-Uhlenbeck process."""
from __future__ import annotations

from typing import Optional

import numpy as np

from stochastic.processes.diffusion.vasicek import VasicekProcess
from stochastic.utils import single_arg_constant_function


class OrnsteinUhlenbeckProcess(VasicekProcess):
    r"""Ornstein-Uhlenbeck process.

    A mean-reverting process commonly used to model interest rates and
    asset-price deviations from a fundamental level.

    .. image:: _static/ornstein_uhlenbeck_process.png
        :scale: 50%

    The process :math:`X_t` satisfies the stochastic differential equation
    with Wiener process :math:`W_t`:

    .. math::

        dX_t = \theta(\mu - X_t) \, dt + \sigma \, dW_t

    Realisations are generated using the Euler–Maruyama method.

    :param float speed: the speed of mean reversion :math:`\theta > 0`.
    :param float mean: the long-run mean :math:`\mu`.
    :param float vol: the volatility coefficient :math:`\sigma > 0`.
    :param float t: the right-hand endpoint of the time interval
        :math:`[0, t]`.
    :param numpy.random.Generator rng: a custom random-number generator.
    """

    def __init__(
        self,
        speed: float = 1,
        mean: float = 0,
        vol: float = 1,
        t: float = 1,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__(
            speed=speed,
            mean=mean,
            vol=vol,
            t=t,
            rng=rng,
        )

    def __str__(self) -> str:
        return (
            "Ornstein-Uhlenbeck process with speed={s}, mean={m}, "
            "vol={v} on [0, {t}]"
        ).format(
            s=str(self.speed),
            m=str(self.mean),
            v=str(self.vol),
            t=str(self.t),
        )

    def __repr__(self) -> str:
        return (
            "OrnsteinUhlenbeckProcess(speed={s}, mean={m}, vol={v}, t={t})"
        ).format(
            s=str(self.speed),
            m=str(self.mean),
            v=str(self.vol),
            t=str(self.t),
        )
