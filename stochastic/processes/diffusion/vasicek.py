"""Vasicek process."""
from __future__ import annotations

from typing import Optional

import numpy as np

from stochastic.processes.diffusion.extended_vasicek import ExtendedVasicekProcess
from stochastic.utils import single_arg_constant_function


class VasicekProcess(ExtendedVasicekProcess):
    r"""Vasicek process.

    A model for instantaneous interest rate.

    .. image:: _static/vasicek_process.png
        :scale: 50%

    The process :math:`X_t` satisfies the stochastic differential equation
    with Wiener process :math:`W_t`:

    .. math::

        dX_t = \theta(\mu - X_t) \, dt + \sigma \, dW_t

    Realisations are generated using the Euler–Maruyama method.

    :param float speed: the constant speed of reversion :math:`\theta`.
    :param float mean: the long-run mean :math:`\mu`.
    :param float vol: the volatility coefficient :math:`\sigma`.
    :param float t: the right-hand endpoint of the time interval
        :math:`[0, t]`.
    :param numpy.random.Generator rng: a custom random-number generator.
    """

    def __init__(
        self,
        speed: float = 1,
        mean: float = 1,
        vol: float = 1,
        t: float = 1,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__(
            speed=single_arg_constant_function(speed),
            mean=single_arg_constant_function(mean),
            vol=single_arg_constant_function(vol),
            t=t,
            rng=rng,
        )

    def __str__(self) -> str:
        return (
            "Vasicek process with speed={s}, mean={m}, vol={v} on [0, {t}]"
        ).format(
            s=str(self.speed),
            m=str(self.mean),
            v=str(self.vol),
            t=str(self.t),
        )

    def __repr__(self) -> str:
        return (
            "VasicekProcess(speed={s}, mean={m}, vol={v}, t={t})"
        ).format(
            s=str(self.speed),
            m=str(self.mean),
            v=str(self.vol),
            t=str(self.t),
        )
