"""Cox-Ingersoll-Ross process."""
from __future__ import annotations

from typing import Optional

import numpy as np

from stochastic.processes.diffusion.diffusion import DiffusionProcess
from stochastic.utils import single_arg_constant_function


class CoxIngersollRossProcess(DiffusionProcess):
    r"""Cox-Ingersoll-Ross process.

    A model for instantaneous interest rate.

    .. image:: _static/cox_ingersoll_ross_process.png
        :scale: 50%

    The process :math:`X_t` satisfies the stochastic differential equation
    with Wiener process :math:`W_t`:

    .. math::

        dX_t = \theta(\mu - X_t) \, dt + \sigma \sqrt{X_t} \, dW_t

    Realisations are generated using the Euler–Maruyama method.

    .. note::

        The *Feller condition* :math:`2\theta\mu > \sigma^2` ensures that
        :math:`X_t > 0` almost surely.

    :param float speed: the speed of mean reversion :math:`\theta > 0`.
    :param float mean: the long-run mean :math:`\mu > 0`.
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
            speed=single_arg_constant_function(speed),
            mean=single_arg_constant_function(mean),
            vol=single_arg_constant_function(vol),
            volexp=single_arg_constant_function(0.5),
            t=t,
            rng=rng,
        )

    def __str__(self) -> str:
        return (
            "Cox-Ingersoll-Ross process with speed={s}, mean={m}, "
            "vol={v} on [0, {t}]"
        ).format(
            s=str(self.speed),
            m=str(self.mean),
            v=str(self.vol),
            t=str(self.t),
        )

    def __repr__(self) -> str:
        return (
            "CoxIngersollRossProcess(speed={s}, mean={m}, vol={v}, t={t})"
        ).format(
            s=str(self.speed),
            m=str(self.mean),
            v=str(self.vol),
            t=str(self.t),
        )
