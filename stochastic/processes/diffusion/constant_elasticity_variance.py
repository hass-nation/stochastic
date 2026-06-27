"""Constant elasticity of variance (CEV) process."""
from __future__ import annotations

from typing import Optional

import numpy as np

from stochastic.processes.diffusion.diffusion import DiffusionProcess
from stochastic.utils import ensure_single_arg_constant_function
from stochastic.utils import single_arg_constant_function
from stochastic.utils.validation import check_numeric


class ConstantElasticityVarianceProcess(DiffusionProcess):
    r"""Constant elasticity of variance process.

    .. image:: _static/constant_elasticity_variance_process.png
        :scale: 50%

    The process :math:`X_t` satisfies the stochastic differential equation
    with Wiener process :math:`W_t`:

    .. math::

        dX_t = \mu X_t \, dt + \sigma X_t^\gamma \, dW_t

    Realisations are generated using the Euler–Maruyama method.

    .. note::

        Since the family of diffusion processes have parameters which
        generalise to functions of ``t``, parameter attributes are returned
        as callables, even when initialised as constants.  For example, a
        ``speed`` parameter of ``1`` returns a function that always returns
        ``1``.

    :param float drift: the drift coefficient :math:`\mu`.
    :param float vol: the volatility coefficient :math:`\sigma`.
    :param float volexp: the volatility-price exponent :math:`\gamma`.
    :param float t: the right-hand endpoint of the time interval
        :math:`[0, t]`.
    :param numpy.random.Generator rng: a custom random-number generator.
    """

    def __init__(
        self,
        drift: float = 1,
        vol: float = 1,
        volexp: float = 1,
        t: float = 1,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__(
            speed=single_arg_constant_function(-drift),
            mean=single_arg_constant_function(1),
            vol=single_arg_constant_function(vol),
            volexp=single_arg_constant_function(volexp),
            t=t,
            rng=rng,
        )
        self.drift = drift

    def __str__(self) -> str:
        return (
            "Constant elasticity of variance process with drift={m}, "
            "vol={v}, volexp={e} on [0, {t}]"
        ).format(
            m=str(self.drift),
            v=str(self.vol),
            e=str(self.volexp),
            t=str(self.t),
        )

    def __repr__(self) -> str:
        return (
            "ConstantElasticityVarianceProcess("
            "drift={d}, vol={v}, volexp={e}, t={t})"
        ).format(
            v=str(self.vol),
            d=str(self.drift),
            e=str(self.volexp),
            t=str(self.t),
        )

    @property
    def drift(self) -> float:
        r"""Drift coefficient :math:`\mu`."""
        return self._drift

    @drift.setter
    def drift(self, value: float) -> None:
        check_numeric(value, "Drift coefficient.")
        self._drift = ensure_single_arg_constant_function(value)
        self.speed = ensure_single_arg_constant_function(-value)
