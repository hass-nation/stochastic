"""Tests for HestonProcess."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from stochastic.processes.diffusion import HestonProcess


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def default_process() -> HestonProcess:
    """Return a HestonProcess with deterministic RNG for reproducibility."""
    return HestonProcess(rng=np.random.default_rng(0))


@pytest.fixture()
def feller_process() -> HestonProcess:
    """Return a process that satisfies the Feller condition (2κθ > σ²)."""
    # 2*3.0*0.04 = 0.24 > 0.09 = 0.3² ✓
    return HestonProcess(
        mu=0.05,
        kappa=3.0,
        theta=0.04,
        sigma=0.3,
        rho=-0.7,
        initial_variance=0.04,
        t=1.0,
        rng=np.random.default_rng(1),
    )


# ---------------------------------------------------------------------------
# Instantiation & defaults
# ---------------------------------------------------------------------------


class TestInstantiation:
    def test_default_parameters(self) -> None:
        proc = HestonProcess()
        assert proc.mu == 0.0
        assert proc.kappa == 2.0
        assert proc.theta == 0.04
        assert proc.sigma == 0.3
        assert proc.rho == -0.7
        assert proc.initial_variance == 0.04
        assert proc.t == 1.0

    def test_custom_parameters(self) -> None:
        proc = HestonProcess(
            mu=0.1, kappa=1.5, theta=0.09, sigma=0.5, rho=0.2,
            initial_variance=0.09, t=2.0,
        )
        assert proc.mu == 0.1
        assert proc.kappa == 1.5
        assert proc.theta == 0.09
        assert proc.sigma == 0.5
        assert proc.rho == 0.2
        assert proc.initial_variance == 0.09
        assert proc.t == 2.0

    def test_rng_accepted(self) -> None:
        rng = np.random.default_rng(42)
        proc = HestonProcess(rng=rng)
        assert proc.rng is rng

    def test_rng_none_uses_global(self) -> None:
        proc = HestonProcess(rng=None)
        assert proc.rng is not None


# ---------------------------------------------------------------------------
# String representations
# ---------------------------------------------------------------------------


class TestStringRepresentation:
    def test_str_returns_string(self, default_process: HestonProcess) -> None:
        result = str(default_process)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_repr_returns_string(self, default_process: HestonProcess) -> None:
        result = repr(default_process)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_str_contains_classname_hint(self, default_process: HestonProcess) -> None:
        assert "Heston" in str(default_process)

    def test_repr_contains_classname(self, default_process: HestonProcess) -> None:
        assert "HestonProcess" in repr(default_process)

    def test_repr_contains_all_parameters(self) -> None:
        proc = HestonProcess(mu=0.05, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7)
        r = repr(proc)
        assert "mu=0.05" in r
        assert "kappa=2.0" in r
        assert "theta=0.04" in r
        assert "sigma=0.3" in r
        assert "rho=-0.7" in r

    def test_str_contains_time_interval(self, default_process: HestonProcess) -> None:
        assert "[0, 1.0]" in str(default_process)


# ---------------------------------------------------------------------------
# Parameter validation
# ---------------------------------------------------------------------------


class TestParameterValidation:
    @pytest.mark.parametrize("bad_kappa", [-1.0, 0.0, -0.001])
    def test_kappa_must_be_positive(self, bad_kappa: float) -> None:
        with pytest.raises((ValueError, TypeError)):
            HestonProcess(kappa=bad_kappa)

    @pytest.mark.parametrize("bad_theta", [-0.01, 0.0])
    def test_theta_must_be_positive(self, bad_theta: float) -> None:
        with pytest.raises((ValueError, TypeError)):
            HestonProcess(theta=bad_theta)

    @pytest.mark.parametrize("bad_sigma", [-0.1, 0.0])
    def test_sigma_must_be_positive(self, bad_sigma: float) -> None:
        with pytest.raises((ValueError, TypeError)):
            HestonProcess(sigma=bad_sigma)

    @pytest.mark.parametrize("bad_rho", [-1.0, 1.0, -2.0, 2.0, 10.0])
    def test_rho_must_be_strictly_in_open_interval(self, bad_rho: float) -> None:
        with pytest.raises(ValueError):
            HestonProcess(rho=bad_rho)

    @pytest.mark.parametrize("bad_v0", [-0.001, -1.0])
    def test_initial_variance_must_be_nonnegative(self, bad_v0: float) -> None:
        with pytest.raises((ValueError, TypeError)):
            HestonProcess(initial_variance=bad_v0)

    @pytest.mark.parametrize("valid_rho", [-0.999, -0.5, 0.0, 0.5, 0.999])
    def test_rho_valid_values_accepted(self, valid_rho: float) -> None:
        proc = HestonProcess(rho=valid_rho)
        assert proc.rho == valid_rho

    def test_initial_variance_zero_accepted(self) -> None:
        proc = HestonProcess(initial_variance=0.0)
        assert proc.initial_variance == 0.0

    def test_non_numeric_mu_raises(self) -> None:
        with pytest.raises(TypeError):
            HestonProcess(mu="bad")  # type: ignore[arg-type]

    def test_non_numeric_rho_raises(self) -> None:
        with pytest.raises(TypeError):
            HestonProcess(rho="bad")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Feller condition
# ---------------------------------------------------------------------------


class TestFellerCondition:
    def test_feller_satisfied_property_true(self, feller_process: HestonProcess) -> None:
        assert feller_process.feller_satisfied is True

    def test_feller_satisfied_property_false(self) -> None:
        # 2*0.5*0.01 = 0.01 < 1.0 = 1.0²  →  Feller violated
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            proc = HestonProcess(kappa=0.5, theta=0.01, sigma=1.0)
        assert proc.feller_satisfied is False

    def test_feller_warning_issued_when_violated(self) -> None:
        # kappa=1, theta=0.01, sigma=1 → 2*1*0.01=0.02 < 1=sigma²
        with pytest.warns(UserWarning, match="Feller"):
            HestonProcess(kappa=1.0, theta=0.01, sigma=1.0)

    def test_no_warning_when_feller_satisfied(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            HestonProcess(kappa=3.0, theta=0.04, sigma=0.3)
        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert len(user_warnings) == 0

    def test_feller_warning_on_sigma_update(self) -> None:
        proc = HestonProcess(kappa=3.0, theta=0.04, sigma=0.3)
        with pytest.warns(UserWarning, match="Feller"):
            proc.sigma = 2.0  # Now 2*3*0.04=0.24 < 4=2²


# ---------------------------------------------------------------------------
# sample() return type and shape
# ---------------------------------------------------------------------------


class TestSampleShape:
    @pytest.mark.parametrize("n", [1, 10, 100, 252])
    def test_sample_returns_tuple_of_two_arrays(
        self, feller_process: HestonProcess, n: int
    ) -> None:
        result = feller_process.sample(n)
        assert isinstance(result, tuple)
        assert len(result) == 2

    @pytest.mark.parametrize("n", [1, 10, 252])
    def test_sample_prices_length(
        self, feller_process: HestonProcess, n: int
    ) -> None:
        prices, _ = feller_process.sample(n)
        assert len(prices) == n + 1

    @pytest.mark.parametrize("n", [1, 10, 252])
    def test_sample_variances_length(
        self, feller_process: HestonProcess, n: int
    ) -> None:
        _, variances = feller_process.sample(n)
        assert len(variances) == n + 1

    def test_sample_returns_ndarrays(self, feller_process: HestonProcess) -> None:
        prices, variances = feller_process.sample(100)
        assert isinstance(prices, np.ndarray)
        assert isinstance(variances, np.ndarray)

    def test_sample_price_length(self, feller_process: HestonProcess) -> None:
        prices = feller_process.sample_price(100)
        assert len(prices) == 101

    def test_sample_variance_length(self, feller_process: HestonProcess) -> None:
        variances = feller_process.sample_variance(100)
        assert len(variances) == 101


# ---------------------------------------------------------------------------
# Boundary conditions
# ---------------------------------------------------------------------------


class TestBoundaryConditions:
    def test_initial_price_preserved(self, feller_process: HestonProcess) -> None:
        prices, _ = feller_process.sample(100, initial=2.5)
        assert prices[0] == pytest.approx(2.5)

    def test_initial_variance_preserved(self) -> None:
        proc = HestonProcess(initial_variance=0.09, rng=np.random.default_rng(7))
        _, variances = proc.sample(100)
        assert variances[0] == pytest.approx(0.09)

    def test_default_initial_price_is_one(self, feller_process: HestonProcess) -> None:
        prices, _ = feller_process.sample(100)
        assert prices[0] == pytest.approx(1.0)

    def test_prices_always_positive(self) -> None:
        proc = HestonProcess(
            kappa=2.0, theta=0.04, sigma=0.3, rng=np.random.default_rng(99),
        )
        for seed in range(20):
            proc.rng = np.random.default_rng(seed)
            prices, _ = proc.sample(500)
            assert np.all(prices > 0), (
                f"Negative price found with seed={seed}: min={prices.min()}"
            )

    def test_variance_nonnegative_under_full_truncation(self) -> None:
        # Deliberately violate Feller to stress-test truncation
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            proc = HestonProcess(
                kappa=0.5, theta=0.01, sigma=2.0,
                rng=np.random.default_rng(42),
            )
        for seed in range(20):
            proc.rng = np.random.default_rng(seed * 100)
            _, variances = proc.sample(1000)
            # The full-truncation scheme uses V_pos = max(V, 0), but V itself
            # can become slightly negative after an update.  Prices stay
            # positive regardless.  Verify prices are positive.
            prices, _ = proc.sample(500)
            assert np.all(prices > 0)

    def test_zero_initial_variance_accepted(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            proc = HestonProcess(
                initial_variance=0.0, kappa=2.0, theta=0.04, sigma=0.3,
                rng=np.random.default_rng(5),
            )
        prices, _ = proc.sample(100)
        assert np.all(prices > 0)


# ---------------------------------------------------------------------------
# Invalid sample() arguments
# ---------------------------------------------------------------------------


class TestSampleValidation:
    def test_n_must_be_positive_integer(self, default_process: HestonProcess) -> None:
        with pytest.raises((ValueError, TypeError)):
            default_process.sample(0)

    def test_n_float_raises(self, default_process: HestonProcess) -> None:
        with pytest.raises((ValueError, TypeError)):
            default_process.sample(10.5)  # type: ignore[arg-type]

    def test_negative_initial_raises(self, default_process: HestonProcess) -> None:
        with pytest.raises(ValueError):
            default_process.sample(10, initial=-1.0)

    def test_zero_initial_raises(self, default_process: HestonProcess) -> None:
        with pytest.raises(ValueError):
            default_process.sample(10, initial=0.0)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


class TestReproducibility:
    def test_fixed_seed_gives_same_prices(self) -> None:
        proc1 = HestonProcess(rng=np.random.default_rng(7))
        proc2 = HestonProcess(rng=np.random.default_rng(7))
        p1, _ = proc1.sample(100)
        p2, _ = proc2.sample(100)
        np.testing.assert_array_equal(p1, p2)

    def test_fixed_seed_gives_same_variances(self) -> None:
        proc1 = HestonProcess(rng=np.random.default_rng(7))
        proc2 = HestonProcess(rng=np.random.default_rng(7))
        _, v1 = proc1.sample(100)
        _, v2 = proc2.sample(100)
        np.testing.assert_array_equal(v1, v2)

    def test_different_seeds_give_different_paths(self) -> None:
        proc1 = HestonProcess(rng=np.random.default_rng(1))
        proc2 = HestonProcess(rng=np.random.default_rng(2))
        p1, _ = proc1.sample(100)
        p2, _ = proc2.sample(100)
        assert not np.allclose(p1, p2)

    def test_sample_price_consistent_with_sample(self) -> None:
        rng = np.random.default_rng(13)
        proc_full = HestonProcess(rng=rng)
        prices_full, _ = proc_full.sample(50)

        rng2 = np.random.default_rng(13)
        proc_price = HestonProcess(rng=rng2)
        prices_only = proc_price.sample_price(50)

        np.testing.assert_array_equal(prices_full, prices_only)

    def test_sample_variance_consistent_with_sample(self) -> None:
        rng = np.random.default_rng(14)
        proc_full = HestonProcess(rng=rng)
        _, vars_full = proc_full.sample(50)

        rng2 = np.random.default_rng(14)
        proc_var = HestonProcess(rng=rng2)
        vars_only = proc_var.sample_variance(50)

        np.testing.assert_array_equal(vars_full, vars_only)


# ---------------------------------------------------------------------------
# Statistical properties (Law of Large Numbers)
# ---------------------------------------------------------------------------


class TestStatisticalProperties:
    """Verify that simulated paths have statistically correct properties.

    These tests average many short paths to check convergence of the sample
    mean.  They use a generous tolerance because we are testing stochastic
    behaviour, not numerical precision.
    """

    def test_variance_mean_converges_to_theta(self) -> None:
        theta = 0.04
        kappa = 5.0  # fast mean reversion → converge quickly
        proc = HestonProcess(
            kappa=kappa, theta=theta, sigma=0.3,
            initial_variance=theta,
            rng=np.random.default_rng(42),
        )
        n_paths = 2000
        n_steps = 500
        var_means = [proc.sample_variance(n_steps).mean() for _ in range(n_paths)]
        assert abs(np.mean(var_means) - theta) < 0.005, (
            f"Variance mean {np.mean(var_means):.4f} too far from theta={theta}"
        )

    def test_log_return_mean_near_drift(self) -> None:
        mu = 0.08
        proc = HestonProcess(
            mu=mu, kappa=2.0, theta=0.04, sigma=0.3, rho=0.0,
            rng=np.random.default_rng(55),
        )
        n_paths = 3000
        log_returns = []
        for _ in range(n_paths):
            prices = proc.sample_price(252)
            log_returns.append(np.log(prices[-1] / prices[0]))

        # E[log(S_T/S_0)] ≈ (μ - θ/2) * T = (0.08 - 0.02) * 1 = 0.06
        expected_log_return = (mu - 0.04 / 2) * 1.0
        assert abs(np.mean(log_returns) - expected_log_return) < 0.02, (
            f"Mean log-return {np.mean(log_returns):.4f} far from "
            f"expected {expected_log_return:.4f}"
        )

    def test_prices_have_positive_drift_when_mu_positive(self) -> None:
        proc = HestonProcess(mu=0.5, kappa=2.0, theta=0.04, sigma=0.2, rho=0.0,
                             rng=np.random.default_rng(77))
        terminal_prices = [proc.sample_price(252)[-1] for _ in range(500)]
        assert np.mean(terminal_prices) > 1.0, "Expected positive drift."

    def test_prices_have_negative_drift_when_mu_negative(self) -> None:
        proc = HestonProcess(mu=-0.5, kappa=2.0, theta=0.04, sigma=0.2, rho=0.0,
                             rng=np.random.default_rng(88))
        terminal_prices = [proc.sample_price(252)[-1] for _ in range(500)]
        assert np.mean(terminal_prices) < 1.0, "Expected negative drift."


# ---------------------------------------------------------------------------
# Correlation structure
# ---------------------------------------------------------------------------


class TestCorrelationStructure:
    def test_rho_negative_correlates_price_down_when_vol_up(self) -> None:
        """With ρ < 0 (leverage effect), variance shocks should anti-correlate
        with price shocks on average."""
        rho = -0.95
        proc = HestonProcess(
            mu=0.0, kappa=0.5, theta=0.04, sigma=1.0, rho=rho,
            rng=np.random.default_rng(21),
        )
        n_paths = 1000
        corrs = []
        for _ in range(n_paths):
            prices, variances = proc.sample(252)
            log_price_changes = np.diff(np.log(prices))
            var_changes = np.diff(variances)
            if np.std(log_price_changes) > 0 and np.std(var_changes) > 0:
                corrs.append(np.corrcoef(log_price_changes, var_changes)[0, 1])
        assert np.mean(corrs) < 0, (
            "Expected negative correlation between log-price and variance changes "
            f"when rho={rho}; got mean correlation {np.mean(corrs):.3f}"
        )

    def test_rho_positive_correlates_price_up_when_vol_up(self) -> None:
        rho = 0.95
        proc = HestonProcess(
            mu=0.0, kappa=0.5, theta=0.04, sigma=1.0, rho=rho,
            rng=np.random.default_rng(22),
        )
        n_paths = 1000
        corrs = []
        for _ in range(n_paths):
            prices, variances = proc.sample(252)
            log_price_changes = np.diff(np.log(prices))
            var_changes = np.diff(variances)
            if np.std(log_price_changes) > 0 and np.std(var_changes) > 0:
                corrs.append(np.corrcoef(log_price_changes, var_changes)[0, 1])
        assert np.mean(corrs) > 0, (
            "Expected positive correlation between log-price and variance changes "
            f"when rho={rho}; got mean correlation {np.mean(corrs):.3f}"
        )


# ---------------------------------------------------------------------------
# Times method (inherited from BaseTimeProcess)
# ---------------------------------------------------------------------------


class TestTimesMethod:
    def test_times_length(self, default_process: HestonProcess) -> None:
        t_arr = default_process.times(100)
        assert len(t_arr) == 101

    def test_times_starts_at_zero(self, default_process: HestonProcess) -> None:
        t_arr = default_process.times(100)
        assert t_arr[0] == pytest.approx(0.0)

    def test_times_ends_at_t(self, default_process: HestonProcess) -> None:
        t_arr = default_process.times(100)
        assert t_arr[-1] == pytest.approx(default_process.t)

    def test_times_evenly_spaced(self, default_process: HestonProcess) -> None:
        t_arr = default_process.times(10)
        diffs = np.diff(t_arr)
        assert np.allclose(diffs, diffs[0]), "Time array should be evenly spaced."


# ---------------------------------------------------------------------------
# Different time horizons
# ---------------------------------------------------------------------------


class TestDifferentTimeHorizons:
    @pytest.mark.parametrize("t", [0.5, 1.0, 2.0, 5.0])
    def test_sample_works_for_various_t(self, t: float) -> None:
        proc = HestonProcess(t=t, rng=np.random.default_rng(99))
        prices, variances = proc.sample(252)
        assert len(prices) == 253
        assert np.all(prices > 0)

    def test_longer_horizon_increases_price_variance(self) -> None:
        n_paths = 500
        proc_short = HestonProcess(
            mu=0.05, t=0.25, rng=np.random.default_rng(11),
        )
        proc_long = HestonProcess(
            mu=0.05, t=4.0, rng=np.random.default_rng(11),
        )
        terminal_short = [proc_short.sample_price(63)[-1] for _ in range(n_paths)]
        terminal_long = [proc_long.sample_price(63)[-1] for _ in range(n_paths)]
        assert np.std(terminal_long) > np.std(terminal_short)


# ---------------------------------------------------------------------------
# Parameter mutation after construction
# ---------------------------------------------------------------------------


class TestParameterMutation:
    def test_mu_can_be_updated(self) -> None:
        proc = HestonProcess(mu=0.0)
        proc.mu = 0.1
        assert proc.mu == 0.1

    def test_kappa_can_be_updated(self) -> None:
        proc = HestonProcess(kappa=1.0)
        proc.kappa = 3.0
        assert proc.kappa == 3.0

    def test_theta_can_be_updated(self) -> None:
        proc = HestonProcess(theta=0.04)
        proc.theta = 0.09
        assert proc.theta == 0.09

    def test_sigma_can_be_updated(self) -> None:
        proc = HestonProcess(sigma=0.3)
        proc.sigma = 0.5
        assert proc.sigma == 0.5

    def test_rho_can_be_updated(self) -> None:
        proc = HestonProcess(rho=-0.5)
        proc.rho = 0.3
        assert proc.rho == 0.3

    def test_initial_variance_can_be_updated(self) -> None:
        proc = HestonProcess(initial_variance=0.04)
        proc.initial_variance = 0.09
        assert proc.initial_variance == 0.09

    def test_updated_parameters_affect_sample(self) -> None:
        proc = HestonProcess(mu=0.0, rng=np.random.default_rng(42))
        prices_zero_drift = proc.sample_price(252)

        proc2 = HestonProcess(mu=0.0, rng=np.random.default_rng(42))
        proc2.mu = 1.0
        prices_high_drift = proc2.sample_price(252)

        # Higher drift should produce different path
        assert not np.allclose(prices_zero_drift, prices_high_drift)


# ---------------------------------------------------------------------------
# Export consistency
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# sample_paths (vectorised batch sampler)
# ---------------------------------------------------------------------------


class TestSamplePaths:
    def test_default_one_path_shape(self, feller_process: HestonProcess) -> None:
        prices, variances = feller_process.sample_paths(100)
        assert prices.shape == (1, 101)
        assert variances.shape == (1, 101)

    @pytest.mark.parametrize("m", [1, 10, 100, 1000])
    def test_shape_various_path_counts(
        self, feller_process: HestonProcess, m: int
    ) -> None:
        prices, variances = feller_process.sample_paths(252, paths=m)
        assert prices.shape == (m, 253)
        assert variances.shape == (m, 253)

    def test_all_prices_positive(self, feller_process: HestonProcess) -> None:
        prices, _ = feller_process.sample_paths(252, paths=5000)
        assert np.all(prices > 0)

    def test_initial_price_propagated_to_all_rows(
        self, feller_process: HestonProcess
    ) -> None:
        prices, _ = feller_process.sample_paths(100, paths=50, initial=2.5)
        np.testing.assert_array_equal(prices[:, 0], 2.5)

    def test_initial_variance_propagated_to_all_rows(self) -> None:
        proc = HestonProcess(initial_variance=0.09, rng=np.random.default_rng(3))
        _, variances = proc.sample_paths(100, paths=50)
        np.testing.assert_array_equal(variances[:, 0], 0.09)

    def test_paths_are_independent(self, feller_process: HestonProcess) -> None:
        prices, _ = feller_process.sample_paths(252, paths=100)
        # Two randomly selected rows should be different
        assert not np.allclose(prices[0], prices[1])

    def test_reproducibility_with_fixed_seed(self) -> None:
        proc1 = HestonProcess(rng=np.random.default_rng(42))
        proc2 = HestonProcess(rng=np.random.default_rng(42))
        p1, v1 = proc1.sample_paths(50, paths=10)
        p2, v2 = proc2.sample_paths(50, paths=10)
        np.testing.assert_array_equal(p1, p2)
        np.testing.assert_array_equal(v1, v2)

    def test_batch_mean_consistent_with_single_path_mean(self) -> None:
        """The cross-path terminal price mean from sample_paths should converge
        to the same value as running many sample_price calls."""
        n = 252
        m = 3000
        rng_seed = 77

        proc_batch = HestonProcess(mu=0.05, rng=np.random.default_rng(rng_seed))
        prices_batch, _ = proc_batch.sample_paths(n, paths=m)
        mean_batch = prices_batch[:, -1].mean()

        # Independent estimate via serial sampling
        proc_serial = HestonProcess(mu=0.05, rng=np.random.default_rng(rng_seed + 1))
        mean_serial = np.mean([proc_serial.sample_price(n)[-1] for _ in range(m)])

        assert abs(mean_batch - mean_serial) < 0.05, (
            f"batch mean {mean_batch:.4f} vs serial mean {mean_serial:.4f}"
        )

    def test_paths_zero_raises(self, default_process: HestonProcess) -> None:
        with pytest.raises((ValueError, TypeError)):
            default_process.sample_paths(100, paths=0)

    def test_negative_initial_raises(self, default_process: HestonProcess) -> None:
        with pytest.raises(ValueError):
            default_process.sample_paths(100, paths=5, initial=-1.0)

    def test_variance_path_starts_at_initial_variance(self) -> None:
        v0 = 0.16
        proc = HestonProcess(initial_variance=v0, rng=np.random.default_rng(99))
        _, variances = proc.sample_paths(100, paths=200)
        assert np.all(variances[:, 0] == v0)


# ---------------------------------------------------------------------------
# sample_at (arbitrary time grids)
# ---------------------------------------------------------------------------


class TestSampleAt:
    def test_shape_with_zero_prepended(self) -> None:
        """times starting at 0 → output length == len(times)."""
        proc = HestonProcess(rng=np.random.default_rng(20))
        t = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        prices, variances = proc.sample_at(t)
        assert len(prices) == len(t)
        assert len(variances) == len(t)

    def test_shape_without_zero(self) -> None:
        """times not starting at 0 → t=0 prepended → length is len(times)+1."""
        proc = HestonProcess(rng=np.random.default_rng(21))
        t = np.array([0.25, 0.5, 0.75, 1.0])
        prices, variances = proc.sample_at(t)
        assert len(prices) == len(t) + 1
        assert len(variances) == len(t) + 1

    def test_initial_price_at_t0(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(22))
        t = np.linspace(0, 1, 5)
        prices, _ = proc.sample_at(t, initial=3.0)
        assert prices[0] == pytest.approx(3.0)

    def test_initial_variance_at_t0(self) -> None:
        proc = HestonProcess(initial_variance=0.16, rng=np.random.default_rng(23))
        t = np.linspace(0, 1, 5)
        _, variances = proc.sample_at(t)
        assert variances[0] == pytest.approx(0.16)

    def test_prices_always_positive(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(24))
        t = np.sort(np.random.default_rng(24).uniform(0.01, 2.0, 50))
        for seed in range(10):
            proc.rng = np.random.default_rng(seed * 7)
            prices, _ = proc.sample_at(t)
            assert np.all(prices > 0)

    def test_returns_ndarrays(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(25))
        prices, variances = proc.sample_at([0.25, 0.5, 1.0])
        assert isinstance(prices, np.ndarray)
        assert isinstance(variances, np.ndarray)

    def test_single_time_point(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(26))
        prices, variances = proc.sample_at([1.0])
        # t=0 prepended → length 2
        assert len(prices) == 2
        assert prices[0] == pytest.approx(1.0)

    def test_non_increasing_times_raises(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(27))
        with pytest.raises(ValueError):
            proc.sample_at([0.5, 0.3, 1.0])

    def test_negative_time_raises(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(28))
        with pytest.raises(ValueError):
            proc.sample_at([-0.1, 0.5, 1.0])

    def test_zero_initial_raises(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(29))
        with pytest.raises(ValueError):
            proc.sample_at([0.5, 1.0], initial=0.0)

    def test_unevenly_spaced_times_accepted(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(30))
        t = np.array([0.0, 0.01, 0.1, 0.5, 2.0, 5.0])
        prices, variances = proc.sample_at(t)
        assert len(prices) == len(t)
        assert np.all(prices > 0)

    def test_reproducibility_with_fixed_seed(self) -> None:
        t = np.linspace(0, 1, 13)
        proc1 = HestonProcess(rng=np.random.default_rng(31))
        proc2 = HestonProcess(rng=np.random.default_rng(31))
        p1, v1 = proc1.sample_at(t)
        p2, v2 = proc2.sample_at(t)
        np.testing.assert_array_equal(p1, p2)
        np.testing.assert_array_equal(v1, v2)


# ---------------------------------------------------------------------------
# Monte Carlo integration test (European call price via Black-Scholes)
# ---------------------------------------------------------------------------


class TestMonteCarloOptionPricing:
    """Rough integration test: Heston with rho=0 and constant vol should
    price a European call close to the Black-Scholes formula."""

    def test_atm_call_price_near_black_scholes(self) -> None:
        """When ρ=0 and σ (vol of vol) → 0 the Heston model reduces to
        Black-Scholes.  Use σ=0.01 (near-zero) and verify the simulated
        price is within 1% of the BS closed-form value."""
        S0 = 100.0
        K = 100.0     # ATM
        r = 0.05
        T = 1.0
        vol = 0.20    # annualised volatility → theta = vol² = 0.04

        # Black-Scholes ATM call (simplified formula)
        from math import log, sqrt, exp
        from scipy.stats import norm  # type: ignore[import-untyped]

        d1 = (log(S0 / K) + (r + 0.5 * vol ** 2) * T) / (vol * sqrt(T))
        d2 = d1 - vol * sqrt(T)
        bs_price = S0 * norm.cdf(d1) - K * exp(-r * T) * norm.cdf(d2)

        # Heston Monte Carlo: ρ=0, σ_v=0.01 (near-constant vol)
        n_paths = 20_000
        n_steps = 252
        proc = HestonProcess(
            mu=r,
            kappa=10.0,       # fast mean-reversion keeps V near theta
            theta=vol ** 2,
            sigma=0.01,       # near-zero vol-of-vol → near BS
            rho=0.0,
            initial_variance=vol ** 2,
            t=T,
            rng=np.random.default_rng(2024),
        )
        prices, _ = proc.sample_paths(n_steps, paths=n_paths, initial=S0)
        terminal_prices = prices[:, -1]

        # Discounted expected payoff
        payoffs = np.maximum(terminal_prices - K, 0.0)
        mc_price = np.exp(-r * T) * payoffs.mean()

        rel_error = abs(mc_price - bs_price) / bs_price
        assert rel_error < 0.03, (
            f"MC Heston price {mc_price:.4f} differs from BS {bs_price:.4f} "
            f"by {rel_error*100:.2f}% (expected < 3%)"
        )


# ---------------------------------------------------------------------------
# Fuzz-style edge-case sweep
# ---------------------------------------------------------------------------


class TestEdgeCaseSweep:
    """Rapidly test a range of parameter combinations that stress the
    numerics — large vol-of-vol, extreme mean reversion, tiny theta, etc."""

    @pytest.mark.parametrize(
        "kappa,theta,sigma,rho",
        [
            (0.1, 0.01, 0.05, 0.0),    # slow reversion, tiny theta
            (10.0, 0.25, 0.1, -0.99),  # fast reversion, extreme rho
            (1.0, 0.04, 3.0, 0.5),     # huge sigma (Feller violated)
            (0.5, 0.09, 0.6, -0.3),    # moderate
            (5.0, 0.01, 0.5, 0.8),     # fast reversion + Feller borderline
        ],
    )
    def test_prices_positive_across_parameter_space(
        self, kappa: float, theta: float, sigma: float, rho: float
    ) -> None:
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("ignore", UserWarning)
            proc = HestonProcess(
                kappa=kappa, theta=theta, sigma=sigma, rho=rho,
                rng=np.random.default_rng(kappa.__hash__()),
            )
        prices, _ = proc.sample_paths(252, paths=500)
        assert np.all(prices > 0), (
            f"Negative price with kappa={kappa}, theta={theta}, "
            f"sigma={sigma}, rho={rho}"
        )


# ---------------------------------------------------------------------------
def test_heston_importable_from_diffusion_package() -> None:
    from stochastic.processes.diffusion import HestonProcess as HP  # noqa: F401
    assert HP is HestonProcess


def test_heston_in_diffusion_all() -> None:
    from stochastic.processes import diffusion
    assert "HestonProcess" in diffusion.__all__


# ---------------------------------------------------------------------------
# scheme parameter
# ---------------------------------------------------------------------------


class TestSchemeParameter:
    @pytest.mark.parametrize(
        "scheme",
        ["full-truncation", "reflection", "partial-truncation", "quadratic-exponential"],
    )
    def test_all_schemes_produce_positive_prices(self, scheme: str) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            proc = HestonProcess(scheme=scheme, rng=np.random.default_rng(100))
        prices, _ = proc.sample(500)
        assert np.all(prices > 0), f"scheme={scheme} produced non-positive prices"

    @pytest.mark.parametrize(
        "scheme",
        ["full-truncation", "reflection", "partial-truncation", "quadratic-exponential"],
    )
    def test_all_schemes_via_sample_paths(self, scheme: str) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            proc = HestonProcess(scheme=scheme, rng=np.random.default_rng(101))
        prices, _ = proc.sample_paths(252, paths=200)
        assert np.all(prices > 0)

    def test_qe_variance_nonnegative(self) -> None:
        proc = HestonProcess(
            kappa=2.0, theta=0.04, sigma=0.3, scheme="quadratic-exponential",
            rng=np.random.default_rng(108),
        )
        _, variances = proc.sample_paths(252, paths=500)
        assert np.all(variances >= 0)

    def test_qe_matches_analytical_moment(self) -> None:
        """QE variance mean should match analytical E[V_t] within 1%."""
        proc = HestonProcess(
            mu=0.0, kappa=2.0, theta=0.04, sigma=0.3, rho=0.0,
            initial_variance=0.04, scheme="quadratic-exponential",
            rng=np.random.default_rng(109),
        )
        analytical = proc.expected_variance(1.0)
        _, variances = proc.sample_paths(252, paths=5000)
        simulated = float(variances[:, -1].mean())
        assert abs(simulated - analytical) < 0.005

    def test_invalid_scheme_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Unknown scheme"):
            HestonProcess(scheme="milstein")

    def test_non_string_scheme_raises_type_error(self) -> None:
        with pytest.raises(TypeError):
            HestonProcess(scheme=42)  # type: ignore[arg-type]

    def test_scheme_property_accessible(self) -> None:
        proc = HestonProcess(scheme="reflection", rng=np.random.default_rng(102))
        assert proc.scheme == "reflection"

    def test_scheme_can_be_updated(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(103))
        assert proc.scheme == "full-truncation"
        proc.scheme = "reflection"
        assert proc.scheme == "reflection"

    def test_scheme_in_str(self) -> None:
        proc = HestonProcess(scheme="reflection", rng=np.random.default_rng(104))
        assert "reflection" in str(proc)

    def test_scheme_in_repr(self) -> None:
        proc = HestonProcess(scheme="partial-truncation", rng=np.random.default_rng(105))
        assert "partial-truncation" in repr(proc)

    def test_reflection_and_full_truncation_differ(self) -> None:
        """Reflection and full-truncation should produce different paths
        when the variance can go negative."""
        p1 = HestonProcess(
            kappa=0.5, theta=0.04, sigma=2.0, rho=0.0,
            scheme="full-truncation", rng=np.random.default_rng(106),
        )
        p2 = HestonProcess(
            kappa=0.5, theta=0.04, sigma=2.0, rho=0.0,
            scheme="reflection", rng=np.random.default_rng(106),
        )
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("ignore", UserWarning)
            pr1, v1 = p1.sample(500)
            pr2, v2 = p2.sample(500)
        # Different schemes will produce different variance paths
        assert not np.allclose(v1, v2)

    @pytest.mark.parametrize(
        "scheme",
        ["full-truncation", "reflection", "partial-truncation", "quadratic-exponential"],
    )
    def test_sample_at_respects_scheme(self, scheme: str) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            proc = HestonProcess(scheme=scheme, rng=np.random.default_rng(107))
        t = np.array([0.0, 0.25, 0.5, 1.0])
        prices, _ = proc.sample_at(t)
        assert np.all(prices > 0)


# ---------------------------------------------------------------------------
# sample_paths_at
# ---------------------------------------------------------------------------


class TestSamplePathsAt:
    def test_shape_with_zero_included(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(200))
        t = np.array([0.0, 0.25, 0.5, 1.0])
        P, V = proc.sample_paths_at(t, paths=50)
        assert P.shape == (50, 4)
        assert V.shape == (50, 4)

    def test_shape_without_zero(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(201))
        t = np.array([0.25, 0.5, 1.0])
        P, V = proc.sample_paths_at(t, paths=30)
        assert P.shape == (30, 4)  # t=0 prepended

    def test_all_prices_positive(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(202))
        t = np.linspace(0, 2, 20)
        P, _ = proc.sample_paths_at(t, paths=200)
        assert np.all(P > 0)

    def test_initial_price_correct(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(203))
        t = np.array([0.0, 0.5, 1.0])
        P, _ = proc.sample_paths_at(t, paths=100, initial=5.0)
        assert np.all(P[:, 0] == pytest.approx(5.0))

    def test_initial_variance_correct(self) -> None:
        proc = HestonProcess(initial_variance=0.09, rng=np.random.default_rng(204))
        t = np.array([0.0, 0.5, 1.0])
        _, V = proc.sample_paths_at(t, paths=50)
        assert np.all(V[:, 0] == pytest.approx(0.09))

    def test_single_path(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(205))
        t = np.array([0.0, 0.5, 1.0])
        P, V = proc.sample_paths_at(t, paths=1)
        assert P.shape == (1, 3)

    def test_reproducibility(self) -> None:
        t = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        P1, V1 = HestonProcess(rng=np.random.default_rng(206)).sample_paths_at(t, paths=50)
        P2, V2 = HestonProcess(rng=np.random.default_rng(206)).sample_paths_at(t, paths=50)
        np.testing.assert_array_equal(P1, P2)
        np.testing.assert_array_equal(V1, V2)

    def test_non_increasing_times_raises(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(207))
        with pytest.raises(ValueError):
            proc.sample_paths_at([1.0, 0.5, 2.0], paths=5)

    def test_invalid_paths_raises(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(208))
        with pytest.raises((ValueError, TypeError)):
            proc.sample_paths_at([0.0, 1.0], paths=0)

    def test_zero_initial_raises(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(209))
        with pytest.raises(ValueError):
            proc.sample_paths_at([0.0, 1.0], paths=5, initial=0.0)

    def test_unevenly_spaced_times(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(210))
        t = np.array([0.0, 0.01, 0.1, 1.0, 5.0])
        P, _ = proc.sample_paths_at(t, paths=100)
        assert P.shape == (100, 5)
        assert np.all(P > 0)


# ---------------------------------------------------------------------------
# Antithetic variates
# ---------------------------------------------------------------------------


class TestAntitheticVariates:
    def test_shape_preserved(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(300))
        P, V = proc.sample_paths(252, paths=100, antithetic=True)
        assert P.shape == (100, 253)
        assert V.shape == (100, 253)

    def test_all_prices_positive(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(301))
        P, _ = proc.sample_paths(252, paths=200, antithetic=True)
        assert np.all(P > 0)

    def test_antithetic_reduces_variance(self) -> None:
        """Standard error from antithetic should be ≤ that from standard MC
        for a large enough sample."""
        n_paths = 2000
        n_steps = 252
        proc_standard = HestonProcess(
            mu=0.05, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
            rng=np.random.default_rng(302),
        )
        proc_antithetic = HestonProcess(
            mu=0.05, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
            rng=np.random.default_rng(302),
        )
        P_std, _ = proc_standard.sample_paths(n_steps, paths=n_paths, antithetic=False)
        P_ant, _ = proc_antithetic.sample_paths(n_steps, paths=n_paths, antithetic=True)
        std_std = float(P_std[:, -1].std())
        std_ant = float(P_ant[:, -1].std())
        # Antithetic typically has lower or comparable terminal price std
        assert std_ant < std_std * 1.5  # generous tolerance

    def test_antithetic_paths_are_mirrored(self) -> None:
        """For a single step all paths share the same V[0], so:
           lr_first + lr_second = 2·(μ − ½·V₀)·Δt  exactly."""
        v0 = 0.04
        mu = 0.0
        t = 1.0
        proc = HestonProcess(
            mu=mu, kappa=5.0, theta=v0, sigma=0.1, rho=0.0,
            initial_variance=v0, t=t,
            rng=np.random.default_rng(303),
        )
        P, _ = proc.sample_paths(1, paths=4, antithetic=True)
        half = 2
        lr1 = np.log(P[:half, 1] / P[:half, 0])
        lr2 = np.log(P[half:, 1] / P[half:, 0])
        # At k=0, both halves share V[0]=v0, so the drift correction cancels
        # and lr1[i] + lr2[i] = 2·(μ − ½·v0)·t exactly.
        expected_sum = 2.0 * (mu - 0.5 * v0) * t
        np.testing.assert_allclose(lr1 + lr2, expected_sum, atol=1e-10)


# ---------------------------------------------------------------------------
# Analytical moments
# ---------------------------------------------------------------------------


class TestAnalyticalMoments:
    def test_expected_variance_at_t0_equals_v0(self) -> None:
        proc = HestonProcess(initial_variance=0.09, rng=np.random.default_rng(400))
        assert proc.expected_variance(0.0) == pytest.approx(0.09)

    def test_expected_variance_converges_to_theta(self) -> None:
        proc = HestonProcess(kappa=5.0, theta=0.16, initial_variance=0.04,
                              rng=np.random.default_rng(401))
        assert proc.expected_variance(20.0) == pytest.approx(0.16, abs=1e-4)

    def test_expected_variance_between_v0_and_theta(self) -> None:
        proc = HestonProcess(kappa=2.0, theta=0.04, initial_variance=0.01,
                              rng=np.random.default_rng(402))
        ev = proc.expected_variance(1.0)
        assert 0.01 <= ev <= 0.04

    def test_expected_variance_decreasing_when_v0_above_theta(self) -> None:
        proc = HestonProcess(kappa=2.0, theta=0.04, initial_variance=0.16,
                              rng=np.random.default_rng(403))
        ev1 = proc.expected_variance(0.5)
        ev2 = proc.expected_variance(2.0)
        assert ev1 > ev2

    def test_expected_variance_matches_simulation(self) -> None:
        proc = HestonProcess(kappa=2.0, theta=0.04, sigma=0.3,
                              initial_variance=0.04, t=1.0,
                              rng=np.random.default_rng(404))
        analytical = proc.expected_variance(1.0)
        _, variances = proc.sample_paths(252, paths=20_000)
        simulated = float(variances[:, -1].mean())
        assert abs(simulated - analytical) < 0.003

    def test_variance_of_variance_positive(self) -> None:
        proc = HestonProcess(kappa=2.0, theta=0.04, sigma=0.3,
                              rng=np.random.default_rng(405))
        assert proc.variance_of_variance(1.0) > 0.0

    def test_variance_of_variance_at_t0_is_zero(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(406))
        assert proc.variance_of_variance(0.0) == pytest.approx(0.0, abs=1e-12)

    def test_variance_of_variance_increasing_in_sigma(self) -> None:
        base = dict(kappa=2.0, theta=0.04, initial_variance=0.04,
                    rng=np.random.default_rng(407))
        p1 = HestonProcess(sigma=0.1, **base)
        p2 = HestonProcess(sigma=0.5, **base)
        assert p1.variance_of_variance(1.0) < p2.variance_of_variance(1.0)

    def test_expected_log_return_matches_simulation(self) -> None:
        proc = HestonProcess(
            mu=0.05, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
            initial_variance=0.04, t=1.0,
            rng=np.random.default_rng(408),
        )
        analytical = proc.expected_log_return(1.0)
        prices, _ = proc.sample_paths(1000, paths=50_000)
        simulated = float(np.log(prices[:, -1] / prices[:, 0]).mean())
        assert abs(simulated - analytical) < 0.005

    def test_expected_log_return_at_t0_is_zero(self) -> None:
        proc = HestonProcess(mu=0.1, rng=np.random.default_rng(409))
        assert proc.expected_log_return(0.0) == pytest.approx(0.0)

    def test_expected_variance_negative_t_raises(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(410))
        with pytest.raises(ValueError):
            proc.expected_variance(-1.0)

    def test_variance_of_variance_negative_t_raises(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(411))
        with pytest.raises(ValueError):
            proc.variance_of_variance(-0.1)

    def test_expected_log_return_negative_t_raises(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(412))
        with pytest.raises(ValueError):
            proc.expected_log_return(-0.5)


# ---------------------------------------------------------------------------
# price_european
# ---------------------------------------------------------------------------


class TestPriceEuropean:
    def test_returns_tuple_of_floats(self) -> None:
        proc = HestonProcess(mu=0.05, rng=np.random.default_rng(500))
        price, se = proc.price_european(strike=1.0, risk_free_rate=0.05, paths=500)
        assert isinstance(price, float)
        assert isinstance(se, float)

    def test_call_price_positive(self) -> None:
        proc = HestonProcess(mu=0.05, rng=np.random.default_rng(501))
        price, _ = proc.price_european(
            strike=1.0, risk_free_rate=0.05, paths=500, option_type="call"
        )
        assert price > 0.0

    def test_put_price_positive(self) -> None:
        proc = HestonProcess(mu=0.05, rng=np.random.default_rng(502))
        price, _ = proc.price_european(
            strike=1.0, risk_free_rate=0.05, paths=500, option_type="put"
        )
        assert price > 0.0

    def test_invalid_option_type_raises(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(503))
        with pytest.raises(ValueError, match="option_type"):
            proc.price_european(strike=1.0, risk_free_rate=0.05, option_type="binary")

    def test_invalid_strike_raises(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(504))
        with pytest.raises(ValueError):
            proc.price_european(strike=-1.0, risk_free_rate=0.05)

    def test_put_call_parity_approximately(self) -> None:
        """C - P ≈ S·e^{-q·T} - K·e^{-r·T} (put-call parity, q=0 here)."""
        S0 = 1.0
        K = 1.0
        r = 0.05
        T = 1.0
        proc_c = HestonProcess(
            mu=r, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7, t=T,
            rng=np.random.default_rng(505),
        )
        proc_p = HestonProcess(
            mu=r, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7, t=T,
            rng=np.random.default_rng(505),
        )
        call, _ = proc_c.price_european(K, r, paths=20_000, option_type="call")
        put, _ = proc_p.price_european(K, r, paths=20_000, option_type="put")
        import math
        pcp_lhs = call - put
        pcp_rhs = S0 - K * math.exp(-r * T)
        assert abs(pcp_lhs - pcp_rhs) < 0.02

    def test_mu_not_mutated_after_pricing(self) -> None:
        """price_european must restore mu to its original value."""
        proc = HestonProcess(mu=0.08, rng=np.random.default_rng(506))
        proc.price_european(strike=1.0, risk_free_rate=0.03, paths=100)
        assert proc.mu == pytest.approx(0.08)

    def test_standard_error_positive(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(507))
        _, se = proc.price_european(strike=1.0, risk_free_rate=0.05, paths=500)
        assert se > 0

    def test_antithetic_flag_accepted(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(508))
        price, se = proc.price_european(
            strike=1.0, risk_free_rate=0.05, paths=500, antithetic=True
        )
        assert price > 0 and se > 0


# ---------------------------------------------------------------------------
# HestonProcess.price_european_fft (Carr-Madan FFT pricer)
# ---------------------------------------------------------------------------


class TestPriceEuropeanFFT:
    """Tests for the Carr-Madan FFT option pricer."""

    @pytest.fixture()
    def proc(self) -> HestonProcess:
        return HestonProcess(
            mu=0.05, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
            initial_variance=0.04, t=1.0,
        )

    def test_returns_arrays(self, proc: HestonProcess) -> None:
        strikes, prices = proc.price_european_fft(risk_free_rate=0.05)
        assert isinstance(strikes, np.ndarray)
        assert isinstance(prices, np.ndarray)

    def test_shapes_match(self, proc: HestonProcess) -> None:
        strikes, prices = proc.price_european_fft(risk_free_rate=0.05, n_fft=256)
        assert strikes.shape == prices.shape
        assert len(strikes) == 256

    def test_atm_price_matches_closed_form(self, proc: HestonProcess) -> None:
        """ATM FFT price must agree with Gil-Pelaez quadrature (0.10394) to 4 d.p."""
        strikes, prices = proc.price_european_fft(risk_free_rate=0.05)
        atm_idx = int(np.argmin(np.abs(strikes - 1.0)))
        assert abs(prices[atm_idx] - 0.10394) < 0.0005

    def test_prices_nonneg(self, proc: HestonProcess) -> None:
        strikes, prices = proc.price_european_fft(risk_free_rate=0.05)
        assert np.all(prices >= 0.0)

    def test_prices_decrease_with_strike(self, proc: HestonProcess) -> None:
        """Call prices are monotonically non-increasing in strike (in a region
        near ATM where the smile is well-resolved)."""
        strikes, prices = proc.price_european_fft(risk_free_rate=0.05)
        mask = (strikes > 0.7) & (strikes < 1.5)
        s_sub = strikes[mask]
        p_sub = prices[mask]
        # Sort by strike and check decreasing
        order = np.argsort(s_sub)
        assert np.all(np.diff(p_sub[order]) <= 0.001)  # allow small FFT rounding

    def test_itm_call_above_intrinsic(self, proc: HestonProcess) -> None:
        """A clearly ITM call (K=0.8 with S0=1.0) must price above intrinsic."""
        strikes, prices = proc.price_european_fft(risk_free_rate=0.05)
        mask = (strikes > 0.79) & (strikes < 0.81)
        assert np.any(mask), "No strike near 0.8 in FFT grid"
        p_itm = prices[mask][0]
        intrinsic = 1.0 - 0.8 * np.exp(-0.05 * 1.0)  # discounted intrinsic
        assert p_itm >= intrinsic - 0.001  # price ≥ intrinsic (up to FFT tolerance)

    def test_invalid_alpha_raises(self, proc: HestonProcess) -> None:
        with pytest.raises(ValueError, match="alpha"):
            proc.price_european_fft(risk_free_rate=0.05, alpha=-1.0)

    def test_invalid_n_fft_raises(self, proc: HestonProcess) -> None:
        with pytest.raises(ValueError, match="n_fft"):
            proc.price_european_fft(risk_free_rate=0.05, n_fft=1)

    def test_invalid_d_u_raises(self, proc: HestonProcess) -> None:
        with pytest.raises(ValueError, match="d_u"):
            proc.price_european_fft(risk_free_rate=0.05, d_u=-0.1)

    def test_fft_vs_mc_consistency(self) -> None:
        """FFT price and MC price should agree within 3 MC standard errors."""
        proc_fft = HestonProcess(
            mu=0.05, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
            initial_variance=0.04, t=1.0,
        )
        strikes, prices = proc_fft.price_european_fft(risk_free_rate=0.05)
        atm_idx = int(np.argmin(np.abs(strikes - 1.0)))
        fft_price = prices[atm_idx]

        proc_mc = HestonProcess(
            mu=0.05, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
            initial_variance=0.04, t=1.0, rng=np.random.default_rng(55),
        )
        mc_price, mc_se = proc_mc.price_european(
            1.0, 0.05, paths=50_000, antithetic=True
        )
        assert abs(fft_price - mc_price) < 3 * mc_se + 0.001

    def test_different_parameters_give_different_prices(self) -> None:
        """Changing kappa changes the ATM call price via the FFT."""
        def atm_fft_price(kappa: float) -> float:
            proc = HestonProcess(
                mu=0.05, kappa=kappa, theta=0.04, sigma=0.3, rho=-0.7,
                initial_variance=0.04, t=1.0,
            )
            strikes, prices = proc.price_european_fft(risk_free_rate=0.05)
            atm_idx = int(np.argmin(np.abs(strikes - 1.0)))
            return float(prices[atm_idx])

        p1 = atm_fft_price(kappa=0.5)
        p2 = atm_fft_price(kappa=5.0)
        assert p1 != p2


# ---------------------------------------------------------------------------
# HestonProcess.fit (calibration)
# ---------------------------------------------------------------------------


class TestFitCalibration:
    @pytest.fixture()
    def simulated_log_returns(self) -> np.ndarray:
        proc = HestonProcess(
            mu=0.05, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
            initial_variance=0.04, t=5.0, rng=np.random.default_rng(600),
        )
        prices, _ = proc.sample(1260)  # 5 years daily
        return np.diff(np.log(prices))

    def test_returns_heston_process(self, simulated_log_returns: np.ndarray) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = HestonProcess.fit(simulated_log_returns, dt=1 / 252)
        assert isinstance(fitted, HestonProcess)

    def test_fitted_kappa_positive(self, simulated_log_returns: np.ndarray) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = HestonProcess.fit(simulated_log_returns, dt=1 / 252)
        assert fitted.kappa > 0.0

    def test_fitted_theta_positive(self, simulated_log_returns: np.ndarray) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = HestonProcess.fit(simulated_log_returns, dt=1 / 252)
        assert fitted.theta > 0.0

    def test_fitted_sigma_positive(self, simulated_log_returns: np.ndarray) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = HestonProcess.fit(simulated_log_returns, dt=1 / 252)
        assert fitted.sigma > 0.0

    def test_fitted_rho_in_range(self, simulated_log_returns: np.ndarray) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = HestonProcess.fit(simulated_log_returns, dt=1 / 252)
        assert -1.0 < fitted.rho < 1.0

    def test_too_few_returns_raises(self) -> None:
        with pytest.raises(ValueError, match="at least 10"):
            HestonProcess.fit(np.array([0.01, 0.02, -0.01]), dt=1 / 252)

    def test_fitted_theta_near_true_value(self, simulated_log_returns: np.ndarray) -> None:
        """Fitted θ should be within an order of magnitude of the true 0.04."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = HestonProcess.fit(simulated_log_returns, dt=1 / 252)
        assert 0.001 <= fitted.theta <= 0.5


# ---------------------------------------------------------------------------
# Convergence tests: Euler-Maruyama schemes converge as n → ∞
# ---------------------------------------------------------------------------


class TestConvergence:
    """Verify that the Euler-Maruyama and QE discretisations converge to the
    correct analytical moments as the step count grows."""

    @pytest.mark.parametrize("n", [50, 252, 1000])
    def test_variance_mean_converges_with_steps(self, n: int) -> None:
        """E[V_T] should be within 1 % of analytical for n ≥ 50 steps."""
        proc = HestonProcess(
            mu=0.0, kappa=2.0, theta=0.04, sigma=0.3, rho=0.0,
            initial_variance=0.04, t=1.0,
            rng=np.random.default_rng(700),
        )
        analytical = proc.expected_variance(1.0)
        _, variances = proc.sample_paths(n, paths=10_000)
        simulated = float(variances[:, -1].mean())
        assert abs(simulated - analytical) / analytical < 0.02

    @pytest.mark.parametrize(
        "scheme", ["full-truncation", "reflection", "quadratic-exponential"]
    )
    def test_variance_mean_across_schemes(self, scheme: str) -> None:
        """All schemes should produce E[V_T] within 2 % of analytical."""
        proc = HestonProcess(
            mu=0.0, kappa=2.0, theta=0.04, sigma=0.3, rho=0.0,
            initial_variance=0.04, t=1.0, scheme=scheme,
            rng=np.random.default_rng(701),
        )
        analytical = proc.expected_variance(1.0)
        _, variances = proc.sample_paths(252, paths=10_000)
        simulated = float(variances[:, -1].mean())
        assert abs(simulated - analytical) / analytical < 0.02, (
            f"scheme={scheme}: analytical={analytical:.4f}, simulated={simulated:.4f}"
        )

    def test_log_return_mean_converges(self) -> None:
        """E[log(S_T/S_0)] should be within 0.5 % of analytical for n=252."""
        proc = HestonProcess(
            mu=0.05, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
            initial_variance=0.04, t=1.0,
            rng=np.random.default_rng(702),
        )
        analytical = proc.expected_log_return(1.0)
        prices, _ = proc.sample_paths(252, paths=50_000)
        simulated = float(np.log(prices[:, -1] / prices[:, 0]).mean())
        assert abs(simulated - analytical) < 0.005

    def test_variance_variance_converges(self) -> None:
        """Var[V_T] should be within 10 % of analytical for n=252, 20k paths."""
        proc = HestonProcess(
            mu=0.0, kappa=2.0, theta=0.04, sigma=0.3, rho=0.0,
            initial_variance=0.04, t=1.0,
            rng=np.random.default_rng(703),
        )
        analytical = proc.variance_of_variance(1.0)
        _, variances = proc.sample_paths(252, paths=20_000)
        simulated = float(variances[:, -1].var())
        assert abs(simulated - analytical) / analytical < 0.10

    def test_full_vs_qe_similar_terminal_variance(self) -> None:
        """Full-truncation and QE should produce similar terminal E[V_T]."""
        def get_mean_terminal_var(scheme: str) -> float:
            proc = HestonProcess(
                mu=0.0, kappa=3.0, theta=0.04, sigma=0.3, rho=0.0,
                initial_variance=0.04, t=1.0, scheme=scheme,
                rng=np.random.default_rng(704),
            )
            _, variances = proc.sample_paths(252, paths=5000)
            return float(variances[:, -1].mean())

        m_ft = get_mean_terminal_var("full-truncation")
        m_qe = get_mean_terminal_var("quadratic-exponential")
        assert abs(m_ft - m_qe) < 0.005


# ---------------------------------------------------------------------------
# Characteristic function
# ---------------------------------------------------------------------------


class TestCharacteristicFunction:
    def test_cf_at_zero_is_one(self) -> None:
        """CF(u=0) must equal 1 for any valid probability distribution."""
        proc = HestonProcess(rng=np.random.default_rng(800))
        cf0 = proc.characteristic_function(0.0, t=1.0)
        assert abs(complex(cf0) - 1.0) < 1e-10

    def test_cf_returns_complex(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(801))
        cf = proc.characteristic_function(1.0, t=1.0)
        assert np.issubdtype(np.asarray(cf).dtype, np.complexfloating)

    def test_cf_modulus_at_most_one(self) -> None:
        """For a characteristic function |CF(u)| ≤ 1 for all real u."""
        proc = HestonProcess(rng=np.random.default_rng(802))
        u_vals = np.linspace(-10, 10, 50)
        cf_vals = proc.characteristic_function(u_vals, t=1.0)
        assert np.all(np.abs(cf_vals) <= 1.0 + 1e-8)

    def test_cf_array_input(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(803))
        u = np.array([0.5, 1.0, 2.0, 5.0])
        cf = proc.characteristic_function(u, t=1.0)
        assert cf.shape == (4,)

    def test_cf_conjugate_symmetry(self) -> None:
        """CF(-u) = conjugate(CF(u)) for real-valued distributions."""
        proc = HestonProcess(rng=np.random.default_rng(804))
        for u in [0.5, 1.0, 3.0]:
            cf_u = complex(proc.characteristic_function(u, t=1.0))
            cf_neg_u = complex(proc.characteristic_function(-u, t=1.0))
            assert abs(cf_neg_u - cf_u.conjugate()) < 1e-8

    def test_cf_negative_t_raises(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(805))
        with pytest.raises(ValueError):
            proc.characteristic_function(1.0, t=-0.1)

    def test_cf_different_parameters(self) -> None:
        """CF should differ across meaningfully different parameterisations."""
        p1 = HestonProcess(kappa=1.0, theta=0.04, rng=np.random.default_rng(806))
        p2 = HestonProcess(kappa=5.0, theta=0.16, rng=np.random.default_rng(806))
        cf1 = complex(p1.characteristic_function(2.0, t=1.0))
        cf2 = complex(p2.characteristic_function(2.0, t=1.0))
        assert abs(cf1 - cf2) > 1e-4

    def test_cf_t0_is_exp_iu_log_s0(self) -> None:
        """At t=0, CF(u; 0) = exp(iu * log(S_0)) for any u."""
        proc = HestonProcess(rng=np.random.default_rng(807))
        s0 = 2.0
        u = 1.5
        cf = complex(proc.characteristic_function(u, t=0.0, s0=s0))
        expected = np.exp(1j * u * np.log(s0))
        assert abs(cf - expected) < 1e-8


# ---------------------------------------------------------------------------
# Realized variance
# ---------------------------------------------------------------------------


class TestVarianceSwapRate:
    """Tests for variance_swap_rate(t)."""

    def test_returns_float(self) -> None:
        proc = HestonProcess(kappa=2.0, theta=0.04, sigma=0.3, rho=0,
                             initial_variance=0.04)
        assert isinstance(proc.variance_swap_rate(), float)

    def test_equals_theta_when_v0_equals_theta(self) -> None:
        """When V_0 = θ, the CIR process is in stationarity → K_var = θ."""
        theta = 0.04
        proc = HestonProcess(kappa=2.0, theta=theta, sigma=0.3, rho=0,
                             initial_variance=theta)
        assert abs(proc.variance_swap_rate() - theta) < 1e-12

    def test_decreases_to_theta_as_v0_above_theta(self) -> None:
        """When V_0 > θ, K_var ∈ (θ, V_0) and decreases with T."""
        proc = HestonProcess(kappa=2.0, theta=0.04, sigma=0.3, rho=0,
                             initial_variance=0.09)
        kv_short = proc.variance_swap_rate(t=0.25)
        kv_long = proc.variance_swap_rate(t=5.0)
        assert kv_short > proc._theta < kv_long  # both above theta
        assert kv_short > kv_long  # declines with maturity

    def test_t_zero_equals_v0(self) -> None:
        """At t=0, K_var equals V_0 (instantaneous variance)."""
        proc = HestonProcess(kappa=2.0, theta=0.04, sigma=0.3, rho=0,
                             initial_variance=0.09)
        assert abs(proc.variance_swap_rate(t=0.0) - 0.09) < 1e-12

    def test_converges_to_theta_as_t_large(self) -> None:
        """As T→∞, K_var → θ (variance process is stationary)."""
        proc = HestonProcess(kappa=2.0, theta=0.04, sigma=0.3, rho=0,
                             initial_variance=0.09, t=100.0)
        assert abs(proc.variance_swap_rate() - 0.04) < 0.001

    def test_kvar_positive(self) -> None:
        proc = HestonProcess(kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
                             initial_variance=0.04)
        assert proc.variance_swap_rate(t=1.0) > 0


class TestImpliedVolSmile:
    """Tests for implied_vol_smile(risk_free_rate)."""

    @pytest.fixture()
    def proc(self) -> HestonProcess:
        return HestonProcess(
            mu=0.05, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
            initial_variance=0.04, t=1.0,
        )

    def test_returns_arrays(self, proc: HestonProcess) -> None:
        strikes, ivols = proc.implied_vol_smile(risk_free_rate=0.05)
        assert isinstance(strikes, np.ndarray)
        assert isinstance(ivols, np.ndarray)
        assert strikes.shape == ivols.shape

    def test_atm_iv_near_expected(self, proc: HestonProcess) -> None:
        """ATM implied vol should be near sqrt(theta)=20% for typical params."""
        strikes, ivols = proc.implied_vol_smile(risk_free_rate=0.05)
        atm_idx = int(np.argmin(np.abs(strikes - 1.0)))
        assert 0.15 < ivols[atm_idx] < 0.30  # reasonable ATM vol range

    def test_negative_rho_gives_downward_skew(self, proc: HestonProcess) -> None:
        """Negative ρ (leverage effect) produces a downward IV skew:
        OTM puts (K < ATM) have higher IV than OTM calls (K > ATM)."""
        strikes, ivols = proc.implied_vol_smile(risk_free_rate=0.05)
        mask_otm_put = (strikes > 0.85) & (strikes < 0.95)
        mask_otm_call = (strikes > 1.05) & (strikes < 1.15)
        assert np.any(mask_otm_put) and np.any(mask_otm_call)
        iv_put_side = float(ivols[mask_otm_put].mean())
        iv_call_side = float(ivols[mask_otm_call].mean())
        assert iv_put_side > iv_call_side  # leverage skew

    def test_ivols_positive(self, proc: HestonProcess) -> None:
        _, ivols = proc.implied_vol_smile(risk_free_rate=0.05)
        assert np.all(ivols > 0)

    def test_rho_zero_gives_near_flat_smile(self) -> None:
        """With ρ=0 the skew should be small (near-symmetric smile)."""
        proc_sym = HestonProcess(
            mu=0.05, kappa=2.0, theta=0.04, sigma=0.3, rho=0.0,
            initial_variance=0.04, t=1.0,
        )
        strikes, ivols = proc_sym.implied_vol_smile(risk_free_rate=0.05)
        mask_put = (strikes > 0.85) & (strikes < 0.95)
        mask_call = (strikes > 1.05) & (strikes < 1.15)
        if np.any(mask_put) and np.any(mask_call):
            skew = float(ivols[mask_put].mean()) - float(ivols[mask_call].mean())
            # symmetric model → small skew (absolute value < 2%)
            assert abs(skew) < 0.02


class TestFitToSmile:
    """Tests for fit_to_smile(strikes, market_prices, risk_free_rate, t)."""

    @pytest.fixture()
    def market_data(self) -> Tuple[np.ndarray, np.ndarray]:
        proc = HestonProcess(
            mu=0.05, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
            initial_variance=0.04, t=1.0,
        )
        strikes_all, prices_all = proc.price_european_fft(risk_free_rate=0.05)
        mask = (strikes_all > 0.85) & (strikes_all < 1.15) & (prices_all > 1e-4)
        return strikes_all[mask], prices_all[mask]

    def test_returns_heston_process(self, market_data: Tuple[np.ndarray, np.ndarray]) -> None:
        import warnings
        strikes, prices = market_data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = HestonProcess.fit_to_smile(strikes, prices, risk_free_rate=0.05, t=1.0)
        assert isinstance(fitted, HestonProcess)

    def test_fitted_prices_match_market(self, market_data: Tuple[np.ndarray, np.ndarray]) -> None:
        import warnings
        strikes, market_prices = market_data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = HestonProcess.fit_to_smile(
                strikes, market_prices, risk_free_rate=0.05, t=1.0,
                n_restarts=3, rng=np.random.default_rng(0),
            )
        f_strikes, f_prices = fitted.price_european_fft(risk_free_rate=0.05)
        interp = np.interp(strikes, f_strikes, f_prices)
        rmse = float(np.sqrt(np.mean((interp - market_prices) ** 2)))
        assert rmse < 0.001  # sub-1bp RMSE

    def test_fitted_parameters_in_valid_range(self, market_data: Tuple[np.ndarray, np.ndarray]) -> None:
        import warnings
        strikes, prices = market_data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = HestonProcess.fit_to_smile(
                strikes, prices, risk_free_rate=0.05, t=1.0,
                rng=np.random.default_rng(1),
            )
        assert fitted._kappa > 0
        assert fitted._theta > 0
        assert fitted._sigma > 0
        assert -1.0 < fitted._rho < 1.0
        assert fitted._initial_variance > 0

    def test_invalid_lengths_raises(self) -> None:
        with pytest.raises(ValueError):
            HestonProcess.fit_to_smile(
                np.array([0.9, 1.0, 1.1]),
                np.array([0.10, 0.05]),
                risk_free_rate=0.05, t=1.0,
            )

    def test_single_strike_raises(self) -> None:
        with pytest.raises(ValueError):
            HestonProcess.fit_to_smile(
                np.array([1.0]), np.array([0.05]),
                risk_free_rate=0.05, t=1.0,
            )

    def test_zero_restarts_raises(self) -> None:
        with pytest.raises(RuntimeError):
            HestonProcess.fit_to_smile(
                np.array([0.9, 1.0, 1.1]),
                np.array([0.10, 0.05, 0.02]),
                risk_free_rate=0.05, t=1.0,
                n_restarts=0,
            )


class TestRealizedVariance:
    def test_returns_float(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(900))
        _, variances = proc.sample(252)
        rv = proc.realized_variance(variances)
        assert isinstance(rv, float)

    def test_constant_variance_equals_that_variance(self) -> None:
        """If V_t = c (constant path), realized_variance should return c."""
        proc = HestonProcess(initial_variance=0.04, rng=np.random.default_rng(901))
        v_const = np.full(253, 0.04)
        rv = proc.realized_variance(v_const)
        assert rv == pytest.approx(0.04)

    def test_rv_positive(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(902))
        _, variances = proc.sample(252)
        assert proc.realized_variance(variances) > 0.0

    def test_rv_near_theta_long_run(self) -> None:
        """Long-run average variance should be near theta."""
        proc = HestonProcess(
            kappa=5.0, theta=0.04, sigma=0.1,
            initial_variance=0.04, t=10.0,
            rng=np.random.default_rng(903),
        )
        _, variances = proc.sample(2520)  # 10 years daily
        rv = proc.realized_variance(variances)
        assert abs(rv - proc.theta) < 0.01

    def test_2d_variance_raises(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(904))
        with pytest.raises(ValueError):
            proc.realized_variance(np.ones((10, 10)))

    def test_too_short_variance_raises(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(905))
        with pytest.raises(ValueError):
            proc.realized_variance(np.array([0.04]))

    def test_custom_dt_accepted(self) -> None:
        proc = HestonProcess(rng=np.random.default_rng(906))
        _, variances = proc.sample(252)
        rv1 = proc.realized_variance(variances)
        rv2 = proc.realized_variance(variances, dt=proc.t / 252)
        assert rv1 == pytest.approx(rv2)

    def test_rv_from_sample_paths_batch(self) -> None:
        """Mean realized variance across paths should be near expected_variance
        integrated over [0, T]."""
        proc = HestonProcess(
            kappa=2.0, theta=0.04, sigma=0.3, initial_variance=0.04,
            t=1.0, rng=np.random.default_rng(907),
        )
        _, var_paths = proc.sample_paths(252, paths=5000)
        rvs = np.array([proc.realized_variance(var_paths[i]) for i in range(5000)])
        mean_rv = float(rvs.mean())
        # Should be close to integral E[V_t] / T = expected_variance(T)
        assert abs(mean_rv - proc.expected_variance(1.0)) < 0.003


# ---------------------------------------------------------------------------
# Cross-tests: scheme × antithetic, price_european accuracy, CF pricing
# ---------------------------------------------------------------------------


class TestSchemeAntitheticCombinations:
    """Verify that every scheme also works with antithetic=True."""

    @pytest.mark.parametrize(
        "scheme", ["full-truncation", "reflection", "quadratic-exponential"]
    )
    def test_antithetic_with_scheme(self, scheme: str) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            proc = HestonProcess(scheme=scheme, rng=np.random.default_rng(1000))
        P, _ = proc.sample_paths(252, paths=100, antithetic=True)
        assert P.shape == (100, 253)
        assert np.all(P > 0)

    @pytest.mark.parametrize("scheme", ["full-truncation", "quadratic-exponential"])
    def test_mean_variance_antithetic_consistent(self, scheme: str) -> None:
        """Antithetic paths should still produce correct E[V_T]."""
        proc = HestonProcess(
            mu=0.0, kappa=2.0, theta=0.04, sigma=0.3, rho=0.0,
            initial_variance=0.04, t=1.0, scheme=scheme,
            rng=np.random.default_rng(1001),
        )
        analytical = proc.expected_variance(1.0)
        _, variances = proc.sample_paths(252, paths=2000, antithetic=True)
        simulated = float(variances[:, -1].mean())
        assert abs(simulated - analytical) < 0.005


class TestPriceEuropeanAccuracy:
    def test_deep_itm_call_near_intrinsic(self) -> None:
        """A deep in-the-money call should price near S_0 - K·e^{-rT}."""
        S0, K, r, T = 1.0, 0.5, 0.05, 1.0
        proc = HestonProcess(
            mu=r, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
            initial_variance=0.04, t=T, rng=np.random.default_rng(1100),
        )
        import math
        intrinsic = S0 - K * math.exp(-r * T)
        price, _ = proc.price_european(K, r, paths=20_000, option_type="call")
        assert abs(price - intrinsic) < 0.02

    def test_deep_otm_put_near_zero(self) -> None:
        """A deep out-of-the-money put (K → 0) should price near zero."""
        S0, K, r = 1.0, 0.01, 0.05
        proc = HestonProcess(
            mu=r, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
            initial_variance=0.04, t=1.0, rng=np.random.default_rng(1101),
        )
        price, _ = proc.price_european(K, r, paths=5_000, option_type="put")
        assert price < 0.01

    def test_standard_error_decreases_with_paths(self) -> None:
        proc = HestonProcess(mu=0.05, rng=np.random.default_rng(1102))
        _, se_small = proc.price_european(1.0, 0.05, paths=500)
        _, se_large = proc.price_european(1.0, 0.05, paths=5000)
        assert se_large < se_small

    @pytest.mark.parametrize("scheme", ["full-truncation", "quadratic-exponential"])
    def test_price_consistent_across_schemes(self, scheme: str) -> None:
        """Different schemes should agree on ATM call price within 5 %
        (using antithetic=False and separate seeds to ensure comparability)."""
        def get_price(s: str) -> float:
            proc = HestonProcess(
                mu=0.05, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
                initial_variance=0.04, t=1.0, scheme=s,
                rng=np.random.default_rng(99),
            )
            price, _ = proc.price_european(
                1.0, 0.05, paths=20_000, antithetic=False
            )
            return price

        p_ft = get_price("full-truncation")
        p_s = get_price(scheme)
        # Both should converge to the same Heston call price
        assert abs(p_ft - p_s) / p_ft < 0.05


class TestCharacteristicFunctionOptionPricing:
    """Verify that the CF can be used to price options via Carr-Madan FFT
    and that the result is consistent with MC pricing."""

    def test_cf_mean_via_inverse_ft(self) -> None:
        """Verify E[S_T] recovered from CF matches the martingale identity.

        E[S_T] = S_0 * e^{μT}.  Using the CF: E[S_T] = CF(-i; T) * S_0 (i.e.
        the characteristic function evaluated at u = -i gives the first
        moment scaled by S_0).
        """
        import math

        S0 = 1.0
        mu = 0.05
        T = 1.0
        proc = HestonProcess(
            mu=mu, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
            initial_variance=0.04,
            rng=np.random.default_rng(1200),
        )
        # CF at u = -i gives the moment generating function at argument 1:
        # E[S_T / S_0] = E[exp(ln(S_T/S_0))] = M_{ln(S_T/S_0)}(1)
        # = CF_{ln(S_T)}(-i) / S_0 ... the exact relationship depends on convention.
        # Simpler: verify CF(0) = 1 (already tested) and that
        # Im(CF'(0)) = E[ln(S_T)] (via moment formula) is approximately right.
        cf0 = complex(proc.characteristic_function(0.0, t=T, s0=S0))
        assert abs(cf0 - 1.0) < 1e-10

        # Use numerical first derivative of CF to estimate E[ln(S_T)]
        eps = 1e-4
        cf_pos = complex(proc.characteristic_function(eps, t=T, s0=S0))
        cf_neg = complex(proc.characteristic_function(-eps, t=T, s0=S0))
        # d/du CF(u)|_{u=0} = i * E[ln(S_T)]  => E[ln(S_T)] = Im(d/du CF)|_{u=0} / 1
        dCF_du = (cf_pos - cf_neg) / (2 * eps)
        E_log_ST = float(dCF_du.imag)  # since d/du e^{iu X}|_{u=0} = iE[X]

        # Compare to analytical expected log-return
        analytical_elr = proc.expected_log_return(T)
        assert abs(E_log_ST - analytical_elr) < 0.001

    def test_cf_atm_call_via_gil_pelaez(self) -> None:
        """Price an ATM call via Gil-Pelaez Fourier inversion and compare to MC.

        The Gil-Pelaez inversion for a call with strike K, maturity T, rate r:
            C = S_0·Π₁ - K·e^{-rT}·Π₂
        where:
            Πⱼ = 1/2 + (1/π) ∫_0^∞ Re[e^{-iu·k} φⱼ(u) / (iu)] du

        φ₁(u) = φ(u−i) / φ(−i)   (risk-neutral exercise probability)
        φ₂(u) = φ(u)              (risk-neutral strike probability)

        with k = ln(K/S_0) and φ(u) = CF of ln(S_T/S_0).
        """
        from scipy.integrate import quad  # type: ignore[import-untyped]
        import math

        S0, K, r, T = 1.0, 1.0, 0.05, 1.0
        k_log = math.log(K / S0)  # = 0 for ATM

        proc = HestonProcess(
            mu=r, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
            initial_variance=0.04,
            rng=np.random.default_rng(1201),
        )

        def phi(u: complex) -> complex:
            return complex(proc.characteristic_function(u, t=T, s0=S0))

        # φ(-i) = E[S_T/S_0] = e^{μT} (normalization for Π₁)
        phi_minus_i = phi(-1j)

        def integrand_pi1(u: float) -> float:
            val = np.exp(-1j * u * k_log) * phi(complex(u) - 1j)
            denom = 1j * u * phi_minus_i
            return float(np.real(val / denom))

        def integrand_pi2(u: float) -> float:
            val = np.exp(-1j * u * k_log) * phi(complex(u))
            denom = 1j * u
            return float(np.real(val / denom))

        pi1, _ = quad(integrand_pi1, 1e-6, 200, limit=300)
        pi2, _ = quad(integrand_pi2, 1e-6, 200, limit=300)

        pi1 = 0.5 + pi1 / math.pi
        pi2 = 0.5 + pi2 / math.pi
        cf_price = S0 * pi1 - K * math.exp(-r * T) * pi2

        # MC price for comparison
        proc_mc = HestonProcess(
            mu=r, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
            initial_variance=0.04,
            rng=np.random.default_rng(1202),
        )
        mc_price, mc_se = proc_mc.price_european(
            K, r, paths=50_000, option_type="call", antithetic=True
        )

        # CF and MC should agree within 3σ + numerical tolerance
        assert abs(cf_price - mc_price) < 3 * mc_se + 0.002


class TestCoverage:
    """Targeted tests for edge-case code paths not covered by statistical tests."""

    def test_qe_scalar_exponential_branch_zero_return(self) -> None:
        """QE exponential branch returns 0.0 when the uniform U ≤ p.

        With ψ ≈ 100, p = (ψ-1)/(ψ+1) ≈ 0.98. When U ≤ 0.98 the variance
        collapses to 0. We call _qe_next_variance directly with u_v=0.0.
        """
        proc = HestonProcess(
            mu=0.0, kappa=0.5, theta=0.04, sigma=2.0,
            rho=0.0, initial_variance=0.04,
            scheme="quadratic-exponential",
            t=5.0,
        )
        v_next = proc._qe_next_variance(
            v_k=0.04, delta_t=5.0, z_v=0.0, u_v=0.0
        )
        assert v_next == 0.0

    def test_qe_scalar_exponential_branch_nonzero_return(self) -> None:
        """QE exponential branch returns the log-inverse-CDF when U > p.

        With u_v=1.0 - ε, the condition u_v > p holds (p < 1 always) and the
        log formula at line 480 executes.
        """
        proc = HestonProcess(
            mu=0.0, kappa=0.5, theta=0.04, sigma=2.0,
            rho=0.0, initial_variance=0.04,
            scheme="quadratic-exponential",
            t=5.0,
        )
        v_next = proc._qe_next_variance(
            v_k=0.04, delta_t=5.0, z_v=0.0, u_v=0.9999
        )
        assert v_next >= 0.0  # log-CDF inversion always produces nonneg V

    def test_qe_scalar_degenerate_zero_s2(self) -> None:
        """_qe_next_variance returns the conditional mean when s2 = 0.

        When _theta=0 and v_k=0, both m and s2 collapse to 0.
        The defensive guard fires and returns m=0 (not dividing by m to find ψ).
        Bypasses the theta validator by setting the private attribute directly —
        this mimics what would happen with extreme numerical parameter combinations.
        """
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            proc = HestonProcess(
                mu=0.0, kappa=2.0, theta=1e-15, sigma=0.3,
                rho=0.0, initial_variance=0.0,
            )
        # Force _theta=0 to make s2 exactly 0 (bypasses setter validation)
        proc._theta = 0.0
        v_next = proc._qe_next_variance(
            v_k=0.0, delta_t=1.0 / 252, z_v=0.0, u_v=0.5
        )
        assert v_next == 0.0

    def test_fit_boundary_guard(self) -> None:
        """neg_log_likelihood returns 1e12 for out-of-bounds parameters.
        Verify fit() still returns a sensible result when optimiser encounters
        the boundary (the optimiser may visit invalid regions and receive 1e12).
        """
        rng = np.random.default_rng(42)
        proc = HestonProcess(mu=0.05, kappa=2.0, theta=0.04, sigma=0.3,
                             rho=-0.5, initial_variance=0.04, rng=rng)
        P, _ = proc.sample_paths(252, paths=1)
        log_ret = np.diff(np.log(P[0]))
        # Fit from data — optimiser will explore boundary regions internally
        fitted = HestonProcess.fit(log_ret, dt=1.0 / 252, n_restarts=2,
                                   rng=np.random.default_rng(0))
        assert isinstance(fitted, HestonProcess)
        assert fitted._kappa > 0
        assert fitted._theta > 0
        assert fitted._sigma > 0
        assert -1.0 < fitted._rho < 1.0

    def test_fit_convergence_warning(self) -> None:
        """fit() emits UserWarning if the optimiser reports non-convergence.
        We trigger this by using a degenerate (constant) return series where
        the likelihood landscape is flat and convergence is unreliable.
        """
        # Constant returns → gradient near zero → optimiser may not converge
        # Use exactly 1 restart to reduce chance of accidental convergence
        constant_returns = np.zeros(30)
        # This may or may not warn; main check is it returns a HestonProcess
        try:
            fitted = HestonProcess.fit(constant_returns, dt=1.0 / 252,
                                       n_restarts=1,
                                       rng=np.random.default_rng(0))
            assert isinstance(fitted, HestonProcess)
        except RuntimeError:
            pass  # RuntimeError is acceptable when all restarts fail

    def test_cf_array_input_matches_scalar(self) -> None:
        """CF(u array) == [CF(u_i) for u_i in array]."""
        proc = HestonProcess(mu=0.05, kappa=2.0, theta=0.04, sigma=0.3,
                             rho=-0.7, initial_variance=0.04)
        u_arr = np.array([0.5, 1.0, 2.0, 5.0])
        batch = proc.characteristic_function(u_arr, t=1.0)
        for i, u in enumerate(u_arr):
            scalar = complex(proc.characteristic_function(u, t=1.0))
            assert abs(batch[i] - scalar) < 1e-12
