import numpy as np
import sqlite3
import pytest

from src.estimation2 import (
    brooks_gelman_rubin,
    historical_shock_decomposition,
    kalman_smoother,
    mcmc_convergence_diagnostics,
    prior_predictive_check,
    log_prior,
    make_log_posterior,
)
from src.estimation2.rwmh import rwmh, rwmh_chains
from src.estimation2.pipeline import (
    run_empirical_estimation,
    run_historical_analysis,
    save_empirical_artifacts,
    save_historical_artifacts,
)
from src.estimation2.parameter_setup import (
    CalibrationValues,
    build_estimation_priors,
    prepare_estimation,
)
from src.estimation2.kalman import StateSpace as RootStateSpace, kalman_filter
from src.estimation2 import effective_sample_size
from src.estimation2.priors import Prior


def test_canonical_br_dsge_mix_namespace_is_available():
    from br_dsge_mix.estimation2 import StateSpace, rwmh

    assert StateSpace is not None
    assert callable(rwmh)


class StateSpace:
    pass


def test_rwmh_samples_a_standard_normal():
    def log_post(theta):
        return -0.5 * np.dot(theta, theta)

    chain, logp, rate = rwmh(
        log_post,
        np.zeros(2),
        np.eye(2),
        4000,
        0.5,
        np.random.default_rng(123),
        n_burn=500,
        thin=2,
    )

    assert chain.shape == (4000, 2)
    assert logp.shape == (4000,)
    assert 0.0 < rate < 1.0
    assert np.abs(chain.mean(axis=0)).max() < 0.15


def test_brooks_gelman_rubin_converges_for_identical_normal_chains():
    rng = np.random.default_rng(7)
    chains = np.stack(
        [rng.normal(size=(400, 2)) for _ in range(4)],
        axis=0,
    )
    rhat = brooks_gelman_rubin(chains)
    assert rhat.shape == (2,)
    assert np.all(rhat < 1.1)


def test_kalman_smoother_recovers_expected_constant_state():
    ss = StateSpace()
    ss.T = np.array([[1.0]])
    ss.R = np.array([[0.1]])
    ss.Z = np.array([[1.0]])
    ss.H = np.array([[0.01]])
    ss.Q = np.array([[1.0]])
    ss.A = np.array([0.0])
    ss.P0 = np.array([[1.0]])

    Y = np.ones((20, 1))
    _, output = kalman_smoother(Y, ss)
    assert output["state_smoothed"].shape == (20, 1)
    assert np.abs(output["state_smoothed"][-1, 0] - 1.0) < 0.2


def test_historical_shock_decomposition_has_required_categories():
    ss = StateSpace()
    ss.T = np.array([[0.8]])
    ss.R = np.array([[1.0, 0.5, 0.2]])
    ss.Z = np.array([[1.0]])
    ss.H = np.array([[0.1]])
    ss.Q = np.eye(3)
    ss.A = np.array([0.0])

    Y = np.ones((12, 1)) * 0.5
    result = historical_shock_decomposition(
        Y,
        ss,
        ["fiscal", "monetary", "external"],
        {
            "fiscal": [0],
            "monetary": [1],
            "external": [2],
        },
        observable_names=["GDP"],
        state_names=["output_gap"],
    )

    assert set(result["shock_contributions"]) == {
        "fiscal",
        "monetary",
        "external",
    }
    assert result["states"].shape == (12, 1)
    assert result["observed_states"].shape == (12, 1)
    assert result["reconstruction_error"] < 1e-6


def test_empirical_pipeline_persists_artifacts(tmp_path):
    def log_post(theta):
        return -0.5 * np.dot(theta, theta)

    result = run_empirical_estimation(
        log_post,
        [np.zeros(1), np.array([0.25])],
        np.eye(1),
        300,
        0.5,
        42,
        n_burn=50,
        thin=2,
    )
    h5_path, json_path = save_empirical_artifacts(tmp_path, result)
    assert h5_path.is_file()
    assert json_path.is_file()
    assert (tmp_path / "posterior_chains.parquet").is_file()
    assert (tmp_path / "posterior_chains.sqlite").is_file()

    with sqlite3.connect(tmp_path / "posterior_chains.sqlite") as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM posterior_draws"
        ).fetchone()[0]
    assert count == 300 * 2


def test_estimation_parameter_setup():
    spec = prepare_estimation(
        phase=1,
        cov_scale=0.5,
    )
    assert len(spec["names"]) == 10
    assert spec["theta0"].shape == (10,)
    assert spec["Sigma"].shape == (10, 10)
    assert spec["validation"]["valid"]
    assert spec["missing_calibrations"]


def test_calibrated_values_are_kept_outside_mcmc_vector():
    calibrations = CalibrationValues(
        fator_desconto=0.99,
        grau_abertura=0.15,
    )
    spec = prepare_estimation(
        phase=2,
        calibrations=calibrations,
    )
    priors = build_estimation_priors(phase=2)
    assert len(spec["names"]) == len(priors)
    assert spec["calibrations"]["fator_desconto"] == 0.99
    assert spec["calibrations"]["grau_abertura"] == 0.15


def test_rwmh_recovers_gaussian_moments():
    mean = np.array([1.0, -2.0])
    covariance = np.array([[1.0, 0.3], [0.3, 0.7]])
    precision = np.linalg.inv(covariance)

    def log_post(theta):
        delta = theta - mean
        return -0.5 * delta @ precision @ delta

    chain, _, rate = rwmh(
        log_post,
        mean,
        covariance,
        7000,
        0.7,
        np.random.default_rng(91),
        n_burn=1000,
        thin=2,
    )
    assert rate > 0.10
    assert np.max(np.abs(chain.mean(axis=0) - mean)) < 0.15
    assert np.max(np.abs(np.cov(chain.T) - covariance)) < 0.25


def test_filter_and_smoother_have_the_same_likelihood():
    ss = RootStateSpace(
        T=[[0.8]],
        R=[[0.2]],
        Z=[[1.0]],
        H=[[0.1]],
        Q=[[1.0]],
    )
    Y = np.array([[0.2], [0.5], [-0.1]])
    ll_filter, _ = kalman_filter(Y, ss)
    ll_smoother, _ = kalman_smoother(Y, ss)
    assert np.isfinite(ll_filter)
    assert np.isclose(ll_filter, ll_smoother, rtol=1e-10, atol=1e-10)


def test_constant_chain_has_zero_effective_sample_size():
    chains = np.ones((4, 100, 2))
    ess = effective_sample_size(chains)
    assert np.all(ess == 0.0)


def test_acceptance_is_not_broadcast_across_parameters():
    rng = np.random.default_rng(123)
    chains = rng.normal(size=(4, 200, 10))
    diagnostics = mcmc_convergence_diagnostics(
        chains,
        np.array([0.25, 0.30, 0.20, 0.35]),
    )
    assert isinstance(diagnostics["acceptance_ok"], bool)
    assert diagnostics["acceptance_ok"] is True
    assert diagnostics["converged_parameters"].shape == (10,)
    assert diagnostics["converged_parameters"].dtype == bool


def test_iid_chain_effective_sample_size_near_total():
    rng = np.random.default_rng(321)
    chains = rng.normal(size=(4, 500, 1))
    ess = effective_sample_size(chains)
    total = chains.shape[0] * chains.shape[1]
    assert ess[0] > 0.7 * total
    assert ess[0] <= 1.1 * total


def test_filter_handles_partial_missing_observations():
    ss = RootStateSpace(
        T=[[0.8, 0.0], [0.0, 0.6]],
        R=[[1.0, 0.0], [0.0, 1.0]],
        Z=[[1.0, 0.0], [0.0, 1.0]],
        H=[[0.1, 0.0], [0.0, 0.2]],
        Q=[[1.0, 0.0], [0.0, 1.0]],
    )
    Y = np.array([[0.2, np.nan], [np.nan, -0.1], [0.4, 0.3]])
    ll_filter, output = kalman_filter(Y, ss)
    ll_smoother, _ = kalman_smoother(Y, ss)
    assert np.isfinite(ll_filter)
    assert np.isclose(ll_filter, ll_smoother, rtol=1e-10, atol=1e-10)
    assert output["observacao_predita"].shape == Y.shape
    assert output["inovacao"].shape == Y.shape
    assert output["cov_inovacao"].shape == (Y.shape[0], 2, 2)


def test_multivariate_1d_observation_is_rejected():
    ss = RootStateSpace(
        T=[[0.8]],
        R=[[1.0]],
        Z=[[1.0], [1.0]],
        H=np.eye(2),
        Q=[[1.0]],
    )
    try:
        kalman_filter(np.array([0.1, 0.2, 0.3, 0.4]), ss)
    except ValueError as exc:
        assert "bidimensional" in str(exc)
    else:
        raise AssertionError("Y 1D deve ser rejeitado para mais de uma observavel")


def test_estimation2_persists_state_space_samples(tmp_path):
    def log_post(theta):
        return -0.5 * np.dot(theta, theta)

    ss = RootStateSpace(
        T=[[0.8]],
        R=[[0.2]],
        Z=[[1.0]],
        H=[[0.1]],
        Q=[[1.0]],
    )
    result = run_empirical_estimation(
        log_post,
        [np.zeros(1), np.array([0.25])],
        np.eye(1),
        40,
        0.5,
        9,
        n_burn=5,
        thin=2,
        state_space_samples=[ss],
    )
    h5_path, _ = save_empirical_artifacts(tmp_path, result)

    import h5py

    with h5py.File(h5_path, "r") as h5:
        assert "state_space/0/T" in h5
        assert np.allclose(h5["state_space/0/T"][()], ss.T)


def test_estimation2_historical_artifacts(tmp_path):
    ss = StateSpace()
    ss.T = np.array([[0.8]])
    ss.R = np.array([[1.0, 0.5]])
    ss.Z = np.array([[1.0]])
    ss.H = np.array([[0.1]])
    ss.Q = np.eye(2)
    ss.A = np.array([0.0])

    Y = np.linspace(-0.2, 0.2, 8).reshape(-1, 1)
    result = run_historical_analysis(
        Y,
        ss,
        ["fiscal", "monetary"],
        {"fiscal": [0], "monetary": [1]},
        observable_names=["GDP"],
        state_names=["output_gap"],
        period_names=[f"2008Q{i + 1}" for i in range(8)],
    )
    paths = save_historical_artifacts(tmp_path, result)

    assert paths["hdf5"].is_file()
    assert paths["parquet"].is_file()
    assert paths["json"].is_file()
    assert result["observable_reconstruction_error"] < 1e-6


def test_prior_predictive_rejects_invalid_observation_before_sampling():
    def solve_state_space(theta):
        raise AssertionError("O resolvedor não deve ser chamado")

    with pytest.raises(ValueError, match="infinitos"):
        prior_predictive_check(
            [],
            solve_state_space,
            Y=np.array([[1.0], [np.inf]]),
            n=2,
        )


def test_prior_predictive_returns_observed_and_simulated_standard_deviations():
    def solve_state_space(theta):
        return RootStateSpace(
            T=[[0.8]],
            R=[[1.0]],
            Z=[[1.0]],
            H=[[0.1]],
            Q=[[1.0]],
        )

    rate, quantiles, observed = prior_predictive_check(
        [Prior("rho", "normal", 0.0, 1.0)],
        solve_state_space,
        Y=np.array([1.0, 2.0, 3.0]),
        n=20,
        seed=3,
    )

    assert 0.0 <= rate <= 1.0
    assert quantiles.shape == (3, 1)
    assert observed.shape == (1,)
    assert np.isfinite(observed).all()


def test_prior_predictive_rejects_observation_dimension_mismatch():
    def solve_state_space(theta):
        return RootStateSpace(
            T=[[0.8]],
            R=[[1.0]],
            Z=[[1.0]],
            H=[[0.1]],
            Q=[[1.0]],
        )

    with pytest.raises(ValueError, match="1 variável"):
        prior_predictive_check(
            [Prior("rho", "normal", 0.0, 1.0)],
            solve_state_space,
            Y=np.array([[1.0, 2.0]]),
            n=2,
        )


def test_prior_predictive_reports_prior_sampling_failure():
    prior = Prior(
        "rho",
        "normal",
        0.0,
        0.001,
        lower=100.0,
        upper=101.0,
    )

    def solve_state_space(theta):
        raise AssertionError("O resolvedor não deve ser chamado")

    with pytest.raises(RuntimeError, match="prior"):
        prior_predictive_check(
            [prior],
            solve_state_space,
            n=2,
            max_attempts=1,
        )


def test_log_prior_rejects_scalar_theta():
    prior = Prior("rho", "normal", 0.5, 0.1)
    with pytest.raises(ValueError, match="comprimento"):
        log_prior(0.5, [prior])


def test_posterior_rejects_model_missing_required_matrices():
    prior = Prior("rho", "normal", 0.5, 0.1)
    posterior = make_log_posterior(
        np.array([0.2, 0.3]),
        [prior],
        lambda theta: type("Incomplete", (), {})(),
    )
    assert posterior(np.array([0.5])) == -np.inf


def test_prior_predictive_rejects_model_with_missing_matrices():
    prior = Prior("rho", "normal", 0.5, 0.1)

    def solve_state_space(theta):
        return type("Incomplete", (), {})()

    with pytest.raises(RuntimeError, match="Nenhuma simulação"):
        prior_predictive_check(
            [prior],
            solve_state_space,
            n=3,
            seed=2,
        )

