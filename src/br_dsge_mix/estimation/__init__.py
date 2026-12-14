"""
Modulo 3: API publica do pacote `estimation`.

Este arquivo centraliza os imports dos modulos internos.

Grupos da API:
- diagnosticos R-hat e ESS;
- pipeline de estimacao e arquivos FR-07;
- pipeline historico e arquivos FR-08;
- priors e log-posterior;
- espaco de estados e filtro/suavizador Kalman;
- especificacao de parametros e calibrações;
- RWMH e excecoes especiais.

O namespace recomendado e:

    from estimation import (...)

Quando integrado ao pacote principal, o mesmo conjunto pode ser usado por:

    from br_dsge_mix.estimation import (...)

A lista `__all__` controla os nomes exportados por importacao com `*`.
Cada simbolo continua implementado no modulo interno correspondente.


FUNCOES E SIMBOLOS REFERENCIADOS:
- Reexporta `brooks_gelman_rubin`, `effective_sample_size`, `mcmc_convergence_diagnostics`
  (de `convergence`), `historical_shock_decomposition` (de `historical`),
  `run_empirical_estimation`, `run_historical_analysis`, `save_empirical_artifacts`,
  `save_historical_artifacts`, `export_historical_tables`, `historical_long_table`,
  `historical_shocks_table`, `posterior_point_estimate` (de `pipeline`), `Prior`,
  `log_prior`, `sample_prior` (de `priors`), `make_log_posterior` (de `posterior`),
  `StateSpace`, `kalman_filter` (de `kalman`), `prior_predictive_check` (de
  `diagnostics`), `BlanchardKahnException` (de `exceptions`), `CalibrationValues`,
  `build_estimation_priors`, `build_initial_covariance`, `build_initial_theta`,
  `prepare_estimation`, `validate_estimation_specification` (de `parameter_setup`),
  `rwmh`, `rwmh_chains` (de `rwmh`) e `kalman_smoother` (de `smoother`).
- Nao esta no modulo 3 (deve constar de outro módulo): `solve_state_space` para viabilizar o
  fluxo completo de estimacao e decomposicao historica.

"""

# Diagnosticos R-hat, tamanho efetivo e convergencia conjunta
from .convergence import (
    brooks_gelman_rubin,
    effective_sample_size,
    mcmc_convergence_diagnostics,
)

# Decomposicao historica do espaco de estados para o FR-08
from .historical import historical_shock_decomposition

# Interface principal das rotinas FR-07 e FR-08
from .pipeline import (
    export_historical_tables,
    historical_long_table,
    historical_shocks_table,
    posterior_point_estimate,
    run_empirical_estimation,
    run_historical_analysis,
    save_empirical_artifacts,
)

# Priors e avaliacao da distribuicao bayesiana
from .priors import Prior, log_prior, sample_prior

# Construcao da log-posterior usada pelo MCMC
from .posterior import make_log_posterior

# Estrutura e filtro do modelo linear gaussiano
from .kalman import StateSpace, kalman_filter

# Check preditivo a priori e classificacao de modelos invalidos
from .diagnostics import prior_predictive_check
from .exceptions import BlanchardKahnException

# Configuracao cumulativa de fases, priors e parametros calibrados
from .parameter_setup import (
    CalibrationValues,
    build_estimation_priors,
    build_initial_covariance,
    build_initial_theta,
    prepare_estimation,
    validate_estimation_specification,
)

# Amostragem de uma ou varias cadeias RWMH
from .rwmh import rwmh, rwmh_chains

# Suavizacao Durbin-Koopman usada pelo filtro historico
from .smoother import kalman_smoother

# Persistencia dos artefatos de decomposicao historica
from .pipeline import save_historical_artifacts

# Lista explicita usada por `from estimation import *`
__all__ = [
    "brooks_gelman_rubin",
    "effective_sample_size",
    "run_empirical_estimation",
    "run_historical_analysis",
    "save_empirical_artifacts",
    "save_historical_artifacts",
    "export_historical_tables",
    "historical_long_table",
    "historical_shocks_table",
    "posterior_point_estimate",
    "historical_shock_decomposition",
    "kalman_smoother",
    "mcmc_convergence_diagnostics",
    "rwmh",
    "rwmh_chains",
    "Prior",
    "log_prior",
    "sample_prior",
    "make_log_posterior",
    "StateSpace",
    "kalman_filter",
    "prior_predictive_check",
    "BlanchardKahnException",
    "CalibrationValues",
    "build_estimation_priors",
    "build_initial_covariance",
    "build_initial_theta",
    "prepare_estimation",
    "validate_estimation_specification",
]
