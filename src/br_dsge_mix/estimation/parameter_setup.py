"""Modulo 3: especificacao de priors e parametros calibrados para o FR-07.

Fluxo de configuracao:
priors -> theta0 -> Sigma -> resolvedor DSGE -> log-posterior -> MCMC

- CalibrationValues guarda parâmetros fixos fora de theta;
- build_estimation_priors(phase) monta listas cumulativas de priors para as fases 1, 2 e 3;
- build_initial_theta, build_initial_covariance e validate_estimation_specification constroem e validam theta0 e Sigma;
- prepare_estimation consolida a configuração do FR-07.

As fases sao cumulativas:
- fase 1: identificacao basica do modelo;
- fase 2: fase 1 mais rigidez real e nominal;
- fase 3: fases 1 e 2 mais regra fiscal e economia aberta.

Os parametros calibrados sao mantidos fixos fora do vetor theta do MCMC.
Os valores abaixo sao exemplos iniciais e devem ser ajustados conforme a
modelagem, os dados e a identificacao econometrica do Modulo 2.

A ordem em `priors`, `theta0`, `names` e `Sigma` deve ser sempre identica.
Alterar essa ordem exige alterar o resolvedor `solve_state_space(theta)` na
mesma posicao.

A funcao `prepare_estimation()` retorna os priors, o ponto inicial, a matriz
de covariancia da proposta e os valores calibrados nesta configuracao:

-----------
Entradas:
- CalibrationValues: parametros economicos fixos fora do MCMC (calibrados)
- build_estimation_priors: lista de priors cumulativos por fase (1, 2 ou 3)
- build_estimation_theta(priors): ponto inicial do MCMC com a media de cada prior (list[Prior])
- build_estimation_covariance(priors, cov_scale=1.0): matriz diagonal da proposta MCMC (list[Prior], float)
- validate_estimation_specification(priors, theta0, Sigma): valida dimensoes, finitude e covariancia positiva definida (list[Prior], np.ndarray, np.ndarray)
- prepare_estimation(phase=1, cov_scale=1.0, calibrations=None): retorna a configuracao completa de estimacao (int, float, CalibrationValues | None)

Saidas:
- build_estimation_priors: list[Prior]
- build_initial_theta: np.ndarray (1D)
- build_initial_covariance: np.ndarray (2D)
- validate_estimation_specification (dict com valid, dimension, names)
- prepare_estimation: dict:
{
    "phase": 2,                            # fase usada na configuração
    "names": [...],                        # lista com nomes dos parametros, na mesma ordem do vetor theta
    "priors": [...],                       # lista dos priors, contendo familia, media, desvio-padrao e limites
    "theta0": np.ndarray,                  # vetor inicial do MCMC, com a media dos priors
    "Sigma": np.ndarray,                   # matriz diagonal da covariancia da proposta
    "initial_jitter": np.ndarray,          # diagonal de Sigma, usada como variancia inicial
    "calibrations": {...},                 # parametros fixados fora do MCMC
    "missing_calibrations": [...],         # calibracoes sem valor fornecido
    "validation": {...},                   # dimensoes, finitude e positividade
}
----------

FUNCOES E SIMBOLOS REFERENCIADOS:
- Usa Prior (de priors) e expe CalibrationValues, build_estimation_priors,
  build_initial_theta, build_initial_covariance, build_parameter_names,
  validate_estimation_specification e prepare_estimation
- Deve constar em outro modulo: solve_state_space(theta) (consumindo theta0, priors e
  CalibrationValues) e o ajuste das calibracoes/priors ao modelo final[cite: 7]

"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .priors import Prior


@dataclass(frozen=True)
class CalibrationValues:
    """Parametros mantidos fixos fora do vetor estimado pelo MCMC.

Os valores devem ser fornecidos ao resolvedor DSGE pelas equipes de dados e
modelagem. Este modulo nao define ou estima essas calibracoes economicas.
"""

    fator_desconto: float | None = None
    participacao_capital: float | None = None
    depreciacao: float | None = None
    peso_precos_administrados: float | None = None
    meta_inflacao: float | np.ndarray | None = None
    razao_gasto_pib: float | None = None
    razao_divida_pib: float | None = None
    razao_primario_pib: float | None = None
    grau_abertura: float | None = None

    def as_dict(self) -> dict:
        return {
            "fator_desconto": self.fator_desconto,
            "participacao_capital": self.participacao_capital,
            "depreciacao": self.depreciacao,
            "peso_precos_administrados": self.peso_precos_administrados,
            "meta_inflacao": self.meta_inflacao,
            "razao_gasto_pib": self.razao_gasto_pib,
            "razao_divida_pib": self.razao_divida_pib,
            "razao_primario_pib": self.razao_primario_pib,
            "grau_abertura": self.grau_abertura,
        }


def _phase_one_priors() -> list[Prior]:
    # Identificacao basica: parametros fundamentais da Phillips, Taylor e choques.
    # A ordem desta lista define a ordem inicial do vetor theta.
    return [
        Prior("kappa", "normal", 0.5, 0.15, 0.0, np.inf),
        Prior("taylor_inflacao", "normal", 1.5, 0.25, 1.0, np.inf),
        Prior("taylor_hiato", "normal", 0.125, 0.05),
        Prior("rho_selic", "beta", 0.75, 0.10, 0.0, 1.0),
        Prior("rho_fiscal", "beta", 0.5, 0.20, 0.0, 1.0),
        Prior("rho_monetario", "beta", 0.5, 0.20, 0.0, 1.0),
        Prior("rho_externo", "beta", 0.5, 0.20, 0.0, 1.0),
        Prior("sigma_fiscal", "inverse_gamma", 0.5, 0.25, 0.0, np.inf),
        Prior("sigma_monetario", "inverse_gamma", 0.5, 0.25, 0.0, np.inf),
        Prior("sigma_externo", "inverse_gamma", 0.5, 0.25, 0.0, np.inf),
    ]


def _phase_two_priors() -> list[Prior]:
    # Rigidezes reais e nominais acrescentadas apos a identificacao basica.
    return [
        Prior("habito", "beta", 0.7, 0.10, 0.0, 1.0),
        Prior("elasticidade_intertemporal", "normal", 1.5, 0.375, 0.0, np.inf),
        Prior("elasticidade_trabalho", "normal", 2.0, 0.75, 0.0, np.inf),
        Prior("parcela_nao_ricardiana", "beta", 0.3, 0.10, 0.0, 1.0),
        Prior("ajuste_investimento", "normal", 4.0, 1.5, 0.0, np.inf),
        Prior("calvo_precos", "beta", 0.5, 0.10, 0.0, 1.0),
        Prior("indexacao_precos", "beta", 0.5, 0.15, 0.0, 1.0),
        Prior("calvo_salarios", "beta", 0.5, 0.10, 0.0, 1.0),
    ]


def _phase_three_priors() -> list[Prior]:
    # Parametros de regra fiscal e economia aberta da especificacao mais ampla.
    return [
        Prior("resposta_primaria_divida", "gamma", 0.5, 0.25, 0.0, np.inf),
        Prior("resposta_primaria_ciclo", "normal", 0.5, 0.25),
        Prior("persistencia_gasto", "beta", 0.5, 0.20, 0.0, 1.0),
        Prior("persistencia_regra_fiscal", "beta", 0.5, 0.20, 0.0, 1.0),
        Prior("elasticidade_domestico_importado", "gamma", 1.5, 0.50, 0.0, np.inf),
        Prior("sensibilidade_premio_risco_divida", "gamma", 0.5, 0.25, 0.0, np.inf),
    ]


def build_estimation_priors(phase: int = 1) -> list[Prior]:
    """Constroi os priors das fases selecionadas.

As fases sao cumulativas: fase 2 inclui a fase 1 e fase 3 inclui as fases
1 e 2. Somente os valores inteiros 1, 2 e 3 sao aceitos.
"""
    if isinstance(phase, bool) or not isinstance(phase, int):
        raise TypeError("phase deve ser um inteiro")
    if phase not in (1, 2, 3):
        raise ValueError("phase deve ser 1, 2 ou 3")

    # Cada extensao preserva a ordem dos parametros anteriores.
    priors = _phase_one_priors()
    if phase >= 2:
        priors.extend(_phase_two_priors())
    if phase >= 3:
        priors.extend(_phase_three_priors())
    return priors


def build_initial_theta(priors: list[Prior]) -> np.ndarray:
    """Constroi theta0 com a media de cada prior e valida os limites."""
    theta = np.array([p.mean for p in priors], dtype=float)
    for x, p in zip(theta, priors):
        if not (p.lower <= x <= p.upper):
            raise ValueError(
                f"O ponto inicial de '{p.name}' esta fora de seus limites"
            )
    return theta


def build_initial_covariance(
    priors: list[Prior],
    cov_scale: float = 1.0,
) -> np.ndarray:
    """Constroi uma covariancia diagonal da proposta MCMC.

Cada variancia e `(desvio do prior * cov_scale) ** 2`.
Covariancias entre parametros nao sao inferidas neste modulo.
"""
    if isinstance(cov_scale, bool) or not np.isscalar(cov_scale):
        raise TypeError("cov_scale deve ser um escalar")
    cov_scale = float(cov_scale)
    if not np.isfinite(cov_scale) or cov_scale <= 0:
        raise ValueError("cov_scale deve ser positivo e finito")

    scale = np.maximum(
        np.array([p.std for p in priors], dtype=float) * cov_scale,
        1e-8,
    )
    return np.diag(scale**2)


def build_parameter_names(priors: list[Prior]) -> list[str]:
    # Os nomes seguem a posicao correspondente no vetor theta.
    return [p.name for p in priors]


def validate_estimation_specification(
    priors: list[Prior],
    theta0: np.ndarray,
    Sigma: np.ndarray,
) -> dict:
    """Valida dimensoes, finitude e a covariancia positiva definida da proposta.

Esta funcao valida a especificacao numerica do MCMC. Ela nao valida
identificacao econometrica, solucao do modelo ou condicoes de Blanchard-Kahn.
"""
    theta0 = np.asarray(theta0, dtype=float)
    Sigma = np.asarray(Sigma, dtype=float)
    d = len(priors)

    if theta0.shape != (d,):
        raise ValueError(f"theta0 deve ter formato ({d},)")
    if Sigma.shape != (d, d):
        raise ValueError(f"Sigma deve ter formato ({d}, {d})")
    if not np.all(np.isfinite(theta0)):
        raise ValueError("theta0 deve conter apenas valores finitos")
    if not np.all(np.isfinite(Sigma)):
        raise ValueError("Sigma deve conter apenas valores finitos")
    if not np.allclose(Sigma, Sigma.T, rtol=1e-10, atol=1e-12):
        raise ValueError("Sigma deve ser simetrica")
    try:
        np.linalg.cholesky(Sigma)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Sigma deve ser positiva definida") from exc

    for x, p in zip(theta0, priors):
        if not (p.lower <= x <= p.upper):
            raise ValueError(
                f"O ponto inicial de '{p.name}' esta fora de seus limites"
            )

    return {
        "valid": True,
        "dimension": d,
        "names": build_parameter_names(priors),
    }


def prepare_estimation(
    *,
    phase: int = 1,
    cov_scale: float = 1.0,
    calibrations: CalibrationValues | None = None,
) -> dict:
    """Constroi a especificacao completa de estimacao para o FR-07.

O resultado reune priors, vetor inicial, covariancia da proposta, nomes dos
parametros, calibracoes e diagnosticos basicos da configuracao.
"""
    priors = build_estimation_priors(phase)
    theta0 = build_initial_theta(priors)
    Sigma = build_initial_covariance(priors, cov_scale)
    names = build_parameter_names(priors)
    validation = validate_estimation_specification(priors, theta0, Sigma)

    calibrated = (
        CalibrationValues() if calibrations is None else calibrations
    )
    if not isinstance(calibrated, CalibrationValues):
        raise TypeError("calibrations deve ser CalibrationValues")

    missing_calibrations = [
        name
        for name, value in calibrated.as_dict().items()
        if value is None
    ]

    return {
        "phase": phase,
        "names": names,
        "priors": priors,
        "theta0": theta0,
        "Sigma": Sigma,
        "initial_jitter": np.diag(Sigma).copy(),
        "calibrations": calibrated.as_dict(),
        "missing_calibrations": missing_calibrations,
        "validation": validation,
    }
