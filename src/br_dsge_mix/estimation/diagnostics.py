"""Modulo 3: diagnosticos preditivos a priori

Fluxo principal:
lista de priors -> amostras de theta -> DSGE-solver ->
covariancia estacionaria -> desvio-padrao das observaveis ->
quantis 5%, 50% e 95%

Valida n, max_attempts e Y (quando informado), sorteia n vetores theta via sample_prior,
chama solve_state_space(theta) e valida StateSpace, confere estabilidade/Lyapunov para covariância
estacionária do estado, calcula covariância das observáveis e extrai os quantis 5%, 50% e 95% dos desvios-padrão simulados.

O objetivo e verificar antes da estimacao se os priors produzem magnitudes
economicas plausiveis para as observaveis. Uma configuracao pode ser
inadequada quando quase todas as amostras produzem:
- falta de determinacao de Blanchard-Kahn;
- modelo nao estacionario;
- covariancias nao finitas;
- covariancias indefinidas ou singularidades.

Quando Y e fornecido, o desvio-padrao observado por variavel e comparado
com a distribuicao dos desvios simulados a priori.


FUNCOES E SIMBOLOS REFERENCIADOS:
- Usa BlanchardKahnException (de exceptions), StateSpace (de kalman) e
  sample_prior (de priors), e expe prior_predictive_check
- Depende externamente de solve_state_space(theta) e, opcionalmente, de Y
- Deve estar em outro modulo: a implementacao de solve_state_space(theta) e a obtencao dos
  dados observados Y

"""

import numpy as np
from scipy.linalg import LinAlgError, solve_discrete_lyapunov

from .exceptions import BlanchardKahnException
from .kalman import StateSpace
from .priors import sample_prior


def prior_predictive_check(
    priors,
    solve_state_space,
    Y=None,
    n=2000,
    seed=0,
    max_attempts=10000,
):
    """Compara desvios observados com desvios simulados a partir dos priors.

Entradas:
- priors: lista de distribuicoes dos parametros estruturais;
- solve_state_space: resolvedor que recebe theta e devolve T, R, Z, H e Q;
- Y: dados observados opcionais no formato vetor ou matriz;
- n: numero de amostras a priori;
- seed: semente usada pelo gerador;
- max_attempts: tentativas para amostrar cada prior dentro dos limites.

Saidas:
- taxa_bk: proporcao rejeitada por solucao ou covariancia invalida;
- quantis: matriz com quantis 5%, 50% e 95% dos desvios simulados;
- desvio_observado: vetor com desvio-padrao observado por variavel,
  ou None quando Y nao foi fornecido.

Cada amostra sorteia theta, resolve o estado estacionario e calcula a
covariancia das observaveis. Simulacoes nao estacionarias ou indefinidas
sao contabilizadas como rejeitadas por Blanchard-Kahn ou covariancia invalida.
"""
    # n deve ser inteiro positivo; booleanos nao sao considerados inteiros.
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
        raise TypeError("n deve ser um inteiro positivo")
    if n <= 0:
        raise ValueError("n deve ser um inteiro positivo")
    if (
        isinstance(max_attempts, (bool, np.bool_))
        or not isinstance(max_attempts, (int, np.integer))
        or max_attempts <= 0
    ):
        raise ValueError("max_attempts deve ser um inteiro positivo")

    desvio_observado = None
    if Y is not None:
        try:
            Y = np.asarray(Y, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("Y deve conter somente valores numéricos") from exc

        if Y.ndim == 0:
            raise ValueError("Y deve ser um vetor ou uma matriz")
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
        elif Y.ndim != 2:
            raise ValueError("Y deve ser um vetor ou uma matriz bidimensional")
        if Y.shape[0] == 0:
            raise ValueError("Y não pode estar vazio")
        if np.any(np.isinf(Y)):
            raise ValueError("Y não pode conter valores infinitos")
        if np.all(np.isnan(Y)):
            raise ValueError("Y não pode conter apenas valores ausentes")
        if np.any(np.all(np.isnan(Y), axis=0)):
            raise ValueError(
                "Todas as observações de pelo menos uma variável são ausentes"
            )

    # Uma mesma semente garante reprodutibilidade das amostras a priori.
    rng = np.random.default_rng(seed)
    n_bk = 0
    desvios = []

    for _ in range(n):
        # theta contem um sorteio independente para cada elemento de priors.
        try:
            theta = sample_prior(priors, rng, max_attempts=max_attempts)
        except RuntimeError as exc:
            raise RuntimeError(
                "Não foi possível gerar uma amostra válida dos priors"
            ) from exc

        try:
            ss = solve_state_space(theta)
        except (
            BlanchardKahnException,
            LinAlgError,
            ValueError,
            OverflowError,
            FloatingPointError,
            AttributeError,
            KeyError,
            TypeError,
        ):
            n_bk += 1
            continue
        try:
            base = StateSpace(
                T=ss.T,
                R=ss.R,
                Z=ss.Z,
                H=ss.H,
                Q=ss.Q,
                A=getattr(ss, "A", None),
                P0=getattr(ss, "P0", None),
            )
        except (
            AttributeError,
            KeyError,
            TypeError,
            ValueError,
            FloatingPointError,
        ):
            n_bk += 1
            continue

        Z = base.Z
        n_observables = Z.shape[0]
        if Y is not None and Y.shape[1] != n_observables:
            raise ValueError(
                f"Y deve ter {n_observables} variável(is) observada(s)"
            )

        try:
            # Sem P0, a covariancia estacionaria exige transicao estavel.
            if np.max(np.abs(np.linalg.eigvals(ss.T))) >= 1.0:
                n_bk += 1
                continue
            cov_estado = solve_discrete_lyapunov(
                base.T,
                base.R @ base.Q @ base.R.T,
            )
        except (
            BlanchardKahnException,
            LinAlgError,
            ValueError,
            OverflowError,
            FloatingPointError,
        ):
            n_bk += 1
            continue

        try:
            cov_observada = base.Z @ cov_estado @ base.Z.T + base.H
            cov_observada = 0.5 * (cov_observada + cov_observada.T)
            # Variancias devem ser nao negativas e a matriz deve ser semidefinida positiva.
            variancias = np.real(np.diag(cov_observada))
            autovalores = np.linalg.eigvalsh(cov_observada)
        except (TypeError, ValueError, LinAlgError, FloatingPointError):
            n_bk += 1
            continue

        if (
            not np.all(np.isfinite(cov_estado))
            or not np.all(np.isfinite(cov_observada))
            or not np.all(np.isfinite(variancias))
            or not np.all(np.isfinite(autovalores))
            or np.any(variancias < -1e-10)
            or np.min(autovalores) < -1e-10
        ):
            n_bk += 1
            continue

        # Desvios negativos numericamente sao corrigidos para zero.
        desvios.append(np.sqrt(np.maximum(variancias, 0.0)))

    if not desvios:
        raise RuntimeError(
            "Nenhuma simulação satisfez as condições de Blanchard-Kahn "
            "e produziu uma covariância válida"
        )

    desvios = np.asarray(desvios, dtype=float)
    # Quantis sao calculados entre amostras validas, nao entre todas as tentativas.
    quantis = np.percentile(desvios, [5, 50, 95], axis=0)

    if Y is not None:
        if Y.shape[1] != quantis.shape[1]:
            raise ValueError(
                f"Y deve ter {quantis.shape[1]} variável(is) observada(s)"
            )

        # NaN nao participa da medicao amostral do desvio observado.
        desvio_observado = np.nanstd(Y, axis=0)

    return n_bk / n, quantis, desvio_observado