"""Modulo 3: construcao da log-posterior para o FR-07.

Fluxo da log-posterior:
theta -> validacao dos priors -> resolucao do espaco de estados ->
filtro de Kalman -> log-prior + log-verossimilhanca

As entradas sao:
- Y: dados observados em formato (n_periodos, n_observaveis);
- priors: objetos com distribuicao e limites de cada parametro;
- solve_state_space: resolvedor externo que transforma theta em T, R, Z,
  H, Q e, opcionalmente, A e P0.

A saida de `make_log_posterior` e uma funcao fechada. Ela recebe um vetor
theta e retorna um escalar utilizado pelo algoritmo RWMH.

Um vetor fora do suporte ou um modelo sem solucao numerica recebe -inf.
Isso representa probabilidade posterior igual a zero sem interromper o MCMC.

FUNCOES E SIMBOLOS REFERENCIADOS:
- Usa BlanchardKahnException (de exceptions), kalman_filter (de kalman) e
  log_prior (de priors), e expe make_log_posterior (que retorna
  log_posterior(theta) para rwmh/rwmh_chains/run_empirical_estimation)
- Depende externamente de solve_state_space(theta), priors e Y
- Deve estar em outro modulo: a implementacao de solve_state_space(theta), priors e Y
"""

import numpy as np
from scipy.linalg import LinAlgError

from .exceptions import BlanchardKahnException
from .kalman import kalman_filter
from .priors import log_prior


def make_log_posterior(Y, priors, solve_state_space):
    """Combina prior, resolucao DSGE e verossimilhanca Kalman.

Entrada:
- Y: vetor de uma observavel ou matriz
  (n_periodos, n_observaveis);
- priors: especificacao dos parametros estimados;
- solve_state_space: resolvedor que recebe theta e devolve o modelo.

Saida:
- uma funcao `log_posterior(theta)`, usada diretamente pelo RWMH.

Regra aplicada:
- log-posterior = log-prior + log-verossimilhanca;
- valores fora do suporte ou modelos invalidos retornam -inf.
"""
    Y = np.asarray(Y, dtype=float)
    # Escalares nao representam uma serie temporal e sao rejeitados.
    if Y.ndim == 0:
        raise ValueError("Y deve ser uma matriz bidimensional")
    # Vetores unidimensionais sao interpretados como uma unica observavel.
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    # Deve existir pelo menos um periodo de observacao.
    if Y.ndim != 2 or Y.shape[0] == 0:
        raise ValueError("Y deve ter formato (n_periodos, n_observaveis)")
    if not callable(solve_state_space):
        raise TypeError("solve_state_space deve ser uma funcao")

    def log_posterior(theta):
        # Primeira rejeicao: limites ou distribuicoes dos priors invalidos.
        lp = log_prior(theta, priors)
        if not np.isfinite(lp):
            return -np.inf
        try:
            # O resolvedor traduz theta nas matrizes do modelo.
            ss = solve_state_space(theta)
            # Matrizes numericamente nao finitas nao produzem probabilidade valida.
            if not all(hasattr(ss, name) for name in ("T", "R", "Z", "H", "Q")):
                return -np.inf
            if not all(
                np.all(np.isfinite(getattr(ss, name)))
                for name in ("T", "R", "Z", "H", "Q")
            ):
                return -np.inf
            # A verossimilhanca incorpora os dados Y e o filtro Kalman.
            ll, _ = kalman_filter(Y, ss)
        except (
            BlanchardKahnException,
            LinAlgError,
            ValueError,
            FloatingPointError,
            OverflowError,
            KeyError,
            AttributeError,
            TypeError,
        ):
            # Solucoes DSGE invalidas tornam theta inviavel para esta proposta.
            return -np.inf
        if not np.isfinite(ll):
            return -np.inf

        # A soma e o resultado escalar que o RWMH compara entre duas propostas.
        return lp + ll

    return log_posterior