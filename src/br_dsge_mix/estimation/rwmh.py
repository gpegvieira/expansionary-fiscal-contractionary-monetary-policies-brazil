"""
Modulo 3: amostragem Random-Walk Metropolis-Hastings

Fluxo da execucao:
theta0 + Sigma + c -> proposta aleatoria -> avaliacao da log-posterior ->
criterio de Metropolis (em log) -> amostra preservada

O modulo oferece dois niveis:
- `rwmh`: executa uma unica cadeia;
- `rwmh_chains`: executa varias cadeias independentes com sementes distintas.

A matriz Sigma define a direcao e a escala da proposta.
O escalar c ajusta a escala global.
O burn-in remove os primeiros estados da cadeia.
O thinning preserva apenas um estado a cada numero configurado de iteracoes.

O vetor theta deve manter a mesma ordem dos priors e do resolvedor DSGE.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np


class RandomGenerator(Protocol):
    """Interface minima exigida de um gerador aleatorio.

Um objeto compativel deve gerar vetores normais e numeros uniformes.
Isso permite utilizar `numpy.random.Generator` ou geradores personalizados.
"""
    def standard_normal(self, size: int) -> np.ndarray:
        ...

    def uniform(self) -> float:
        ...


def _integer(value: object, name: str, minimum: int) -> int:
    """Valida tamanhos inteiros usados nas configuracoes do MCMC.

Booleanos nao sao aceitos como inteiros. O valor precisa ser finito e nao
negativo quando o limite minimo for zero.
"""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise TypeError(f"{name} deve ser um inteiro")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} deve ser maior ou igual a {minimum}")
    return value


def _evaluate(log_post, theta, location):
    """Avalia a log-posterior em uma proposta ou no ponto inicial.

Entrada:
- log_post: funcao que recebe theta;
- theta: candidato a parametro;
- location: texto usado para identificar a iteracao em mensagens de erro.

Saida:
- escalar float da log-posterior.

NaN e +inf sao rejeitados. Excecoes da log-posterior sao agrupadas em um
erro de runtime, evitando resultados ambiguos no MCMC.
"""
    try:
        value = float(log_post(theta.copy()))
    except Exception as exc:
        raise RuntimeError(
            f"Erro ao avaliar a log-posterior em {location}"
        ) from exc
    if np.isnan(value):
        raise ValueError(
            f"A log-posterior retornou NaN em {location}"
        )
    if np.isposinf(value):
        raise ValueError(
            f"A log-posterior retornou +inf em {location}"
        )
    return value


def rwmh(
    log_post: Callable[[np.ndarray], float],
    theta0: np.ndarray,
    Sigma: np.ndarray,
    n_draws: int,
    c: float,
    rng: RandomGenerator | None = None,
    *,
    n_burn: int = 0,
    thin: int = 1,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Executa uma cadeia Random-Walk Metropolis-Hastings.

O gerador de proposta usa `proposal = theta + c * L @ z`, em que L e a
fatoracao de Cholesky de Sigma e z segue uma normal padrao. A iteracao
realizada antes do burn-in nao e preservada na cadeia final.

------
Entradas:
- log_post: funcao escalar da log-posterior;
- theta0: ponto inicial da cadeia;
- Sigma: matriz positiva definida da proposta;
- n_draws: numero de amostras preservadas;
- c: fator positivo de escala da proposta;
- rng: gerador aleatorio opcional;
- n_burn: numero de iteracoes descartadas;
- thin: intervalo entre amostras preservadas.

Saidas:
- chain: array (n_draws, n_parametros);
- logp: log-posterior correspondente a cada amostra;
- taxa de aceitacao entre a primeira amostra pos-burn-in e o final.
--------

# FUNCOES E SIMBOLOS REFERENCIADOS:
- RandomGenerator, _integer, _evaluate, rwmh e rwmh_chains;
  rwmh_chains e chamada por run_empirical_estimation (em pipeline)
- Depende externamente de log_post (ex.: criada por make_log_posterior),
  starting_points, Sigma e c
- Deve estar em outro modulo: a composicao de log_post (via make_log_posterior e
  solve_state_space) e a selecao/calibracao de starting_points, Sigma e c

"""
    if not callable(log_post):
        raise TypeError("log_post deve ser uma funcao")
    # n_burn e thin sao convertidos antes do calculo do numero de iteracoes.
    n_draws = _integer(n_draws, "n_draws", 1)
    n_burn = _integer(n_burn, "n_burn", 0)
    thin = _integer(thin, "thin", 1)

    theta0 = np.asarray(theta0, dtype=float)
    # O ponto inicial deve ser um vetor unidimensional nao vazio.
    if theta0.ndim != 1 or theta0.size == 0:
        raise ValueError("theta0 deve ser um vetor unidimensional nao vazio")
    if not np.all(np.isfinite(theta0)):
        raise ValueError("theta0 deve conter apenas valores finitos")

    Sigma = np.asarray(Sigma, dtype=float)
    d = theta0.size
    # Sigma deve ser quadrada e corresponder ao numero de parametros.
    if Sigma.shape != (d, d):
        raise ValueError(f"Sigma deve ter formato ({d}, {d})")
    if not np.all(np.isfinite(Sigma)):
        raise ValueError("Sigma deve conter apenas valores finitos")
    if not np.allclose(Sigma, Sigma.T, rtol=1e-10, atol=1e-12):
        raise ValueError("Sigma deve ser simetrica")
    try:
        # L transforma normais padrao em deslocamentos correlacionados por Sigma.
        L = np.linalg.cholesky(Sigma)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Sigma deve ser positiva definida") from exc

    if isinstance(c, (bool, np.bool_)):
        raise TypeError("c deve ser um numero real positivo")
    c = float(c)
    if not np.isfinite(c) or c <= 0:
        raise ValueError("c deve ser positivo e finito")

    if rng is None:
        # Sem gerador externo, o sistema cria um gerador nao reproduzivel.
        rng = np.random.default_rng()
    elif not (
        hasattr(rng, "standard_normal") and hasattr(rng, "uniform")
    ):
        raise TypeError("rng deve ser um gerador aleatorio")

    th = theta0.copy()
    lp = _evaluate(log_post, th, "inicial")
    # theta0 precisa pertencer ao suporte do modelo, nao apenas aos limites.
    if lp == -np.inf:
        raise ValueError("theta0 deve pertencer ao suporte")

    n_iterations = n_burn + n_draws * thin
    chain = np.empty((n_draws, d), dtype=float)
    logp = np.empty(n_draws, dtype=float)
    accepted = 0
    accepted_post_burn = 0
    retained = 0

    for i in range(n_iterations):
        # A proposta altera todas as coordenadas por um passeio aleatorio.
        proposal = th + c * (L @ rng.standard_normal(d))
        lp_proposal = (
            -np.inf
            if not np.all(np.isfinite(proposal))
            else _evaluate(log_post, proposal, f"na iteracao {i + 1}")
        )
        if lp_proposal != -np.inf:
            u = float(rng.uniform())
            if not np.isfinite(u) or u < 0 or u >= 1:
                raise ValueError(
                    "rng.uniform() deve retornar um valor em [0, 1)"
                )
            if (u == 0.0) or np.log(u) < lp_proposal - lp:
                # A proposta substitui o estado atual apos a aceitacao.
                th = proposal
                lp = lp_proposal
                accepted += 1
                if i >= n_burn:
                    accepted_post_burn += 1

        j = i - n_burn
        # Apos o burn-in, somente multiplos de thin sao armazenados.
        if j >= 0 and j % thin == 0 and retained < n_draws:
            chain[retained] = th
            logp[retained] = lp
            retained += 1

    post_burn_iterations = n_draws * thin
    return chain, logp, accepted_post_burn / post_burn_iterations


def rwmh_chains(
    log_post,
    starting_points: Sequence[np.ndarray],
    Sigma: np.ndarray,
    n_draws: int,
    c: float,
    seed: int | Sequence[int] = 0,
    *,
    n_burn: int = 0,
    thin: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Executa cadeias RWMH independentes para convergencia de R-hat.

Um inteiro de seed gera sementes independentes com SeedSequence.spawn.
Uma sequencia de seeds pode ser fornecida quando o usuario deseja controlar
explicitamente uma semente por cadeia.

Saidas:
- cadeias no formato (n_cadeias, n_amostras, n_parametros);
- log-posterior no formato (n_cadeias, n_amostras);
- taxas de aceitacao no formato (n_cadeias,).
"""
    starting_points = list(starting_points)
    if not starting_points:
        raise ValueError("starting_points nao pode estar vazio")
    m = len(starting_points)
    # A lista de sementes precisa ter exatamente uma entrada por cadeia.
    if isinstance(seed, (int, np.integer)) and not isinstance(seed, (bool, np.bool_)):
        sequences = np.random.SeedSequence(int(seed)).spawn(m)
        seeds = [sequence.generate_state(1)[0] for sequence in sequences]
    else:
        if isinstance(seed, (bool, np.bool_)) or isinstance(seed, (int, np.integer)):
            raise TypeError("seed deve ser um inteiro ou uma sequencia de inteiros")
        try:
            seeds = list(seed)
        except TypeError as exc:
            raise TypeError(
                "seed deve ser um inteiro ou uma sequencia de inteiros"
            ) from exc
        if len(seeds) != m:
            raise ValueError("seed deve ser um inteiro ou ter uma entrada por cadeia")

    chains = []
    logps = []
    rates = []
    for theta0, chain_seed in zip(starting_points, seeds):
        rng = np.random.default_rng(chain_seed)
        chain, logp, rate = rwmh(
            log_post,
            theta0,
            Sigma,
            n_draws,
            c,
            rng,
            n_burn=n_burn,
            thin=thin,
        )
        chains.append(chain)
        logps.append(logp)
        rates.append(rate)
    return (
        np.asarray(chains),
        np.asarray(logps),
        np.asarray(rates),
    )
