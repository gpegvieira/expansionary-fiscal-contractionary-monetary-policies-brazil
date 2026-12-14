"""Modulo 3: Definicao, avaliacao e amostragem dos priors bayesianos.

Fluxo de uso:
parameter_setup -> lista de objetos Prior -> log_prior(theta, priors)
                                -> sample_prior(priors)

Os objetos Prior guardam a configuracao estatistica de cada parametro.
O vetor theta deve seguir exatamente a mesma ordem da lista priors.

O modulo oferece quatro familias:
- normal;
- gamma;
- beta;
- inverse-gamma.

A distribuicao e convertida para SciPy por `_dist`.
Os limites lower e upper implementam o truncamento usado por `log_prior` 
(que valida limites antes de somar log-densidades) e `sample_prior`
(que sorteia por rejeição dentro dos limites).

Os nomes e valores usados pelo modelo sao definidos em `parameter_setup.py`.

----------------
Entradas:
- Prior(name, family, mean, std, lower=-np.inf, upper=np.inf)
- log_prior(theta, priors)
- sample_prior(priors, rng=None, max_attempts=10000)

Saidas:
- log_prior: float (soma da log-densidade dos priors) ou -inf quando theta excede os limites
- sample_prior: vetor NumPy nd.ndarray com uma amostra de theta respeitando os limites truncados
----------------

FUNÇOES E SIMBOLOS REFERENCIADOS:
- Expoe `Prior`, `_dist`, `log_prior` e `sample_prior`, consumidos por
  `build_estimation_priors`/`prepare_estimation` (em `parameter_setup`),
  `prior_predictive_check` (em `diagnostics`) e `make_log_posterior` (em `posterior`).
- Deve estar em outro modulo: `solve_state_space` (que le `theta` na ordem de `priors`) e a
  definicao definitiva dos priors econômicos do modelo.

"""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Prior:
    """Especificacao de um prior para um parametro estimado.

`name` identifica o parametro no vetor theta.
`family` seleciona a distribuicao.
`lower` e `upper` aplicam truncamento suportado pelo MCMC.
"""

    name: str                       # nome do parâmetro
    family: str                     # família da distribuição
    mean: float                     # média desejada
    std: float                      # desvio-padrão desejado
    lower: float = -np.inf          # limite inferior (-infinito)
    upper: float = np.inf           # limite superior (+infinito)


@lru_cache(maxsize=None)
def _dist(p: Prior):
    """Converte um `Prior` em uma distribuicao do SciPy.

Os parametros da gamma, beta e inverse-gamma sao derivados a partir da
media e do desvio-padrao informados pelo usuario.

O cache evita recriar repetidamente a mesma distribuicao durante o MCMC.
A chave do cache e o objeto Prior, que e imutavel devido a `frozen=True`.
"""
    m, s = p.mean, p.std
    # O desvio-padrao deve ser positivo e finito em todas as familias.
    if not np.isfinite(s) or s <= 0:
        raise ValueError(f"O prior '{p.name}' deve ter desvio-padrão positivo e finito")

    if p.family == 'normal':
        # A distribuicao normal usa diretamente media e desvio-padrao.
        if not np.isfinite(m):
            raise ValueError(f"O prior '{p.name}' deve ter média finita")
        return stats.norm(m, s)
    if p.family == 'gamma':
        # Media positiva e finita garante parametros de forma validos.
        if not np.isfinite(m) or m <= 0:
            raise ValueError(f"O prior gamma '{p.name}' deve ter média positiva e finita")
        return stats.gamma(a=m**2/s**2, scale=s**2/m)
    if p.family == 'beta':
        # A media beta precisa estar estritamente entre zero e um.
        if not np.isfinite(m) or not 0 < m < 1:
            raise ValueError(f"O prior beta '{p.name}' deve ter média estritamente entre 0 e 1")
        k = m*(1-m)/s**2 - 1
        if k <= 0:
            raise ValueError(f"O prior beta '{p.name}' tem combinação inválida de média/desvio-padrão")
        return stats.beta(m*k, (1-m)*k)
    if p.family == 'inverse_gamma':
        # Media e desvio-padrao determinam forma e escala da inverse-gamma.
        if not np.isfinite(m) or m <= 0:
            raise ValueError(
                f"O prior inverse gamma '{p.name}' deve ter "
                "média positiva e finita"
            )
        a = 2 + m**2/s**2
        scale = m*(a-1)
        return stats.invgamma(a=a, scale=scale)
    raise ValueError(p.family)

def log_prior(theta, priors):
    """Calcula o log-prior conjunto de um vetor de parametros.

Entrada:
- theta: vetor com um valor por parametro;
- priors: lista na mesma ordem usada pelo vetor theta.

Saida:
- soma dos logaritmos das densidades dos priors;
- -inf quando theta tem dimensao incorreta ou quando algum valor excede
  os limites lower/upper.

A resposta -inf permite que o MCMC rejeite propostas fora do suporte sem
interromper a execucao.
"""
    theta = np.asarray(theta, dtype=float)
    if theta.ndim != 1 or theta.size != len(priors):
        raise ValueError("Theta e os priors devem ter o mesmo comprimento")

    lp = 0
    for x, p in zip(theta, priors):
        # Os limites sao avaliados antes da densidade da familia estatistica.
        if not (p.lower <= x <= p.upper):
            return -np.inf
        lp += _dist(p).logpdf(x)
    return lp


def sample_prior(priors, rng=None, max_attempts=10000):
    """Amostra um vetor theta respeitando os limites truncados dos priors.

Entrada:
- priors: lista na mesma ordem esperada pelo resolvedor e pelo MCMC;
- rng: gerador NumPy opcional;
- max_attempts: numero maximo de sorteios por parametro.

Saida:
- vetor NumPy com uma amostra aceita por parametro.

Cada parametro e sorteado independentemente. Se o sorteio estiver fora dos
limites, uma nova tentativa ocorre ate encontrar um valor permitido. Se isso
falhar, a funcao informa qual prior impediu a amostragem.

Esta funcao e usada principalmente no check preditivo a priori.
"""
    if rng is None:
        rng = np.random.default_rng()

    theta = np.empty(len(priors), dtype=float)

    for i, p in enumerate(priors):
        # A rejeicao se aplica a cada parametro separadamente.
        for _ in range(max_attempts):
            x = float(_dist(p).rvs(random_state=rng))
            if p.lower <= x <= p.upper:
                theta[i] = x
                break
        else:
            raise RuntimeError(
                f"Não foi possível amostrar o prior '{p.name}' "
                f"dentro de [{p.lower}, {p.upper}]"
            )

    return theta