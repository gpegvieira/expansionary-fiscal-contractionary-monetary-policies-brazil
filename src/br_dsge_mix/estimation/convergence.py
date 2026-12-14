"""
Modulo 3: diagnosticos de convergencia das cadeias MCMC

Fluxo principal:
cadeias RWMH -> R-hat dividido -> tamanho efetivo da amostra ->
taxas de aceitacao -> criterio global de convergencia

As funcoes deste modulo recebem cadeias no formato:
(n_cadeias, n_amostras, n_parametros)

O modulo usa tres criterios complementares:
- R-hat: compara variacao dentro e entre cadeias (verifica se as cadeias convergiram para a mesma distribuicao);
- ESS (effective sample size): mede quantas amostras efetivamente independentes existem;
- taxa de aceitacao: verifica se a escala da proposta foi adequada.

Nenhum desses criterios, isoladamente, confirma totalmente a convergencia.
A avaliacao global exige que todos os parametros atendam R-hat e ESS e que
todas as cadeias estejam dentro da faixa de aceitacao configurada.


FUNCOES E SIMBOLOS REFERENCIADOS:
- Solta brooks_gelman_rubin, effective_sample_size e
  mcmc_convergence_diagnostics; mcmc_convergence_diagnostics e chamada por
  run_empirical_estimation (em pipeline)
- Deve estar em outro modulo: a execucao de rwmh_chains / run_empirical_estimation
  sobre a log_posterior do modelo para gerar chains e acceptance_rates


"""

import numpy as np


def brooks_gelman_rubin(
    chains: np.ndarray,
    *,
    split: bool = True,
) -> np.ndarray:
    """Calcula o R-hat de Brooks-Gelman-Rubin por parametro.

Entrada:
- chains: amostras no formato (n_cadeias, n_amostras, n_parametros);
- split: divide cada cadeia ao meio para aumentar a sensibilidade interna.

Saida:
- vetor R-hat com uma posicao por parametro.

Quando split=True, as metades inicial e final de cada cadeia passam a ser
tratadas como cadeias distintas. Isso ajuda a detectar drift temporal.

R-hat elevado indica diferencas relativas entre variancias ou medias.
Variancia interna nula deixa o resultado como infinito por falta de base
numerica para comparar.
    """
    chains = np.asarray(chains, dtype=float)
    if chains.ndim != 3:
        raise ValueError(
            "chains deve ter formato (n_cadeias, n_amostras, n_parametros)"
        )
    if chains.shape[0] < 2:
        raise ValueError("Sao necessarias pelo menos duas cadeias")
    if chains.shape[1] < 4:
        raise ValueError("Cada cadeia precisa de pelo menos quatro amostras")
    if not np.all(np.isfinite(chains)):
        raise ValueError("chains nao pode conter NaN ou infinito")

    if split:
        # A metade inicial e a metade final tornam-se cadeias independentes
        n = chains.shape[1]
        half = n // 2
        chains = np.concatenate(
            (chains[:, :half], chains[:, n - half:]),
            axis=0,
        )

    m, n, d = chains.shape
    # W mede variacao dentro das cadeias
    means = np.mean(chains, axis=1)
    variances = np.var(chains, axis=1, ddof=1)
    W = np.mean(variances, axis=0)
    # B mede variacao entre as medias das cadeias
    B = n * np.var(means, axis=0, ddof=1)

    rhat = np.full(d, np.inf, dtype=float)
    positive = W > 0
    var_plus = (n - 1) / n * W + B / n
    rhat[positive] = np.sqrt(var_plus[positive] / W[positive])
    return rhat


def effective_sample_size(
    chains: np.ndarray,
    *,
    split: bool = True,
) -> np.ndarray:
    """Estima ESS por parametro com soma positiva pareada (Geyer)

Entrada:
- chains: amostras no formato (n_cadeias, n_amostras, n_parametros);
- split: divide cada cadeia ao meio quando n_amostras >= 4.

Saida:
- vetor ESS com uma posicao por parametro

O tamanho efetivo considera a autocorrelacao dos parametros.
Cadeias perfeitamente constantes recebem ESS igual a zero.

A soma positiva pareada interrompe a autocorrelacao no primeiro par negativo
ou nao finito. Isso evita que pares tardios, dominados pelo ruido, aumentem
artificialmente a estimativa de ESS.
"""
    chains = np.asarray(chains, dtype=float)
    if chains.ndim != 3:
        raise ValueError(
            "chains deve ter formato (n_cadeias, n_amostras, n_parametros)"
        )
    m, n, d = chains.shape
    if n < 2:
        raise ValueError("Cada cadeia precisa de pelo menos duas amostras")
    if split and n >= 4:
        half = n // 2
        chains = np.concatenate(
            (chains[:, :half], chains[:, n - half:]),
            axis=0,
        )
        m, n, d = chains.shape

    ess = np.empty(d, dtype=float)
    for j in range(d):
        # tau e calculado separadamente em cada cadeia antes da media
        tau_values = []
        for k in range(m):
            x = chains[k, :, j]
            centered = x - np.mean(x)
            denominator = np.dot(centered, centered)
            scale = max(float(np.max(np.abs(centered))), np.finfo(float).eps)
            if denominator <= (scale * np.finfo(float).eps) ** 2 * n:
                # A variacao constante e considerada nao informativa
                tau_values.append(np.inf)
                continue
            fft_size = 1 << (2 * n - 1).bit_length()
            # A FFT reduz o custo do calculo da autocovariancia
            spectrum = np.fft.rfft(centered, fft_size)
            autocovariance = np.fft.irfft(
                spectrum * np.conjugate(spectrum),
                fft_size,
            )[:n]
            rho = autocovariance / max(autocovariance[0], np.finfo(float).eps)

            positive_pairs = []
            for lag in range(0, n - 2, 2):
                if lag + 2 >= n:
                    break
                pair = rho[lag] + rho[lag + 1]
                if not np.isfinite(pair) or pair <= 0:
                    break
                positive_pairs.append(pair)
            positive_pairs = np.minimum.accumulate(positive_pairs)
            tau = -1.0 + 2.0 * float(np.sum(positive_pairs))
            tau_values.append(max(tau, 1.0))

        tau_arr = np.asarray(tau_values, dtype=float)
        finite_mask = np.isfinite(tau_arr)
        if not np.any(finite_mask):
            ess[j] = 0.0
        else:
            valid_chains = int(np.sum(finite_mask))
            mean_tau = float(np.mean(tau_arr[finite_mask]))
            ess[j] = (valid_chains * n) / mean_tau
    return ess


def mcmc_convergence_diagnostics(
    chains: np.ndarray,
    acceptance_rates: np.ndarray,
) -> dict:
    """Retorna R-hat, ESS, taxas de aceitacao e status de convergencia.

Entradas:
- chains: amostras no formato (n_cadeias, n_amostras, n_parametros);
- acceptance_rates: uma taxa por cadeia.

Saidas:
- rhat: vetor por parametro;
- effective_sample_size: vetor por parametro;
- converged: resultado global verdadeiro somente se todos os criterios passam;
- converged_parameters: mascara booleana por parametro;
- acceptance_ok: resultado comum a todas as taxas de aceitação.

R-hat menor ou igual a 1.01 e ESS pelo menos igual a `100 * n_cadeias`
sao os criterios utilizados.
As taxas de aceitacao devem estar entre
0.15 e 0.40 em todas as cadeias.
"""
    rhat = brooks_gelman_rubin(chains)
    ess = effective_sample_size(chains)
    # O vetor e achatado para aceitar qualquer array unidimensional semelhante
    acceptance_rates = np.asarray(acceptance_rates, dtype=float).reshape(-1)
    if acceptance_rates.size == 0:
        raise ValueError("acceptance_rates nao pode estar vazio")
    if (
        not np.all(np.isfinite(acceptance_rates))
        or np.any(acceptance_rates < 0)
        or np.any(acceptance_rates > 1)
    ):
        raise ValueError("Taxas de aceitacao devem estar entre 0 e 1")
    target_ess = 100 * chains.shape[0]
    # O mesmo limite de aceitacao e exigido em todas as cadeias
    acceptance_ok = bool(
        np.all(
            (acceptance_rates >= 0.15)
            & (acceptance_rates <= 0.40)
        )
    )
    acceptance_mask = np.full(rhat.shape, acceptance_ok, dtype=bool)
    converged = (
        # Cada elemento indica se o parametro individual passou em todos os criterios
        (rhat <= 1.01)
        & (ess >= target_ess)
        & acceptance_mask
    )
    return {
        "rhat": rhat,
        "acceptance_rates": acceptance_rates,
        "mean_acceptance_rate": float(np.mean(acceptance_rates)),
        "converged": bool(np.all(converged)),
        "converged_parameters": converged,
        "effective_sample_size": ess,
        "acceptance_ok": acceptance_ok,
    }
