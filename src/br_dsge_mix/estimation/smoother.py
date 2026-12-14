"""Modulo 3: suavizacao Durbin-Koopman para sistemas lineares gaussianos

Fluxo principal:
Y + StateSpace -> `kalman_filter` -> estados filtrados e preditos ->
recursao reversa Durbin-Koopman -> estados suavizados

O passo direto nao e reimplementado aqui: ele e executado por
`kalman_filter`, de modo que verossimilhanca, filtro e suavizador sempre
usam a mesma aritmetica. Este modulo acrescenta apenas a recursao reversa.

As matrizes seguem a convencao:
- T: transicao dos estados;
- R: carga dos choques estruturais;
- Z: relacao estado-observavel;
- H: covariancia dos erros de observacao;
- Q: covariancia dos choques;
- A: constante das observaveis;
- P0: covariancia inicial opcional.

O resultado combina a informacao passada e futura de todos os periodos.
Observacoes ausentes sao indicadas por NaN e sao ignoradas apenas naquele
periodo e naquela observavel.

Sem P0, o modelo precisa ser estavel para calcular uma covariancia inicial
estacionaria por `solve_discrete_lyapunov`.

FUNCOES E SIMBOLOS REFERENCIADOS:
- Usa StateSpace, kalman_filter e prepare_observations (de kalman), e
  solta _validate_ss e kalman_smoother (chamada por
  historical_shock_decomposition em historical)
- Deve estar em outro modulo: solve_state_space (para produzir ss no parametro desejado,
  ex.: via posterior_point_estimate) e os dados observados Y
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve, solve_discrete_lyapunov

from .kalman import StateSpace, kalman_filter, prepare_observations


def _validate_ss(ss):
    """Extrai os componentes obrigatorios e aplica uma matriz A padrao.

Entrada:
- ss: objeto com T, R, Z, H e Q; A e opcional.

Saida:
- tupla (T, R, Z, H, Q, A).

Quando A nao existe, considera-se uma especificacao sem constantes de
observacao e cria-se um vetor nulo com uma posicao por observavel.
"""
    required = ("T", "R", "Z", "H", "Q")
    missing = [name for name in required if not hasattr(ss, name)]
    if missing:
        raise ValueError(
            "State-space incompleto; faltam: " + ", ".join(missing)
        )
    T = np.asarray(ss.T, dtype=float)
    R = np.asarray(ss.R, dtype=float)
    Z = np.asarray(ss.Z, dtype=float)
    H = np.asarray(ss.H, dtype=float)
    Q = np.asarray(ss.Q, dtype=float)
    A = getattr(ss, "A", None)
    if A is None:
        A = np.zeros(np.atleast_2d(Z).shape[0], dtype=float)
    else:
        A = np.asarray(A, dtype=float).reshape(-1)
    return T, R, Z, H, Q, A


def kalman_smoother(Y, ss):
    """Executa filtro e suavizacao Durbin-Koopman.

    Entrada:
- Y: matriz de observacoes no formato (n_periodos, n_observaveis).
      Vetores 1D so sao aceitos quando ha uma unica observavel;
- ss: objeto com T, R, Z, H, Q e, opcionalmente, A e P0.

    Saida:
- log_verossimilhanca: escalar calculado pelo filtro direto;
- saida: dicionario com estados e covariancias filtrados, preditos e
      suaves. Se o filtro falhar, retorna ``(-inf, {})``.

    O filtro direto e executado por `kalman_filter`; em seguida a
    informacao futura e propagada de tras para frente pelas inovacoes
    padronizadas da suavizacao Durbin-Koopman.
    """
    T, R, Z, H, Q, A = _validate_ss(ss)
    # StateSpace normaliza formatos e valida dimensoes das matrizes.
    base = StateSpace(T=T, R=R, Z=Z, H=H, Q=Q, A=A)
    T, R, Z, H, Q, A = base.T, base.R, base.Z, base.H, base.Q, base.A
    n = T.shape[0]
    if n == 0:
        raise ValueError("T deve ser uma matriz quadrada nao vazia")
    Y = prepare_observations(Y, Z.shape[0])

    RQR = R @ Q @ R.T
    # RQR e a covariancia da transicao produzida pelos choques estruturais.
    P0 = getattr(ss, "P0", None)
    if P0 is None:
        if np.max(np.abs(np.linalg.eigvals(T))) >= 1.0:
            raise ValueError(
                "Modelo nao estacionario: forneca P0 explicitamente"
            )
        try:
            P0 = solve_discrete_lyapunov(T, RQR)
        except LinAlgError as exc:
            raise ValueError(
                "Nao foi possivel calcular a covariancia estacionaria"
            ) from exc
    else:
        P0 = np.asarray(P0, dtype=float)
        if P0.shape != (n, n):
            raise ValueError(f"P0 deve ter formato ({n}, {n})")
    P0 = 0.5 * (P0 + P0.T)

    model = StateSpace(T=T, R=R, Z=Z, H=H, Q=Q, A=A, P0=P0)
    log_likelihood, forward = kalman_filter(Y, model)
    Tn = Y.shape[0]
    if (
        not np.isfinite(log_likelihood)
        or len(forward.get("estado_filtrado", ())) != Tn
    ):
        return -np.inf, {}

    s_pred = forward["estado_predito"]
    P_pred = forward["cov_predita"]
    s_filt = forward["estado_filtrado"]
    P_filt = forward["cov_filtrada"]

    # Recursao reversa Durbin-Koopman:
    # K_t = T P_{t|t-1} Z'_t F_t^{-1}
    # L_t = T - K_t Z_t
    # r_{t-1} = Z'_t F_t^{-1} v_t + L'_t r_t
    # N_{t-1} = Z'_t F_t^{-1} Z_t + L'_t N_t L_t
    # s_{t|T} = s_{t|t-1} + P_{t|t-1} r_{t-1}
    # P_{t|T} = P_{t|t-1} - P_{t|t-1} N_{t-1} P_{t|t-1}
    r_next = np.zeros(n, dtype=float)
    N_next = np.zeros((n, n), dtype=float)
    s_smooth = np.empty_like(s_pred)
    P_smooth = np.empty_like(P_pred)

    for t in range(Tn - 1, -1, -1):
        y = Y[t]
        observed = ~np.isnan(y)

        if observed.any():
            Z_o = Z[observed]
            y_o = y[observed]
            A_o = A[observed]
            H_o = H[np.ix_(observed, observed)]

            innovation = y_o - (A_o + Z_o @ s_pred[t])
            innovation_cov = Z_o @ P_pred[t] @ Z_o.T + H_o
            innovation_cov = 0.5 * (innovation_cov + innovation_cov.T)

            factor = cho_factor(
                innovation_cov,
                lower=True,
                check_finite=True,
            )
            # Ganho filtrado: P_{t|t-1} Z_o' F_t^{-1}
            filt_gain = cho_solve(factor, Z_o @ P_pred[t]).T
            # Ganho predito de Durbin-Koopman: K_t = T P_{t|t-1} Z_o' F_t^{-1}
            K_t = T @ filt_gain
            L = T - K_t @ Z_o

            r = Z_o.T @ cho_solve(factor, innovation) + L.T @ r_next
            N = Z_o.T @ cho_solve(factor, Z_o) + L.T @ N_next @ L
        else:
            L = T
            r = L.T @ r_next
            N = L.T @ N_next @ L

        N = 0.5 * (N + N.T)
        s_smooth[t] = s_pred[t] + P_pred[t] @ r
        P_smooth[t] = P_pred[t] - P_pred[t] @ N @ P_pred[t]
        P_smooth[t] = 0.5 * (P_smooth[t] + P_smooth[t].T)

        r_next = r
        N_next = N

    return float(log_likelihood), {
        "state_filtered": s_filt,
        "cov_filtered": P_filt,
        "state_predicted": s_pred,
        "cov_predicted": P_pred,
        "state_smoothed": s_smooth,
        "cov_smoothed": P_smooth,
        "initial_covariance": P0,
        "log_likelihood": float(log_likelihood),
    }