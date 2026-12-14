"""Modulo 9: decomposicao historica de estados e choques.

Fluxo FR-08:
Y + StateSpace -> suavizacao Kalman -> estados suavizados ->
choques estruturais suavizados -> contribuicoes por grupo ->
reconstrucao de estados e observaveis

Convencao temporal (contemporanea):

    s_t = T s_{t-1} + R e_t        y_t = A + Z s_t + v_t

O choque e_t entra no estado do proprio periodo t. Assim,
`structural_shocks[t]` e o choque do periodo t, alinhado a `period_names[t]`,
inclusive para t = 0. O estado anterior a amostra, s_{-1}, nao e observado;
sua contribuicao entra como "condicoes iniciais" e e representada por
T s_{-1} = s_0 - R e_0 (estado suavizado menos o efeito do choque de t = 0).

Para estimar choques suavizados, o vetor de estados e aumentado com os
choques do proprio periodo, a_t = (s_t, e_t):

    a_t = [[T, 0], [0, 0]] a_{t-1} + [[R], [I]] e_t

A covariancia inicial do sistema aumentado e [[P0, R Q], [Q R', Q]], em que
P0 e a covariancia de s_0. Isso equivale a s_0 = T s_{-1} + R e_0 e exige
P0 - R Q R' semidefinida positiva; com P0 estacionario, P0 - R Q R' = T P0 T'.

Cada estado e decomposto como soma de:
- condicoes iniciais: T^t (T s_{-1});
- contribuicoes dos choques de cada grupo: sum_j T^(t-j) R_g e_{j,g}.

Cada observavel e decomposta como:
    y_t = A + condicoes iniciais + contribuicoes dos grupos + erro de medida
em que o erro de medida suavizado e y_t - A - Z s_t nas observacoes
disponiveis (NaN onde o dado falta).

Os choques sao agrupados pelos indices das colunas de R. Choques nao
explicitamente classificados entram automaticamente no grupo `other`.

As entradas economicas sao fornecidas pelo usuario: dados Y, nomes de
choques, nomes de grupos e nomes opcionais de estados, observaveis e periodos.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from .kalman import StateSpace, prepare_observations
from .smoother import _validate_ss, kalman_smoother


def _validate_shock_groups(
    shock_names: Sequence[str],
    shock_groups: Mapping[str, Sequence[int]],
):
    """Valida o agrupamento das colunas da matriz R.

Entrada:
- shock_names: um nome por choque, correspondente a uma coluna de R;
- shock_groups: nome do grupo e indices das colunas pertencentes a ele.

Saida:
- conjunto com todos os indices ja atribuidos a grupos.

Um choque nao pode estar fora do intervalo nem pertencer a mais de um
grupo. Nomes de grupo devem ser strings nao vazias e sem "/", pois viram
nomes de datasets no HDF5. Colunas nao classificadas sao tratadas como
`other`; por isso `other` nao pode ser usado como nome de grupo explicito
quando restarem choques sem grupo.
"""
    q = len(shock_names)
    assigned = set()
    for name, indices in shock_groups.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Os nomes dos grupos devem ser strings nao vazias")
        if "/" in name:
            raise ValueError(
                f"O nome do grupo '{name}' nao pode conter '/'"
            )
        indices = list(indices)
        if not indices:
            raise ValueError(f"O grupo de choque '{name}' nao pode estar vazio")
        for index in indices:
            if isinstance(index, (bool, np.bool_)) or not isinstance(
                index, (int, np.integer)
            ):
                raise TypeError("Indices de choques devem ser inteiros")
            index = int(index)
            if index < 0 or index >= q:
                raise ValueError(f"Indice de choque fora do intervalo: {index}")
            if index in assigned:
                raise ValueError("Um choque nao pode pertencer a dois grupos")
            assigned.add(index)
    if len(assigned) < q and "other" in shock_groups:
        raise ValueError(
            "O nome 'other' e reservado ao grupo residual de choques "
            "nao classificados"
        )
    return assigned


def historical_shock_decomposition(
    Y,
    ss,
    shock_names,
    shock_groups,
    *,
    observable_names=None,
    state_names=None,
    period_names=None,
):
    """Decompoe estados e observaveis em choques e condicoes iniciais.

Entradas:
- Y: dados observados no formato (n_periodos, n_observaveis);
- ss: modelo com T, R, Z, H, Q e, opcionalmente, A e P0;
- shock_names: nome de cada coluna estrutural de R;
- shock_groups: indices das colunas classificados por grupo economico;
- observable_names: nomes opcionais das observaveis;
- state_names: nomes opcionais dos estados;
- period_names: nomes opcionais dos periodos.

Saidas principais:
- states: estados suavizados;
- structural_shocks: choque suavizado de cada periodo (convencao
  contemporanea, ver o topo do modulo);
- initial_conditions: contribuicao propagada de T s_{-1};
- shock_contributions: contribuicao de cada grupo por estado e periodo;
- observed_states: A + Z s suavizado (observaveis implicitas no modelo);
- observable_constant, observable_initial_conditions,
  observable_shock_contributions: componentes das observaveis;
- measurement_error: y - A - Z s suavizado (NaN onde y e NaN);
- observable_data_reconstruction: soma de todos os componentes das
  observaveis, que deve reproduzir os dados observados;
- reconstruction_error, observable_reconstruction_error,
  data_reconstruction_error: erros maximos de cada reconstrucao;
- cov_smoothed: covariancia suavizada dos estados (n, n por periodo);
- cov_smoothed_augmented: covariancia do sistema aumentado (estados e
  choques).

Os erros de reconstrucao verificam a consistencia aritmetica da
decomposicao. Eles nao validam, por si so, a identificacao dos choques.
"""
    shock_names = list(shock_names)
    if not shock_names:
        raise ValueError("shock_names nao pode estar vazio")
    # Define quais choques possuem um grupo economico explicito.
    assigned = _validate_shock_groups(shock_names, shock_groups)

    T_, R_, Z_, H_, Q_, A_ = _validate_ss(ss)
    # StateSpace normaliza formatos e valida dimensoes de T, R, Z, H, Q, A, P0.
    base = StateSpace(
        T=T_, R=R_, Z=Z_, H=H_, Q=Q_, A=A_, P0=getattr(ss, "P0", None)
    )
    T, R, Z, H, Q, A, P0 = base.T, base.R, base.Z, base.H, base.Q, base.A, base.P0
    Y = prepare_observations(Y, Z.shape[0])

    n = T.shape[0]
    q = R.shape[1]
    l = Z.shape[0]
    # n e o numero de estados; q e o numero de choques estruturais.
    if len(shock_names) != q:
        raise ValueError("shock_names deve ter uma entrada por coluna de R")

    RQR = R @ Q @ R.T
    if P0 is None:
        # Sem P0, o modelo precisa ser estavel para calcular o estado inicial.
        if np.max(np.abs(np.linalg.eigvals(T))) >= 1.0:
            raise ValueError(
                "Modelo nao estacionario: forneca P0 explicitamente"
            )
        try:
            P0 = solve_discrete_lyapunov(T, RQR)
        except Exception as exc:
            raise ValueError(
                "Nao foi possivel calcular a covariancia inicial"
            ) from exc
    P0 = 0.5 * (P0 + P0.T)
    # P0 = T P_{-1} T' + R Q R' exige P0 - R Q R' semidefinida positiva.
    gap = P0 - RQR
    gap = 0.5 * (gap + gap.T)
    tolerance = 1e-8 * max(1.0, float(np.max(np.abs(P0))))
    if np.min(np.linalg.eigvalsh(gap)) < -tolerance:
        raise ValueError(
            "P0 deve satisfazer P0 - R Q R' semidefinida positiva "
            "(P0 e a covariancia do estado ja afetado pelo primeiro choque)"
        )

    periods = Y.shape[0]
    if period_names is not None and len(period_names) != periods:
        raise ValueError("period_names deve ter uma entrada por periodo")
    if observable_names is None:
        observable_names = [f"observable_{i + 1}" for i in range(l)]
    if state_names is None:
        state_names = [f"state_{i + 1}" for i in range(n)]
    if len(observable_names) != l:
        raise ValueError("observable_names tem tamanho incorreto")
    if len(state_names) != n:
        raise ValueError("state_names tem tamanho incorreto")

    group_items = [
        (name, [int(i) for i in indices])
        for name, indices in shock_groups.items()
    ]
    residual = [i for i in range(q) if i not in assigned]
    if residual:
        # Choques sem classificacao sao agrupados automaticamente como "other".
        group_items.append(("other", residual))

    na = n + q
    # Ta propaga so os estados; os choques do periodo nao persistem.
    Ta = np.zeros((na, na), dtype=float)
    Ta[:n, :n] = T
    # Ra leva o choque do periodo ao estado (via R) e ao bloco de choques.
    Ra = np.vstack((R, np.eye(q)))
    # Za observa apenas os estados.
    Za = np.zeros((l, na), dtype=float)
    Za[:, :n] = Z
    # Covariancia inicial de (s_0, e_0): s_0 = T s_{-1} + R e_0.
    P0a = np.block([[P0, R @ Q], [Q @ R.T, Q]])
    aug = StateSpace(T=Ta, R=Ra, Z=Za, H=H, Q=Q, A=A, P0=0.5 * (P0a + P0a.T))

    log_likelihood, output = kalman_smoother(Y, aug)
    if not np.isfinite(log_likelihood) or "state_smoothed" not in output:
        raise RuntimeError(
            "O filtro/suavizador falhou; "
            "a decomposicao historica nao pode ser calculada"
        )
    augmented = output["state_smoothed"]
    states = augmented[:, :n]
    structural_shocks = augmented[:, n:]

    # Estado anterior a amostra propagado ate t=0: T s_{-1} = s_0 - R e_0.
    initial_state = states[0] - R @ structural_shocks[0]
    initial_contribution = np.empty((periods, n), dtype=float)
    current = initial_state.copy()
    for t in range(periods):
        initial_contribution[t] = current
        current = T @ current

    shock_contributions = {}
    for name, indices in group_items:
        # c_t = T c_{t-1} + R_g e_{t,g}: acumula os choques do grupo.
        contribution = np.empty((periods, n), dtype=float)
        Rg = R[:, indices]
        current = np.zeros(n, dtype=float)
        for t in range(periods):
            current = T @ current + Rg @ structural_shocks[t, indices]
            contribution[t] = current
        shock_contributions[name] = contribution

    reconstructed = initial_contribution.copy()
    # Somar todas as contribuicoes deve reproduzir os estados suavizados.
    for contribution in shock_contributions.values():
        reconstructed += contribution

    observable_shocks = {
        # Z.T transforma cada contribuicao de estado em observavel.
        name: contribution @ Z.T
        for name, contribution in shock_contributions.items()
    }
    observable_initial = initial_contribution @ Z.T
    observed_states = A + states @ Z.T
    observed_reconstruction = A + reconstructed @ Z.T

    # Erro de medida suavizado: so existe onde o dado foi observado.
    measurement_error = np.where(np.isnan(Y), np.nan, Y - observed_states)
    data_reconstruction = observed_reconstruction + measurement_error

    reconstruction_error = np.max(
        np.abs(reconstructed - states),
        initial=0.0,
    )
    observable_reconstruction_error = np.max(
        np.abs(observed_reconstruction - observed_states),
        initial=0.0,
    )
    observed_mask = ~np.isnan(Y)
    data_reconstruction_error = np.max(
        np.abs(data_reconstruction[observed_mask] - Y[observed_mask]),
        initial=0.0,
    )

    return {
        "states": states,
        "structural_shocks": structural_shocks,
        "initial_conditions": initial_contribution,
        "shock_contributions": shock_contributions,
        "decomposition_reconstruction": reconstructed,
        "reconstruction_error": float(reconstruction_error),
        "observed_states": observed_states,
        "observable_decomposition_reconstruction": observed_reconstruction,
        "observable_reconstruction_error":
            float(observable_reconstruction_error),
        "observable_constant": A.copy(),
        "observable_initial_conditions": observable_initial,
        "observable_shock_contributions": observable_shocks,
        "measurement_error": measurement_error,
        "observable_data_reconstruction": data_reconstruction,
        "data_reconstruction_error": float(data_reconstruction_error),
        "data": Y.copy(),
        "cov_smoothed": output["cov_smoothed"][:, :n, :n],
        "cov_smoothed_augmented": output["cov_smoothed"],
        "shock_names": list(shock_names),
        "shock_groups": {name: list(idx) for name, idx in group_items},
        "period_names": (
            list(period_names)
            if period_names is not None
            else None
        ),
        "observable_names": list(observable_names),
        "state_names": list(state_names),
        "log_likelihood": float(log_likelihood),
    }
