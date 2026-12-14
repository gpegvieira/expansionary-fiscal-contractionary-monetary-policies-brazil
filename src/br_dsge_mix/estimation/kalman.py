"""Modulo 3: filtro de Kalman para modelos lineares gaussianos.

Fluxo principal:
matrizes do modelo -> validacao -> covariancia inicial -> predicao ->
observacao disponivel -> ganho de Kalman -> estado filtrado -> proximo periodo

- StateSpace normaliza e valida T, R, Z, H, Q, A e P0 (incluindo escalares e vetores 1D em R e Z);
- prepare_observations formata Y como 2D (n_periodos, n_observaveis);
- kalman_filter calcula P0 estacionário via Lyapunov quando P0 is None e T é estável,
executa o passo temporal com tratamento de NaN, Cholesky na inovação e forma de Joseph na covariância filtrada;
- kalman atua como wrapper de compatibilidade.

As matrizes seguem a seguinte convencao:
- T: transicao dos estados;
- R: impacto dos choques estruturais;
- Z: relacao entre estados e observaveis;
- H: covariancia dos erros de observacao;
- Q: covariancia dos choques estruturais;
- A: constantes das equacoes de observacao;
- P0: covariancia inicial dos estados, opcional.

`StateSpace` representa os parametros do modelo em um objeto imutavel.
`kalman_filter` calcula a log-verossimilhanca e os estados filtrados.
Observacoes ausentes devem ser indicadas por `NaN`.

A ordem e o tamanho das matrizes devem ser consistentes:
- T: (n_estados, n_estados);
- R: (n_estados, n_choques);
- Z: (n_observaveis, n_estados);
- H: (n_observaveis, n_observaveis);
- Q: (n_choques, n_choques);
- A: (n_observaveis,);
- P0: (n_estados, n_estados).

--------
Entradas:
- StateSpace(T, R, Z, H, Q, A=None, P0=None): especificacao completa do modelo linear gaussiano
- prepare_observations(Y, n_observables): normaliza Y para o formato (n_periodos, n_observaveis)
- kalman_filter(Y, ss): executa o filtro de Kalman e retorna log-verossimilhanca e estados
- kalman(A, B, H, R, Se, Phi, y)

Saídas:
- prepare_observations: np.ndarray, Y normalizado como (n_periodos, n_observaveis)
- kalman_filter: (ll, saida), ll float ou -np.inf, saida dict com:
{
    estado_predito: (n_periodos, n_estados)
    cov_predita: (n_periodos, n_estados, n_estados)
    estado_filtrado: (n_periodos, n_estados)
    cov_filtrada: (n_periodos, n_estados, n_estados)
    observacao_predita: (n_periodos, n_observaveis)
    inovacao: (n_periodos, n_observaveis)
    cov_inovacao: (n_periodos, n_observaveis, n_observaveis)
    log_densidade: (n_periodos,)
    }
- kalman: (log_densidade, observacao_predita, estado_predito, cov_predita) ou LinAlgError se ll não finito
---------


FUNCOES E SIMBOLOS REFERENCIADOS:
- Expe StateSpace, prepare_observations, kalman_filter e kalman
  (wrapper legado), usados por prior_predictive_check (diagnostics),
  make_log_posterior (posterior), kalman_smoother (smoother) e
  historical_shock_decomposition (historical)
- Deve constar em outro modulo: solve_state_space(theta) para gerar as matrizes de StateSpace
  e a rotina/fonte que fornece os dados observados Y
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import (
    LinAlgError,
    cho_factor,
    cho_solve,
    solve_discrete_lyapunov,
)


@dataclass(frozen=True)
class StateSpace:
    """Especificacao completa de um modelo linear gaussiano.

T, R, Z, H e Q sao obrigatorios. A pode ser omitida e vira zero. P0 pode
ser omitida; nesse caso, o filtro calcula uma covariancia estacionaria,
quando o modelo for estavel.
"""

    T: np.ndarray
    R: np.ndarray
    Z: np.ndarray
    H: np.ndarray
    Q: np.ndarray
    A: np.ndarray | None = None
    P0: np.ndarray | None = None

    def __post_init__(self):
        """Normaliza tipos e valida as dimensoes do modelo linear gaussiano."""
        # Todas as matrizes sao armazenadas como arrays NumPy de ponto flutuante.
        object.__setattr__(self, "T", np.asarray(self.T, dtype=float))
        object.__setattr__(self, "R", np.asarray(self.R, dtype=float))
        object.__setattr__(self, "Z", np.asarray(self.Z, dtype=float))
        object.__setattr__(self, "H", np.asarray(self.H, dtype=float))
        object.__setattr__(self, "Q", np.asarray(self.Q, dtype=float))

# Normaliza formatos aceitos para uso uniforme nas funcoes de filtro.
        if self.T.ndim == 0:
            object.__setattr__(self, "T", self.T.reshape(1, 1))
        if self.R.ndim == 0:
            object.__setattr__(self, "R", self.R.reshape(1, 1))
        elif self.R.ndim == 1:
            object.__setattr__(self, "R", self.R.reshape(-1, 1))
        if self.Z.ndim == 0:
            object.__setattr__(self, "Z", self.Z.reshape(1, 1))
        elif self.Z.ndim == 1:
            object.__setattr__(self, "Z", self.Z.reshape(-1, 1))
        if self.H.ndim == 0:
            object.__setattr__(self, "H", self.H.reshape(1, 1))
        if self.Q.ndim == 0:
            object.__setattr__(self, "Q", self.Q.reshape(1, 1))

        # n e o numero de estados; l e o numero de observaveis.
        n = self.T.shape[0]
        l = self.Z.shape[0]
        if self.T.shape != (n, n):
            raise ValueError("T deve ser uma matriz quadrada")
        if self.R.shape[0] != n:
            raise ValueError(f"R deve ter {n} linhas")
        if self.Z.shape != (l, n):
            raise ValueError(f"Z deve ter o formato ({l}, {n})")
        if self.H.shape != (l, l):
            raise ValueError(f"H deve ter o formato ({l}, {l})")
        if self.Q.shape != (self.R.shape[1], self.R.shape[1]):
            raise ValueError(
                f"Q deve ter o formato ({self.R.shape[1]}, {self.R.shape[1]})"
            )

        if self.A is None:
            object.__setattr__(self, "A", np.zeros(l, dtype=float))
        else:
            A = np.asarray(self.A, dtype=float).reshape(-1)
            if A.shape != (l,):
                raise ValueError(f"A deve ter o formato ({l},)")
            object.__setattr__(self, "A", A)
        if self.P0 is None:
            return
        P0 = np.asarray(self.P0, dtype=float)
        if P0.shape != (n, n):
            raise ValueError(f"P0 deve ter o formato ({n}, {n})")
        object.__setattr__(self, "P0", P0)


def prepare_observations(Y, n_observables):
    """Normaliza Y para o formato (n_periodos, n_observaveis).

Regra unica usada pelo filtro, pelo suavizador e pela decomposicao historica.
Escalares e vetores unidimensionais so sao aceitos quando ha uma unica
observavel; com mais de uma, Y deve ser bidimensional. Reorganizar um vetor
em silencio poderia misturar periodos e variaveis.
"""
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 0:
        Y = Y.reshape(1, 1)
    elif Y.ndim == 1:
        if n_observables > 1:
            raise ValueError(
                "Y deve ser bidimensional quando houver mais de uma observavel"
            )
        Y = Y.reshape(-1, 1)
    if Y.ndim != 2 or Y.shape[1] != n_observables:
        raise ValueError(
            f"Y deve ter {n_observables} variável(is) observada(s)"
        )
    return Y


def kalman_filter(Y, ss):
    """Executa o filtro de Kalman e retorna log-verossimilhanca e estados.

Observacoes ausentes sao indicadas por NaN. Nesse caso, apenas as
observaveis disponiveis entram na atualizacao; observacoes totalmente
ausentes preservam a predicao anterior.

Retorno:
- ll: log-verossimilhanca acumulada;
- saida: estados preditos, estados filtrados, covariancias e inovações.

Se o modelo nao for estavel sem P0 ou uma covariancia nao puder ser
fatorada, o resultado representa uma observacao invalida com ll = -inf.
"""
    l = ss.Z.shape[0]
    Y = prepare_observations(Y, l)

    n = ss.T.shape[0]
    # RQR representa a covariancia aplicada pela transicao por choque estrutural.
    RQR = ss.R @ ss.Q @ ss.R.T

    P0 = getattr(ss, "P0", None)
    if P0 is None:
        # Sem P0, o estado inicial exige uma solucao estacionaria finita.
        if np.max(np.abs(np.linalg.eigvals(ss.T))) >= 1.0:
            return -np.inf, {}
        try:
            P = solve_discrete_lyapunov(ss.T, RQR)
        except LinAlgError:
            return -np.inf, {}
    else:
        P = np.asarray(P0, dtype=float)
        if P.shape != (n, n):
            return -np.inf, {}

    s = np.zeros(n, dtype=float)
    saida = {
        # Cada chave guarda uma matriz ou vetor reconstruido apos o loop.
        "estado_predito": [],
        "cov_predita": [],
        "estado_filtrado": [],
        "cov_filtrada": [],
        "observacao_predita": [],
        "inovacao": [],
        "cov_inovacao": [],
        "log_densidade": [],
    }
    ll = 0.0

    for y in Y:
        # Predicao antes da observacao do periodo atual.
        saida["estado_predito"].append(s.copy())
        saida["cov_predita"].append(P.copy())

        observadas = ~np.isnan(y)
        if observadas.any():
            # O filtro usa apenas as linhas de Z, H e A observadas neste periodo.
            Z_o = ss.Z[observadas]
            y_o = y[observadas]
            A_o = ss.A[observadas]
            H_o = ss.H[np.ix_(observadas, observadas)]

            observacao_predita = A_o + Z_o @ s
            inovacao = y_o - observacao_predita
            cov_inovacao = Z_o @ P @ Z_o.T + H_o
            cov_inovacao = 0.5 * (cov_inovacao + cov_inovacao.T)

            # Uma covariancia indefinida ou singular invalida o modelo nesta avaliacao.
            try:
                fator_cholesky = cho_factor(
                    cov_inovacao, lower=True, check_finite=True
                )
            except LinAlgError:
                return -np.inf, saida

            k = observadas.sum()
            tri = fator_cholesky[0]
            # Ganho de Kalman: combina predicao e inovacao observada.
            ganho = cho_solve(fator_cholesky, Z_o @ P).T
            s_f = s + ganho @ inovacao

            IKZ = np.eye(n) - ganho @ Z_o
            # Joseph form mantem a covariancia filtrada simetrica e estabilizada.
            P_f = (
                IKZ @ P @ IKZ.T
                + ganho @ H_o @ ganho.T
            )
            P_f = 0.5 * (P_f + P_f.T)

            densidade = -0.5 * (
                k * np.log(2 * np.pi)
                + 2 * np.sum(np.log(np.diag(tri)))
                + inovacao @ cho_solve(fator_cholesky, inovacao)
            )
            ll += densidade

            # Arrays completos preservam NaN nas observaveis ausentes.
            observacao_full = np.full(l, np.nan, dtype=float)
            observacao_full[observadas] = observacao_predita
            inovacao_full = np.full(l, np.nan, dtype=float)
            inovacao_full[observadas] = inovacao
            cov_inovacao_full = np.full((l, l), np.nan, dtype=float)
            cov_inovacao_full[np.ix_(observadas, observadas)] = cov_inovacao

            saida["observacao_predita"].append(observacao_full)
            saida["inovacao"].append(inovacao_full)
            saida["cov_inovacao"].append(cov_inovacao_full)
            saida["log_densidade"].append(densidade)
        else:
            # Sem observacoes, o estado filtrado coincide com o estado predito.
            s_f = s.copy()
            P_f = P.copy()
            saida["observacao_predita"].append(np.full(l, np.nan))
            saida["inovacao"].append(np.full(l, np.nan))
            saida["cov_inovacao"].append(
                np.full((l, l), np.nan)
            )
            saida["log_densidade"].append(0.0)

        saida["estado_filtrado"].append(s_f.copy())
        saida["cov_filtrada"].append(P_f.copy())

        # Avanca o modelo para o inicio do periodo seguinte.
        s = ss.T @ s_f
        P = ss.T @ P_f @ ss.T.T + RQR
        P = 0.5 * (P + P.T)

    for chave in saida:
        saida[chave] = np.asarray(saida[chave])

    return ll, saida


def kalman(A, B, H, R, Se, Phi, y):
    """Wrapper de compatibilidade com a API anterior.

Novos modulos devem usar `StateSpace` e `kalman_filter`. Os argumentos
antigos sao convertidos para o formato atual antes da execucao.

    Correspondencia antiga -> atual:
    - A -> constante de observacao;
    - B -> matriz de observacao Z;
    - H -> covariancia de medida;
    - R -> carga dos estados R;
    - Se -> covariancia dos choques Q;
    - Phi -> transicao dos estados T;
    - y -> dados observados Y.
    """
    ss = StateSpace(
        T=Phi,
        R=R,
        Z=B,
        H=H,
        Q=Se,
        A=A,
    )
    ll, saida = kalman_filter(y, ss)

    if not np.isfinite(ll):
        raise LinAlgError("A covariância da inovação não é positiva definida")

    return (
        saida["log_densidade"],
        saida["observacao_predita"],
        np.vstack(
            [np.asarray(saida["estado_predito"][0]).reshape(1, -1),
             saida["estado_filtrado"]]
        ),
        np.vstack(
            [np.asarray(saida["cov_predita"][0]).reshape(1, ss.T.shape[0],
                                                         ss.T.shape[0]),
             saida["cov_filtrada"]]
        ),
    )
