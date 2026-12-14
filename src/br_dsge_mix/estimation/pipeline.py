"""
Modulo 3: orquestracao offline dos requisitos FR-07 e FR-08.

Fluxo FR-07:
log-posterior + pontos iniciais + Sigma -> varias cadeias RWMH ->
diagnosticos -> HDF5 + Parquet + SQLite + JSON

Fluxo FR-08:
dados observados Y + modelo no espaco de estados ->
suavizacao Kalman -> estados, choques e contribuicoes historicas ->
HDF5 + Parquet + JSON

As funcoes deste modulo nao resolvem o modelo DSGE nem definem priors.
Elas recebem os resultados prontos das etapas anteriores e coordenam a
execucao e a persistencia dos artefatos.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import csv
import json
from pathlib import Path
import sqlite3

import numpy as np

from .convergence import mcmc_convergence_diagnostics
from .historical import historical_shock_decomposition
from .rwmh import rwmh_chains


def run_empirical_estimation(
    log_post: Callable[[np.ndarray], float],
    starting_points: Sequence[np.ndarray],
    Sigma: np.ndarray,
    n_draws: int,
    c: float,
    seed: int | Sequence[int],
    *,
    n_burn: int = 0,
    thin: int = 1,
    parameter_names: Sequence[str] | None = None,
    state_space_samples: Sequence | None = None,
) -> dict:
    """Executa a estimacao empírica pela interface principal do FR-07.

Entradas:
- log_post: log-posterior de um vetor theta;
- starting_points: vetor inicial de cada cadeia RWMH;
- Sigma: matriz de covariancia da proposta;
- n_draws: numero de amostras preservadas por cadeia;
- c: escala da proposta;
- seed: uma semente inteira ou uma sequencia com uma semente por cadeia;
- n_burn: iteracoes descartadas no inicio;
- thin: intervalo entre amostras preservadas;
- parameter_names: nomes opcionais das dimensoes de theta;
- state_space_samples: objetos opcionais de espaco de estados para salvar.

Saidas:
- chains: amostras com formato (n_cadeias, n_amostras, n_parametros);
- log_posterior: valores por cadeia e amostra;
- acceptance_rates: taxa de aceitacao por cadeia;
- diagnostics: R-hat, ESS e criterios de convergencia;
- metadata: configuracao usada para reproduzir e persistir a execucao.

A coordenacao nao altera as cadeias; ela apenas calcula os diagnosticos
apos `rwmh_chains` terminar.
"""
    chains, logp, acceptance = rwmh_chains(
        log_post,
        starting_points,
        Sigma,
        n_draws,
        c,
        seed,
        n_burn=n_burn,
        thin=thin,
    )
    diagnostics = mcmc_convergence_diagnostics(chains, acceptance)
    return {
        "chains": chains,
        "log_posterior": logp,
        "acceptance_rates": acceptance,
        "diagnostics": diagnostics,
        "metadata": {
            "seed": seed,
            "c": c,
            "Sigma": np.asarray(Sigma, dtype=float),
            "n_draws": n_draws,
            "n_burn": n_burn,
            "thin": thin,
            "starting_points": np.asarray(starting_points, dtype=float),
            "parameter_names": (
                list(parameter_names)
                if parameter_names is not None
                else None
            ),
            "state_space_samples": state_space_samples,
        },
    }


def posterior_point_estimate(
    chains: np.ndarray,
    statistic: str = "mean",
) -> np.ndarray:
    """Resume as cadeias em um unico vetor theta (media ou mediana posterior).

Entrada:
- chains: cadeias no formato (n_cadeias, n_amostras, n_parametros), ja sem
  burn-in e com thinning aplicado, como devolvidas por `rwmh_chains`;
- statistic: "mean" ou "median".

Saida:
- vetor theta com uma posicao por parametro, na ordem dos priors.

O vetor serve para resolver o modelo e alimentar `run_historical_analysis`.
"""
    chains = np.asarray(chains, dtype=float)
    if chains.ndim != 3:
        raise ValueError(
            "chains deve ter formato (n_cadeias, n_amostras, n_parametros)"
        )
    if statistic not in ("mean", "median"):
        raise ValueError("statistic deve ser 'mean' ou 'median'")
    flat = chains.reshape(-1, chains.shape[-1])
    reducer = np.mean if statistic == "mean" else np.median
    return reducer(flat, axis=0)


def run_historical_analysis(
    Y: np.ndarray,
    ss,
    shock_names: Sequence[str],
    shock_groups: Mapping[str, Sequence[int]],
    *,
    observable_names: Sequence[str] | None = None,
    state_names: Sequence[str] | None = None,
    period_names: Sequence[str] | None = None,
    theta: np.ndarray | None = None,
    theta_label: str | None = None,
    parameter_names: Sequence[str] | None = None,
) -> dict:
    """Executa a suavizacao Kalman e a decomposicao historica do FR-08.

Entradas:
- Y: dados observados no formato (n_periodos, n_observaveis);
- ss: objeto com T, R, Z, H, Q e, opcionalmente, A e P0, resolvido em theta;
- shock_names: nome de cada coluna de R;
- shock_groups: mapeamento de grupos economicos para indices de choque;
- observable_names: nomes opcionais das observaveis;
- state_names: nomes opcionais dos estados;
- period_names: nomes opcionais dos periodos;
- theta: vetor de parametros usado para resolver `ss`;
- theta_label: descricao de theta (por exemplo "media posterior");
- parameter_names: nomes dos parametros, na ordem de theta.

Saida:
- dicionario de `historical_shock_decomposition`, acrescido de `metadata`
  com theta, seu rotulo e os nomes dos parametros.

Os nomes economicos sao rotulos; os agrupamentos continuam definidos pelos
indices das colunas da matriz R. A decomposicao e condicional a um unico
theta; ela nao propaga a incerteza dos parametros.
"""
    result = historical_shock_decomposition(
        Y,
        ss,
        shock_names,
        shock_groups,
        observable_names=observable_names,
        state_names=state_names,
        period_names=period_names,
    )
    theta_array = None
    names = None
    if theta is not None:
        theta_array = np.asarray(theta, dtype=float).reshape(-1)
        if not np.all(np.isfinite(theta_array)):
            raise ValueError("theta deve conter apenas valores finitos")
    if parameter_names is not None:
        names = [str(name) for name in parameter_names]
        if theta_array is not None and len(names) != theta_array.size:
            raise ValueError(
                "parameter_names deve ter uma entrada por elemento de theta"
            )
    result["metadata"] = {
        "theta": theta_array,
        "theta_label": theta_label,
        "parameter_names": names,
    }
    return result


def save_empirical_artifacts(
    output_dir: str | Path,
    estimation_result: Mapping,
) -> tuple[Path, Path]:
    """Persiste o resultado empirico em quatro formatos interligados.

Entrada:
- output_dir: diretorio de destino;
- estimation_result: dicionario retornado por `run_empirical_estimation`.

Saidas:
- caminho de `posterior_chains.h5`;
- caminho de `posterior_diagnostics.json`.

Arquivos adicionais gerados no diretorio:
- posterior_chains.parquet;
- posterior_chains.sqlite.

HDF5:
- conserva cadeias, log-posterior, taxas e metadados;
- pode incluir Sigma, pontos iniciais, nomes e amostras de espaco de estados.

Parquet e SQLite:
- guardam uma linha por cadeia, amostra e parametro;
- permitem consulta das cadeias por `chain_id`, `draw_id` e `parameter`.

JSON:
- resume R-hat, ESS, taxas de aceitação, convergencia e metadados.

Se h5py ou pyarrow nao estiverem disponiveis, uma excecao explicita informa
qual dependencia falta.
"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    h5_path = output_dir / "posterior_chains.h5"
    # O HDF5 preserva arrays completos, que seriam menos naturais em CSV.
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(
            "h5py e necessario para salvar posterior_chains.h5"
        ) from exc

    with h5py.File(h5_path, "w") as h5:
        # Matrizes principais da posterior.
        h5.create_dataset("chains", data=estimation_result["chains"])
        h5.create_dataset(
            "log_posterior",
            data=estimation_result["log_posterior"],
        )
        h5.create_dataset(
            "acceptance_rates",
            data=estimation_result["acceptance_rates"],
        )
        metadata = estimation_result.get("metadata", {})
        h5.attrs["seed"] = str(metadata.get("seed", ""))
        h5.attrs["c"] = float(metadata.get("c", 0.0))
        h5.attrs["n_draws"] = int(metadata.get("n_draws", 0))
        h5.attrs["n_burn"] = int(metadata.get("n_burn", 0))
        h5.attrs["thin"] = int(metadata.get("thin", 1))
        if "Sigma" in metadata:
            h5.create_dataset("Sigma", data=metadata["Sigma"])
        if "starting_points" in metadata:
            h5.create_dataset(
                "starting_points",
                data=metadata["starting_points"],
            )
        if "parameter_names" in metadata and metadata["parameter_names"] is not None:
            h5.create_dataset(
                "parameter_names",
                data=np.asarray(
                    metadata["parameter_names"],
                    dtype=object,
                ),
                dtype=h5py.string_dtype("utf-8"),
            )
        state_space_samples = metadata.get("state_space_samples")
        if state_space_samples:
            # Cada amostra recebe uma subarvore independente do espaco de estados.
            for index, ss in enumerate(state_space_samples):
                group = h5.create_group(f"state_space/{index}")
                for name in ("T", "R", "Z", "H", "Q", "A", "P0"):
                    value = getattr(ss, name, None)
                    if value is not None:
                        group.create_dataset(
                            name,
                            data=np.asarray(value, dtype=float),
                        )

    diagnostics = estimation_result["diagnostics"]
    rhat_values = np.asarray(diagnostics["rhat"], dtype=float)
    rhat_json = [
        None if not np.isfinite(value) else float(value)
        for value in rhat_values
    ]
    json_payload = {
        "rhat": rhat_json,
        "acceptance_rates": np.asarray(
            diagnostics["acceptance_rates"]
        ).tolist(),
        "mean_acceptance_rate": diagnostics["mean_acceptance_rate"],
        "converged": diagnostics["converged"],
        "converged_parameters": np.asarray(
            diagnostics["converged_parameters"]
        ).tolist(),
        "effective_sample_size": np.asarray(
            diagnostics["effective_sample_size"]
        ).tolist(),
        "acceptance_ok": bool(diagnostics["acceptance_ok"]),
        "metadata": {
            "seed": str(metadata.get("seed", "")),
            "c": float(metadata.get("c", 0.0)),
            "n_draws": int(metadata.get("n_draws", 0)),
            "n_burn": int(metadata.get("n_burn", 0)),
            "thin": int(metadata.get("thin", 1)),
            "acceptance_rate_outside_target":
                bool(
                    np.any(np.asarray(
                        diagnostics["acceptance_rates"]
                    ) < 0.15)
                    or np.any(np.asarray(
                        diagnostics["acceptance_rates"]
                    ) > 0.40)
                ),
        },
    }
    json_path = output_dir / "posterior_diagnostics.json"
    json_path.write_text(
        json.dumps(json_payload, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    parquet_path = output_dir / "posterior_chains.parquet"
    # O formato tabular repete cada parametro como uma coluna de dados nominal.
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "pyarrow e necessario para salvar posterior_chains.parquet"
        ) from exc

    chains = np.asarray(estimation_result["chains"], dtype=float)
    log_posterior = np.asarray(
        estimation_result["log_posterior"],
        dtype=float,
    )
    chains_2d = chains.reshape(-1, chains.shape[-1])
    # Identificadores permitem distinguir cadeia e iteracao apos a achatamento.
    n_chains = chains.shape[0]
    n_draws = chains.shape[1]
    chain_ids = np.repeat(np.arange(n_chains), n_draws)
    draw_ids = np.tile(np.arange(n_draws), n_chains)
    parameter_names = np.asarray(
        metadata.get("parameter_names")
        or [f"parameter_{index}" for index in range(chains.shape[-1])],
        dtype=str,
    )
    parameter_names_repeated = np.repeat(parameter_names[np.newaxis, :], chains.size // chains.shape[-1], axis=0)
    rows = np.column_stack(
        (
            np.repeat(chain_ids, chains.shape[-1]),
            np.repeat(draw_ids, chains.shape[-1]),
            parameter_names_repeated.ravel(),
            chains_2d.ravel(),
            np.repeat(log_posterior.ravel(), chains.shape[-1]),
        )
    )
    table = pa.table(
        {
            "chain_id": pa.array(rows[:, 0].astype(int)),
            "draw_id": pa.array(rows[:, 1].astype(int)),
            "parameter": pa.array(rows[:, 2]),
            "value": pa.array(rows[:, 3].astype(float)),
            "log_posterior": pa.array(rows[:, 4].astype(float)),
        }
    )
    pq.write_table(table, parquet_path)

    sqlite_path = output_dir / "posterior_chains.sqlite"
    # SQLite oferece a mesma estrutura tabular para consultas SQL locais.
    with sqlite3.connect(sqlite_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS posterior_draws (
                chain_id INTEGER NOT NULL,
                draw_id INTEGER NOT NULL,
                parameter TEXT NOT NULL,
                value REAL NOT NULL,
                log_posterior REAL NOT NULL
            )
            """
        )
        connection.execute("DELETE FROM posterior_draws")
        connection.executemany(
            "INSERT INTO posterior_draws VALUES (?, ?, ?, ?, ?)",
            [
                (
                    int(rows[index, 0]),
                    int(rows[index, 1]),
                    str(rows[index, 2]),
                    float(rows[index, 3]),
                    float(rows[index, 4]),
                )
                for index in range(rows.shape[0])
            ],
        )
        connection.commit()
    return h5_path, json_path


def _period_labels(historical_result: Mapping) -> list[str]:
    """Rotulos dos periodos; usa o indice quando nao ha nomes."""
    periods = np.asarray(historical_result["states"]).shape[0]
    names = historical_result["period_names"]
    if names is None:
        return [str(index) for index in range(periods)]
    return [str(name) for name in names]


def historical_long_table(historical_result: Mapping) -> dict[str, list]:
    """Tabela longa da decomposicao historica, uma linha por valor.

Colunas:
- period, period_index: rotulo e posicao do periodo;
- kind: "state" ou "observable";
- name: nome do estado ou da observavel;
- component_type: "smoothed", "initial_conditions", "shock", "constant",
  "measurement_error" ou "data";
- component: nome do grupo de choques quando component_type e "shock";
  nos demais casos repete component_type;
- value: valor numerico finito.

Para cada observavel, constant + initial_conditions + soma dos shock +
measurement_error reproduz data. `smoothed` e o total implicito no modelo
(constant + initial_conditions + soma dos shock). Valores ausentes
(NaN) nao geram linha.
"""
    columns = {
        "period": [],
        "period_index": [],
        "kind": [],
        "name": [],
        "component_type": [],
        "component": [],
        "value": [],
    }
    labels = _period_labels(historical_result)

    def add(kind, name, component_type, component, values):
        values = np.asarray(values, dtype=float).reshape(-1)
        for index, value in enumerate(values):
            if not np.isfinite(value):
                continue
            columns["period"].append(labels[index])
            columns["period_index"].append(index)
            columns["kind"].append(kind)
            columns["name"].append(str(name))
            columns["component_type"].append(component_type)
            columns["component"].append(component)
            columns["value"].append(float(value))

    periods = len(labels)
    states = np.asarray(historical_result["states"], dtype=float)
    for i, name in enumerate(historical_result["state_names"]):
        add("state", name, "smoothed", "smoothed", states[:, i])
        add(
            "state", name, "initial_conditions", "initial_conditions",
            np.asarray(historical_result["initial_conditions"])[:, i],
        )
        for group, values in historical_result["shock_contributions"].items():
            add("state", name, "shock", group, np.asarray(values)[:, i])

    observed = np.asarray(historical_result["observed_states"], dtype=float)
    for k, name in enumerate(historical_result["observable_names"]):
        add("observable", name, "smoothed", "smoothed", observed[:, k])
        add(
            "observable", name, "constant", "constant",
            np.full(periods, historical_result["observable_constant"][k]),
        )
        add(
            "observable", name, "initial_conditions", "initial_conditions",
            np.asarray(historical_result["observable_initial_conditions"])[:, k],
        )
        for group, values in historical_result[
            "observable_shock_contributions"
        ].items():
            add("observable", name, "shock", group, np.asarray(values)[:, k])
        add(
            "observable", name, "measurement_error", "measurement_error",
            np.asarray(historical_result["measurement_error"])[:, k],
        )
        add(
            "observable", name, "data", "data",
            np.asarray(historical_result["data"])[:, k],
        )
    return columns


def historical_shocks_table(historical_result: Mapping) -> dict[str, list]:
    """Tabela longa dos choques estruturais suavizados.

Colunas: period, period_index, shock, group, value. O choque de uma linha
e o do proprio periodo (convencao contemporanea de `historical.py`).
"""
    columns = {
        "period": [],
        "period_index": [],
        "shock": [],
        "group": [],
        "value": [],
    }
    labels = _period_labels(historical_result)
    group_of = {}
    for group, indices in historical_result["shock_groups"].items():
        for index in indices:
            group_of[index] = group
    shocks = np.asarray(historical_result["structural_shocks"], dtype=float)
    for j, shock in enumerate(historical_result["shock_names"]):
        for t, value in enumerate(shocks[:, j]):
            columns["period"].append(labels[t])
            columns["period_index"].append(t)
            columns["shock"].append(str(shock))
            columns["group"].append(group_of[j])
            columns["value"].append(float(value))
    return columns


def _records(columns: Mapping[str, list]) -> list[dict]:
    keys = list(columns)
    return [dict(zip(keys, row)) for row in zip(*(columns[k] for k in keys))]


def export_historical_tables(
    output_dir: str | Path,
    historical_result: Mapping,
    formats: Sequence[str] = ("csv", "json"),
) -> dict[str, Path]:
    """Exporta as tabelas longas da decomposicao em CSV e/ou JSON.

Arquivos gerados:
- historical_shock_decomposition.csv e historical_structural_shocks.csv;
- historical_tables.json, com as chaves `decomposition` e
  `structural_shocks`, cada uma uma lista de registros.

Saida: dicionario com os caminhos `csv`, `csv_shocks` e `json_tables`,
conforme os formatos pedidos.
"""
    unknown = set(formats) - {"csv", "json"}
    if unknown:
        raise ValueError(f"Formatos nao suportados: {sorted(unknown)}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    decomposition = historical_long_table(historical_result)
    shocks = historical_shocks_table(historical_result)
    paths: dict[str, Path] = {}

    if "csv" in formats:
        for key, filename, table in (
            ("csv", "historical_shock_decomposition.csv", decomposition),
            ("csv_shocks", "historical_structural_shocks.csv", shocks),
        ):
            path = output_dir / filename
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(list(table))
                for row in zip(*table.values()):
                    # repr preserva os 17 digitos significativos do float.
                    writer.writerow(
                        [repr(v) if isinstance(v, float) else v for v in row]
                    )
            paths[key] = path

    if "json" in formats:
        path = output_dir / "historical_tables.json"
        path.write_text(
            json.dumps(
                {
                    "decomposition": _records(decomposition),
                    "structural_shocks": _records(shocks),
                },
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        paths["json_tables"] = path
    return paths


def save_historical_artifacts(
    output_dir: str | Path,
    historical_result: Mapping,
    *,
    export_tables: bool = True,
) -> dict[str, Path]:
    """Persiste a decomposicao historica em HDF5, Parquet, JSON, CSV.

Entrada:
- output_dir: diretorio de destino;
- historical_result: dicionario retornado por `run_historical_analysis`;
- export_tables: tambem grava CSV e JSON das tabelas longas.

Saida:
- dicionario com os caminhos `hdf5`, `parquet`, `parquet_shocks`, `json` e,
  se export_tables, `csv`, `csv_shocks` e `json_tables`.

HDF5 conserva estados, choques, condicoes iniciais, contribuicoes de
estados e de observaveis, erro de medida, dados, covariancias, nomes,
grupos de choques e o theta usado.
Parquet (esquema versao 2) guarda a tabela longa de `historical_long_table`
e a de choques de `historical_shocks_table`.
JSON conserva erros de reconstrucao, log-verossimilhanca, rotulos, grupos e
theta.
"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = historical_result.get("metadata") or {}

    h5_path = output_dir / "historical_shock_decomposition.h5"
    # Arrays temporais e matrizes completas sao preservados no HDF5.
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(
            "h5py e necessario para salvar a decomposicao historica"
        ) from exc

    def strings(handle, name, values):
        handle.create_dataset(
            name,
            data=np.asarray([str(v) for v in values], dtype=object),
            dtype=h5py.string_dtype("utf-8"),
        )

    arrays = (
        "states",
        "structural_shocks",
        "initial_conditions",
        "observed_states",
        "observable_initial_conditions",
        "observable_constant",
        "measurement_error",
        "data",
        "cov_smoothed",
        "cov_smoothed_augmented",
    )
    with h5py.File(h5_path, "w") as h5:
        for name in arrays:
            h5.create_dataset(
                name,
                data=np.asarray(historical_result[name], dtype=float),
            )
        group = h5.create_group("shock_contributions")
        for name, values in historical_result["shock_contributions"].items():
            group.create_dataset(name, data=np.asarray(values, dtype=float))
        group = h5.create_group("observable_shock_contributions")
        for name, values in historical_result[
            "observable_shock_contributions"
        ].items():
            group.create_dataset(name, data=np.asarray(values, dtype=float))
        group = h5.create_group("shock_groups")
        for name, indices in historical_result["shock_groups"].items():
            group.create_dataset(name, data=np.asarray(indices, dtype=int))
        strings(h5, "period_names", _period_labels(historical_result))
        strings(h5, "state_names", historical_result["state_names"])
        strings(h5, "observable_names", historical_result["observable_names"])
        strings(h5, "shock_names", historical_result["shock_names"])
        h5.attrs["log_likelihood"] = float(historical_result["log_likelihood"])
        h5.attrs["schema_version"] = 2
        if metadata.get("theta") is not None:
            h5.create_dataset("theta", data=np.asarray(metadata["theta"]))
        if metadata.get("parameter_names") is not None:
            strings(h5, "parameter_names", metadata["parameter_names"])
        if metadata.get("theta_label") is not None:
            h5.attrs["theta_label"] = str(metadata["theta_label"])

    json_path = output_dir / "historical_shock_decomposition.json"
    theta = metadata.get("theta")
    json_payload = {
        "schema_version": 2,
        "reconstruction_error":
            historical_result["reconstruction_error"],
        "observable_reconstruction_error":
            historical_result["observable_reconstruction_error"],
        "data_reconstruction_error":
            historical_result["data_reconstruction_error"],
        "log_likelihood":
            historical_result["log_likelihood"],
        "observable_names":
            historical_result["observable_names"],
        "state_names":
            historical_result["state_names"],
        "period_names":
            historical_result["period_names"],
        "shock_names":
            historical_result["shock_names"],
        "shock_groups":
            historical_result["shock_groups"],
        "theta": None if theta is None else np.asarray(theta).tolist(),
        "theta_label": metadata.get("theta_label"),
        "parameter_names": metadata.get("parameter_names"),
    }
    json_path.write_text(
        json.dumps(json_payload, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "pyarrow e necessario para salvar a decomposicao historica"
        ) from exc

    decomposition_schema = pa.schema(
        [
            ("period", pa.string()),
            ("period_index", pa.int64()),
            ("kind", pa.string()),
            ("name", pa.string()),
            ("component_type", pa.string()),
            ("component", pa.string()),
            ("value", pa.float64()),
        ]
    )
    shocks_schema = pa.schema(
        [
            ("period", pa.string()),
            ("period_index", pa.int64()),
            ("shock", pa.string()),
            ("group", pa.string()),
            ("value", pa.float64()),
        ]
    )
    parquet_path = output_dir / "historical_shock_decomposition.parquet"
    pq.write_table(
        pa.table(
            historical_long_table(historical_result),
            schema=decomposition_schema,
        ),
        parquet_path,
    )
    parquet_shocks_path = output_dir / "historical_structural_shocks.parquet"
    pq.write_table(
        pa.table(
            historical_shocks_table(historical_result),
            schema=shocks_schema,
        ),
        parquet_shocks_path,
    )

    paths = {
        "hdf5": h5_path,
        "parquet": parquet_path,
        "parquet_shocks": parquet_shocks_path,
        "json": json_path,
    }
    if export_tables:
        paths.update(export_historical_tables(output_dir, historical_result))
    return paths
