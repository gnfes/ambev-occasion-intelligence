"""Generalização por região: o modelo prevê bem uma região que ele não viu no treino?

O brief (seção 6) pede, além da validação temporal, splits por região ou canal para
medir generalização. A POF não registra canal, então o split é por região, combinado
com o tempo:

- Para cada região R, a logística das features finais é treinada na POF 2008-09 sem R
  e avaliada na POF 2017-18 só em R (fora da região e fora do tempo).
- Comparações, nas mesmas linhas de R em 2017-18:
  1. o baseline dia × turno treinado em 2008-09 sem R (o "sexta à noite" sem ML);
  2. a mesma logística treinada em 2008-09 com todas as regiões (o que se perde por
     não ter visto R).
- Métrica principal: PR-AUC, como na validação temporal. Também recall e lift nos 10%
  maiores (dentro da região). IC95 das diferenças por bootstrap pareado de setores
  censitários de R (mesma reamostragem para as três previsões).

Só ranking: as probabilidades não são recalibradas, porque a pergunta é se o modelo
ordena os turnos de uma região nova, não se acerta o nível dela (o nível por região é
medido e corrigido em `vies_grupos`).

    uv run python -m occasion.modelagem.regioes
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from occasion.modelagem import treino as t
from occasion.modelagem.experimentos import FEATURES_FINAIS
from occasion.paths import PROCESSED_DIR

REGIOES = ["Norte", "Nordeste", "Sudeste", "Sul", "Centro-Oeste"]
N_BOOT = 300
SEMENTE = 2026


def _recall_topo(y: np.ndarray, p: np.ndarray, sample_weight: np.ndarray) -> float:
    if not y.any():
        return float("nan")
    topo = sample_weight * t.fracao_topo(p, sample_weight)
    return float((y * topo).sum() / (y * sample_weight).sum())


def _pr_auc(y: np.ndarray, p: np.ndarray, sample_weight: np.ndarray) -> float:
    """PR-AUC, ou NaN numa réplica sem ocasião (fica fora do IC95)."""
    if not y.any():
        return float("nan")
    return float(average_precision_score(y, p, sample_weight=sample_weight))


def _ic(serie: pd.Series) -> list[float]:
    """IC95 percentil, ignorando réplicas sem ocasião (NaN)."""
    serie = serie.dropna()
    return [float(serie.quantile(0.025)), float(serie.quantile(0.975))]


def avaliar_regiao(
    antiga: pd.DataFrame,
    recente: pd.DataFrame,
    regiao: str,
    modelo_todas: t.Modelo,
    n_boot: int = N_BOOT,
) -> dict:
    """Métricas em 2017-18 na `regiao`, com o modelo treinado em 2008-09 sem ela."""
    treino = antiga[antiga["regiao"].astype(str) != regiao]
    teste = recente[recente["regiao"].astype(str) == regiao].reset_index(drop=True)
    y = teste[t.ALVO].astype(int).to_numpy()
    w = teste["peso_metrica"].to_numpy()
    prev = {
        "sem_regiao": t.Modelo("logistica", FEATURES_FINAIS).fit(treino).predict(teste),
        "baseline": t.Baseline().fit(treino).predict(teste),
        "com_regiao": modelo_todas.predict(teste),
    }
    linha = {"regiao": regiao, "positivos": int(y.sum()), "linhas": len(teste)}
    for k, p in prev.items():
        m = t.metricas(y, p, w)
        linha[f"pr_auc_{k}"] = m["pr_auc"]
        linha[f"recall_top10_{k}"] = m["recall_top10"]
        linha[f"lift_top10_{k}"] = m["lift_top10"]
    for nome, metrica in (("pr_auc", _pr_auc), ("recall_top10", _recall_topo)):
        boot = t.bootstrap_setor(teste, prev, metrica=metrica, n=n_boot, semente=SEMENTE)
        dif_base = boot["sem_regiao"] - boot["baseline"]
        dif_todas = boot["sem_regiao"] - boot["com_regiao"]
        linha[f"{nome}_vs_baseline"] = linha[f"{nome}_sem_regiao"] - linha[f"{nome}_baseline"]
        linha[f"{nome}_vs_baseline_ic95"] = _ic(dif_base)
        linha[f"{nome}_vs_com_regiao"] = linha[f"{nome}_sem_regiao"] - linha[f"{nome}_com_regiao"]
        linha[f"{nome}_vs_com_regiao_ic95"] = _ic(dif_todas)
    return linha


def rodar(saida: Path = PROCESSED_DIR, n_boot: int = N_BOOT) -> Path:
    antiga = t.preparar(t.carregar("2008_2009"))
    recente = t.preparar(t.carregar("2017_2018"))
    todas = t.Modelo("logistica", FEATURES_FINAIS).fit(antiga)
    linhas = [avaliar_regiao(antiga, recente, r, todas, n_boot) for r in REGIOES]
    df = pd.DataFrame(linhas)
    saida.mkdir(parents=True, exist_ok=True)
    df.to_csv(saida / "generalizacao_regiao.csv", index=False)
    destino = saida / "generalizacao_regiao.md"
    destino.write_text(relatorio(df, n_boot), encoding="utf-8")
    return destino


def _f(x: float, casas: int = 4) -> str:
    return f"{x:.{casas}f}".replace(".", ",")


def _fic(ic: list[float], casas: int = 4) -> str:
    return f"{_f(ic[0], casas)} a {_f(ic[1], casas)}"


def relatorio(df: pd.DataFrame, n_boot: int = N_BOOT) -> str:
    linhas = [
        "# Generalização por região",
        "",
        (
            "Para cada região, a logística final (7 features) é treinada na POF 2008-09 sem a "
            "região e avaliada na POF 2017-18 só nela: fora da região e fora do tempo. "
            "Comparações nas mesmas linhas: o baseline dia × turno treinado sem a região e a "
            "mesma logística treinada com todas as regiões. IC95 por bootstrap pareado de "
            f"setores censitários da região ({n_boot} réplicas, semente {SEMENTE}). "
            "Gerado por `occasion.modelagem.regioes`."
        ),
        "",
        "## PR-AUC",
        "",
        (
            "| Região | Ocasiões | Sem a região | Baseline | Com a região | "
            "Sem − baseline (IC95) | Sem − com (IC95) |"
        ),
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for _, r in df.iterrows():
        linhas.append(
            f"| {r['regiao']} | {r['positivos']} | {_f(r['pr_auc_sem_regiao'])} | "
            f"{_f(r['pr_auc_baseline'])} | {_f(r['pr_auc_com_regiao'])} | "
            f"{_f(r['pr_auc_vs_baseline'])} ({_fic(r['pr_auc_vs_baseline_ic95'])}) | "
            f"{_f(r['pr_auc_vs_com_regiao'])} ({_fic(r['pr_auc_vs_com_regiao_ic95'])}) |"
        )
    linhas += [
        "",
        "## Recall nos 10% maiores da região",
        "",
        (
            "| Região | Sem a região | Baseline | Com a região | Sem − baseline (IC95) | "
            "Sem − com (IC95) |"
        ),
        "|---|---:|---:|---:|---|---|",
    ]
    for _, r in df.iterrows():
        linhas.append(
            f"| {r['regiao']} | {_f(100 * r['recall_top10_sem_regiao'], 1)}% | "
            f"{_f(100 * r['recall_top10_baseline'], 1)}% | "
            f"{_f(100 * r['recall_top10_com_regiao'], 1)}% | "
            f"{_f(100 * r['recall_top10_vs_baseline'], 1)} pp "
            f"({_fic([100 * x for x in r['recall_top10_vs_baseline_ic95']], 1)}) | "
            f"{_f(100 * r['recall_top10_vs_com_regiao'], 1)} pp "
            f"({_fic([100 * x for x in r['recall_top10_vs_com_regiao_ic95']], 1)}) |"
        )
    linhas += [
        "",
        "## Limites",
        "",
        "- A POF não registra canal (delivery, pizzaria), então não há split por canal.",
        (
            "- Só ranking: o nível da probabilidade por região é medido e corrigido em "
            "`vies_por_grupo.md`."
        ),
        "- Regiões com poucas ocasiões (Norte, Centro-Oeste) têm intervalos largos.",
        "",
    ]
    return "\n".join(linhas)


def main() -> None:
    print(rodar())


if __name__ == "__main__":
    main()
