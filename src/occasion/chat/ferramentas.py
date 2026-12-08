"""Ferramentas do chat: resumos do Decision Engine, do modelo, do Mapa e do Trend Radar.

São as mesmas fontes de `/predict`, `/mapa` e `/radar`, reduzidas ao que uma resposta
precisa. Erro de entrada volta como `{"erro": ...}` em vez de exceção, para o modelo de
linguagem poder corrigir a chamada.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from occasion.decisao import engine, personas
from occasion.modelagem import final
from occasion.modelagem import incerteza as inc

REPO = "https://github.com/gnfes/ambev-occasion-intelligence/blob/main"

# Resultados dos experimentos que não ficam no metadata do modelo, copiados dos relatórios
# versionados (a fonte de cada bloco vai junto na resposta).
CANDIDATOS = {
    "regra": "maior PR-AUC na metade de seleção dos setores de 2017-18; se a diferença para um "
    "candidato mais simples tem IC95 com zero, fica o mais simples. A outra metade só mede.",
    "pr_auc_avaliacao": {
        "logistica (escolhida)": 0.0274,
        "logistica + turno x dia": 0.0279,
        "lightgbm regularizado": 0.0266,
        "automl (flaml, lgbm)": 0.0231,
        "random forest": 0.0211,
    },
    "fonte": f"{REPO}/docs/relatorios/candidatos_occasion_score.md",
}
IMPORTANCIA = {
    "metodo": "queda da PR-AUC ao embaralhar a feature (permutation importance)",
    "queda_pct": {
        "turno": 80,
        "dia_semana": 29,
        "renda": 19,
        "faixa_idade": 13,
        "regiao": 5,
    },
    "fonte": f"{REPO}/docs/relatorios/avaliacao_occasion_score.md",
}

UF_REGIAO = {
    **dict.fromkeys(["AC", "AM", "AP", "PA", "RO", "RR", "TO"], "Norte"),
    **dict.fromkeys(["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"], "Nordeste"),
    **dict.fromkeys(["ES", "MG", "RJ", "SP"], "Sudeste"),
    **dict.fromkeys(["PR", "RS", "SC"], "Sul"),
    **dict.fromkeys(["DF", "GO", "MS", "MT"], "Centro-Oeste"),
}


@dataclass
class Ferramentas:
    modelo: final.OccasionScore
    incerteza: inc.Incerteza | None
    mapa: list[dict]
    radar: dict | None
    # Personas sugeridas nesta resposta (o front mostra como cartões).
    personas: list[dict] = field(default_factory=list)

    def sugerir_personas(
        self,
        objetivo: str | None = None,
        regiao: str | None = None,
        canal: str | None = None,
        dia_semana: int = 6,
        turno: str = "noite",
        quantidade: int = 4,
    ) -> dict:
        try:
            if isinstance(dia_semana, float) and dia_semana.is_integer():
                dia_semana = int(dia_semana)
            r = personas.sugerir(
                self.modelo,
                self.incerteza,
                objetivo=objetivo or None,
                regiao=regiao or None,
                canal=canal or None,
                dia_semana=dia_semana,
                turno=turno,
                quantidade=int(quantidade),
            )
        except (ValueError, TypeError) as erro:
            return {"erro": str(erro)}
        # Mais de uma chamada na mesma resposta (ex.: comparar regiões) soma os cartões.
        vistos = {(str(p["contexto"]), str(p["momento"])) for p in self.personas}
        for p in r["personas"]:
            nova = {**p, "momento": {"dia_semana": dia_semana, "turno": turno}}
            if (str(nova["contexto"]), str(nova["momento"])) not in vistos:
                self.personas.append(nova)
        return {
            "pedido": r["pedido"],
            "personas": [
                {
                    "perfil": p["perfil"],
                    "occasion_score": p["occasion_score"],
                    "faixa": p["classification"],
                    "recomendacao": p["recommendation_name"],
                    "regra": p["rule"],
                    "sinal_de_associacao": p["sinal"],
                }
                for p in r["personas"]
            ],
            "como_foram_escolhidas": r["como"],
            "fonte": "Occasion Score (POF 2008-09 e 2017-18, IBGE) e Decision Engine",
        }

    def consultar_contexto(
        self,
        turno: str,
        dia_semana: int,
        regiao: str,
        tipo_area: str,
        faixa_idade: str,
        sexo: str,
        renda_sm: float,
        canal: str | None = None,
    ) -> dict:
        try:
            if isinstance(dia_semana, float) and dia_semana.is_integer():
                dia_semana = int(dia_semana)  # JSON do modelo de linguagem pode vir como 6.0
            contexto = engine.Contexto(
                turno=turno,
                dia_semana=dia_semana,
                regiao=regiao,
                tipo_area=tipo_area,
                faixa_idade=faixa_idade,
                sexo=sexo,
                renda_sm=float(renda_sm),
                canal=canal or None,
            )
        except (ValueError, TypeError) as erro:
            return {"erro": str(erro)}
        r = engine.decidir(contexto, self.modelo, incerteza=self.incerteza).como_dict()
        plano = r.get("activation_plan") or {}
        cidades = (plano.get("onde") or {}).get("cidades") or []
        return {
            "contexto": {
                "turno": turno,
                "dia": engine.DIAS[contexto.dia_semana],
                "regiao": regiao,
                "tipo_area": tipo_area,
                "faixa_idade": faixa_idade,
                "sexo": sexo,
                "renda_sm": contexto.renda_sm,
                "classe": contexto.classe,
                "canal": contexto.canal,
            },
            "occasion_score": r["occasion_score"],
            "occasion_score_ic95": r["uncertainty"].get("occasion_score_ic95"),
            "probabilidade_pct": r["occasion_probability_pct"],
            "faixa": r["classification"],
            "faixa_estavel": r["uncertainty"].get("faixa_estavel"),
            "avisos_incerteza": r["uncertainty"].get("avisos"),
            "fatores": [
                {"fator": f["rotulo"], "valor": f["valor"], "efeito": f["direcao"]}
                for f in r["top_factors"]
            ],
            "recomendacao": r["recommendation_name"],
            "justificativa": r["recommendation_reason"],
            "canal": r["recommendation_channel"],
            "mensagens": r["messages"],
            "melhor_momento": {
                k: r["best_moment"][k] for k in ("dia", "turno", "occasion_score", "classification")
            },
            "posicao_na_classe": r["class_position"],
            "cidades_sugeridas": [c["municipio"] + "/" + c["uf"] for c in cidades],
            "fontes": [f"{f['fonte']} ({f['ano']})" for f in r["sources"]],
        }

    def mapa_oportunidade(self, uf: str | None = None, limite: int = 5) -> dict:
        pontos = self.mapa
        if uf:
            uf = uf.upper()
            if uf not in UF_REGIAO:
                return {"erro": f"UF desconhecida: {uf}"}
            pontos = [p for p in pontos if p["uf"] == uf]
        limite = max(1, min(int(limite), 20))
        return {
            "uf": uf,
            "municipios_no_recorte": len(pontos),
            "ranking": [
                {
                    "prioridade_nacional": p["prioridade"],
                    "municipio": p["municipio"],
                    "uf": p["uf"],
                    "recomendacao": p["recomendacao"],
                    "ocasioes_semana": p["ocasioes_semana"],
                    "pizzarias_por_100k": p["pizzarias_100k"],
                    "justificativa": p["justificativa"],
                }
                for p in pontos[:limite]
            ],
            "fonte": "Mapa de Oportunidade (POF 2017-18, Censo 2022, CNPJ e OpenStreetMap)",
        }

    def metricas_modelo(self) -> dict:
        """Como o modelo foi escolhido e validado, com as métricas contra o baseline."""
        meta = self.modelo.metadata
        val = meta.get("validacao_temporal") or {}
        return {
            "modelo": meta.get("algoritmo"),
            "versao": meta.get("versao"),
            "alvo": meta.get("alvo"),
            "unidade": meta.get("unidade"),
            "features": meta.get("features"),
            "treino_servido": meta.get("treino"),
            "escala_do_score": "percentil 0 a 100 da probabilidade calibrada entre as "
            "pessoas-turno de 2017-18; faixa alta = 90 ou mais (10% maiores), média = 70 a 90",
            "taxa_media_2017_18_pct": round(100 * meta.get("taxa_media_2017_18", 0), 3),
            "validacao_temporal": {
                "treino": val.get("treino"),
                "teste": val.get("teste"),
                "modelo": val.get("modelo"),
                "baseline_dia_x_turno": val.get("baseline"),
                "nota": "métrica principal PR-AUC (a ocasião ocorre em 0,33% dos turnos); "
                + (val.get("nota") or ""),
            },
            "candidatos": CANDIDATOS,
            "importancia": IMPORTANCIA,
            "fonte": f"{REPO}/README.md#resultados",
        }

    def trend_radar(self, sigla: str | None = None) -> dict:
        if self.radar is None:
            return {"erro": "alertas do Trend Radar não encontrados"}
        alertas = self.radar["alertas"]
        base = {
            "semana_ate": self.radar.get("semana_ate"),
            "fonte": "Google Trends (interesse de busca, não consumo), BrasilAPI e Open-Meteo",
        }
        if sigla:
            alerta = next((a for a in alertas if a["sigla"] == sigla.upper()), None)
            if alerta is None:
                return {"erro": f"UF desconhecida: {sigla}"}
            return {**base, "alerta": {k: v for k, v in alerta.items() if k != "fatores_4s"}}
        return {
            **base,
            "alertas": [
                {
                    "uf": a["sigla"],
                    "nivel": a["nivel"],
                    "motivo": a["motivo"],
                    "variacao_anual_pct": (a.get("tendencia") or {}).get("variacao_anual_pct"),
                }
                for a in alertas
            ],
        }
