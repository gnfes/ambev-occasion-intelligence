"""Ferramentas do chat: resumos do Decision Engine, do Mapa e do Trend Radar.

São as mesmas fontes de `/predict`, `/mapa` e `/radar`, reduzidas ao que uma resposta
precisa. Erro de entrada volta como `{"erro": ...}` em vez de exceção, para o modelo de
linguagem poder corrigir a chamada.
"""

from __future__ import annotations

from dataclasses import dataclass

from occasion.decisao import engine
from occasion.modelagem import final
from occasion.modelagem import incerteza as inc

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
