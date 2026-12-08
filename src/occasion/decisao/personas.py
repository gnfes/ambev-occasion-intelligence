"""Personas sugeridas pelos dados: os perfis de maior Occasion Score para um objetivo.

Aprovado em 08/12/2026, no lugar do conjunto fixo de personas do front. A persona não é
escolhida à mão: o modelo pontua todos os perfis da grade (região × tipo de área × faixa de
20 a 44 anos × sexo × classe) no momento pedido e os ordena pelas ocasiões esperadas, a
chance do turno vezes o tamanho do perfil na POF (linhas pessoa-turno das duas edições, sem
peso). Assim a persona é um público grande onde a ocasião acontece, e não um nicho de score
alto (a classe A tem o maior score, mas é uma fatia pequena das ocasiões). O Decision Engine
decide os perfis nessa ordem até achar perfis variados com a ação pedida. Nome e rosto ficam
para a interface; aqui só há perfil, score, regra e o sinal de associação que a justifica.

Perfis com menos de `MIN_LINHAS` linhas na POF ficam de fora, para a persona não nascer de
poucas entrevistas.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict

from occasion.decisao import engine
from occasion.modelagem import final
from occasion.modelagem import incerteza as inc

# Renda típica de cada classe (salários mínimos), no meio da faixa do engine.
RENDA_POR_CLASSE = {"E": 1.5, "D": 3.0, "C": 6.0, "B": 15.0, "A": 30.0}
FAIXAS = ["20-24", "25-29", "30-34", "35-39", "40-44"]
OBJETIVOS = {
    "conversao": {engine.Categoria.CONVERSAO_ASSOCIACAO},
    "awareness": {engine.Categoria.AWARENESS},
    "canal": {
        engine.Categoria.ATIVACAO_DELIVERY,
        engine.Categoria.COMBO_EM_CASA,
        engine.Categoria.ACAO_PIZZARIA,
    },
    "frequencia": {engine.Categoria.CRIAR_FREQUENCIA},
}
CAMPOS_DIVERSIDADE = ("regiao", "tipo_area", "faixa_idade", "sexo", "classe")
MAX_DECISOES = 80  # teto de perfis decididos por pedido (cada decisão custa dezenas de ms)
MIN_LINHAS = 500  # tamanho mínimo do perfil na POF (pessoa-turno, duas edições)
# Decisões já feitas, pela versão do modelo e das réplicas (a API serve uma versão por vez).
_CACHE: dict = {}


def _grade(regiao: str | None, canal: str | None, dia: int, turno: str) -> list[engine.Contexto]:
    regioes = [regiao] if regiao else engine.REGIOES
    return [
        engine.Contexto(
            turno=turno,
            dia_semana=dia,
            regiao=r,
            tipo_area=a,
            faixa_idade=f,
            sexo=s,
            renda_sm=renda,
            canal=canal,
        )
        for r, a, f, s, renda in itertools.product(
            regioes, engine.TIPOS_AREA, FAIXAS, engine.SEXOS, RENDA_POR_CLASSE.values()
        )
    ]


def _chave(c: engine.Contexto) -> dict:
    return {
        "regiao": c.regiao,
        "tipo_area": c.tipo_area,
        "faixa_idade": c.faixa_idade,
        "sexo": c.sexo,
        "classe": c.classe,
    }


def _diferente(a: dict, b: dict) -> bool:
    """Dois perfis só contam como personas distintas se mudarem em 2 campos ou mais."""
    return sum(a[k] != b[k] for k in CAMPOS_DIVERSIDADE) >= 2


def sugerir(
    modelo: final.OccasionScore,
    incerteza: inc.Incerteza | None = None,
    *,
    objetivo: str | None = None,
    regiao: str | None = None,
    canal: str | None = None,
    dia_semana: int = 6,
    turno: str = "noite",
    quantidade: int = 4,
) -> dict:
    """Até `quantidade` perfis variados, do maior score para o menor, com a ação do objetivo.

    Sem objetivo, vale qualquer ação menos "sem ativação", e o primeiro passe pega o melhor
    perfil de cada ação antes de repetir uma.
    """
    if objetivo and objetivo not in OBJETIVOS:
        raise ValueError(f"objetivo deve ser um de {sorted(OBJETIVOS)}")
    if regiao and regiao not in engine.REGIOES:
        raise ValueError(f"regiao deve ser uma de {engine.REGIOES}")
    if canal and canal not in engine.CANAIS:
        raise ValueError(f"canal deve ser um de {engine.CANAIS}")
    if turno not in engine.TURNOS:
        raise ValueError(f"turno deve ser um de {list(engine.TURNOS)}")
    if dia_semana not in engine.DIAS:
        raise ValueError("dia_semana deve ir de 1 (segunda) a 7 (domingo)")
    quantidade = max(1, min(int(quantidade), 6))
    aceitas = (
        OBJETIVOS[objetivo] if objetivo else set(engine.Categoria) - {engine.Categoria.SEM_ATIVACAO}
    )

    grade = _grade(regiao, canal or None, dia_semana, turno)
    linhas = engine._linhas(modelo, grade)
    prob = modelo.prever(linhas)
    tamanho = [_tamanho(incerteza, linhas.iloc[i], c.classe) for i, c in enumerate(grade)]
    # Sem as réplicas (e o suporte), não há tamanho: ordena só pelo score.
    peso = [p * (n if n is not None else 1) for p, n in zip(prob, tamanho, strict=True)]
    ordem = [
        i
        for i in sorted(range(len(grade)), key=lambda i: -peso[i])
        if tamanho[i] is None or tamanho[i] >= MIN_LINHAS
    ]

    candidatos: list[tuple[engine.Contexto, dict]] = []
    decididos = 0
    for i in ordem:
        if decididos >= MAX_DECISOES or len(candidatos) >= quantidade * 6:
            break
        c = grade[i]
        decididos += 1
        versao = (
            modelo.metadata.get("versao"),
            (incerteza.metadata if incerteza else {}).get("versao_modelo"),
        )
        chave = (versao, incerteza is None, c)
        r = _CACHE.get(chave)
        if r is None:
            r = engine.decidir(c, modelo, incerteza=incerteza).como_dict()
            if len(_CACHE) > 5000:
                _CACHE.clear()
            _CACHE[chave] = r
        if r["recommendation_category"] not in aceitas:
            continue
        candidatos.append((c, r))

    escolhidos: list[tuple[engine.Contexto, dict]] = []
    if not objetivo:  # primeiro o melhor de cada ação
        vistas: set[str] = set()
        for c, r in candidatos:
            novo = r["recommendation_category"] not in vistas
            if novo and all(_diferente(_chave(c), _chave(e)) for e, _ in escolhidos):
                vistas.add(r["recommendation_category"])
                escolhidos.append((c, r))
    for c, r in candidatos:
        if len(escolhidos) >= quantidade:
            break
        if all(_diferente(_chave(c), _chave(e)) for e, _ in escolhidos):
            escolhidos.append((c, r))
    escolhidos = escolhidos[:quantidade]

    return {
        "pedido": {
            "objetivo": objetivo,
            "regiao": regiao,
            "canal": canal or None,
            "dia": engine.DIAS[dia_semana],
            "dia_semana": dia_semana,
            "turno": turno,
        },
        "perfis_avaliados": len(grade),
        "perfis_decididos": decididos,
        "personas": [_persona(c, r) for c, r in escolhidos],
        "como": (
            "perfis de 20 a 44 anos ordenados pelas ocasiões esperadas no momento pedido "
            "(chance do turno × tamanho do perfil na POF); entram os de ação compatível com o "
            "objetivo e com pelo menos 500 linhas na POF, variando em pelo menos 2 campos. "
            "Nome e rosto são ilustrativos."
        ),
    }


def _tamanho(incerteza: inc.Incerteza | None, linha, classe: str) -> int | None:
    if incerteza is None:
        return None
    return incerteza.suporte_de(linha, classe)["perfil"]["linhas"]


def _persona(c: engine.Contexto, r: dict) -> dict:
    plano = r.get("activation_plan") or {}
    para_quem = plano.get("para_quem") or {}
    suporte = ((r.get("uncertainty") or {}).get("suporte") or {}).get("perfil") or {}
    contexto = {k: v for k, v in asdict(c).items() if k not in {"turno", "dia_semana"}}
    return {
        "contexto": contexto,
        "classe": c.classe,
        "perfil": para_quem.get("perfil"),
        "occasion_score": r["occasion_score"],
        "probabilidade_pct": r["occasion_probability_pct"],
        "classification": r["classification"],
        "recommendation_category": r["recommendation_category"],
        "recommendation_name": r["recommendation_name"],
        "rule": r["rule"],
        "sinal": para_quem.get("segmento_do_sinal") or [],
        "ocasioes_na_pof": suporte.get("ocasioes"),
        "linhas_na_pof": suporte.get("linhas"),
    }
