"""Modo local do chat: interpreta a pergunta por palavras-chave, sem modelo de linguagem.

Cobre as perguntas da demo: score de um contexto (com o que faltar preenchido por um
perfil padrão, sempre dito na resposta), comparação de dois valores de um mesmo campo
("sexta ou domingo?"), Mapa de Oportunidade e Trend Radar. Não inventa número: tudo vem
de `Ferramentas`.
"""

from __future__ import annotations

import re
import unicodedata

from occasion.chat.ferramentas import UF_REGIAO, Ferramentas
from occasion.decisao import engine
from occasion.modelagem.tabela import FAIXAS_IDADE

PADRAO = {
    "turno": "noite",
    "dia_semana": 6,
    "regiao": "Sudeste",
    "tipo_area": "capital",
    "faixa_idade": "25-29",
    "sexo": "mulher",
    "renda_sm": 5.0,
}

ESTADOS = {
    "acre": "AC", "alagoas": "AL", "amapa": "AP", "amazonas": "AM", "bahia": "BA",
    "ceara": "CE", "distrito federal": "DF", "espirito santo": "ES", "goias": "GO",
    "maranhao": "MA", "mato grosso do sul": "MS", "mato grosso": "MT", "minas gerais": "MG",
    "para": "PA", "paraiba": "PB", "parana": "PR", "pernambuco": "PE", "piaui": "PI",
    "rio de janeiro": "RJ", "rio grande do norte": "RN", "rio grande do sul": "RS",
    "rondonia": "RO", "roraima": "RR", "santa catarina": "SC", "sao paulo": "SP",
    "sergipe": "SE", "tocantins": "TO",
}  # fmt: skip

TERMOS = {
    "turno": [
        (r"manha|cafe da manha", "manha"),
        (r"almoco", "almoco"),
        (r"tarde", "tarde"),
        (r"noite|jantar", "noite"),
    ],
    "dia_semana": [
        (r"segunda", 1), (r"terca", 2), (r"quarta", 3), (r"quinta", 4),
        (r"sexta", 5), (r"sabado|fim de semana", 6), (r"domingo", 7),
    ],
    "regiao": [
        (r"norte(?!\s*e)|regiao norte", "Norte"), (r"nordeste", "Nordeste"),
        (r"sudeste", "Sudeste"), (r"(?<!\w)sul(?!\w)", "Sul"),
        (r"centro.oeste", "Centro-Oeste"),
    ],
    "tipo_area": [
        (r"capita(l|is)", "capital"), (r"regiao metropolitana|grande ", "resto_rm"),
        (r"interior", "interior_urbano"), (r"rural|campo", "rural"),
    ],
    "sexo": [(r"mulher(es)?|feminin", "mulher"), (r"hom(em|ens)|masculin", "homem")],
    "canal": [(r"delivery|ifood|entrega", "delivery"), (r"pizzaria", "pizzaria"),
              (r"em casa|caseir", "em_casa")],
}  # fmt: skip

CAPITAIS = {
    "rio branco": "AC", "maceio": "AL", "macapa": "AP", "manaus": "AM", "salvador": "BA",
    "fortaleza": "CE", "brasilia": "DF", "vitoria": "ES", "goiania": "GO", "sao luis": "MA",
    "cuiaba": "MT", "campo grande": "MS", "belo horizonte": "MG", "belem": "PA",
    "joao pessoa": "PB", "curitiba": "PR", "recife": "PE", "teresina": "PI",
    "natal": "RN", "porto alegre": "RS", "porto velho": "RO", "boa vista": "RR",
    "florianopolis": "SC", "aracaju": "SE", "palmas": "TO",
}  # fmt: skip

CLASSE_SM = {"a": 25.0, "b": 15.0, "c": 7.0, "d": 3.0, "e": 1.5}

TEXTO_CAMPO = {
    "turno": "turno",
    "dia_semana": "dia",
    "regiao": "região",
    "tipo_area": "tipo de área",
    "faixa_idade": "faixa de idade",
    "sexo": "sexo",
    "renda_sm": "renda",
}


def _normalizar(texto: str) -> str:
    sem_acento = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return sem_acento.lower()


def _faixa(idade: int) -> str:
    return next(f for f, limite in FAIXAS_IDADE.items() if idade <= limite)


def _achados(padroes: list[tuple[str, object]], t: str) -> list:
    """Valores citados, na ordem em que aparecem no texto, sem repetir."""
    posicoes = []
    for padrao, valor in padroes:
        m = re.search(padrao, t)
        if m:
            posicoes.append((m.start(), valor))
    vistos: list = []
    for _, v in sorted(posicoes, key=lambda p: p[0]):
        if v not in vistos:
            vistos.append(v)
    return vistos


def ler_campos(pergunta: str) -> dict[str, list]:
    """Valores de cada campo citados na pergunta (lista vazia quando o campo não aparece)."""
    t = _normalizar(pergunta)
    campos = {campo: _achados(padroes, t) for campo, padroes in TERMOS.items()}
    ufs = []
    resto = t
    capital = False
    for nome, uf in CAPITAIS.items():  # antes dos estados: "sao paulo" fica para o estado
        if re.search(rf"\b{nome}\b", resto):
            ufs.append(uf)
            capital = True
            resto = re.sub(rf"\b{nome}\b", " ", resto)
    for nome in sorted(
        ESTADOS, key=len, reverse=True
    ):  # "mato grosso do sul" antes de "mato grosso"
        # "para" é preposição: Pará só com artigo ("no Pará", "do Pará").
        padrao = r"\b(?:no|do|o) para\b" if nome == "para" else rf"\b{nome}\b"
        if re.search(padrao, resto):
            ufs.append(ESTADOS[nome])
            resto = re.sub(padrao, " ", resto)
    ufs += [s for s in re.findall(r"\b([A-Z]{2})\b", pergunta) if s in UF_REGIAO]
    campos["uf"] = list(dict.fromkeys(ufs))
    if capital and not campos["tipo_area"]:
        campos["tipo_area"] = ["capital"]
    if not campos["regiao"]:
        campos["regiao"] = list(dict.fromkeys(UF_REGIAO[u] for u in campos["uf"]))
    idades = [int(i) for i in re.findall(r"(\d{2})\s*anos", t)]
    faixas = re.findall(r"\b(\d{2}\s*[-a]\s*\d{2})\b", t)
    campos["faixa_idade"] = list(
        dict.fromkeys(
            [_faixa(i) for i in idades]
            + [
                re.sub(r"\s*[-a]\s*", "-", f)
                for f in faixas
                if re.sub(r"\s*[-a]\s*", "-", f) in FAIXAS_IDADE
            ]
        )
    )
    rendas = [float(r.replace(",", ".")) for r in re.findall(r"(\d+(?:[.,]\d+)?)\s*salario", t)]
    rendas += [CLASSE_SM[c] for c in re.findall(r"classe ([a-e])\b", t)]
    campos["renda_sm"] = list(dict.fromkeys(rendas))
    return campos


def _brl(x: float) -> str:
    return f"{x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _texto_contexto(r: dict) -> str:
    c = r["contexto"]
    ic = r["occasion_score_ic95"]
    linhas = [
        f"**{c['dia'].capitalize()}, {engine.TURNO_TEXTO[c['turno']]}** · {c['sexo']}, {c['faixa_idade']} anos, "
        f"classe {c['classe']}, {c['regiao']} ({c['tipo_area']})"
        + (f", canal {c['canal']}" if c["canal"] else ""),
        "",
        f"- **Occasion Score:** {engine._num(r['occasion_score'])} de 100"
        + (f" (IC95 {engine._num(ic[0])} a {engine._num(ic[1])})" if ic else "")
        + f", faixa **{r['faixa']}**",
        (
            f"- **Chance no turno:** {engine._prob(r['probabilidade_pct'])}% "
            "(média da população: 0,33%)"
        ),
        "- **Fatores:** "
        + "; ".join(f"{f['fator']} = {f['valor']} ({f['efeito']})" for f in r["fatores"]),
        f"- **Recomendação:** {r['recomendacao']}",
        f"- **Por quê:** {r['justificativa']}",
    ]
    m = r["melhor_momento"]
    linhas.append(
        f"- **Melhor momento para esse perfil:** {m['dia']}, {engine.TURNO_TEXTO[m['turno']]} "
        f"(score {engine._num(m['occasion_score'])}, faixa {m['classification']})"
    )
    if r["cidades_sugeridas"]:
        linhas.append("- **Onde:** " + ", ".join(r["cidades_sugeridas"]))
    return "\n".join(linhas)


def _resposta_mapa(f: Ferramentas, uf: str | None) -> tuple[str, list[str]]:
    r = f.mapa_oportunidade(uf=uf, limite=5)
    if "erro" in r:
        return r["erro"], ["mapa_oportunidade"]
    titulo = f"em {uf}" if uf else "no Brasil"
    linhas = [
        f"**Prioridades do Mapa de Oportunidade {titulo}** ({r['municipios_no_recorte']} municípios):",
        "",
    ]
    for p in r["ranking"]:
        linhas.append(
            f"{p['prioridade_nacional']}. **{p['municipio']}/{p['uf']}**: {p['recomendacao']} "
            f"({p['ocasioes_semana']:,} ocasiões por semana)".replace(",", ".")
        )
    linhas += ["", f"_Fonte: {r['fonte']}._"]
    return "\n".join(linhas), ["mapa_oportunidade"]


def _resposta_radar(f: Ferramentas, uf: str | None) -> tuple[str, list[str]]:
    r = f.trend_radar(sigla=uf)
    if "erro" in r:
        return r["erro"], ["trend_radar"]
    if uf:
        a = r["alerta"]
        t = a.get("tendencia") or {}
        texto = (
            f"**Trend Radar {a['sigla']}** (semana até {r['semana_ate']}): nível **{a['nivel']}**, "
            f"{a['motivo']}."
        )
        if t.get("variacao_anual_pct") is not None:
            texto += f" Variação anual do interesse por pizza: {_brl(t['variacao_anual_pct'])}%."
        janela = a.get("proxima_janela") or {}
        if janela:
            texto += (
                f" Próximas semanas: desvio previsto de {_brl(janela['desvio_previsto_pct'])}%"
                + (
                    f" (feriados: {', '.join(janela['feriados'])})"
                    if janela.get("feriados")
                    else ""
                )
                + "."
            )
    else:
        ordem = {"oportunidade": 0, "atencao": 1}
        alertas = sorted(r["alertas"], key=lambda a: ordem.get(a["nivel"], 2))
        texto = f"**Trend Radar** (semana até {r['semana_ate']}):\n\n" + "\n".join(
            f"- **{a['uf']}**: {a['nivel']}, {a['motivo']}" for a in alertas[:8]
        )
    return texto + f"\n\n_Fonte: {r['fonte']}._", ["trend_radar"]


AJUDA = (
    "No modo local eu entendo perguntas como:\n\n"
    "- *Qual o score de mulher de 25 anos, classe C, capital do Sudeste, sábado à noite?*\n"
    "- *Sexta ou domingo para homens de 30 anos no Nordeste?*\n"
    "- *Quais cidades priorizar em MG?* (Mapa de Oportunidade)\n"
    "- *Como está o radar de SP?* (Trend Radar)\n\n"
    "Para perguntas livres, configure `GEMINI_API_KEY` no `.env`."
)


def responder(pergunta: str, f: Ferramentas) -> tuple[str, list[str]]:
    """Resposta em Markdown e nomes das ferramentas usadas."""
    t = _normalizar(pergunta)
    campos = ler_campos(pergunta)
    uf = campos["uf"][0] if campos["uf"] else None
    if re.search(
        r"persona|(quem|que publico|quais perfis) (priorizar|ativar|focar|mirar)",
        t,
    ):
        return _resposta_personas(f, t, campos)
    if re.search(r"radar|tendencia|trends|busca|alerta", t):
        return _resposta_radar(f, uf)
    if re.search(r"mapa|cidade|municipio|ranking|onde (ativar|investir|priorizar)|priorizar", t):
        return _resposta_mapa(f, uf)
    citados = {k: v for k, v in campos.items() if v and k in PADRAO | {"canal": None}}
    if not citados and not re.search(r"score|ocasiao|pizza|guarana|perfil|recomend", t):
        return AJUDA, []
    base = {k: (citados[k][0] if k in citados else v) for k, v in PADRAO.items()}
    canal = citados.get("canal", [None])[0]
    assumidos = [TEXTO_CAMPO[k] for k in PADRAO if k not in citados]
    comparar = next((k for k, v in citados.items() if len(v) >= 2 and k != "canal"), None)
    variantes = (
        [base] if comparar is None else [{**base, comparar: v} for v in citados[comparar][:2]]
    )
    partes = []
    for v in variantes:
        r = f.consultar_contexto(**v, canal=canal)
        if "erro" in r:
            return r["erro"], ["consultar_contexto"]
        partes.append((r, _texto_contexto(r)))
    texto = "\n\n---\n\n".join(p[1] for p in partes)
    if comparar:
        a, b = (p[0] for p in partes)
        # Desempate pela probabilidade: acima do topo da referência o score satura em 100.
        maior = a if a["probabilidade_pct"] >= b["probabilidade_pct"] else b
        campo = TEXTO_CAMPO[comparar]
        valor = maior["contexto"]["dia" if comparar == "dia_semana" else comparar]
        texto = f"**Comparação por {campo}: {valor} tem o score maior.**\n\n" + texto
    if assumidos:
        valores = {
            "dia_semana": engine.DIAS[PADRAO["dia_semana"]],
            "renda_sm": f"{PADRAO['renda_sm']:g} salários mínimos",
        }
        texto += (
            "\n\n_Não vi na pergunta e usei o padrão: "
            + ", ".join(
                f"{TEXTO_CAMPO[k]} = {valores.get(k, PADRAO[k])}"
                for k in PADRAO
                if k not in citados
            )
            + "._"
        )
    fontes = partes[0][0]["fontes"]
    texto += "\n\n_Fontes: " + "; ".join(fontes) + "._"
    texto += "\n\n_O score é associação, não causa: indica onde a ocasião já acontece._"
    return texto, ["consultar_contexto"]


OBJETIVOS_TEXTO = [
    (r"convers|converter", "conversao"),
    (r"awareness|associa|conhecimento|lembran", "awareness"),
    (r"frequencia|semana toda|dia de semana", "frequencia"),
    (r"canal|delivery|ifood|pizzaria|em casa", "canal"),
]
TURNO_TEXTO = {"manha": "manhã", "almoco": "almoço", "tarde": "tarde", "noite": "noite"}
NOMES_OBJETIVO = {
    "conversao": "conversão",
    "awareness": "awareness",
    "frequencia": "criar frequência",
    "canal": "ação no canal",
}


def _resposta_personas(f: Ferramentas, t: str, campos: dict) -> tuple[str, list[str]]:
    objetivo = next((o for padrao, o in OBJETIVOS_TEXTO if re.search(padrao, t)), None)
    regiao = campos["regiao"][0] if campos["regiao"] else None
    dia = campos["dia_semana"][0] if campos["dia_semana"] else 6
    turno = campos["turno"][0] if campos["turno"] else "noite"
    canal = campos["canal"][0] if campos["canal"] else None
    r = f.sugerir_personas(objetivo, regiao, canal, dia, turno, 4)
    if "erro" in r:
        return r["erro"], ["sugerir_personas"]
    alvo = NOMES_OBJETIVO.get(objetivo, "qualquer ação")
    onde = f" no {regiao}" if regiao else " no Brasil"
    momento = f"{engine.DIAS[dia]}, {TURNO_TEXTO.get(turno, turno)}"
    if not r["personas"]:
        return (
            (
                f"Não achei persona com {alvo}{onde} em {momento}. "
                "Tente outro momento ou outra região."
            ),
            ["sugerir_personas"],
        )
    linhas = [
        f"- **{p['perfil']}**: score {str(p['occasion_score']).replace('.', ',')} "
        f"(faixa {p['faixa']}), "
        f"{p['recomendacao']} (regra {p['regra']})"
        for p in r["personas"]
    ]
    texto = (
        f"**Personas para {alvo}{onde}, {momento}:**\n\n"
        + "\n".join(linhas)
        + f"\n\n_Como escolhi: {r['como_foram_escolhidas']}_"
        + f"\n\n_Fonte: {r['fonte']}._"
    )
    return texto, ["sugerir_personas"]
