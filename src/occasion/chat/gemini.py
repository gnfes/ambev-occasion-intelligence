"""Modo Gemini do chat: o modelo do Google AI Studio chama as ferramentas do engine.

A chave fica no servidor da API (`GEMINI_API_KEY`) e nunca vai para o app nem para o
git. O modelo sai de `GEMINI_MODEL`, que aceita uma lista separada por vírgula: se um
modelo estiver sobrecarregado (503/504) ou não existir, tenta o próximo. A chamada usa a
chamada automática de funções do SDK `google-genai`: o SDK executa as ferramentas e
devolve o texto final.
"""

from __future__ import annotations

import os

from occasion.chat.ferramentas import Ferramentas
from occasion.decisao import engine
from occasion.modelagem.tabela import FAIXAS_IDADE, TURNOS

MODELO_PADRAO = "gemini-3.8-flash,gemini-3.5-flash-lite"
TIMEOUT_MS = 30_000  # por modelo: a demo não pode travar esperando o Google
MAX_CHAMADAS = 8

SISTEMA = f"""Você é o assistente do Occasion Intelligence (Pizza + Guaraná, Ambev).
Responda em português do Brasil, de forma curta e direta, em Markdown.

Regras:
- Todo número da resposta vem de uma ferramenta. Nunca estime nem invente número.
- Use só o que as ferramentas devolveram. Não diga que um dado falta se a ferramenta o
  devolveu, e não explique como a ferramenta funciona por dentro.
- Para score, fatores, recomendação ou melhor momento, chame consultar_contexto. Para
  comparar contextos, chame a ferramenta uma vez para cada um e compare os resultados.
- Para "para quem", público, persona ou perfil a priorizar, chame sugerir_personas. Apresente
  cada persona pelo perfil e pelo número, sem inventar nome, idade exata, profissão, hábito
  ou gosto: a tela mostra as personas como cartões.
- Para cidades e prioridades, chame mapa_oportunidade. Para tendência de buscas, trend_radar.
- Para métricas, validação, baseline, candidatos, importância das variáveis ou por que o
  modelo é uma regressão logística, chame metricas_modelo.
- Se a pergunta não disser algum campo, use o perfil padrão (sábado, noite, Sudeste,
  capital, mulher, 25-29, 5 salários mínimos) e diga quais campos assumiu.
- Valores aceitos: turno {list(TURNOS)}; dia_semana 1 segunda, 2 terça, 3 quarta, 4 quinta, 5 sexta,
  6 sábado, 7 domingo; regiao
  {engine.REGIOES}; tipo_area {engine.TIPOS_AREA}; faixa_idade {list(FAIXAS_IDADE)};
  sexo {list(engine.SEXOS)}; canal {engine.CANAIS} ou vazio. Classe A: mais de 20
  salários mínimos; B: 10 a 20; C: 4 a 10; D: 2 a 4; E: até 2.
- O Occasion Score é o percentil (0 a 100) do contexto entre as pessoas-turno da POF
  2017-18: 99 quer dizer acima de 99% delas. Faixa alta = 90 ou mais. A chance real de
  pizza com refrigerante no turno vem em probabilidade_pct (média 0,33%). É associação,
  não causa. O Trends mede interesse de busca, não consumo.
- Cite as fontes que a ferramenta devolver. Se a pergunta fugir do case, diga que não
  tem dados para isso.
"""


def chave() -> str | None:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or None


def modelos() -> list[str]:
    nomes = (os.environ.get("GEMINI_MODEL") or MODELO_PADRAO).split(",")
    return [n.strip() for n in nomes if n.strip()]


def modelo() -> str:
    """Modelos configurados, em ordem de tentativa (para exibir)."""
    return ", ".join(modelos())


def _funcoes(f: Ferramentas) -> list:
    """Ferramentas com assinatura e docstring, que o SDK converte em declarações."""

    def consultar_contexto(
        turno: str,
        dia_semana: int,
        regiao: str,
        tipo_area: str,
        faixa_idade: str,
        sexo: str,
        renda_sm: float,
        canal: str = "",
    ) -> dict:
        """Occasion Score, fatores, recomendação do Decision Engine, melhor momento e cidades.

        Args:
            turno: manha, almoco, tarde ou noite.
            dia_semana: 1 = segunda ... 7 = domingo.
            regiao: Norte, Nordeste, Sudeste, Sul ou Centro-Oeste.
            tipo_area: capital, resto_rm, interior_urbano ou rural.
            faixa_idade: 10-19, 20-24, 25-29, 30-34, 35-39, 40-44, 45-59 ou 60+.
            sexo: homem ou mulher.
            renda_sm: renda mensal do domicílio em salários mínimos.
            canal: delivery, pizzaria, em_casa ou vazio.
        """
        return f.consultar_contexto(
            turno, dia_semana, regiao, tipo_area, faixa_idade, sexo, renda_sm, canal or None
        )

    def mapa_oportunidade(uf: str = "", limite: int = 5) -> dict:
        """Municípios prioritários do Mapa de Oportunidade, com recomendação e justificativa.

        Args:
            uf: sigla da UF para filtrar (ex.: SP); vazio para o Brasil.
            limite: quantos municípios devolver (1 a 20).
        """
        return f.mapa_oportunidade(uf or None, limite)

    def trend_radar(uf: str = "") -> dict:
        """Alertas do Trend Radar (interesse de busca por pizza e guaraná) por UF.

        Args:
            uf: sigla da UF para o detalhe (ex.: SP); vazio para todas as UFs.
        """
        return f.trend_radar(uf or None)

    def metricas_modelo() -> dict:
        """Escolha do modelo, validação temporal, métricas contra o baseline e importância."""
        return f.metricas_modelo()

    def sugerir_personas(
        objetivo: str = "",
        regiao: str = "",
        canal: str = "",
        dia_semana: int = 6,
        turno: str = "noite",
        quantidade: int = 4,
    ) -> dict:
        """Personas sugeridas pelos dados: perfis com mais ocasiões esperadas para um objetivo.

        Args:
            objetivo: conversao, awareness, canal, frequencia ou vazio para qualquer ação.
            regiao: Norte, Nordeste, Sudeste, Sul, Centro-Oeste ou vazio para o Brasil.
            canal: delivery, pizzaria, em_casa ou vazio.
            dia_semana: 1 = segunda ... 7 = domingo.
            turno: manha, almoco, tarde ou noite.
            quantidade: quantas personas (1 a 6).
        """
        return f.sugerir_personas(
            objetivo or None, regiao or None, canal or None, dia_semana, turno, quantidade
        )

    return [consultar_contexto, sugerir_personas, mapa_oportunidade, trend_radar, metricas_modelo]


def responder(mensagens: list[dict], f: Ferramentas) -> tuple[str, list[str], str]:
    """Texto final, ferramentas chamadas e modelo que respondeu.

    Tenta os modelos em ordem; se todos falharem, o último erro sobe para quem chamou.
    """
    from google import genai
    from google.genai import types

    cliente = genai.Client(api_key=chave(), http_options=types.HttpOptions(timeout=TIMEOUT_MS))
    conteudo = [
        types.Content(
            role="model" if m["papel"] == "assistente" else "user",
            parts=[types.Part(text=m["texto"])],
        )
        for m in mensagens
    ]
    config = types.GenerateContentConfig(
        system_instruction=SISTEMA,
        tools=_funcoes(f),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(
            maximum_remote_calls=MAX_CHAMADAS
        ),
    )
    erro: Exception | None = None
    for nome in modelos():
        try:
            resposta = cliente.models.generate_content(model=nome, contents=conteudo, config=config)
            return _extrair(resposta) + (nome,)
        except Exception as e:  # noqa: BLE001 (sobrecarga, prazo, modelo inexistente: próximo)
            erro = e
    raise erro or RuntimeError("nenhum modelo configurado em GEMINI_MODEL")


def _extrair(resposta) -> tuple[str, list[str]]:
    chamadas = [
        p.function_call.name
        for c in resposta.automatic_function_calling_history or []
        for p in c.parts or []
        if p.function_call
    ]
    texto = resposta.text
    if not texto:
        raise RuntimeError("o Gemini não devolveu texto")
    return texto, chamadas
