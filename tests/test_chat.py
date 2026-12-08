"""Chat: modo local (palavras-chave), troca para o Gemini e queda segura para o local."""

import pytest
from fastapi.testclient import TestClient

from occasion.api.app import app
from occasion.chat import gemini, local


@pytest.fixture(scope="module")
def api():
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def sem_chave(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)


def pergunta(texto: str) -> dict:
    return {"mensagens": [{"papel": "usuario", "texto": texto}]}


def test_le_campos_da_pergunta():
    c = local.ler_campos("Sexta ou domingo para homens de 30 anos, classe C, interior da Bahia?")
    assert c["dia_semana"] == [5, 7]
    assert c["sexo"] == ["homem"]
    assert c["faixa_idade"] == ["30-34"]
    assert c["renda_sm"] == [local.CLASSE_SM["c"]]
    assert c["tipo_area"] == ["interior_urbano"]
    assert c["uf"] == ["BA"] and c["regiao"] == ["Nordeste"]


def test_sem_chave_responde_no_modo_local(api):
    assert api.get("/chat/status").json() == {"modo": "local", "modelo": None}
    r = api.post("/chat", json=pergunta("Score de mulher de 25 anos no Sul, sexta à noite"))
    assert r.status_code == 200
    corpo = r.json()
    assert corpo["modo"] == "local" and corpo["ferramentas"] == ["consultar_contexto"]
    assert "Occasion Score" in corpo["resposta"] and "Sul" in corpo["resposta"]
    assert "GEMINI_API_KEY" in corpo["aviso"]


def test_comparacao_traz_os_dois_contextos(api):
    corpo = api.post("/chat", json=pergunta("Sexta ou domingo no Nordeste?")).json()
    assert corpo["resposta"].count("**Occasion Score:**") == 2
    assert "Comparação por dia" in corpo["resposta"]


@pytest.mark.parametrize(
    ("texto", "trecho"),
    [("Quais cidades priorizar em MG?", "Belo Horizonte"), ("radar de SP", "Trend Radar SP")],
)
def test_mapa_e_radar(api, texto, trecho):
    assert trecho in api.post("/chat", json=pergunta(texto)).json()["resposta"]


def test_com_chave_usa_o_gemini(api, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "teste")
    monkeypatch.setattr(
        gemini, "responder", lambda m, f: ("resposta do modelo", ["trend_radar"], "gemini-x")
    )
    corpo = api.post("/chat", json=pergunta("oi")).json()
    assert corpo["modo"] == "gemini" and corpo["modelo"] == "gemini-x"
    assert corpo["resposta"] == "resposta do modelo"


def test_falha_do_gemini_cai_no_modo_local(api, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "teste")

    def falha(m, f):
        raise ConnectionError("sem rede")

    monkeypatch.setattr(gemini, "responder", falha)
    corpo = api.post("/chat", json=pergunta("radar de SP")).json()
    assert corpo["modo"] == "local" and "sem rede" in corpo["aviso"]
    assert "Trend Radar SP" in corpo["resposta"]


def test_ferramentas_do_gemini_usam_o_engine(api):
    s = app.state
    from occasion.chat.ferramentas import Ferramentas

    f = Ferramentas(s.modelo, s.incerteza, s.mapa, s.radar)
    consultar, sugerir, mapa, radar, metricas = gemini._funcoes(f)
    lista = sugerir("conversao", "Nordeste", "", 6.0)["personas"]
    assert lista and len(f.personas) == len(lista)
    assert "erro" in sugerir("outro")
    r = consultar("noite", 6.0, "Sudeste", "capital", "25-29", "mulher", 5)
    assert 0 < r["occasion_score"] < 100 and r["faixa"] in {"alta", "media", "baixa"}
    assert "erro" in consultar("noite", 9, "Sudeste", "capital", "25-29", "mulher", 5)
    m = metricas()
    assert (
        m["validacao_temporal"]["modelo"]["pr_auc"]
        > m["validacao_temporal"]["baseline_dia_x_turno"]["pr_auc"]
    )
    assert "percentil" in m["escala_do_score"]
    assert mapa("sp", 3)["ranking"][0]["uf"] == "SP"
    assert radar("")["alertas"]


def test_ultima_mensagem_deve_ser_do_usuario(api):
    r = api.post("/chat", json={"mensagens": [{"papel": "assistente", "texto": "oi"}]})
    assert r.status_code == 422


def test_capital_vira_uf_regiao_e_tipo_de_area():
    c = local.ler_campos("mulheres de 22 anos em Salvador")
    assert c["uf"] == ["BA"] and c["regiao"] == ["Nordeste"] and c["tipo_area"] == ["capital"]


def test_numeros_fixos_das_metricas_batem_com_os_relatorios():
    """CANDIDATOS e IMPORTANCIA são cópias dos relatórios versionados: não podem divergir."""
    from pathlib import Path

    from occasion.chat import ferramentas as fe

    docs = Path(__file__).resolve().parents[1] / "docs" / "relatorios"
    candidatos = (docs / "candidatos_occasion_score.md").read_text(encoding="utf-8")
    for v in fe.CANDIDATOS["pr_auc_avaliacao"].values():
        assert f"{v:.4f}" in candidatos or f"{v:.4f}".replace(".", ",") in candidatos
    avaliacao = (docs / "avaliacao_occasion_score.md").read_text(encoding="utf-8")
    for feature, pct in fe.IMPORTANCIA["queda_pct"].items():
        nome = "renda_pct" if feature == "renda" else feature
        linha = next(x for x in avaliacao.splitlines() if x.startswith(f"| {nome} |"))
        assert round(float(linha.split("|")[3])) == pct
