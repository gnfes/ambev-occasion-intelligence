import pytest
from fastapi.testclient import TestClient

from occasion.api.app import app
from occasion.decisao import engine, personas


@pytest.fixture(scope="module")
def cliente():
    with TestClient(app) as c:
        yield c


def _campos(p):
    return {
        **{k: p["contexto"][k] for k in ("regiao", "tipo_area", "faixa_idade", "sexo")},
        "classe": p["classe"],
    }


def test_personas_batem_com_o_engine_e_variam(cliente):
    corpo = cliente.post("/personas", json={"regiao": "Nordeste", "objetivo": "conversao"}).json()
    lista = corpo["personas"]
    assert 1 <= len(lista) <= 4
    for p in lista:
        assert p["contexto"]["regiao"] == "Nordeste"
        assert p["recommendation_category"] == "conversao_associacao"
        assert p["linhas_na_pof"] >= personas.MIN_LINHAS
        r = cliente.post("/predict", json={**p["contexto"], "turno": "noite", "dia_semana": 6})
        assert r.json()["occasion_score"] == p["occasion_score"]
    for i, a in enumerate(lista):
        for b in lista[i + 1 :]:
            assert sum(_campos(a)[k] != _campos(b)[k] for k in _campos(a)) >= 2


def test_sem_objetivo_nao_traz_sem_ativacao(cliente):
    lista = cliente.post("/personas", json={}).json()["personas"]
    assert lista
    assert all(p["recommendation_category"] != engine.Categoria.SEM_ATIVACAO for p in lista)


@pytest.mark.parametrize(
    "corpo", [{"objetivo": "outro"}, {"quantidade": 9}, {"dia_semana": 8}, {"regiao": "Lua"}]
)
def test_pedido_invalido_e_422(cliente, corpo):
    assert cliente.post("/personas", json=corpo).status_code == 422


def test_chat_local_devolve_os_cartoes(cliente, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    pergunta = "Quais personas priorizar para awareness no Sul?"
    r = cliente.post("/chat", json={"mensagens": [{"papel": "usuario", "texto": pergunta}]})
    corpo = r.json()
    assert corpo["ferramentas"] == ["sugerir_personas"]
    assert corpo["personas"]
    assert all(p["contexto"]["regiao"] == "Sul" for p in corpo["personas"])
    assert all(p["perfil"] in corpo["resposta"] for p in corpo["personas"])
