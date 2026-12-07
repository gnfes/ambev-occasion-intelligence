"""Perguntar: chat sobre o engine, o Mapa e o Radar, via API (`POST /chat`)."""

import streamlit as st

import cliente

st.title("Perguntar")

try:
    status = cliente.chat_status()
except cliente.ErroApi as erro:
    st.error(str(erro))
    st.stop()

if status["modo"] == "gemini":
    st.caption(
        f"Respostas do Gemini ({status['modelo']}). Todo número vem das ferramentas do engine."
    )
else:
    st.info(
        "Modo local: entendo perguntas sobre score de um contexto, comparação, cidades do "
        "Mapa e Trend Radar. Para perguntas livres, defina `GEMINI_API_KEY` no `.env` e "
        "reinicie com `app/rodar.sh`."
    )

EXEMPLOS = [
    "Qual o score de mulher de 25 anos, classe C, capital do Sudeste, sábado à noite?",
    "Sexta ou domingo para homens de 30 anos no Nordeste?",
    "Quais cidades priorizar em MG?",
    "Como está o radar de SP?",
]

if "conversa" not in st.session_state:
    st.session_state.conversa = []

conversa = st.session_state.conversa
pergunta = st.chat_input("Pergunte sobre ocasiões de pizza com Guaraná")
if not conversa and not pergunta:
    st.write("Exemplos:")
    for i, exemplo in enumerate(EXEMPLOS):
        if st.button(exemplo, key=f"exemplo_{i}"):
            pergunta = exemplo

for m in conversa:
    with st.chat_message("user" if m["papel"] == "usuario" else "assistant"):
        st.markdown(m["texto"])

if pergunta:
    with st.chat_message("user"):
        st.markdown(pergunta)
    historico = conversa + [{"papel": "usuario", "texto": pergunta}]
    with st.chat_message("assistant"):
        with st.spinner("Consultando o engine..."):
            try:
                r = cliente.chat(historico)
            except cliente.ErroApi as erro:
                st.error(str(erro))
                st.stop()
        st.markdown(r["resposta"])
        rodape = f"modo {r['modo']}" + (f" ({r['modelo']})" if r["modelo"] else "")
        if r["ferramentas"]:
            rodape += " · ferramentas: " + ", ".join(dict.fromkeys(r["ferramentas"]))
        st.caption(rodape)
        if r["aviso"]:
            st.caption(f"⚠️ {r['aviso']}")
    conversa.extend(historico[-1:] + [{"papel": "assistente", "texto": r["resposta"]}])

if conversa and st.button("Limpar conversa"):
    st.session_state.conversa = []
    st.rerun()
