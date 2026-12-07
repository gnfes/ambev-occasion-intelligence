"""Chat "Perguntar": perguntas em português respondidas com os números do engine.

Dois modos, escolhidos no servidor da API:

- `gemini`: com `GEMINI_API_KEY` definida, o Gemini (Google AI Studio) interpreta a
  pergunta e chama as ferramentas de `ferramentas.py`; todo número da resposta vem delas.
- `local`: sem chave (ou se o Gemini falhar), um interpretador por palavras-chave
  (`local.py`) monta o contexto e responde com as mesmas ferramentas. Roda em qualquer
  computador, sem conta nem internet.
"""
