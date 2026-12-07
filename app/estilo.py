"""Identidade visual do protótipo aplicada ao Streamlit.

As cores e fontes base estão em `.streamlit/config.toml`. Este CSS completa o que o tema
não alcança: faixa da marca no topo, cards com borda e cantos, número do score em
Archivo condensada, rótulos em caixa alta monoespaçada e a borda colorida da
recomendação e do plano, como no protótipo.
"""

import streamlit as st

CSS = """
<style>
:root{
  --ground:#F2F5F0; --paper:#FFFFFF; --wash:#E8EEE7; --ink:#0E1A13; --muted:#56665C;
  --hair:#D3DDD3; --green:#0A5A2B; --green-deep:#073F1F; --on-green:#F4FAF5;
  --on-green-muted:#A9CDB4; --fruit:#D7262C; --gold:#F7C531;
  --f-disp:"Archivo","Arial Narrow",system-ui,sans-serif;
  --f-mono:"JetBrains Mono",ui-monospace,Menlo,monospace;
}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:var(--ground)}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{color:var(--on-green-muted)!important}
[data-testid="stHeader"]{background:var(--green-deep);color:var(--on-green);height:3.5rem}
[data-testid="stHeader"] *{color:var(--on-green)}
[data-testid="stSidebar"]{border-right:0}
[data-testid="stSidebarNav"] a[aria-current="page"]{box-shadow:inset 3px 0 0 var(--gold)}

/* faixa da marca */
.oi-marca{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;margin:-.5rem 0 1.25rem}
.oi-marca b{font-family:var(--f-disp);font-weight:800;font-stretch:112%;font-size:1rem;
  letter-spacing:-.01em;color:var(--green)}
.oi-marca span{font-family:var(--f-mono);font-size:.68rem;letter-spacing:.12em;
  text-transform:uppercase;color:var(--muted)}

/* títulos */
h1{font-family:var(--f-disp)!important;font-weight:900!important;font-stretch:72%;
  text-transform:uppercase;letter-spacing:-.015em;line-height:.95!important}
h2,h3{font-family:var(--f-disp)!important;font-weight:800!important;font-stretch:90%}

/* métricas como cards */
[data-testid="stMetric"]{background:var(--paper);border:1px solid var(--hair);
  border-radius:12px;padding:14px 16px}
[data-testid="stMetricLabel"] p{font-family:var(--f-mono);font-size:.68rem!important;
  letter-spacing:.12em;text-transform:uppercase;color:var(--muted);font-weight:500}
[data-testid="stMetricValue"]{font-family:var(--f-disp);font-weight:900;font-stretch:70%;
  font-size:3rem!important;line-height:1}

/* cards (containers com borda, expanders, tabelas) */
.st-key-recomendacao,.st-key-fatores{background:var(--paper);border-color:var(--hair)!important;
  border-radius:12px!important}
[data-testid="stExpander"] details{background:var(--paper);border:1px solid var(--hair);
  border-radius:12px}
[data-testid="stExpander"] summary{font-weight:600}
[data-testid="stDataFrame"]{border:1px solid var(--hair);border-radius:8px;overflow:hidden}
[data-testid="stMain"] [data-testid="stCaptionContainer"]{color:var(--muted)}

/* recomendação e plano: borda colorida à esquerda */
.st-key-recomendacao{border-left:5px solid var(--green)!important}
.st-key-recomendacao [data-testid="stExpander"] details{border-left:5px solid var(--gold)}

/* botões */
.stButton button[kind="primary"]{background:var(--ink);border-color:var(--ink)}
</style>
"""


def aplicar() -> None:
    """Injeta o CSS e a faixa da marca no topo da página."""
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="oi-marca"><b>Occasion Intelligence</b>'
        "<span>Pizza + Guaraná Antarctica · Inteli × Ambev</span></div>",
        unsafe_allow_html=True,
    )
