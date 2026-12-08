import { motion } from "motion/react";
import { useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { api, type Mensagem, type RespostaChat } from "../api";
import { useCarregar } from "../componentes";
import { FolhagemPalco } from "../Folhagem";
import { abrirNaTela, linhaPerfil, nomear } from "../personas";
import { fmt } from "../rotulos";

const SUGESTOES = [
  { tema: "Score", texto: "Qual o score de mulher de 25 anos, classe C, capital do Sudeste, sábado à noite?" },
  { tema: "Comparar", texto: "Sexta ou domingo para homens de 30 anos no Nordeste?" },
  { tema: "Mapa", texto: "Quais cidades priorizar em MG?" },
  { tema: "Radar", texto: "Como está o radar de SP?" },
  { tema: "Personas", texto: "Quais personas priorizar para conversão no Nordeste?" },
];

// Ferramentas do chat (src/occasion/chat/ferramentas.py) e a tela onde dá para ver mais.
const FERRAMENTAS: Record<string, { nome: string; tela: string; descricao: string }> = {
  consultar_contexto: { nome: "Occasion Score e engine", tela: "personas", descricao: "score, faixa, regra e plano de um contexto" },
  sugerir_personas: { nome: "Personas sugeridas", tela: "personas", descricao: "perfis com mais ocasiões para um objetivo" },
  mapa_oportunidade: { nome: "Mapa de oportunidades", tela: "mapa", descricao: "cidades em prioridade e ação recomendada" },
  trend_radar: { nome: "Trend Radar", tela: "radar", descricao: "tendência de buscas e próximas semanas" },
  metricas_modelo: { nome: "Métricas do modelo", tela: "modelo", descricao: "validação no tempo e limites" },
};
const nomeFerramenta = (f: string) => FERRAMENTAS[f]?.nome ?? f.replaceAll("_", " ");

type Item = Mensagem & { meta?: Omit<RespostaChat, "resposta"> };
type Conversa = { id: string; titulo: string; atualizada: string; mensagens: Item[] };

// Histórico salvo só neste navegador (localStorage): nada vai para a API nem para servidor.
const CHAVE = "occasion.conversas.v1";
const MAX_CONVERSAS = 30;

function lerConversas(): Conversa[] {
  try {
    const bruto = JSON.parse(localStorage.getItem(CHAVE) ?? "[]");
    return Array.isArray(bruto) ? bruto : [];
  } catch {
    return [];
  }
}

function gravarConversas(lista: Conversa[]) {
  try {
    localStorage.setItem(CHAVE, JSON.stringify(lista.slice(0, MAX_CONVERSAS)));
  } catch {
    // Sem espaço ou navegação privada: segue sem salvar.
  }
}

const novoId = () => `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;

export default function Pergunte() {
  const status = useCarregar(api.chatStatus, []);
  const [salvas, setSalvas] = useState<Conversa[]>(lerConversas);
  const [id, setId] = useState(novoId);
  const [conversa, setConversa] = useState<Item[]>([]);

  // Cada mudança na conversa atual atualiza o histórico, com a mais recente no topo.
  useEffect(() => {
    if (conversa.length === 0) return;
    setSalvas((antes) => {
      const titulo = conversa.find((m) => m.papel === "usuario")?.texto.slice(0, 80) ?? "Conversa";
      const atual: Conversa = { id, titulo, atualizada: new Date().toISOString(), mensagens: conversa };
      const lista = [atual, ...antes.filter((c) => c.id !== id)];
      gravarConversas(lista);
      return lista;
    });
  }, [conversa, id]);

  function abrir(c: Conversa) {
    if (pensando) return;
    setId(c.id);
    setConversa(c.mensagens);
    setErro(null);
  }

  function nova() {
    if (pensando) return;
    setId(novoId());
    setConversa([]);
    setErro(null);
  }

  function apagar(alvo: string) {
    setSalvas((antes) => {
      const lista = antes.filter((c) => c.id !== alvo);
      gravarConversas(lista);
      return lista;
    });
    if (alvo === id) nova();
  }
  const [texto, setTexto] = useState("");
  const [pensando, setPensando] = useState(false);
  const [erro, setErro] = useState<string | null>(null);
  const fim = useRef<HTMLDivElement>(null);

  useEffect(() => {
    fim.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [conversa, pensando]);

  async function enviar(pergunta: string) {
    const p = pergunta.trim();
    if (!p || pensando) return;
    const historico: Item[] = [...conversa, { papel: "usuario", texto: p }];
    setConversa(historico);
    setTexto("");
    setPensando(true);
    setErro(null);
    try {
      // A API aceita até 40 mensagens de até 4000 caracteres; manda as últimas e corta respostas
      // longas do assistente, que voltam como histórico.
      const r = await api.chat(
        historico
          .slice(-40)
          .map(({ papel, texto }) => ({ papel, texto: texto.slice(0, 4000) }))
          .filter((m) => m.texto.trim()),
      );
      const { resposta, ...meta } = r;
      setConversa([...historico, { papel: "assistente", texto: resposta, meta }]);
    } catch (e) {
      setErro((e as Error).message);
    } finally {
      setPensando(false);
    }
  }

  const modo = status.dados;
  const usadas = [...new Set(conversa.flatMap((m) => m.meta?.ferramentas ?? []))];
  return (
    <div>
      <section className="palco palco-chat" aria-labelledby="titulo-chat">
        <FolhagemPalco />
        <h1 id="titulo-chat" className="display">
          Pergunte ao engine
        </h1>
        <p>
          Pergunte em português, como numa conversa. O assistente consulta o Occasion Score, o Mapa e o Radar para
          responder: todo número vem dessas ferramentas, não da memória do modelo de linguagem.
        </p>
        {modo && (
          <span className="selo selo-modo">
            <span className={`luz ${modo.modo}`} aria-hidden />
            {modo.modo === "gemini" ? `Gemini conectado (${modo.modelo})` : "Modo local, sem chave do Gemini"}
          </span>
        )}
      </section>

      <div className="chat-grade">
        <div className="chat">
          {conversa.length === 0 && (
            <div className="sugestoes">
              {SUGESTOES.map((s) => (
                <button key={s.texto} onClick={() => enviar(s.texto)}>
                  <span className="tema">{s.tema}</span>
                  {s.texto}
                </button>
              ))}
            </div>
          )}
          {conversa.map((m, i) => (
            <motion.div
              key={i}
              className={`linha-chat ${m.papel}`}
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.2 }}
            >
              {m.papel === "assistente" && <Avatar />}
              <div className={`bolha ${m.papel}`}>
                {m.papel === "assistente" ? <Markdown remarkPlugins={[remarkGfm]}>{m.texto}</Markdown> : m.texto}
                {m.meta && m.meta.ferramentas.length > 0 && (
                  <div className="ferramentas" aria-label="Ferramentas consultadas">
                    {m.meta.ferramentas.map((f, j) => (
                      <span key={j}>{nomeFerramenta(f)}</span>
                    ))}
                  </div>
                )}
                {m.meta?.personas && m.meta.personas.length > 0 && (
                  <div className="personas-chat">
                    {m.meta.personas.map((p, j, todas) => {
                      const nome = nomear(todas)[j];
                      return (
                      <div key={JSON.stringify(p.contexto)} className="persona-chat">
                        <span className="avatar" aria-hidden>
                          {nome[0]}
                        </span>
                        <div>
                          <b>{nome}</b>
                          <small>{linhaPerfil(p)}</small>
                          <span className="frase">{p.recommendation_name}</span>
                          <button className="link-botao" disabled={pensando} onClick={() => abrirNaTela(p, nome)}>
                            Abrir na tela de Personas
                          </button>
                        </div>
                        <span className="score-mini">{fmt(p.occasion_score, 1)}</span>
                      </div>
                      );
                    })}
                  </div>
                )}
                {m.meta?.aviso && <p className="nota" style={{ marginBottom: 0 }}>{m.meta.aviso}</p>}
              </div>
            </motion.div>
          ))}
          {pensando && (
            <div className="linha-chat assistente" aria-live="polite">
              <Avatar />
              <div className="bolha assistente digitando" aria-label="Consultando o engine">
                <span />
                <span />
                <span />
              </div>
            </div>
          )}
          {erro && (
            <div className="erro" role="alert">
              {erro}
            </div>
          )}
          <div ref={fim} />
          <form
            className="entrada"
            onSubmit={(e) => {
              e.preventDefault();
              enviar(texto);
            }}
          >
            <input
              aria-label="Sua pergunta"
              placeholder="Ex.: onde ativar no Sul no sábado à noite?"
              value={texto}
              maxLength={4000}
              onChange={(e) => setTexto(e.target.value)}
            />
            <button className="botao" type="submit" disabled={pensando || !texto.trim()}>
              Perguntar
            </button>
          </form>
        </div>

        <aside className="chat-lado">
          <div className="cartao">
            <p className="rotulo">O que o assistente consulta</p>
            <div className="lista-ferramentas">
              {Object.entries(FERRAMENTAS).map(([id, f]) => (
                <a key={id} href={`#${f.tela}`} className={usadas.includes(id) ? "usada" : undefined}>
                  <b>{f.nome}</b>
                  <span>{f.descricao}</span>
                  {usadas.includes(id) && <em>usada nesta conversa</em>}
                </a>
              ))}
            </div>
          </div>
          {conversa.length > 0 && (
            <button className="chip" onClick={nova} disabled={pensando}>
              Começar outra conversa
            </button>
          )}
          {salvas.length > 0 && (
            <div className="cartao">
              <p className="rotulo">Conversas salvas neste navegador</p>
              <div className="lista-conversas">
                {salvas.map((c) => (
                  <div key={c.id} className={c.id === id ? "atual" : undefined}>
                    <button className="abrir" onClick={() => abrir(c)} disabled={pensando}>
                      <b>{c.titulo}</b>
                      <span>
                        {new Date(c.atualizada).toLocaleString("pt-BR", {
                          day: "2-digit",
                          month: "2-digit",
                          hour: "2-digit",
                          minute: "2-digit",
                        })}{" "}
                        · {c.mensagens.length} mensagens
                      </span>
                    </button>
                    <button className="apagar" aria-label={`Apagar a conversa ${c.titulo}`} onClick={() => apagar(c.id)}>
                      ×
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}

function Avatar() {
  return (
    <svg className="avatar-chat" viewBox="0 0 32 32" aria-hidden>
      <circle cx="16" cy="16" r="15" fill="#D7262C" />
      <circle cx="16" cy="17" r="9" fill="#fff" />
      <circle cx="16" cy="17" r="5" fill="#0E1A13" />
    </svg>
  );
}
