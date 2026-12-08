import { motion } from "motion/react";
import { useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { api, type Mensagem, type RespostaChat } from "../api";
import { useCarregar } from "../componentes";

const SUGESTOES = [
  "Qual o score de mulher de 25 anos, classe C, capital do Sudeste, sábado à noite?",
  "Sexta ou domingo para homens de 30 anos no Nordeste?",
  "Quais cidades priorizar em MG?",
  "Como está o radar de SP?",
];

type Item = Mensagem & { meta?: Omit<RespostaChat, "resposta"> };

export default function Pergunte() {
  const status = useCarregar(api.chatStatus, []);
  const [conversa, setConversa] = useState<Item[]>([]);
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
  return (
    <div>
      <header className="cabeca">
        <h1 className="display">Pergunte ao engine</h1>
        <p>
          Pergunte em português, como numa conversa. O assistente consulta o Occasion Score, o Mapa e o Radar para
          responder: todo número vem dessas ferramentas, não da memória do modelo de linguagem.
        </p>
        {modo && (
          <p className="nota" style={{ marginTop: 8 }}>
            {modo.modo === "gemini"
              ? `Respostas do Gemini (${modo.modelo}).`
              : "Modo local: sem GEMINI_API_KEY no servidor, respondo por palavras-chave."}
          </p>
        )}
      </header>

      <div className="chat">
        {conversa.length === 0 && (
          <div className="sugestoes">
            {SUGESTOES.map((s) => (
              <button key={s} onClick={() => enviar(s)}>
                {s}
              </button>
            ))}
          </div>
        )}
        {conversa.map((m, i) => (
          <motion.div
            key={i}
            className={`bolha ${m.papel}`}
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.2 }}
          >
            {m.papel === "assistente" ? <Markdown remarkPlugins={[remarkGfm]}>{m.texto}</Markdown> : m.texto}
            {m.meta && m.meta.ferramentas.length > 0 && (
              <div className="ferramentas" aria-label="Ferramentas consultadas">
                {m.meta.ferramentas.map((f, j) => (
                  <span key={j}>{f.replaceAll("_", " ")}</span>
                ))}
              </div>
            )}
            {m.meta?.aviso && <p className="nota" style={{ marginBottom: 0 }}>{m.meta.aviso}</p>}
          </motion.div>
        ))}
        {pensando && (
          <div className="bolha assistente nota" aria-live="polite">
            Consultando o engine…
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
    </div>
  );
}
