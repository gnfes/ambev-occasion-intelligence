import { AnimatePresence, motion } from "motion/react";
import { useMemo, useState, type ReactNode } from "react";
import { api, type Contexto, type Recomendacao } from "../api";
import { Erro, Fatores, Fruto, SeloFaixa, useCarregar } from "../componentes";
import { FolhagemPalco } from "../Folhagem";
import { PERSONAS } from "../personas";
import {
  CANAIS,
  DIAS,
  DIAS_LONGOS,
  FAIXAS_IDADE,
  REGIOES,
  TIPOS_AREA,
  TURNOS,
  TURNOS_HORA,
  classeDeRenda,
  fmt,
} from "../rotulos";

const ORDEM_TURNOS = ["manha", "almoco", "tarde", "noite"] as const;
type Perfil = Omit<Contexto, "turno" | "dia_semana">;

export default function Personas() {
  const [personaId, setPersonaId] = useState(PERSONAS[0].id);
  const [perfil, setPerfil] = useState<Perfil>(PERSONAS[0].contexto);
  const [dia, setDia] = useState(6);
  const [turno, setTurno] = useState<Contexto["turno"]>("noite");
  const [ajustar, setAjustar] = useState(false);
  const persona = PERSONAS.find((p) => p.id === personaId);

  function escolher(id: string) {
    const p = PERSONAS.find((x) => x.id === id)!;
    setPersonaId(id);
    setPerfil(p.contexto);
  }

  const contexto: Contexto = { ...perfil, canal: perfil.canal || null, turno, dia_semana: dia };
  const chave = JSON.stringify(contexto);
  const reco = useCarregar(() => api.prever(contexto), [chave]);

  // A semana inteira do perfil (7 dias × 4 turnos), numa chamada só.
  const chavePerfil = JSON.stringify(perfil);
  const semana = useCarregar(
    () =>
      api
        .semana({ ...perfil, canal: perfil.canal || null, turno: "noite", dia_semana: 6 })
        .then((g) => g.map((c) => ({ d: c.dia_semana, t: c.turno, score: c.occasion_score, faixa: c.classification }))),
    [chavePerfil],
  );

  return (
    <div>
      <section className="palco" aria-labelledby="titulo-personas">
        <FolhagemPalco />
        <h1 id="titulo-personas" className="display">
          Para quem a pizza pede Guaraná?
        </h1>
        <p>
          Escolha uma persona e um momento da semana. O Occasion Score diz quão provável é a ocasião de pizza com
          refrigerante, e o engine responde que ação faz sentido, onde, quando e com que mensagem.
        </p>
        <div className="elenco" role="group" aria-label="Personas">
          {PERSONAS.map((p) => (
            <button key={p.id} className="persona" aria-pressed={p.id === personaId} onClick={() => escolher(p.id)}>
              <span className="avatar" aria-hidden>
                {p.nome[0]}
              </span>
              <span>
                <b>
                  {p.nome}, {p.idade}
                </b>
                <small>{p.cidade}</small>
                <span className="frase">{p.frase}</span>
              </span>
            </button>
          ))}
        </div>
        <p className="aviso">
          Personas sintéticas: nome, cidade e frase são ilustrativos. O engine só usa região, tipo de área, faixa de
          idade, sexo, renda e canal; os números vêm da POF/IBGE.
        </p>
      </section>

      <div className="momento">
        <div className="grupo">
          <span className="rotulo">Dia</span>
          <div className="chips" role="group" aria-label="Dia da semana">
            {DIAS.map((n, i) => (
              <button key={n} className="chip" aria-pressed={dia === i + 1} onClick={() => setDia(i + 1)}>
                {n}
              </button>
            ))}
          </div>
        </div>
        <div className="grupo">
          <span className="rotulo">Turno</span>
          <div className="chips" role="group" aria-label="Turno">
            {ORDEM_TURNOS.map((t) => (
              <button key={t} className="chip" aria-pressed={turno === t} onClick={() => setTurno(t)}>
                {TURNOS[t]}
              </button>
            ))}
          </div>
        </div>
        <button className="chip" aria-expanded={ajustar} onClick={() => setAjustar((a) => !a)}>
          {ajustar ? "Fechar ajustes" : "Ajustar o perfil"}
        </button>
      </div>

      <AnimatePresence>
        {ajustar && (
          <motion.div
            className="cartao"
            style={{ marginBottom: 22, overflow: "hidden" }}
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: "auto" }}
            exit={{ opacity: 0, height: 0 }}
          >
            <AjustePerfil
              perfil={perfil}
              mudar={(p) => {
                setPerfil(p);
                setPersonaId("");
              }}
            />
          </motion.div>
        )}
      </AnimatePresence>

      {reco.erro && <Erro mensagem={reco.erro} />}
      {reco.dados && (
        <Resultado
          r={reco.dados}
          nome={persona?.nome ?? "Este perfil"}
          perfil={perfil}
          dia={dia}
          turno={turno}
          semana={semana.dados}
          semanaErro={semana.erro}
          semanaCarregando={semana.carregando}
          carregando={reco.carregando}
          escolherMomento={(d, t) => {
            setDia(d);
            setTurno(t as Contexto["turno"]);
          }}
        />
      )}
    </div>
  );
}

function AjustePerfil({ perfil, mudar }: { perfil: Perfil; mudar: (p: Perfil) => void }) {
  const set = (k: keyof Perfil, v: string | number) => mudar({ ...perfil, [k]: v });
  return (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(170px, 1fr))", gap: 12 }}>
      <label className="campo">
        Região
        <select value={perfil.regiao} onChange={(e) => set("regiao", e.target.value)}>
          {REGIOES.map((r) => (
            <option key={r}>{r}</option>
          ))}
        </select>
      </label>
      <label className="campo">
        Tipo de área
        <select value={perfil.tipo_area} onChange={(e) => set("tipo_area", e.target.value)}>
          {Object.entries(TIPOS_AREA).map(([v, n]) => (
            <option key={v} value={v}>
              {n}
            </option>
          ))}
        </select>
      </label>
      <label className="campo">
        Faixa de idade
        <select value={perfil.faixa_idade} onChange={(e) => set("faixa_idade", e.target.value)}>
          {FAIXAS_IDADE.map((f) => (
            <option key={f}>{f}</option>
          ))}
        </select>
      </label>
      <label className="campo">
        Sexo
        <select value={perfil.sexo} onChange={(e) => set("sexo", e.target.value)}>
          <option value="mulher">Mulher</option>
          <option value="homem">Homem</option>
        </select>
      </label>
      <label className="campo">
        Renda do domicílio (salários mínimos)
        <input
          type="number"
          min={0}
          step={0.5}
          value={perfil.renda_sm}
          onChange={(e) => e.target.value !== "" && set("renda_sm", Math.max(0, Number(e.target.value)))}
        />
      </label>
      <label className="campo">
        Canal
        <select value={perfil.canal ?? ""} onChange={(e) => set("canal", e.target.value)}>
          {Object.entries(CANAIS).map(([v, n]) => (
            <option key={v} value={v}>
              {n}
            </option>
          ))}
        </select>
      </label>
    </div>
  );
}

type Celula = { d: number; t: string; score: number; faixa: string };

function Resultado({
  r,
  nome,
  perfil,
  dia,
  turno,
  semana,
  semanaErro,
  semanaCarregando,
  carregando,
  escolherMomento,
}: {
  r: Recomendacao;
  nome: string;
  perfil: Perfil;
  dia: number;
  turno: string;
  semana?: Celula[];
  semanaErro?: string;
  semanaCarregando: boolean;
  carregando: boolean;
  escolherMomento: (d: number, t: string) => void;
}) {
  const ic = r.uncertainty?.occasion_score_ic95;
  const plano = r.activation_plan;
  const classe = classeDeRenda(perfil.renda_sm);
  const semAcao = r.recommendation_category === "sem_ativacao";

  // Enquanto a resposta nova não chega, o resultado anterior fica esmaecido para não passar por
  // resultado do contexto novo.
  return (
    <div className="resultado" aria-busy={carregando} style={{ opacity: carregando ? 0.45 : 1, transition: "opacity .2s" }}>
      <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
        <div className="cartao placar">
          <p className="rotulo" style={{ margin: 0 }}>
            Occasion Score de {nome}, {DIAS_LONGOS[dia - 1]} {TURNOS[turno].toLowerCase()}
          </p>
          <Fruto score={r.occasion_score} />
          <SeloFaixa faixa={r.classification} />
          {ic && (
            <span className="ic">
              Intervalo de 95%: {fmt(ic[0], 1)} a {fmt(ic[1], 1)}
              {r.uncertainty?.faixa_estavel ? ", faixa estável" : ", a faixa pode mudar"}
            </span>
          )}
          <span className="nota">
            Percentil entre todos os turnos de pessoas da POF 2017-18. Classe {classe}
            {r.class_position ? `, percentil ${fmt(r.class_position.percentil_na_classe, 0)} dentro da classe` : ""}.
          </span>
        </div>

        <div className="cartao">
          <p className="rotulo">O que mais pesa no score</p>
          <Fatores fatores={r.top_factors} />
        </div>

        <div className="cartao">
          <p className="rotulo">A semana de {nome}</p>
          {semanaErro ? (
            <p className="nota">Não consegui calcular a semana: {semanaErro}</p>
          ) : semana ? (
            <div style={{ opacity: semanaCarregando ? 0.4 : 1, transition: "opacity .2s" }} aria-busy={semanaCarregando}>
              <Semana celulas={semana} dia={dia} turno={turno} escolher={escolherMomento} />
            </div>
          ) : (
            <p className="nota">Calculando os 28 momentos…</p>
          )}
          {r.best_moment && (
            <p className="nota" style={{ marginBottom: 0 }}>
              Melhor momento: {r.best_moment.dia}, {TURNOS[r.best_moment.turno]?.toLowerCase()} (score{" "}
              {fmt(r.best_moment.occasion_score, 1)}).
            </p>
          )}
        </div>
      </div>

      <AnimatePresence mode="wait">
        <motion.div
          key={r.recommendation_category + r.rule + perfil.regiao}
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -8 }}
          transition={{ duration: 0.25 }}
          style={{ display: "flex", flexDirection: "column", gap: 18 }}
        >
          <div className="cartao reco" style={semAcao ? { borderLeftColor: "#9AA79E" } : undefined}>
            <p className="rotulo">
              Recomendação do engine · <span className="regra">regra {r.rule}</span>
            </p>
            <h2 className="display">{r.recommendation_name}</h2>
            <p>{r.recommendation_reason}</p>
          </div>

          {plano && (
            <div className="cartao">
              <p className="rotulo">Plano de ativação</p>
              <div className="ficha">
                <div className="inteira">
                  <h3>Mensagem</h3>
                  <p className="mensagem">{plano.mecanica.mensagem}</p>
                  <p className="nota">
                    {plano.mecanica.texto} ({plano.mecanica.natureza})
                  </p>
                </div>
                <div>
                  <h3>Para quem</h3>
                  <p>{plano.para_quem.perfil}</p>
                  {plano.para_quem.segmento_do_sinal.length > 0 && (
                    <p className="nota">Sinal: {plano.para_quem.segmento_do_sinal.join(" e ")}</p>
                  )}
                </div>
                <div>
                  <h3>Quando</h3>
                  <p>
                    {plano.quando.dia}, {TURNOS[plano.quando.turno]?.toLowerCase()}
                    {plano.quando.horario ? `, ${plano.quando.horario.janela}` : ""}
                  </p>
                  {plano.quando.horario && (
                    <p className="nota">
                      {fmt(plano.quando.horario.pct_ocasioes_comecam, 0)}% das ocasiões começam nessa janela
                    </p>
                  )}
                </div>
                <div>
                  <h3>Onde</h3>
                  <p>{plano.onde.cidades.map((c) => `${c.municipio} (${c.uf})`).join(", ") || "sem cidade no Mapa"}</p>
                  <p className="nota">{plano.onde.criterio}</p>
                </div>
                <div>
                  <h3>Canal</h3>
                  <p>{plano.canal?.valor ?? r.recommendation_channel ?? "não definido"}</p>
                  {plano.canal?.base && <p className="nota">{plano.canal.base}</p>}
                </div>
                {plano.criador && (
                  <div className="inteira">
                    <h3>Criador de conteúdo</h3>
                    <p>
                      <b>{plano.criador.nome}</b>: {plano.criador.nicho}. {plano.criador.porte}, {plano.criador.plataforma}.
                      {plano.criador.custo_por_post && ` Custo por post: ${plano.criador.custo_por_post.faixa}.`}
                    </p>
                    {plano.criador.por_que[0] && (
                      <p className="nota">
                        {plano.criador.por_que[0].texto} (
                        <a href={plano.criador.por_que[0].fonte.url} target="_blank" rel="noreferrer">
                          {plano.criador.por_que[0].fonte.titulo}
                        </a>
                        )
                      </p>
                    )}
                  </div>
                )}
                <div className="inteira">
                  <h3>Como medir</h3>
                  <p>
                    {plano.medicao.indicador}
                    {plano.medicao.segmento ? ` ${plano.medicao.segmento}` : ""}
                    {plano.medicao.linha_de_base_pct != null &&
                      `: linha de base ${fmt(plano.medicao.linha_de_base_pct, 1)}%`}
                    {plano.medicao.ic95 && ` (IC95 ${fmt(plano.medicao.ic95[0], 1)} a ${fmt(plano.medicao.ic95[1], 1)})`}
                  </p>
                </div>
              </div>
            </div>
          )}

          {r.messages.length > 0 && (
            <div className="cartao">
              <p className="rotulo">Mensagens de apoio</p>
              <ul style={{ margin: 0, paddingLeft: 18 }}>
                {r.messages.map((m) => (
                  <li key={m}>{m}</li>
                ))}
              </ul>
            </div>
          )}
        </motion.div>
      </AnimatePresence>
    </div>
  );
}

function Semana({
  celulas,
  dia,
  turno,
  escolher,
}: {
  celulas: Celula[];
  dia: number;
  turno: string;
  escolher: (d: number, t: string) => void;
}) {
  const mapa = useMemo(() => new Map(celulas.map((c) => [`${c.d}-${c.t}`, c])), [celulas]);
  return (
    <div className="semana" role="grid" aria-label="Score por dia e turno">
      <span />
      {DIAS.map((d) => (
        <span key={d} className="cab">
          {d}
        </span>
      ))}
      {ORDEM_TURNOS.map((t) => (
        <Linha key={t} t={t}>
          {[1, 2, 3, 4, 5, 6, 7].map((d) => {
            const c = mapa.get(`${d}-${t}`)!;
            const cor = corDoScore(c.score);
            return (
              <button
                key={d}
                style={{ background: cor.fundo, color: cor.texto }}
                aria-pressed={d === dia && t === turno}
                title={`${DIAS_LONGOS[d - 1]}, ${TURNOS[t].toLowerCase()} (${TURNOS_HORA[t]}): score ${fmt(c.score, 1)}`}
                onClick={() => escolher(d, t)}
              >
                {fmt(c.score, 0)}
              </button>
            );
          })}
        </Linha>
      ))}
    </div>
  );
}

function Linha({ t, children }: { t: string; children: ReactNode }) {
  return (
    <>
      <span className="lin">{TURNOS[t]}</span>
      {children}
    </>
  );
}

// Escala sequencial em verde (do fundo claro ao verde da lata), legível nos dois extremos.
function corDoScore(s: number) {
  if (s >= 90) return { fundo: "#0A5A2B", texto: "#F4FAF5" };
  if (s >= 70) return { fundo: "#5E9C72", texto: "#FFFFFF" };
  if (s >= 40) return { fundo: "#B9D3BF", texto: "#0E1A13" };
  return { fundo: "#E8EEE7", texto: "#56665C" };
}
