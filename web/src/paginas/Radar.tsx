import { useState } from "react";
import { api, type AlertaRadar, type FatorRadar, type SerieRadar } from "../api";
import { Erro, useCarregar } from "../componentes";
import { NIVEIS, fmt } from "../rotulos";

// Grade de mosaico do Brasil: cada UF numa célula, perto de onde fica no mapa.
const GRADE: Record<string, [number, number]> = {
  RR: [1, 0], AP: [3, 0],
  AM: [1, 1], PA: [2, 1], MA: [3, 1], CE: [4, 1], RN: [5, 1],
  AC: [0, 2], RO: [1, 2], TO: [2, 2], PI: [3, 2], PE: [4, 2], PB: [5, 2],
  MT: [1, 3], GO: [2, 3], BA: [3, 3], SE: [4, 3], AL: [5, 3],
  MS: [1, 4], DF: [2, 4], MG: [3, 4], ES: [4, 4],
  PR: [1, 5], SP: [2, 5], RJ: [3, 5],
  SC: [1, 6],
  RS: [1, 7],
};

export default function Radar() {
  const { dados, erro } = useCarregar(api.radar, []);
  const [sigla, setSigla] = useState<string | null>(null);

  if (erro) return <Erro mensagem={erro} />;
  if (!dados) return <p className="carregando">Carregando o radar…</p>;

  const atual = sigla ?? dados.alertas[0]?.sigla;
  const porUf = new Map(dados.alertas.map((a) => [a.sigla, a]));
  const semana = new Date(dados.semana_ate + "T12:00").toLocaleDateString("pt-BR");

  return (
    <div>
      <header className="cabeca">
        <h1 className="display">Trend Radar</h1>
        <p>
          Como está o interesse por pizza em cada estado agora, comparado com o mesmo período do ano passado, e o que
          vem nas próximas semanas (feriados e clima). Dados do Google Trends até a semana de {semana}.
        </p>
      </header>

      <div className="radar-grade">
        <div className="cartao">
          <div className="tiles" role="group" aria-label="Estados">
            {Array.from({ length: 8 }).flatMap((_, lin) =>
              Array.from({ length: 6 }).map((_, col) => {
                const uf = Object.entries(GRADE).find(([, [c, l]]) => c === col && l === lin)?.[0];
                if (!uf) return <span key={`${lin}-${col}`} aria-hidden />;
                const a = porUf.get(uf);
                const n = NIVEIS[a?.nivel ?? "sem_volume"];
                const v = a?.tendencia?.variacao_anual_pct;
                return (
                  <button
                    key={uf}
                    className="tile"
                    style={{ background: n.cor, color: n.texto }}
                    aria-pressed={uf === atual}
                    aria-label={`${uf}: ${n.nome}`}
                    onClick={() => setSigla(uf)}
                  >
                    <b>{uf}</b>
                    <span>{v == null ? "–" : `${v > 0 ? "+" : ""}${fmt(v, 0)}%`}</span>
                  </button>
                );
              }),
            )}
          </div>
          <div className="legenda">
            {Object.entries(NIVEIS).map(([k, n]) => (
              <span key={k}>
                <span className="ponto" style={{ background: n.cor, border: "1px solid #D3DDD3" }} />
                {n.nome}
              </span>
            ))}
          </div>
          <p className="nota" style={{ marginBottom: 0 }}>
            O número é a variação do interesse por pizza contra o mesmo período do ano anterior.
          </p>
        </div>

        {atual && <DetalheUf key={atual} sigla={atual} />}
      </div>
    </div>
  );
}

function DetalheUf({ sigla }: { sigla: string }) {
  const { dados, erro } = useCarregar(() => api.radarUf(sigla), [sigla]);
  if (erro) return <Erro mensagem={erro} />;
  if (!dados) return <div className="cartao carregando">Carregando {sigla}…</div>;
  const a: AlertaRadar = dados.alerta;
  const n = NIVEIS[a.nivel];
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <div className="cartao reco" style={{ borderLeftColor: n.cor === "#FFFFFF" ? "#D3DDD3" : n.cor }}>
        <p className="rotulo">
          {a.capital} ({a.sigla})
        </p>
        <h2 className="display">{n.nome}</h2>
        <p>{a.motivo[0].toUpperCase() + a.motivo.slice(1)}.</p>
        <div className="numeros">
          <div>
            <b>
              {a.tendencia?.variacao_anual_pct == null
                ? "–"
                : `${a.tendencia.variacao_anual_pct > 0 ? "+" : ""}${fmt(a.tendencia.variacao_anual_pct, 1)}%`}
            </b>
            <span>pizza contra o ano anterior</span>
          </div>
          <div>
            <b>
              {a.marca_guarana?.variacao_anual_pct == null
                ? "–"
                : `${a.marca_guarana.variacao_anual_pct > 0 ? "+" : ""}${fmt(a.marca_guarana.variacao_anual_pct, 1)}%`}
            </b>
            <span>buscas por guaraná contra o ano anterior</span>
          </div>
          <div>
            <b>{a.mapa?.municipios_potencial_alto ?? "–"}</b>
            <span>cidades de potencial alto no Mapa</span>
          </div>
        </div>
        {a.mapa?.municipio_destaque && (
          <p className="nota" style={{ margin: 0 }}>
            Destaque no Mapa: {a.mapa.municipio_destaque}. {a.mapa.recomendacao_destaque}.
          </p>
        )}
      </div>

      <div className="cartao">
        <p className="rotulo">Buscas no Google por semana (índice 0 a 100, último ano)</p>
        <Grafico serie={dados.serie.slice(-52)} />
        <div className="legenda">
          <span>
            <span className="ponto" style={{ background: "#0A5A2B" }} />
            pizza
          </span>
          <span>
            <span className="ponto" style={{ background: "#D7262C" }} />
            guaraná
          </span>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 18 }}>
        <div className="cartao">
          <p className="rotulo">O que explica as últimas 4 semanas</p>
          <BarrasFatores fatores={a.fatores_4s} />
        </div>
        {a.proxima_janela && (
          <div className="cartao">
            <p className="rotulo">Próximas 4 semanas</p>
            {a.proxima_janela.feriados.length > 0 && (
              <p style={{ marginTop: 0 }}>
                Feriados: <b>{a.proxima_janela.feriados.join(", ")}</b>
              </p>
            )}
            <BarrasFatores fatores={a.proxima_janela.fatores} />
            <p className="nota" style={{ marginBottom: 0 }}>
              Janela informativa: no teste, a previsão não superou a média do último ano.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}

function BarrasFatores({ fatores }: { fatores: FatorRadar[] }) {
  if (!fatores.length) return <p className="nota">Nada relevante.</p>;
  const max = Math.max(1, ...fatores.map((f) => Math.abs(f.pontos_pct)));
  return (
    <div className="fatores">
      {fatores.map((f) => (
        <div key={f.fator} className="fator" style={{ gridTemplateColumns: "1fr 90px 52px" }}>
          <span>{f.descricao[0].toUpperCase() + f.descricao.slice(1)}</span>
          <div className="trilha" aria-hidden>
            <div className="meio" />
            <div
              className="barra"
              style={{
                background: f.pontos_pct >= 0 ? "#0A5A2B" : "#D7262C",
                width: `${(Math.abs(f.pontos_pct) / max) * 50}%`,
                [f.pontos_pct >= 0 ? "left" : "right"]: "50%",
              }}
            />
          </div>
          <span className="nota" style={{ textAlign: "right" }}>
            {f.pontos_pct > 0 ? "+" : ""}
            {fmt(f.pontos_pct, 1)}%
          </span>
        </div>
      ))}
    </div>
  );
}

function Grafico({ serie }: { serie: SerieRadar }) {
  const W = 640;
  const H = 220;
  const m = { l: 30, r: 8, t: 10, b: 24 };
  const x = (i: number) => m.l + (i / Math.max(1, serie.length - 1)) * (W - m.l - m.r);
  const y = (v: number) => m.t + (1 - v / 100) * (H - m.t - m.b);
  const linha = (k: "pizza" | "guaraná") =>
    serie
      .map((s, i) => (s[k] == null ? null : `${x(i)},${y(s[k] as number)}`))
      .filter(Boolean)
      .join(" ");
  const meses = serie.filter((_, i) => i % 13 === 0);
  return (
    <svg className="linha-grafico" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Série semanal de buscas">
      {[0, 50, 100].map((v) => (
        <g key={v}>
          <line x1={m.l} x2={W - m.r} y1={y(v)} y2={y(v)} stroke="#E8EEE7" />
          <text x={m.l - 6} y={y(v) + 4} textAnchor="end" fontSize="10" fill="#56665C">
            {v}
          </text>
        </g>
      ))}
      {meses.map((s) => {
        const i = serie.indexOf(s);
        return (
          <text key={s.semana} x={x(i)} y={H - 6} fontSize="10" fill="#56665C" textAnchor="middle">
            {new Date(s.semana + "T12:00").toLocaleDateString("pt-BR", { month: "short", year: "2-digit" })}
          </text>
        );
      })}
      <polyline points={linha("guaraná")} fill="none" stroke="#D7262C" strokeWidth="2" />
      <polyline points={linha("pizza")} fill="none" stroke="#0A5A2B" strokeWidth="2.5" />
    </svg>
  );
}
