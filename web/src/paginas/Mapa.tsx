import { geoArea, geoMercator, geoPath } from "d3-geo";
import type { FeatureCollection, MultiPoint, MultiPolygon, Polygon } from "geojson";
import { useMemo, useState } from "react";
import ufsBruto from "../../../data/referencia/ufs_ibge_minima.geojson?raw";
import { api, type PontoMapa } from "../api";
import { Erro, useCarregar } from "../componentes";
import { CATEGORIAS_MAPA, fmt } from "../rotulos";

// O GeoJSON segue a RFC 7946 (anel externo anti-horário); o d3-geo espera o sentido contrário e,
// sem inverter, desenha o globo inteiro menos o estado.
const UFS = JSON.parse(ufsBruto) as FeatureCollection;
for (const f of UFS.features) {
  if (geoArea(f) > 2 * Math.PI) {
    const g = f.geometry as Polygon | MultiPolygon;
    const poligonos = g.type === "Polygon" ? [g.coordinates] : g.coordinates;
    for (const poligono of poligonos) for (const anel of poligono) anel.reverse();
  }
}
const L = 620;
const A = 600;

export default function Mapa() {
  const { dados, erro } = useCarregar(api.mapa, []);
  // Filtros por etiqueta, como no app anterior: ações e estados, cada um com seleção múltipla.
  const [acoes, setAcoes] = useState<Set<string>>(new Set());
  const [ufs, setUfs] = useState<Set<string>>(new Set());
  const [sel, setSel] = useState<number | null>(null);

  const visiveis = useMemo(
    () =>
      (dados ?? []).filter(
        (p) => (acoes.size === 0 || acoes.has(p.categoria)) && (ufs.size === 0 || ufs.has(p.uf)),
      ),
    [dados, acoes, ufs],
  );

  // Com estado filtrado, o mapa aproxima nas cidades que sobraram (até 6× o Brasil inteiro).
  const { caminho, proj } = useMemo(() => {
    const brasil = geoMercator().fitSize([L, A], UFS);
    if (ufs.size === 0 || visiveis.length === 0) return { caminho: geoPath(brasil), proj: brasil };
    const pontos: MultiPoint = { type: "MultiPoint", coordinates: visiveis.map((p) => [p.lon, p.lat]) };
    const ajuste = geoMercator().fitExtent(
      [
        [80, 80],
        [L - 80, A - 80],
      ],
      pontos,
    );
    const lons = visiveis.map((p) => p.lon);
    const lats = visiveis.map((p) => p.lat);
    const centro: [number, number] = [
      (Math.min(...lons) + Math.max(...lons)) / 2,
      (Math.min(...lats) + Math.max(...lats)) / 2,
    ];
    // Uma cidade só não tem extensão: a escala do ajuste vira infinita, então vale o teto.
    const teto = brasil.scale() * 6;
    const escala = Number.isFinite(ajuste.scale()) ? Math.min(ajuste.scale(), teto) : teto;
    const perto = geoMercator().scale(escala).center(centro).translate([L / 2, A / 2]);
    return { caminho: geoPath(perto), proj: perto };
  }, [ufs, visiveis]);

  if (erro) return <Erro mensagem={erro} />;
  if (!dados) return <p className="carregando">Carregando o mapa…</p>;

  const todasUfs = [...new Set(dados.map((p) => p.uf))].sort();
  const maxOc = Math.max(1, ...dados.map((p) => p.ocasioes_semana));
  const raio = (p: PontoMapa) => 2.5 + Math.sqrt(p.ocasioes_semana / maxOc) * 22;
  const escolhido = visiveis.find((p) => p.cd_mun === sel) ?? visiveis[0];
  const contagem = (c: string) =>
    dados.filter((p) => p.categoria === c && (ufs.size === 0 || ufs.has(p.uf))).length;

  return (
    <div>
      <header className="cabeca">
        <h1 className="display">Mapa de oportunidades</h1>
        <p>
          Os {dados.length} municípios com 100 mil habitantes ou mais, em ordem de prioridade: quantas ocasiões de pizza
          com refrigerante o Occasion Score espera por semana no público de 20 a 44 anos, cruzadas com a oferta de
          pizzarias. Cada cidade recebe a ação que faz sentido para ela.
        </p>
      </header>

      <div className="chips" role="group" aria-label="Filtrar por ação" style={{ marginBottom: 10 }}>
        <button className="chip" aria-pressed={acoes.size === 0} onClick={() => setAcoes(new Set())}>
          Todas as ações
        </button>
        {Object.entries(CATEGORIAS_MAPA).map(([c, { nome, cor }]) => (
          <button key={c} className="chip" aria-pressed={acoes.has(c)} onClick={() => setAcoes(alternar(acoes, c))}>
            <span className="ponto" style={{ background: cor, marginRight: 6 }} />
            {nome} ({contagem(c)})
          </button>
        ))}
      </div>
      <div className="chips chips-uf" role="group" aria-label="Filtrar por estado" style={{ marginBottom: 16 }}>
        <button className="chip" aria-pressed={ufs.size === 0} onClick={() => setUfs(new Set())}>
          Todos os estados
        </button>
        {todasUfs.map((uf) => (
          <button key={uf} className="chip" aria-pressed={ufs.has(uf)} onClick={() => setUfs(alternar(ufs, uf))}>
            {uf}
          </button>
        ))}
      </div>
      <p className="nota" style={{ margin: "-6px 0 14px" }}>
        {visiveis.length} de {dados.length} municípios
      </p>

      <div className="mapa-grade">
        <div className="cartao" style={{ padding: 12 }}>
          <svg className="mapa-svg" viewBox={`0 0 ${L} ${A}`} role="img" aria-label="Mapa do Brasil com os municípios">
            {UFS.features.map((f, i) => (
              <path key={i} className="uf" d={caminho(f) ?? undefined} />
            ))}
            {[...visiveis]
              .sort((a, b) => b.ocasioes_semana - a.ocasioes_semana)
              .map((p) => {
                const [x, y] = proj([p.lon, p.lat]) ?? [0, 0];
                return (
                  <circle
                    key={p.cd_mun}
                    cx={x}
                    cy={y}
                    r={raio(p)}
                    fill={CATEGORIAS_MAPA[p.categoria]?.cor ?? "#999"}
                    fillOpacity={0.82}
                    className={p.cd_mun === escolhido?.cd_mun ? "sel" : undefined}
                    onClick={() => setSel(p.cd_mun)}
                  >
                    <title>
                      {p.prioridade}º {p.municipio} ({p.uf}): {fmt(p.ocasioes_semana)} ocasiões por semana
                    </title>
                  </circle>
                );
              })}
          </svg>
          <p className="nota" style={{ margin: "4px 8px" }}>
            Tamanho do círculo: ocasiões esperadas por semana. Cor: ação recomendada.
          </p>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
          {escolhido ? <Detalhe p={escolhido} /> : <div className="cartao nota">Nenhum município com esses filtros.</div>}
          <div className="cartao" style={{ padding: "14px 14px 4px" }}>
            <p className="rotulo">Ranking ({visiveis.length} municípios)</p>
            <div className="lista">
              {visiveis.slice(0, 60).map((p) => (
                <button key={p.cd_mun} aria-pressed={p.cd_mun === escolhido?.cd_mun} onClick={() => setSel(p.cd_mun)}>
                  <span className="pos">{p.prioridade}</span>
                  <span>
                    <span className="ponto" style={{ background: CATEGORIAS_MAPA[p.categoria]?.cor, marginRight: 8 }} />
                    {p.municipio} <span className="nota">{p.uf}</span>
                  </span>
                  <span className="nota">{fmt(p.ocasioes_semana / 1000, 0)} mil/sem</span>
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

function Detalhe({ p }: { p: PontoMapa }) {
  const cat = CATEGORIAS_MAPA[p.categoria];
  return (
    <div className="cartao reco" style={{ borderLeftColor: cat?.cor }}>
      <p className="rotulo">{p.prioridade}º no ranking nacional</p>
      <h2 className="display" style={{ fontSize: "2.4rem" }}>
        {p.municipio}, {p.uf}
      </h2>
      <div className="numeros">
        <div>
          <b>{fmt(p.ocasioes_semana / 1000, 0)} mil</b>
          <span>ocasiões por semana</span>
        </div>
        <div>
          <b>{fmt(p.ocasioes_por_mil, 0)}</b>
          <span>por mil pessoas de 20 a 44</span>
        </div>
        <div>
          <b>{fmt(p.pizzarias_100k, 1)}</b>
          <span>pizzarias por 100 mil hab.</span>
        </div>
      </div>
      <p style={{ fontWeight: 700, margin: "0 0 6px" }}>{p.recomendacao}</p>
      <p className="nota" style={{ margin: "0 0 6px" }}>
        Canal: {p.canal}
      </p>
      <p className="nota" style={{ margin: 0 }}>
        {p.justificativa}
      </p>
    </div>
  );
}

function alternar(conjunto: Set<string>, valor: string) {
  const novo = new Set(conjunto);
  if (novo.has(valor)) novo.delete(valor);
  else novo.add(valor);
  return novo;
}
