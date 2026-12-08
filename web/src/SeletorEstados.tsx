import { useEffect, useRef, useState } from "react";

// Seletor único de estados, com seleção múltipla agrupada por região.
const REGIOES_UF: [string, string[]][] = [
  ["Norte", ["AC", "AM", "AP", "PA", "RO", "RR", "TO"]],
  ["Nordeste", ["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"]],
  ["Centro-Oeste", ["DF", "GO", "MS", "MT"]],
  ["Sudeste", ["ES", "MG", "RJ", "SP"]],
  ["Sul", ["PR", "RS", "SC"]],
];

export function SeletorEstados({
  disponiveis,
  selecionados,
  mudar,
}: {
  disponiveis: string[];
  selecionados: Set<string>;
  mudar: (s: Set<string>) => void;
}) {
  const [aberto, setAberto] = useState(false);
  const caixa = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!aberto) return;
    const fora = (e: MouseEvent) => !caixa.current?.contains(e.target as Node) && setAberto(false);
    const esc = (e: KeyboardEvent) => e.key === "Escape" && setAberto(false);
    document.addEventListener("mousedown", fora);
    document.addEventListener("keydown", esc);
    return () => {
      document.removeEventListener("mousedown", fora);
      document.removeEventListener("keydown", esc);
    };
  }, [aberto]);

  const alternar = (ufs: string[]) => {
    const novo = new Set(selecionados);
    const todos = ufs.every((u) => novo.has(u));
    for (const u of ufs) {
      if (todos) novo.delete(u);
      else novo.add(u);
    }
    mudar(novo);
  };
  const lista = [...selecionados].sort();
  const resumo =
    lista.length === 0 ? "Todos" : lista.length <= 4 ? lista.join(", ") : `${lista.slice(0, 3).join(", ")} e mais ${lista.length - 3}`;

  return (
    <div className="seletor" ref={caixa}>
      <button className="chip seletor-botao" aria-expanded={aberto} aria-haspopup="true" onClick={() => setAberto((a) => !a)}>
        Estados: <b>{resumo}</b> <span aria-hidden>▾</span>
      </button>
      {aberto && (
        <div className="seletor-painel" role="group" aria-label="Estados">
          {REGIOES_UF.map(([regiao, ufs]) => {
            const doMapa = ufs.filter((u) => disponiveis.includes(u));
            if (!doMapa.length) return null;
            return (
              <div key={regiao} className="seletor-regiao">
                <label className="seletor-titulo">
                  <input
                    type="checkbox"
                    checked={doMapa.every((u) => selecionados.has(u))}
                    onChange={() => alternar(doMapa)}
                  />
                  {regiao}
                </label>
                <div className="seletor-ufs">
                  {doMapa.map((u) => (
                    <label key={u}>
                      <input type="checkbox" checked={selecionados.has(u)} onChange={() => alternar([u])} />
                      {u}
                    </label>
                  ))}
                </div>
              </div>
            );
          })}
          <button className="chip" onClick={() => mudar(new Set())} disabled={selecionados.size === 0}>
            Limpar
          </button>
        </div>
      )}
    </div>
  );
}
