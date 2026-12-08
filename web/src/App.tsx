import { useEffect, useState } from "react";
import { FolhagemTrilho } from "./Folhagem";
import Mapa from "./paginas/Mapa";
import Modelo from "./paginas/Modelo";
import Personas from "./paginas/Personas";
import Pergunte from "./paginas/Pergunte";
import Radar from "./paginas/Radar";

const PAGINAS = [
  { id: "personas", nome: "Personas", Comp: Personas },
  { id: "mapa", nome: "Mapa de oportunidades", Comp: Mapa },
  { id: "radar", nome: "Trend Radar", Comp: Radar },
  { id: "pergunte", nome: "Pergunte", Comp: Pergunte },
  { id: "modelo", nome: "Como funciona", Comp: Modelo },
] as const;

// Navegação pelo hash (#mapa, #radar...), para dar para abrir uma tela direto pelo link.
function lerHash() {
  const h = window.location.hash.slice(1);
  return PAGINAS.some((p) => p.id === h) ? h : "personas";
}

export default function App() {
  const [pagina, setPagina] = useState(lerHash);
  useEffect(() => {
    const ouvir = () => setPagina(lerHash());
    window.addEventListener("hashchange", ouvir);
    return () => window.removeEventListener("hashchange", ouvir);
  }, []);
  const { Comp } = PAGINAS.find((p) => p.id === pagina)!;

  return (
    <div className="casca">
      <aside className="trilho">
        <FolhagemTrilho />
        <div className="marca">
          <svg width="34" height="34" viewBox="0 0 32 32" aria-hidden>
            <circle cx="16" cy="16" r="15" fill="#D7262C" />
            <circle cx="16" cy="16" r="9" fill="#fff" />
            <circle cx="16" cy="16" r="5" fill="#0E1A13" />
          </svg>
          <div>
            <strong>Occasion Intelligence</strong>
            <small>Pizza + Guaraná Antarctica</small>
          </div>
        </div>
        <nav className="nav" aria-label="Telas">
          {PAGINAS.map((p) => (
            <button
              key={p.id}
              aria-current={p.id === pagina ? "page" : undefined}
              onClick={() => {
                window.location.hash = p.id;
                window.scrollTo(0, 0);
              }}
            >
              {p.nome}
            </button>
          ))}
        </nav>
        <p className="rodape">Inteli × Ambev · dados públicos do IBGE, Censo, CNPJ e Google Trends</p>
      </aside>
      <main className="principal">
        <div className="pagina">
          <Comp />
        </div>
      </main>
    </div>
  );
}
