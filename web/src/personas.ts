import type { Contexto, PersonaSugerida } from "./api";

// As personas vêm da API (POST /personas): perfis com mais ocasiões esperadas para o objetivo.
// Aqui só há a camada de interface: um nome fictício, estável para o mesmo perfil, e a ponte
// para abrir no simulador uma persona sugerida pelo chat.

const NOMES: Record<string, string[]> = {
  mulher: ["Ana", "Camila", "Júlia", "Larissa", "Beatriz", "Fernanda", "Aline", "Patrícia", "Renata", "Bruna"],
  homem: ["Rafael", "Diego", "Marcos", "Bruno", "Lucas", "Thiago", "Felipe", "André", "Gustavo", "Rodrigo"],
};

function nomeBase(p: PersonaSugerida): number {
  const c = p.contexto;
  const chave = `${c.regiao}|${c.tipo_area}|${c.faixa_idade}|${p.classe}`;
  let h = 0;
  for (const ch of chave) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return h;
}

// Nomes da lista: estáveis para o mesmo perfil e sem repetir dentro da mesma lista.
export function nomear(lista: PersonaSugerida[]): string[] {
  const usados = new Set<string>();
  return lista.map((p) => {
    if (p.nome) {
      usados.add(p.nome);
      return p.nome;
    }
    const nomes = NOMES[p.contexto.sexo] ?? NOMES.mulher;
    const h = nomeBase(p);
    for (let i = 0; i < nomes.length; i++) {
      const n = nomes[(h + i) % nomes.length];
      if (!usados.has(n)) {
        usados.add(n);
        return n;
      }
    }
    return nomes[h % nomes.length];
  });
}

export const AREA_CURTA: Record<string, string> = {
  capital: "capital",
  resto_rm: "região metropolitana",
  interior_urbano: "interior",
  rural: "área rural",
};

export function linhaPerfil(p: PersonaSugerida): string {
  const c = p.contexto;
  return `${c.faixa_idade.replace("-", " a ")} anos · classe ${p.classe} · ${c.regiao}, ${AREA_CURTA[c.tipo_area] ?? c.tipo_area}`;
}

// Persona escolhida no chat para abrir na tela de Personas.
const CHAVE_ABRIR = "occasion.persona_aberta";

export function abrirNaTela(p: PersonaSugerida, nome: string) {
  sessionStorage.setItem(CHAVE_ABRIR, JSON.stringify({ ...p, nome }));
  window.location.hash = "personas";
  window.scrollTo(0, 0);
}

export function personaPedida(): PersonaSugerida | null {
  const bruto = sessionStorage.getItem(CHAVE_ABRIR);
  sessionStorage.removeItem(CHAVE_ABRIR);
  try {
    return bruto ? (JSON.parse(bruto) as PersonaSugerida) : null;
  } catch {
    return null;
  }
}

export type Perfil = Omit<Contexto, "turno" | "dia_semana">;
