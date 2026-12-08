// Rótulos legíveis dos valores da API (os mesmos do app Streamlit, em app/rotulos.py).

export const TURNOS: Record<string, string> = {
  manha: "Manhã",
  almoco: "Almoço",
  tarde: "Tarde",
  noite: "Noite",
};
export const TURNOS_HORA: Record<string, string> = {
  manha: "0h às 10h",
  almoco: "11h às 14h",
  tarde: "15h às 17h",
  noite: "18h às 23h",
};
export const DIAS = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"];
export const DIAS_LONGOS = ["segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo"];
export const REGIOES = ["Norte", "Nordeste", "Sudeste", "Sul", "Centro-Oeste"];
export const TIPOS_AREA: Record<string, string> = {
  capital: "Capital",
  resto_rm: "Região metropolitana",
  interior_urbano: "Interior urbano",
  rural: "Rural",
};
export const FAIXAS_IDADE = ["20-24", "25-29", "30-34", "35-39", "40-44"];
export const CANAIS: Record<string, string> = {
  "": "Sem canal definido",
  delivery: "App de delivery",
  pizzaria: "Pizzaria do bairro",
  em_casa: "Consumo em casa",
};
export const FAIXAS: Record<string, string> = { alta: "Alta", media: "Média", baixa: "Baixa" };

// Categorias do Mapa de Oportunidade (src/occasion/mapa/oportunidade.py).
export const CATEGORIAS_MAPA: Record<string, { nome: string; cor: string }> = {
  conversao_pizzaria_bairro: { nome: "Conversão na pizzaria do bairro", cor: "#0A5A2B" },
  conversao_delivery_criadores: { nome: "Conversão no delivery e com criadores", cor: "#D7262C" },
  awareness_criadores: { nome: "Awareness com criadores", cor: "#E0A100" },
  monitorar: { nome: "Monitorar", cor: "#9AA79E" },
};

// Níveis do Trend Radar (src/occasion/radar/radar.py).
export const NIVEIS: Record<string, { nome: string; cor: string; texto: string }> = {
  oportunidade: { nome: "Oportunidade", cor: "#0A5A2B", texto: "#F4FAF5" },
  observar: { nome: "Observar", cor: "#F7C531", texto: "#0E1A13" },
  atencao: { nome: "Atenção", cor: "#D7262C", texto: "#FFFFFF" },
  estavel: { nome: "Estável", cor: "#DCE6DC", texto: "#0E1A13" },
  sem_volume: { nome: "Sem volume", cor: "#FFFFFF", texto: "#56665C" },
};

export function classeDeRenda(rendaSm: number): string {
  // Mesmo corte do engine (IBGE, renda do domicílio em salários mínimos).
  for (const [limite, classe] of [
    [2, "E"],
    [4, "D"],
    [10, "C"],
    [20, "B"],
  ] as const) {
    if (rendaSm <= limite) return classe;
  }
  return "A";
}

export const fmt = (n: number, casas = 0) =>
  n.toLocaleString("pt-BR", { minimumFractionDigits: casas, maximumFractionDigits: casas });
