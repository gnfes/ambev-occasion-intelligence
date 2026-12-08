// Cliente da API (FastAPI em src/occasion/api). O front não calcula nada: só mostra o que a
// API devolve. Os tipos cobrem os campos usados nas telas.

export type Contexto = {
  turno: "manha" | "almoco" | "tarde" | "noite";
  dia_semana: number;
  regiao: string;
  tipo_area: string;
  faixa_idade: string;
  sexo: "homem" | "mulher";
  renda_sm: number;
  canal?: "delivery" | "pizzaria" | "em_casa" | null;
};

export type Fonte = { titulo: string; ano?: string; url?: string };

export type Fator = {
  feature: string;
  rotulo: string;
  valor: string | number;
  contribuicao_logit: number;
  razao_chances: number;
  direcao: "aumenta" | "reduz";
};

export type Cidade = {
  municipio: string;
  uf: string;
  prioridade_nacional: number;
  ocasioes_semana: number;
  pizzarias_por_100k: number;
};

export type Criador = {
  nome: string;
  nicho: string;
  porte: string;
  plataforma: string;
  por_que: { texto: string; fonte: Fonte }[];
  custo_por_post?: { faixa: string; fonte: Fonte };
  exemplos: { nome?: string; perfil?: string; url?: string }[];
  sem_exemplo?: string;
  natureza: string;
};

export type Plano = {
  para_quem: { perfil: string; segmento_do_sinal: string[]; percentil_na_classe: number | null };
  onde: { cidades: Cidade[]; criterio: string };
  quando: {
    dia: string;
    turno: string;
    horario?: { janela: string; pct_ocasioes_comecam: number; base: string } | null;
    proximas_4_semanas?: { uf: string; de: string; ate: string; feriados: string[]; natureza: string } | null;
  };
  canal: { valor: string; base: string } | null;
  criador: Criador | null;
  mecanica: { texto: string; mensagem: string; natureza: string };
  medicao: { indicador: string; segmento?: string; linha_de_base_pct: number | null; ic95?: number[] | null };
};

export type Recomendacao = {
  occasion_score: number;
  occasion_probability_pct: number;
  classification: "alta" | "media" | "baixa";
  top_factors: Fator[];
  recommendation_category: string;
  recommendation_name: string;
  recommendation_reason: string;
  recommendation_channel: string | null;
  messages: string[];
  rule: number;
  best_moment: { dia: string; turno: string; occasion_score: number } | null;
  activation_plan: Plano | null;
  class_position: { classe: string; percentil_na_classe: number } | null;
  uncertainty: {
    disponivel: boolean;
    occasion_score_ic95: number[] | null;
    faixa_estavel: boolean;
    poucos_dados: boolean;
    avisos: string[];
  } | null;
  limitations: string[];
  model_metadata: { versao: string };
};

export type PontoMapa = {
  cd_mun: number;
  municipio: string;
  uf: string;
  lat: number;
  lon: number;
  prioridade: number;
  categoria: string;
  recomendacao: string;
  canal: string;
  ocasioes_semana: number;
  ocasioes_por_mil: number;
  pizzarias_100k: number;
  pct_classe_bd: number;
  populacao: number;
  justificativa: string;
};

export type FatorRadar = { fator: string; descricao: string; pontos_pct: number };

export type AlertaRadar = {
  sigla: string;
  capital: string;
  nivel: "oportunidade" | "observar" | "atencao" | "estavel" | "sem_volume";
  motivo: string;
  tendencia: { variacao_anual_pct: number | null; faixa_ruido_pct: number | null; status: string; semana_ate: string } | null;
  fatores_4s: FatorRadar[];
  proxima_janela: { semanas: string[]; feriados: string[]; desvio_previsto_pct: number | null; fatores: FatorRadar[] } | null;
  marca_guarana: { status: string; variacao_anual_pct: number | null } | null;
  mapa: {
    municipios_no_mapa: number;
    municipios_potencial_alto: number;
    ocasioes_semana: number;
    municipio_destaque: string | null;
    recomendacao_destaque: string | null;
  } | null;
};

export type Radar = { gerado_em: string; semana_ate: string; alertas: AlertaRadar[] };
export type SerieRadar = { semana: string; pizza: number | null; ["guaraná"]: number | null }[];

export type PersonaSugerida = {
  contexto: Omit<Contexto, "turno" | "dia_semana">;
  classe: string;
  perfil: string;
  occasion_score: number;
  classification: string;
  recommendation_category: string;
  recommendation_name: string;
  rule: number;
  sinal: string[];
  ocasioes_na_pof: number | null;
  linhas_na_pof: number | null;
  momento?: { dia_semana: number; turno: Contexto["turno"] };
  nome?: string; // só na interface: nome fictício dado na lista onde ela apareceu
};

export type PedidoPersonas = {
  objetivo?: "conversao" | "awareness" | "canal" | "frequencia" | null;
  regiao?: string | null;
  canal?: string | null;
  dia_semana?: number;
  turno?: Contexto["turno"];
  quantidade?: number;
};

export type Mensagem = { papel: "usuario" | "assistente"; texto: string };
export type RespostaChat = {
  resposta: string;
  modo: "gemini" | "local";
  modelo: string | null;
  ferramentas: string[];
  aviso: string | null;
  personas: PersonaSugerida[];
};

async function pedir<T>(caminho: string, init?: RequestInit): Promise<T> {
  const r = await fetch(`/api${caminho}`, {
    ...init,
    headers: { "content-type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!r.ok) {
    const corpo = await r.text();
    throw new Error(`A API respondeu ${r.status} em ${caminho}: ${corpo.slice(0, 200)}`);
  }
  return r.json() as Promise<T>;
}

export const api = {
  prever: (c: Contexto) => pedir<Recomendacao>("/predict", { method: "POST", body: JSON.stringify(c) }),
  semana: (c: Contexto) =>
    pedir<{ dia_semana: number; turno: string; occasion_score: number; classification: string }[]>("/semana", {
      method: "POST",
      body: JSON.stringify(c),
    }),
  personas: (p: PedidoPersonas) =>
    pedir<{ personas: PersonaSugerida[]; como: string; pedido: { objetivo: string | null; regiao: string | null } }>("/personas", { method: "POST", body: JSON.stringify(p) }),
  mapa: () => pedir<PontoMapa[]>("/mapa"),
  radar: () => pedir<Radar>("/radar"),
  radarUf: (sigla: string) => pedir<{ alerta: AlertaRadar; serie: SerieRadar }>(`/radar/${sigla}`),
  modelo: () => pedir<Record<string, any>>("/model"),
  chat: (mensagens: Mensagem[]) =>
    pedir<RespostaChat>("/chat", { method: "POST", body: JSON.stringify({ mensagens }) }),
  chatStatus: () => pedir<{ modo: string; modelo: string | null }>("/chat/status"),
};
