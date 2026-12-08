import type { Contexto } from "./api";

// Personas sintéticas: perfis fictícios que só preenchem o contexto do engine (região, área,
// idade, sexo, renda e canal). Nome, cidade e frase são interface, não dado: o score e a
// recomendação vêm da API, e nenhuma pessoa real está por trás de nenhuma delas.
export type Persona = {
  id: string;
  nome: string;
  idade: number;
  cidade: string;
  frase: string;
  contexto: Omit<Contexto, "turno" | "dia_semana">;
};

export const PERSONAS: Persona[] = [
  {
    id: "ana",
    nome: "Ana",
    idade: 27,
    cidade: "Fortaleza, CE",
    frase: "Trabalha no centro e encontra as amigas no fim de semana.",
    contexto: { regiao: "Nordeste", tipo_area: "capital", faixa_idade: "25-29", sexo: "mulher", renda_sm: 3 },
  },
  {
    id: "rafael",
    nome: "Rafael",
    idade: 28,
    cidade: "Porto Alegre, RS",
    frase: "Divide apartamento e junta os amigos no sábado.",
    contexto: { regiao: "Sul", tipo_area: "capital", faixa_idade: "25-29", sexo: "homem", renda_sm: 6 },
  },
  {
    id: "camila",
    nome: "Camila",
    idade: 37,
    cidade: "São Paulo, SP",
    frase: "Pede pelo app depois do trabalho e divide a pizza com a família.",
    contexto: {
      regiao: "Sudeste",
      tipo_area: "capital",
      faixa_idade: "35-39",
      sexo: "mulher",
      renda_sm: 12,
      canal: "delivery",
    },
  },
  {
    id: "diego",
    nome: "Diego",
    idade: 22,
    cidade: "Belém, PA",
    frase: "Universitário, pizza é o programa barato da sexta com a turma.",
    contexto: { regiao: "Norte", tipo_area: "capital", faixa_idade: "20-24", sexo: "homem", renda_sm: 2 },
  },
  {
    id: "marcos",
    nome: "Marcos",
    idade: 42,
    cidade: "Anápolis, GO",
    frase: "Pizza em casa no domingo, com os filhos na frente da TV.",
    contexto: {
      regiao: "Centro-Oeste",
      tipo_area: "interior_urbano",
      faixa_idade: "40-44",
      sexo: "homem",
      renda_sm: 4,
    },
  },
  {
    id: "bruno",
    nome: "Bruno",
    idade: 31,
    cidade: "Guarulhos, SP",
    frase: "Conhece o dono da pizzaria da esquina e janta lá toda semana.",
    contexto: {
      regiao: "Sudeste",
      tipo_area: "resto_rm",
      faixa_idade: "30-34",
      sexo: "homem",
      renda_sm: 4,
      canal: "pizzaria",
    },
  },
];
