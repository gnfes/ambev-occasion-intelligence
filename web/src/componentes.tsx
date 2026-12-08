import { animate, motion, useMotionValue, useTransform } from "motion/react";
import { useEffect, useState } from "react";
import type { Fator } from "./api";
import { fmt } from "./rotulos";

// Placar em forma de fruto do guaraná: casca vermelha (o arco é o score), polpa branca e a
// semente escura com o número. O arco e o número animam juntos quando o score muda.
export function Fruto({ score }: { score: number }) {
  const r = 100;
  const valor = useMotionValue(0);
  const texto = useTransform(valor, (v) => fmt(v, 1));
  useEffect(() => {
    const c = animate(valor, score, { duration: 0.9, ease: [0.2, 0.8, 0.2, 1] });
    return () => c.stop();
  }, [score, valor]);
  return (
    <svg className="fruto" viewBox="0 0 240 240" role="img" aria-label={`Occasion Score ${fmt(score, 1)} de 100`}>
      <circle cx="120" cy="120" r={r + 12} fill="#F3D3D4" />
      <motion.circle
        cx="120"
        cy="120"
        r={r + 6}
        fill="none"
        stroke="#D7262C"
        strokeWidth="14"
        strokeLinecap="round"
        transform="rotate(-90 120 120)"
        initial={{ pathLength: 0 }}
        animate={{ pathLength: Math.max(0.001, score / 100) }}
        transition={{ duration: 0.9, ease: [0.2, 0.8, 0.2, 1] }}
      />
      <circle cx="120" cy="120" r={r - 8} fill="#fff" />
      <circle cx="120" cy="120" r={r - 30} fill="#0E1A13" />
      <motion.text
        className="valor"
        x="120"
        y="136"
        textAnchor="middle"
        fill="#fff"
        fontSize="58"
      >
        {texto}
      </motion.text>
      <text x="120" y="160" textAnchor="middle" fill="#A9CDB4" fontSize="12" fontWeight="600">
        de 100
      </text>
    </svg>
  );
}

const CORES_FAIXA: Record<string, { fundo: string; texto: string }> = {
  alta: { fundo: "#0A5A2B", texto: "#F4FAF5" },
  media: { fundo: "#F7C531", texto: "#0E1A13" },
  baixa: { fundo: "#E8EEE7", texto: "#0E1A13" },
};

export function SeloFaixa({ faixa }: { faixa: string }) {
  const c = CORES_FAIXA[faixa] ?? CORES_FAIXA.baixa;
  const nome = { alta: "Faixa alta", media: "Faixa média", baixa: "Faixa baixa" }[faixa] ?? faixa;
  return (
    <span className="selo" style={{ background: c.fundo, color: c.texto }}>
      {nome}
    </span>
  );
}

// Barras divergentes: o quanto cada fator empurra o score para cima ou para baixo (contribuição
// no logit, a mesma da API).
export function Fatores({ fatores }: { fatores: Fator[] }) {
  const max = Math.max(1, ...fatores.map((f) => Math.abs(f.contribuicao_logit)));
  return (
    <div className="fatores">
      {fatores.map((f) => {
        const w = (Math.abs(f.contribuicao_logit) / max) * 50;
        const sobe = f.contribuicao_logit >= 0;
        return (
          <div className="fator" key={f.feature}>
            <span>
              <b>{f.rotulo}</b>: {String(f.valor)}
            </span>
            <div className="trilha" aria-hidden>
              <div className="meio" />
              <motion.div
                className="barra"
                style={{ background: sobe ? "#0A5A2B" : "#D7262C", [sobe ? "left" : "right"]: "50%" }}
                initial={{ width: 0 }}
                animate={{ width: `${w}%` }}
                transition={{ duration: 0.6 }}
              />
            </div>
            <span className="nota" style={{ textAlign: "right" }}>
              {sobe ? "×" : "÷"}
              {fmt(f.razao_chances >= 1 ? f.razao_chances : 1 / f.razao_chances, 1)}
            </span>
          </div>
        );
      })}
    </div>
  );
}

export function useCarregar<T>(carregar: () => Promise<T>, deps: unknown[]) {
  const [estado, setEstado] = useState<{ dados?: T; erro?: string; carregando: boolean }>({ carregando: true });
  useEffect(() => {
    let vivo = true;
    setEstado((e) => ({ ...e, carregando: true }));
    carregar()
      .then((dados) => vivo && setEstado({ dados, carregando: false }))
      .catch((e: Error) => vivo && setEstado({ erro: e.message, carregando: false }));
    return () => {
      vivo = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return estado;
}

export function Erro({ mensagem }: { mensagem: string }) {
  return (
    <div className="erro" role="alert">
      <b>Não consegui falar com a API.</b> {mensagem}. Confira se ela está no ar (<code>app/rodar.sh</code> ou{" "}
      <code>uv run uvicorn occasion.api.app:app</code>).
    </div>
  );
}
