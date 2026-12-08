import { motion, useReducedMotion } from "motion/react";

// Folhagem do guaraná desenhada em SVG: folhas compostas de cinco folíolos serrilhados, em
// verde sobre verde (tom sobre tom, para não competir com o texto), e um cacho de frutos com a
// casca vermelha aberta, a polpa branca e a semente escura. Só entra nas áreas verdes de marca,
// nunca atrás de dados.

// Um folíolo: lâmina larga e oval, de borda lisa, com nervura central e laterais.
const FOLIOLO = "M0 0 C 16 -28 62 -38 104 -6 Q 112 0 104 6 C 62 38 16 28 0 0 Z";

function Folha({ x, y, giro, escala, cor, nervura }: { x: number; y: number; giro: number; escala: number; cor: string; nervura: string }) {
  // Folha composta pinada, como a do guaraná: dois pares de folíolos ao longo da raque e um no
  // fim, maior.
  const foliolos = [
    { px: 40, a: -48, s: 0.7 },
    { px: 40, a: 48, s: 0.7 },
    { px: 95, a: -38, s: 0.85 },
    { px: 95, a: 38, s: 0.85 },
    { px: 140, a: 0, s: 1.05 },
  ];
  return (
    <g transform={`translate(${x} ${y}) rotate(${giro}) scale(${escala})`}>
      <path d="M -30 0 L 140 0" stroke={cor} strokeWidth="4" strokeLinecap="round" />
      {foliolos.map(({ px, a, s }) => (
        <g key={`${px}${a}`} transform={`translate(${px} 0) rotate(${a}) scale(${s})`}>
          <path d={FOLIOLO} fill={cor} />
          <path d="M 4 0 Q 60 -3 104 0" stroke={nervura} strokeWidth="1.8" fill="none" />
          {[22, 42, 62, 80].map((v) => (
            <g key={v} stroke={nervura} strokeWidth="1.1" fill="none">
              <path d={`M ${v} -1 Q ${v + 10} -10 ${v + 20} -18`} />
              <path d={`M ${v} 1 Q ${v + 10} 10 ${v + 20} 18`} />
            </g>
          ))}
        </g>
      ))}
    </g>
  );
}

// Fruto do guaraná: casca vermelha aberta, polpa branca e semente preta.
function Fruto({ x, y, r, giro = 0 }: { x: number; y: number; r: number; giro?: number }) {
  return (
    <g transform={`translate(${x} ${y}) rotate(${giro})`}>
      <ellipse rx={r} ry={r * 1.08} fill="#D7262C" />
      <path d={`M ${-r * 0.95} ${-r * 0.2} Q 0 ${-r * 1.35} ${r * 0.95} ${-r * 0.2}`} fill="#B51E23" />
      <ellipse cy={r * 0.12} rx={r * 0.62} ry={r * 0.66} fill="#FFFFFF" />
      <circle cy={r * 0.16} r={r * 0.36} fill="#0E1A13" />
      <circle cx={-r * 0.12} cy={r * 0.04} r={r * 0.09} fill="#FFFFFF" opacity="0.5" />
    </g>
  );
}

export function FolhagemPalco() {
  const parado = useReducedMotion();
  const entrada = (atraso: number) =>
    parado
      ? {}
      : {
          initial: { opacity: 0, rotate: -6, scale: 0.96 },
          animate: { opacity: 1, rotate: 0, scale: 1 },
          transition: { duration: 1.1, delay: atraso, ease: [0.2, 0.8, 0.2, 1] as const },
        };
  const cacho: [number, number, number, number][] = [
    [392, 150, 24, -8],
    [432, 138, 22, 14],
    [366, 186, 21, -18],
    [410, 188, 23, 4],
    [450, 176, 19, 20],
    [386, 224, 18, -6],
    [428, 226, 17, 10],
  ];
  return (
    <svg className="folhagem-palco" viewBox="0 0 520 420" aria-hidden preserveAspectRatio="xMaxYMin meet">
      <motion.g style={{ originX: "100%", originY: "0%" }} {...entrada(0)}>
        <Folha x={540} y={20} giro={160} escala={1.35} cor="#0B4D26" nervura="#073F1F" />
        <Folha x={540} y={300} giro={200} escala={1.15} cor="#0A5A2B" nervura="#084A23" />
      </motion.g>
      <motion.g style={{ originX: "100%", originY: "0%" }} {...entrada(0.15)}>
        <Folha x={430} y={-20} giro={120} escala={0.95} cor="#0E6B34" nervura="#0A5A2B" />
      </motion.g>
      <motion.g {...entrada(0.35)}>
        <path d="M 470 40 C 455 80 430 110 410 140" stroke="#5B3A1E" strokeWidth="4" fill="none" strokeLinecap="round" />
        {cacho.map(([x, y, r, g]) => (
          <Fruto key={`${x}-${y}`} x={x} y={y} r={r} giro={g} />
        ))}
      </motion.g>
    </svg>
  );
}

export function FolhagemTrilho() {
  return (
    <svg className="folhagem-trilho" viewBox="0 0 232 300" aria-hidden preserveAspectRatio="xMidYMax slice">
      <Folha x={-20} y={300} giro={-60} escala={1.2} cor="#0A4D26" nervura="#073F1F" />
      <Folha x={250} y={250} giro={-130} escala={0.95} cor="#0B5229" nervura="#073F1F" />
      <Folha x={90} y={330} giro={-95} escala={0.8} cor="#0E5E30" nervura="#0A4D26" />
    </svg>
  );
}
