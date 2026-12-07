# Generalização por região

Para cada região, a logística final (7 features) é treinada na POF 2008-09 sem a região e avaliada na POF 2017-18 só nela: fora da região e fora do tempo. Comparações nas mesmas linhas: o baseline dia × turno treinado sem a região e a mesma logística treinada com todas as regiões. IC95 por bootstrap pareado de setores censitários da região (300 réplicas, semente 2026). Gerado por `occasion.modelagem.regioes`.

## PR-AUC

| Região | Ocasiões | Sem a região | Baseline | Com a região | Sem − baseline (IC95) | Sem − com (IC95) |
|---|---:|---:|---:|---:|---|---|
| Norte | 101 | 0,0526 | 0,0085 | 0,0534 | 0,0441 (0,0036 a 0,1288) | -0,0008 (-0,0046 a 0,0003) |
| Nordeste | 272 | 0,0303 | 0,0127 | 0,0317 | 0,0176 (0,0086 a 0,0349) | -0,0014 (-0,0043 a 0,0020) |
| Sudeste | 176 | 0,0344 | 0,0220 | 0,0285 | 0,0125 (0,0017 a 0,0532) | 0,0059 (-0,0005 a 0,0364) |
| Sul | 148 | 0,0486 | 0,0236 | 0,0463 | 0,0250 (0,0063 a 0,0807) | 0,0023 (-0,0035 a 0,0163) |
| Centro-Oeste | 114 | 0,0289 | 0,0223 | 0,0282 | 0,0066 (0,0012 a 0,0193) | 0,0007 (-0,0017 a 0,0060) |

## Recall nos 10% maiores da região

| Região | Sem a região | Baseline | Com a região | Sem − baseline (IC95) | Sem − com (IC95) |
|---|---:|---:|---:|---|---|
| Norte | 70,9% | 48,7% | 69,4% | 22,2 pp (4,2 a 44,0) | 1,5 pp (-1,3 a 7,2) |
| Nordeste | 74,0% | 56,8% | 76,0% | 17,2 pp (10,3 a 24,7) | -1,9 pp (-3,6 a 0,2) |
| Sudeste | 69,7% | 56,5% | 71,8% | 13,2 pp (5,9 a 21,1) | -2,2 pp (-6,9 a 3,8) |
| Sul | 60,2% | 49,7% | 61,5% | 10,5 pp (0,3 a 22,3) | -1,3 pp (-6,2 a 2,6) |
| Centro-Oeste | 57,7% | 55,5% | 58,6% | 2,2 pp (-3,4 a 9,2) | -0,9 pp (-3,2 a 1,6) |

## Limites

- A POF não registra canal (delivery, pizzaria), então não há split por canal.
- Só ranking: o nível da probabilidade por região é medido e corrigido em `vies_por_grupo.md`.
- Regiões com poucas ocasiões (Norte, Centro-Oeste) têm intervalos largos.
