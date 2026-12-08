#!/usr/bin/env bash
# Sobe a API (porta 8000, ou PORTA_API) e o front React (porta 5173). Ctrl+C encerra os dois.
set -euo pipefail
cd "$(dirname "$0")/.."
# Variáveis do .env (ex.: GEMINI_API_KEY do chat), se o arquivo existir.
if [ -f .env ]; then set -a; . ./.env; set +a; fi
PORTA="${PORTA_API:-8000}"
if curl -sf "http://localhost:$PORTA/health" >/dev/null; then
  echo "Já há uma API na porta $PORTA; feche-a (ou use PORTA_API) e rode de novo." >&2
  exit 1
fi
uv run uvicorn occasion.api.app:app --port "$PORTA" &
API=$!
trap 'kill $API 2>/dev/null' EXIT
export OCCASION_API_URL="http://localhost:$PORTA"
for _ in $(seq 60); do
  curl -sf "$OCCASION_API_URL/health" >/dev/null && break
  sleep 1
done
if ! curl -sf "$OCCASION_API_URL/health" >/dev/null; then
  echo "A API não respondeu em $OCCASION_API_URL/health em 60 s; veja o erro acima." >&2
  exit 1
fi
if ! kill -0 "$API" 2>/dev/null; then
  echo "A API nova não subiu (porta $PORTA ocupada?); feche a outra e rode de novo." >&2
  exit 1
fi
cd web
[ -d node_modules ] || npm ci
npm run dev
