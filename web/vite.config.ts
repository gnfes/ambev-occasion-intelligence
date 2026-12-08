import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// A API (FastAPI) roda em OCCASION_API_URL (padrão http://localhost:8000). O front fala com
// ela por /api, então não precisa de CORS: o Vite repassa as chamadas no dev e no preview.
const api = process.env.OCCASION_API_URL ?? "http://localhost:8000";
const proxy = {
  "/api": { target: api, changeOrigin: true, rewrite: (p: string) => p.replace(/^\/api/, "") },
};

export default defineConfig({
  plugins: [react()],
  // O contorno das UFs vem de data/referencia, fora da pasta web/; só essa pasta é liberada.
  server: { port: 5173, proxy, fs: { allow: [".", "../data/referencia"] } },
  preview: { port: 4173, proxy },
});
