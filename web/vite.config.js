import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Build output goes to ../public (served by Vercel and by src/local_server.py).
// "npm run dev" forwards /api calls to the local Python server (python -m src.local_server).
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../public", emptyOutDir: true },
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
});
