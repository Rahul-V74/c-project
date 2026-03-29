import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/dataset": "http://localhost:8000",
      "/search": "http://localhost:8000",
      "/stats": "http://localhost:8000",
      "/save": "http://localhost:8000",
      "/load": "http://localhost:8000",
    },
  },
});
