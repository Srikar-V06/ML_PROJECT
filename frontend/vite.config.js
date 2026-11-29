import { defineConfig } from "vite";
import tailwindcss from "@tailwindcss/vite";
const proxy = Object.fromEntries(
  ["/api", "/artifacts"].map((path) => [path, "http://127.0.0.1:8000"]),
);
export default defineConfig({
  plugins: [tailwindcss()],
  build: {
    rollupOptions: {
      output: {
        manualChunks: {
          react: ["react", "react-dom", "react-dom/client"],
          charts: ["recharts"],
        },
      },
    },
  },
  server: { proxy, strictPort: true },
  preview: { proxy },
});
