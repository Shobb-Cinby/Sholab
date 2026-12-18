import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

const canonicalRoot = fs.realpathSync(fileURLToPath(new URL('.', import.meta.url)));

export default defineConfig({
  root: canonicalRoot,
  plugins: [react(), tailwindcss()],
  build: {
    outDir: '../backend/static',
    emptyOutDir: true,
    sourcemap: false,
  },
  server: {
    host: '127.0.0.1',
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:39180',
        changeOrigin: true,
      },
      '/v1': {
        target: 'http://127.0.0.1:39180',
        changeOrigin: true,
      },
      '/healthz': {
        target: 'http://127.0.0.1:39180',
        changeOrigin: true,
      },
      '/instances': {
        target: 'http://127.0.0.1:39180',
        changeOrigin: true,
      },
    },
  },
});
