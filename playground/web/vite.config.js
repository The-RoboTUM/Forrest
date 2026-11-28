import { defineConfig } from 'vite';

export default defineConfig({
  server: { host: '127.0.0.1', port: 5174, strictPort: true },
  preview: { host: '127.0.0.1', port: 5174 },
  optimizeDeps: { exclude: ['@mujoco/mujoco'] },
  // the generated data bundle (repo root /bundle) is served at the site root; the web app never writes it
  publicDir: '../bundle',
  base: './',
  build: { target: 'es2022' },
});
