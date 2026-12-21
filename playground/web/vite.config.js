import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

// Dev server only: the "Save 0.1× video" button posts rendered frames here; they land in ../captures/<id>/
// (git-ignored) and tools/capture_to_mp4.py joins them. Nothing in bundle/ is ever written.
const CAPTURES = fileURLToPath(new URL('../captures', import.meta.url));
const capture = () => ({
  name: 'forrest-capture',
  apply: 'serve',
  configureServer(server) {
    server.middlewares.use('/__capture', (req, res) => {
      if (req.method !== 'POST') { res.statusCode = 405; res.end(); return; }
      const u = new URL(req.url, 'http://local');
      const id = (u.searchParams.get('id') || 'capture').replace(/[^\w.-]/g, '_');
      const dir = path.join(CAPTURES, id);
      fs.mkdirSync(dir, { recursive: true });
      const chunks = [];
      req.on('data', c => chunks.push(c));
      req.on('end', () => {
        const k = u.searchParams.get('k');
        const file = k !== null ? `f_${String(+k).padStart(5, '0')}.jpg` : 'meta.json';
        fs.writeFileSync(path.join(dir, file), Buffer.concat(chunks));
        res.end('ok');
      });
    });
  },
});

export default defineConfig({
  plugins: [capture()],
  server: { host: '127.0.0.1', port: 5174, strictPort: true },
  preview: { host: '127.0.0.1', port: 5174 },
  optimizeDeps: { exclude: ['@mujoco/mujoco'] },
  // the generated data bundle (repo root /bundle) is served at the site root; the web app never writes it
  publicDir: '../bundle',
  base: './',
  build: { target: 'es2022' },
});
