import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

// Dev server only: the "Save 0.1× video" button posts rendered frames here; they land in ../captures/<id>/
// (git-ignored) and playground/tools/capture_to_mp4.py joins them. Nothing in bundle/ is ever written.
const CAPTURES = path.resolve(fileURLToPath(new URL('../captures', import.meta.url)));
const capture = () => ({
  name: 'forrest-capture',
  apply: 'serve',
  configureServer(server) {
    server.middlewares.use('/__capture', (req, res) => {
      if (req.method !== 'POST') { res.statusCode = 405; res.end(); return; }
      const u = new URL(req.url, 'http://local');
      const id = (u.searchParams.get('id') || 'capture').replace(/[^\w.-]/g, '_').replace(/^\.+|\.+$/g, '') || 'capture';
      const dir = path.resolve(CAPTURES, id);
      if (!dir.startsWith(CAPTURES + path.sep)) { res.statusCode = 400; res.end('invalid id'); return; }
      const k = u.searchParams.get('k');
      if (k !== null && !/^\d+$/.test(k)) { res.statusCode = 400; res.end('invalid frame index'); return; }
      fs.mkdirSync(dir, { recursive: true });
      const chunks = [];
      req.on('data', c => chunks.push(c));
      req.on('end', () => {
        const file = k !== null ? `f_${k.padStart(5, '0')}.jpg` : 'meta.json';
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
  // the generated data bundle (playground/bundle/) is served at the site root; the web app never writes it
  publicDir: '../bundle',
  base: './',
  build: { target: 'es2022' },
});
