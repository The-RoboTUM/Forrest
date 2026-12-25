import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

// Dev server only: the "Save 0.1× video" button posts rendered frames here; they land in ../captures/<id>/
// (gitignored) and `forrest-playground-video` joins them. Nothing in bundle/ is ever written.
const CAPTURES = path.resolve(fileURLToPath(new URL('../captures', import.meta.url)));
const USER_RECORDINGS = path.resolve(fileURLToPath(new URL('../recordings', import.meta.url)));
const ALLOWED_ORIGINS = new Set(['http://127.0.0.1:5174', 'http://localhost:5174']);
const MAX_CAPTURE_BYTES = 10 * 1024 * 1024;

// Serve user-created recordings (`playground/recordings/`, separate from `bundle/`) in dev and preview.
const userRecordings = () => {
  const serve = (req, res, next) => {
    if (req.method !== 'GET' && req.method !== 'HEAD') { next(); return; }
    let rel;
    try {
      rel = decodeURIComponent((req.url || '/').split('?')[0]).replace(/^\/+/, '');
    } catch {
      res.statusCode = 400; res.end('malformed path'); return;
    }
    if (!rel || rel.includes('/') || rel.includes('\\')) { res.statusCode = 404; res.end(); return; }
    let rootReal, fileReal, stat;
    try {
      rootReal = fs.realpathSync(USER_RECORDINGS);
      fileReal = fs.realpathSync(path.resolve(USER_RECORDINGS, rel));
      stat = fs.statSync(fileReal);
    } catch {
      res.statusCode = 404; res.end(); return;
    }
    if (!fileReal.startsWith(rootReal + path.sep) || !stat.isFile()) { res.statusCode = 404; res.end(); return; }
    res.setHeader('Content-Type', 'application/json; charset=utf-8');
    res.setHeader('Content-Length', String(stat.size));
    if (req.method === 'HEAD') { res.end(); return; }
    const stream = fs.createReadStream(fileReal);
    stream.on('error', () => { if (!res.headersSent) res.statusCode = 500; res.end(); });
    stream.pipe(res);
  };
  return {
    name: 'forrest-user-recordings',
    configureServer(server) { server.middlewares.use('/user-recordings', serve); },
    configurePreviewServer(server) { server.middlewares.use('/user-recordings', serve); },
  };
};

const capture = () => ({
  name: 'forrest-capture',
  apply: 'serve',
  configureServer(server) {
    server.middlewares.use('/__capture', (req, res) => {
      if (req.method !== 'POST') { res.statusCode = 405; res.end(); return; }
      const origin = req.headers.origin;
      if (origin && !ALLOWED_ORIGINS.has(origin)) { res.statusCode = 403; res.end('forbidden origin'); return; }
      const u = new URL(req.url, 'http://local');
      const id = (u.searchParams.get('id') || 'capture').replace(/[^\w.-]/g, '_').replace(/^\.+|\.+$/g, '') || 'capture';
      const dir = path.resolve(CAPTURES, id);
      if (!dir.startsWith(CAPTURES + path.sep)) { res.statusCode = 400; res.end('invalid id'); return; }
      const k = u.searchParams.get('k');
      if (k !== null && !/^\d+$/.test(k)) { res.statusCode = 400; res.end('invalid frame index'); return; }
      const chunks = [];
      let total = 0;
      let aborted = false;
      req.on('data', c => {
        if (aborted) return;
        total += c.length;
        if (total > MAX_CAPTURE_BYTES) {
          aborted = true;
          res.statusCode = 413;
          res.end('payload too large');
          req.destroy();
          return;
        }
        chunks.push(c);
      });
      req.on('end', async () => {
        if (aborted) return;
        try {
          await fs.promises.mkdir(dir, { recursive: true });
          const file = k !== null ? `f_${k.padStart(5, '0')}.jpg` : 'meta.json';
          await fs.promises.writeFile(path.join(dir, file), Buffer.concat(chunks));
          res.end('ok');
        } catch (err) {
          res.statusCode = 500;
          res.end(String(err.message || err));
        }
      });
    });
  },
});

export default defineConfig({
  plugins: [capture(), userRecordings()],
  server: { host: '127.0.0.1', port: 5174, strictPort: true },
  preview: { host: '127.0.0.1', port: 5174 },
  optimizeDeps: { exclude: ['@mujoco/mujoco'] },
  publicDir: '../bundle',
  base: './',
  build: { target: 'es2022' },
});
