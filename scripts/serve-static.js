const http = require('http');
const fs = require('fs').promises;
const path = require('path');

// This file is used for testing wasm build from emscripten
// Example build command:
// emcmake cmake -B build-wasm -DGGML_WEBGPU=ON -DLLAMA_OPENSSL=OFF
// cmake --build build-wasm --target test-backend-ops -j

const PORT = 8080;
const STATIC_DIR = path.resolve(__dirname, '../build-wasm/bin');
console.log(`Serving static files from: ${STATIC_DIR}`);

const mimeTypes = {
  '.html': 'text/html',
  '.js': 'text/javascript',
  '.css': 'text/css',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.gif': 'image/gif',
  '.svg': 'image/svg+xml',
  '.json': 'application/json',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
};

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function isWithinRoot(rootDir, targetPath) {
  return targetPath === rootDir || targetPath.startsWith(rootDir + path.sep);
}

async function resolveSafePath(rootDir, requestPath) {
  if (requestPath.includes('\0')) {
    const err = new Error('Invalid path');
    err.statusCode = 400;
    throw err;
  }
  const normalized = path.posix.normalize('/' + requestPath);
  const candidate = path.resolve(rootDir, '.' + normalized);
  if (!isWithinRoot(rootDir, candidate)) {
    const err = new Error('Forbidden');
    err.statusCode = 403;
    throw err;
  }
  const realRoot = await fs.realpath(rootDir);
  const realCandidate = await fs.realpath(candidate);
  if (!isWithinRoot(realRoot, realCandidate)) {
    const err = new Error('Forbidden');
    err.statusCode = 403;
    throw err;
  }
  return realCandidate;
}

async function generateDirListing(dirPath, reqPath) {
  const realRoot = await fs.realpath(STATIC_DIR);
  const resolvedDir = await fs.realpath(dirPath);
  if (!isWithinRoot(realRoot, resolvedDir)) {
    const err = new Error('Forbidden');
    err.statusCode = 403;
    throw err;
  }
  const files = await fs.readdir(resolvedDir);
  const safeReqPath = escapeHtml(reqPath);
  let html = `
    <!DOCTYPE html>
    <html>
    <head>
      <title>Directory Listing</title>
      <style>
        body { font-family: Arial, sans-serif; padding: 20px; }
        ul { list-style: none; padding: 0; }
        li { margin: 5px 0; }
        a { text-decoration: none; color: #0066cc; }
        a:hover { text-decoration: underline; }
      </style>
    </head>
    <body>
      <h1>Directory: ${safeReqPath}</h1>
      <ul>
  `;

  if (reqPath !== '/') {
    html += `<li><a href="../">../ (Parent Directory)</a></li>`;
  }

  for (const file of files) {
    const filePath = path.resolve(resolvedDir, file);
    if (!isWithinRoot(resolvedDir, filePath)) {
      continue;
    }
    const stats = await fs.stat(filePath);
    const link = encodeURIComponent(file) + (stats.isDirectory() ? '/' : '');
    const safeName = escapeHtml(file) + (stats.isDirectory() ? '/' : '');
    html += `<li><a href="${escapeHtml(link)}">${safeName}</a></li>`;
  }

  html += `
      </ul>
    </body>
    </html>
  `;
  return html;
}

const server = http.createServer(async (req, res) => {
  try {
    // Set COOP and COEP headers
    res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
    res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
    res.setHeader('Cache-Control', 'no-store, no-cache, must-revalidate, proxy-revalidate');
    res.setHeader('Pragma', 'no-cache');
    res.setHeader('Expires', '0');

    let decodedPath;
    try {
      const parsed = new URL(req.url || '/', `http://localhost:${PORT}`);
      decodedPath = decodeURIComponent(parsed.pathname);
    } catch {
      res.writeHeader(400, { 'Content-Type': 'text/plain' });
      res.end('400 Bad Request');
      return;
    }

    const filePath = await resolveSafePath(STATIC_DIR, decodedPath);
    const stats = await fs.stat(filePath);

    if (stats.isDirectory()) {
      const indexPath = path.resolve(filePath, 'index.html');
      if (!isWithinRoot(filePath, indexPath)) {
        res.writeHeader(403, { 'Content-Type': 'text/plain' });
        res.end('403 Forbidden');
        return;
      }
      try {
        const indexData = await fs.readFile(indexPath);
        res.writeHeader(200, { 'Content-Type': 'text/html' });
        res.end(indexData);
      } catch {
        // No index.html, generate directory listing
        const dirListing = await generateDirListing(filePath, decodedPath);
        res.writeHeader(200, { 'Content-Type': 'text/html' });
        res.end(dirListing);
      }
    } else {
      const ext = path.extname(filePath).toLowerCase();
      const contentType = mimeTypes[ext] || 'application/octet-stream';
      const data = await fs.readFile(filePath);
      res.writeHeader(200, { 'Content-Type': contentType });
      res.end(data);
    }
  } catch (err) {
    if (err.statusCode === 400) {
      res.writeHeader(400, { 'Content-Type': 'text/plain' });
      res.end('400 Bad Request');
    } else if (err.statusCode === 403) {
      res.writeHeader(403, { 'Content-Type': 'text/plain' });
      res.end('403 Forbidden');
    } else if (err.code === 'ENOENT') {
      res.writeHeader(404, { 'Content-Type': 'text/plain' });
      res.end('404 Not Found');
    } else {
      res.writeHeader(500, { 'Content-Type': 'text/plain' });
      res.end('500 Internal Server Error');
    }
  }
});

server.listen(PORT, () => {
  console.log(`Server running at http://localhost:${PORT}/`);
});
