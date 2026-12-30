// Keeps the app itself available offline. The big model files are cached by app.js.
const CACHE = 'face-reader-app';
const SHELL = ['./', 'index.html', 'style.css', 'app.js', 'store.js', 'worker.js', 'lib/ort.wasm.bundle.min.mjs',
  'manifest.webmanifest', 'icon-180.png', 'icon-512.png'];
self.addEventListener('install', e => {
  self.skipWaiting();
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL.map(u => new Request(u, { cache: 'reload' })))));
});
self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', e => {
  const url = new URL(e.request.url);
  const path = url.pathname.slice(new URL('./', self.location).pathname.length) || './';
  if (e.request.method !== 'GET' || url.origin !== location.origin || !SHELL.includes(path)) return;
  e.respondWith((async () => {
    const cache = await caches.open(CACHE);
    try {
      const fresh = await fetch(e.request, { cache: 'no-cache' });
      if (fresh.ok) await cache.put(path, fresh.clone());
      return fresh;
    } catch {
      return (await cache.match(path)) ?? Response.error();
    }
  })());
});
