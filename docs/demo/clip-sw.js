// Lets the CLIP demos use several CPU cores. WebAssembly threads need a "cross-origin isolated" page, which needs two
// response headers that GitHub Pages cannot send, so this service worker adds them. Registered by clip-engine.js for
// paths starting with /demo/clip- only. It stores nothing; requests to other sites are left alone.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));
self.addEventListener("fetch", (e) => {
  const r = e.request;
  if (new URL(r.url).origin !== self.location.origin || (r.cache === "only-if-cached" && r.mode !== "same-origin")) return;
  e.respondWith(fetch(r).then((res) => {
    if (res.status === 0) return res; // redirects are followed by the browser
    const h = new Headers(res.headers);
    h.set("Cross-Origin-Opener-Policy", "same-origin");
    h.set("Cross-Origin-Embedder-Policy", "require-corp");
    h.set("Cross-Origin-Resource-Policy", "same-origin");
    const empty = [101, 204, 205, 304].includes(res.status);
    return new Response(empty ? null : res.body, { status: res.status, statusText: res.statusText, headers: h });
  }));
});
