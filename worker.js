// Password gate for the SectorPulse site.
// Username and password come from the Worker's secrets SITE_USER and SITE_PASS.
// If either is missing the site stays closed.

async function digest(text) {
  return new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text)));
}

async function same(a, b) {
  const x = await digest(a);
  const y = await digest(b);
  let diff = 0;
  for (let i = 0; i < x.length; i++) diff |= x[i] ^ y[i];
  return diff === 0;
}

function askForLogin() {
  return new Response("Sign in required", {
    status: 401,
    headers: {
      "WWW-Authenticate": 'Basic realm="SectorPulse", charset="UTF-8"',
      "Cache-Control": "no-store",
    },
  });
}

export default {
  async fetch(request, env) {
    if (!env.SITE_USER || !env.SITE_PASS) {
      return new Response("Site is closed", { status: 503, headers: { "Cache-Control": "no-store" } });
    }
    const header = request.headers.get("Authorization") || "";
    if (!header.startsWith("Basic ")) return askForLogin();
    let decoded = "";
    try {
      decoded = atob(header.slice(6));
    } catch (e) {
      return askForLogin();
    }
    const cut = decoded.indexOf(":");
    if (cut < 0) return askForLogin();
    const userOk = await same(decoded.slice(0, cut), env.SITE_USER);
    const passOk = await same(decoded.slice(cut + 1), env.SITE_PASS);
    if (!(userOk && passOk)) return askForLogin();
    const page = await env.ASSETS.fetch(request);
    const out = new Response(page.body, page);
    out.headers.set("Cache-Control", "private, no-store");
    out.headers.set("X-Robots-Tag", "noindex, nofollow");
    return out;
  },
};
