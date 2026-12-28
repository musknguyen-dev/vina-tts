// The page itself is served by Cloudflare; what needs the speech engine is
// passed on to the machine that runs it. The engine checks the password.
export default {
  async fetch(request, env) {
    const url = new URL(request.url), origin = request.headers.get("Origin");
    if (url.pathname !== "/health" && !url.pathname.startsWith("/v1/")) return new Response("Not found", { status: 404 });
    if (origin && origin !== url.origin) return new Response("Forbidden", { status: 403 });
    const headers = new Headers(request.headers);
    headers.delete("Origin");
    try {
      return await fetch(env.ENGINE + url.pathname + url.search, { method: request.method, headers, body: request.body, redirect: "manual" });
    } catch {
      return Response.json({ error: { message: "Máy tạo giọng đang khởi động, hãy thử lại sau vài giây." } }, { status: 503 });
    }
  },
};
