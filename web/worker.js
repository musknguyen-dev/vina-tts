// The page itself is served by Cloudflare; what needs the speech engine is
// passed on to the machine that runs it.
//
// Whoever knows the password has everything: the engine checks it. If
// TURNSTILE_SITEKEY is set, everybody else gets a trial: a check that they are
// not a robot, short texts, the built-in voices, and a limit for every day.
import { DurableObject } from "cloudflare:workers";

const MOST = 500; // characters in one go
const TIMES = 20; // goes for one visitor in a day
const BURST = 5; // goes for one visitor in a minute
const HOUR = 3600e3;

const json = (value, status = 200, headers = {}) =>
  Response.json(value, { status, headers: { "Cache-Control": "no-store", ...headers } });
const refuse = (status, code, message) => json({ error: { code, message } }, status);

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url), path = url.pathname, origin = request.headers.get("Origin");
    // The page has one address; its older ones lead there.
    if (env.HOME && url.host !== new URL(env.HOME).host) return Response.redirect(env.HOME + path + url.search, 308);
    if (origin && origin !== url.origin) return refuse(403, "origin", "Requests from other web sites are not allowed.");
    const trial = !!env.TURNSTILE_SITEKEY;
    if (path === "/trial") {
      if (!trial) return json({ trial: false });
      return request.method === "POST" ? enter(request, env) : json({ trial: true, sitekey: env.TURNSTILE_SITEKEY, most: MOST });
    }
    if (path !== "/health" && !path.startsWith("/v1/")) return env.ASSETS.fetch(request);
    if (trial && !request.headers.get("Authorization")) return visit(request, env, ctx, url);
    const headers = new Headers(request.headers);
    headers.delete("Origin");
    return engine(env, path + url.search, { method: request.method, headers, body: request.body });
  },
};

async function engine(env, path, options) {
  try {
    return await fetch(env.ENGINE + path, { ...options, redirect: "manual" });
  } catch {
    return refuse(503, "down", "Máy tạo giọng đang khởi động, hãy thử lại sau vài giây.");
  }
}

// What visitors without the password may do. Nothing of theirs is kept.
async function visit(request, env, ctx, url) {
  const path = url.pathname, what = request.method + " " + path;
  if (what === "GET /v1/words") return json({ words: {} });
  if (what === "GET /v1/languages") return json({ packs: [], can_add: false, speech: await spoken(env, ctx), voices: (await copied(env, ctx)) || undefined });
  if (what === "GET /v1/voices") return json({ voices: await voices(env, ctx, url.searchParams.get("language")) });
  if (what !== "POST /v1/audio/speech" && what !== "POST /v1/audio/subtitled")
    return refuse(401, "password", "This needs the password.");
  if (!(await known(request, env))) return refuse(401, "robot", "Please confirm that you are not a robot.");

  if (+request.headers.get("Content-Length") > 20_000) return refuse(413, "long", `At most ${MOST} characters.`);
  let asked;
  try {
    asked = JSON.parse(await request.text());
  } catch {
    return refuse(400, "bad", "Bad JSON.");
  }
  const input = typeof asked?.input === "string" ? asked.input.trim() : "";
  if (!input) return refuse(400, "bad", "\"input\" is empty.");
  if ([...input].length > MOST) return refuse(413, "long", `At most ${MOST} characters.`);
  const language = String(asked.language || "vi"), foreign = language !== "vi";
  if (foreign && !(await spoken(env, ctx))?.languages.includes(language)) return refuse(400, "language", "No such language.");
  // Also those that a script names, as in "@Name: text", so that voices which
  // somebody added with the password stay theirs.
  const plain = x => x.normalize("NFD").replace(/\p{M}/gu, "").replace(/đ/gi, "d").toLowerCase().replace(/[^a-z0-9]+/g, "");
  const allowed = new Set((await voices(env, ctx, language)).flatMap(v => [plain(v.id), plain(v.name)]));
  const named = foreign ? [] : [...input.matchAll(/^[\s\u0085]*@([^:\n]*):/gm)].map(m => m[1]);
  if (![String(asked.voice), ...named].every(n => allowed.has(plain(n)))) return refuse(400, "voice", "No such voice.");

  const quota = env.QUOTA.get(env.QUOTA.idFromName("all")), who = await visitor(request, env), cost = weigh(input);
  const no = await quota.take(who, cost, +env.CHARACTERS_PER_DAY || 300_000);
  if (no) return refuse(429, no, "Too many requests.");
  // Written anew: only what is listed here reaches the engine.
  const body = JSON.stringify({
    input, voice: asked.voice, language, podcast: !foreign && asked.podcast === true,
    speed: Math.min(1.6, Math.max(0.7, +asked.speed || 1)), seed: Math.abs(Math.trunc(+asked.seed || 0)),
    response_format: path.endsWith("speech") ? "pcm" : "wav", sample_rate: 48000, stream: true,
  });
  const answer = await engine(env, path, { method: "POST", headers: { "Content-Type": "application/json", Authorization: "Bearer " + env.ENGINE_KEY }, body });
  if (!answer.ok) ctx.waitUntil(quota.back(who, cost));
  // The key is ours: if it is wrong, asking the visitor for one does not help.
  return answer.status === 401 ? refuse(503, "down", "The trial is not set up.") : answer;
}

// Signs and numbers are spoken much longer than they are written, pauses too,
// and so are the characters of Japanese and Korean.
function weigh(input) {
  let cost = 0;
  for (const c of input) cost += /[\p{L}\p{M}\s.,!?:;"'()\[\]@-]/u.test(c) ? (/[\p{sc=Han}\p{sc=Hiragana}\p{sc=Katakana}\p{sc=Hangul}]/u.test(c) ? 3 : 1) : 8;
  for (const [, n] of input.matchAll(/\[[^\]\d]*([\d.,]+)[^\]]*\]/g)) cost += 20 * Math.min(10, parseFloat(n.replace(",", ".")) || 0);
  return Math.ceil(cost);
}

// The built-in voices, asked for once an hour so that the engine may sleep.
const voices = async (env, ctx, language) => {
  const foreign = language && language !== "vi";
  // Two lists are enough: languages that all voices speak, and the others.
  const like = (await copied(env, ctx))?.languages.includes(language) ? "en" : "fr";
  return (await ask(env, ctx, foreign ? "/v1/voices?language=" + like : "/v1/voices", a => a.voices.filter(v => !v.custom))) || [];
};
// The languages that the Vietnamese voices speak.
const copied = (env, ctx) => ask(env, ctx, "/v1/languages", a => (a.voices?.ready ? a.voices : null), "#voices");
// The languages besides Vietnamese, if the engine has the model for them.
const spoken = (env, ctx) => ask(env, ctx, "/v1/languages", a => (a.speech?.ready ? a.speech : null));
async function ask(env, ctx, path, pick, part = "") {
  const cache = caches.default, key = env.ENGINE + "/trial/0.4.0" + path + part.replace("#", "/"), kept = await cache.match(key);
  if (kept) return kept.json();
  const answer = await engine(env, path, { headers: { Authorization: "Bearer " + env.ENGINE_KEY } });
  if (!answer.ok) return null;
  const value = pick(await answer.json());
  if (value) ctx.waitUntil(cache.put(key, Response.json(value, { headers: { "Cache-Control": "max-age=3600" } })));
  return value;
}

// One household has one IPv4 address or one /64 of IPv6.
function address(request) {
  const ip = request.headers.get("CF-Connecting-IP") || "local";
  if (!ip.includes(":")) return ip;
  const [head, tail] = ip.split("::"), a = head.split(":");
  if (tail !== undefined) while (a.length < 4) a.push("0");
  return a.slice(0, 4).map(x => x.replace(/^0+(?=.)/, "")).join(":");
}
const base64 = b => btoa(String.fromCharCode(...new Uint8Array(b))).replaceAll("+", "-").replaceAll("/", "_").replaceAll("=", "");
async function sign(env, text) {
  const key = await crypto.subtle.importKey("raw", new TextEncoder().encode("vina-trial " + env.TURNSTILE_SECRET), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  return base64(await crypto.subtle.sign("HMAC", key, new TextEncoder().encode(text)));
}
// Addresses are not stored, only this, and it is different every day.
const visitor = (request, env) => sign(env, `who ${new Date().toISOString().slice(0, 10)} ${address(request)}`);

// Turns a Turnstile token into a pass for one hour.
async function enter(request, env) {
  if (+request.headers.get("Content-Length") > 5000) return refuse(413, "bad", "Too long.");
  let token;
  try {
    token = (await request.json()).token;
  } catch {}
  if (typeof token !== "string" || !token || token.length > 2048) return refuse(403, "robot", "Forbidden.");
  let said;
  try {
    const r = await fetch("https://challenges.cloudflare.com/turnstile/v0/siteverify", {
      method: "POST",
      signal: AbortSignal.timeout(10_000),
      body: new URLSearchParams({ secret: env.TURNSTILE_SECRET, response: token, remoteip: request.headers.get("CF-Connecting-IP") || "" }),
    });
    if (!r.ok) throw 0;
    said = await r.json();
  } catch {
    return refuse(403, "robot", "Forbidden.");
  }
  const hosts = (env.TURNSTILE_HOSTNAMES || "").split(",").map(h => h.trim()).filter(Boolean);
  if (!said.success || (said.action ?? "") !== (env.TURNSTILE_ACTION ?? "speak") || !hosts.includes(said.hostname))
    return refuse(403, "robot", "Forbidden.");
  const until = Date.now() + HOUR, pass = until + "." + (await sign(env, `pass ${until} ${address(request)}`));
  return json({ until }, 200, { "Set-Cookie": `trial=${pass}; Max-Age=3600; Path=/; HttpOnly; Secure; SameSite=Strict` });
}
async function known(request, env) {
  const [until, mark] = (/(?:^|;\s*)trial=([^;]+)/.exec(request.headers.get("Cookie") || "")?.[1] || "").split(".");
  return +until > Date.now() && mark === (await sign(env, `pass ${until} ${address(request)}`));
}

// Counts for the whole site, in one place, and forgets them the next day.
export class Quota extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    ctx.storage.sql.exec("CREATE TABLE IF NOT EXISTS used (day TEXT, who TEXT, times INT, cost INT, minute INT, burst INT, PRIMARY KEY (day, who)) WITHOUT ROWID");
  }
  take(who, cost, most) {
    const sql = this.ctx.storage.sql, day = new Date().toISOString().slice(0, 10), minute = Math.floor(Date.now() / 60e3);
    const read = w => sql.exec("SELECT * FROM used WHERE day = ? AND who = ?", day, w).toArray()[0] || { times: 0, cost: 0, minute, burst: 0 };
    const mine = read(who), all = read("");
    const burst = mine.minute === minute ? mine.burst : 0;
    if (mine.times >= TIMES) return "today";
    if (burst >= BURST) return "minute";
    if (all.cost + cost > most) return "full";
    if (!all.times) sql.exec("DELETE FROM used WHERE day < ?", day);
    const add = (w, burst) => sql.exec(
      "INSERT INTO used VALUES (?, ?, 1, ?, ?, ?) ON CONFLICT DO UPDATE SET times = times + 1, cost = cost + excluded.cost, minute = excluded.minute, burst = excluded.burst",
      day, w, cost, minute, burst);
    add(who, burst + 1);
    add("", 0);
    return null;
  }
  // The engine did not do it.
  back(who, cost) {
    const day = new Date().toISOString().slice(0, 10);
    this.ctx.storage.sql.exec("UPDATE used SET times = times - 1, cost = cost - ? WHERE day = ? AND who IN (?, '')", cost, day, who);
  }
}
