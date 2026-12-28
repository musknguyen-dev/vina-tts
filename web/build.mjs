// The page is the one the server itself shows, plus what the trial needs.
import { readFileSync, writeFileSync, mkdirSync, copyFileSync } from "node:fs";
const here = new URL(".", import.meta.url), at = p => new URL(p, here);
const style = `<style>
html.wait #mirror,html.wait aside details{visibility:hidden}
a.main{background:var(--red);border-color:var(--red);color:var(--red-ink);font-weight:600}
a.button{white-space:nowrap}
.trial{grid-column:1/-1;display:flex;align-items:center;justify-content:space-between;gap:14px}
.trial p{margin:0;font-size:15px}
.like{margin-top:16px;display:flex;align-items:center;justify-content:space-between;gap:14px}
.like p{margin-top:2px}
.bar+.note{margin-top:10px}
#count{font-size:13px;color:var(--soft);text-align:right;min-width:58px}
#count.over{color:var(--red);font-weight:600}
#robot:not(:empty){margin-top:10px}
@media (max-width:560px){.trial,.like{flex-direction:column;align-items:flex-start}.pickrow{flex-wrap:wrap}}
</style>
<script>document.documentElement.classList.add("wait")</script>
</head>`;
let page = readFileSync(at("../crates/vina-tts/src/page.html"), "utf8");
for (const [from, to] of [["</head>", style], ["</body>", '<script src="/trial.js"></script>\n</body>']]) {
  if (page.split(from).length !== 2) throw Error("the page has changed: " + from);
  page = page.replace(from, () => to);
}
mkdirSync(at("public"), { recursive: true });
writeFileSync(at("public/index.html"), page);
copyFileSync(at("trial.js"), at("public/trial.js"));
