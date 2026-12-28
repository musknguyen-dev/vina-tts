"""Print the licences of every crate that is built into the vina-tts program."""
import json, pathlib, subprocess, sys

sys.stdout.reconfigure(encoding="utf-8", newline="\n")
meta = json.loads(subprocess.check_output(["cargo", "metadata", "--format-version", "1", "--locked"]))
nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
packages = {p["id"]: p for p in meta["packages"]}
own = set(meta["workspace_members"])

# Follow normal dependencies only: tools used while building are not shipped.
seen, todo = set(), list(own)
while todo:
    i = todo.pop()
    if i not in seen:
        seen.add(i)
        todo += [d["pkg"] for d in nodes[i]["deps"] if any(k["kind"] is None for k in d["dep_kinds"])]

print("The vina-tts program contains the following crates. Their source code is at\nhttps://crates.io/crates/NAME/VERSION. Crates under MPL-2.0 are used unmodified;\nthe text of that licence is at https://mozilla.org/MPL/2.0/.\n")
missing = []
for p in sorted((packages[i] for i in seen - own), key=lambda p: (p["name"], p["version"])):
    print("=" * 78, f"{p['name']} {p['version']}  ({p['license']})", p["repository"] or "", sep="\n")
    folder = pathlib.Path(p["manifest_path"]).parent
    texts = [f for f in sorted(folder.iterdir()) if f.is_file() and f.name.upper().startswith(("LICEN", "COPYING", "NOTICE", "UNLICENSE"))]
    for f in texts:
        print(f"\n--- {f.name}\n\n{f.read_text(encoding='utf-8', errors='replace').strip()}")
    if not texts:
        missing.append(f"{p['name']} {p['version']}")
    print()
print("no licence file inside:", ", ".join(missing) or "none", file=sys.stderr)
