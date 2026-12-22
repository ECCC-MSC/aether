"""HTML gallery index + manifest helpers."""

from __future__ import annotations

import json
import re
from html import escape
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

def slugify(key: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._+-]+", "__", key.strip())
    return s.strip("_")[:180] or "panel"


def _load_manifest_latest(manifest: Path) -> Dict[str, dict]:
    latest: Dict[str, dict] = {}
    if not manifest.is_file():
        return latest
    with manifest.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = rec.get("key")
            if key:
                latest[str(key)] = rec
    return latest


def _append_manifest(manifest: Path, rec: Mapping[str, Any]) -> None:
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(rec), default=str) + "\n")


def write_gallery_html(
    html_path: Path,
    *,
    keys: Sequence[str],
    latest: Mapping[str, dict],
    ncols: int = 2,
    title: str = "aether regrid gallery",
) -> Path:
    """Write a filterable HTML gallery; missing panels show as lacune cards."""
    counts = {"ok": 0, "lacune": 0, "pending": 0, "total": len(keys)}
    cards: List[str] = []
    for key in keys:
        slug = slugify(key)
        rec = latest.get(key, {})
        status = str(rec.get("status") or "pending")
        png_rel = rec.get("png") or f"panels/{slug}.png"
        png_path = html_path.parent / png_rel
        has_png = Path(png_path).is_file()
        if has_png and status in {"pending", ""}:
            status = "ok"
        if status == "ok" and has_png:
            counts["ok"] += 1
            cls = "ok"
        elif status == "pending" and not has_png:
            counts["pending"] += 1
            cls = "pending"
        else:
            if status == "ok" and not has_png:
                status = "missing_png"
            counts["lacune"] += 1
            cls = "lacune"

        label = escape(key)
        st = escape(status)
        method = escape(str(rec.get("method") or ""))
        var = escape(str(rec.get("var") or ""))
        err = escape(str(rec.get("error") or ""))
        timing = escape(str(rec.get("timing") or ""))
        rel = escape(str(png_rel))
        if has_png:
            img = (
                f'<a href="{rel}" target="_blank" rel="noopener">'
                f'<img src="{rel}" alt="{label}" loading="lazy"/></a>'
            )
        else:
            img = f'<div class="placeholder">{st}</div>'
        meta_bits = []
        if method:
            meta_bits.append(f'<div class="var">method {method}</div>')
        if var:
            meta_bits.append(f'<div class="var">var {var}</div>')
        if timing:
            meta_bits.append(f'<div class="var">{timing}</div>')
        if err:
            meta_bits.append(f'<div class="err">{err}</div>')
        cards.append(
            f'<article class="card {cls}" data-status="{st}" data-key="{label}">'
            f"{img}"
            f'<div class="meta"><span class="badge">{st}</span>'
            f'<code title="{label}">{label}</code>'
            f"{''.join(meta_bits)}"
            f"</div></article>"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{escape(title)}</title>
<style>
:root {{
  --bg: #0f1419; --card: #1a222c; --text: #e7ecf1; --muted: #9aa7b5;
  --ok: #3d9a6a; --lacune: #c45c26; --pending: #6b7c8f; --line: #2a3542;
  --cols: {int(ncols)};
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font: 14px/1.4 ui-sans-serif, system-ui, sans-serif;
  background: var(--bg); color: var(--text); }}
header {{ position: sticky; top: 0; z-index: 5; backdrop-filter: blur(8px);
  background: rgba(15,20,25,.92); border-bottom: 1px solid var(--line);
  padding: 12px 16px; display: flex; flex-wrap: wrap; gap: 10px 16px; align-items: center; }}
h1 {{ font-size: 16px; margin: 0; font-weight: 650; }}
.stats span {{ margin-right: 12px; color: var(--muted); }}
.stats b {{ color: var(--text); }}
.filters button {{ background: var(--card); color: var(--text); border: 1px solid var(--line);
  border-radius: 6px; padding: 4px 10px; cursor: pointer; }}
.filters button.active {{ border-color: #7eb6ff; }}
.grid {{ display: grid; grid-template-columns: repeat(var(--cols), minmax(0, 1fr));
  gap: 12px; padding: 12px 16px 40px; }}
.card {{ background: var(--card); border: 1px solid var(--line); border-radius: 8px;
  overflow: hidden; display: flex; flex-direction: column; }}
.card img {{ width: 100%; height: auto; display: block; background: #000; }}
.placeholder {{ aspect-ratio: 16/6; display: grid; place-items: center;
  color: var(--muted); background: #121820; font-size: 12px; padding: 8px; text-align: center; }}
.meta {{ padding: 8px 10px 10px; display: grid; gap: 4px; }}
.meta code {{ font-size: 11px; color: var(--muted); word-break: break-all; }}
.badge {{ display: inline-block; font-size: 10px; font-weight: 700; letter-spacing: .04em;
  text-transform: uppercase; padding: 2px 6px; border-radius: 4px; width: fit-content; }}
.card.ok .badge {{ background: color-mix(in srgb, var(--ok) 35%, transparent); color: #b6f0d0; }}
.card.lacune .badge {{ background: color-mix(in srgb, var(--lacune) 35%, transparent); color: #ffd0b5; }}
.card.pending .badge {{ background: color-mix(in srgb, var(--pending) 35%, transparent); color: #c9d4e0; }}
.var {{ font-size: 12px; }}
.err {{ font-size: 11px; color: #ffb4a2; }}
@media (max-width: 1100px) {{ .grid {{ grid-template-columns: repeat(1, minmax(0,1fr)); }} }}
</style>
</head>
<body>
<header>
  <h1>{escape(title)}</h1>
  <div class="stats">
    <span>total <b>{counts["total"]}</b></span>
    <span>ok <b>{counts["ok"]}</b></span>
    <span>lacunes <b>{counts["lacune"]}</b></span>
    <span>pending <b>{counts["pending"]}</b></span>
  </div>
  <div class="filters">
    <button type="button" data-filter="all" class="active">all</button>
    <button type="button" data-filter="ok">ok</button>
    <button type="button" data-filter="lacune">lacunes</button>
    <button type="button" data-filter="pending">pending</button>
  </div>
</header>
<main class="grid">
{"".join(cards)}
</main>
<script>
const buttons = document.querySelectorAll('.filters button');
const cards = [...document.querySelectorAll('.card')];
buttons.forEach(btn => btn.addEventListener('click', () => {{
  buttons.forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  const f = btn.dataset.filter;
  cards.forEach(c => {{
    c.style.display = (f === 'all' || c.classList.contains(f)) ? '' : 'none';
  }});
}}));
</script>
</body>
</html>
"""
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html, encoding="utf-8")
    return html_path

