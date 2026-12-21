"""A page for reading single coordinates by eye, from ``sectors.py coords``.

    python scripts/coords_page.py [stem]        # stem: gemma-4-12b (default), qwen3-8b, olmicro-2.7b-base

Writes ``data/pages/coords-<stem>/``: ``index.html`` (from ``coords_page.html``), ``items.json`` (a card per line) and
``census.json`` (per layer and sector quantiles, beside 384 random directions)."""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"gemma-4-12b": "Gemma 4 12B", "qwen3-8b": "Qwen3-8B", "olmicro-2.7b-base": "Olmicro-2.7B"}


def clean(x):
    """JSON without NaN (a layer with no layer four on has no persistence)."""
    if isinstance(x, float):
        return None if math.isnan(x) else x
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return x


def main(stem: str = "gemma-4-12b") -> None:
    res = clean(json.loads((ROOT / "data" / "summary" / f"sectors_coords_{stem}.json").read_text()))
    out = ROOT / "data" / "pages" / f"coords-{stem}"
    out.mkdir(parents=True, exist_ok=True)
    items = []
    for it in res["items"]:
        label = {"random direction": "random direction in the block"}.get(it["kind"], it["kind"])
        if it.get("which"):
            label += f", {it['which']}"
        poles = {name: {**{k: v for k, v in p.items() if k != "fires"}, "S": p["S"][:12], "R": p["R"][:12],
                        "fires": [{**f, "left": "".join(f["left"])[-64:]} for f in p["fires"]]}
                 for name, p in it["poles"].items()}
        items.append({**{k: v for k, v in it.items() if k not in ("poles", "kind")}, "label": label, "poles": poles})
    lines = ",\n".join(json.dumps(it, ensure_ascii=False, separators=(",", ":")) for it in items)
    (out / "items.json").write_text(f"[\n{lines}\n]\n")
    census = [{"layer": int(L), "sector": k, **v} for L, d in res["layers"].items() for k, v in d.items()]
    (out / "census.json").write_text(json.dumps(census, ensure_ascii=False, separators=(",", ":")))
    name = NAMES.get(stem, stem)
    page = (ROOT / "scripts" / "coords_page.html").read_text().replace("{{MODEL}}", name)
    (out / "index.html").write_text(page)
    print(out, sum(f.stat().st_size for f in out.iterdir()) // 1024, "KB")


if __name__ == "__main__":
    main(*sys.argv[1:])
