"""Line boxes of every sentence in every version of a document, measured in Chrome.

python scripts/layout.py            # writes data/layout.json (development and test documents)
"""

from __future__ import annotations

import html
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from lookback.corpus import load_json, save_json

CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
PAGE = """<!doctype html><meta charset=utf-8>
<style>body{margin:0;font:16px/24px Arial}#d{width:620px;padding:20px}p{margin:0 0 16px}</style>
<div id=d></div><script>
const D=/*DATA*/,out={},el=document.getElementById('d');
for(const d of D){out[d.id]=d.texts.map(tx=>{
  el.innerHTML='';const P={};
  tx.forEach((t,i)=>{
    if(t===null)return;
    const k=d.par[i];
    if(!P[k]){P[k]=document.createElement('p');el.append(P[k])}
    const s=document.createElement('span');s.textContent=t;s.dataset.i=i;P[k].append(s,' ')});
  return [...el.querySelectorAll('span')].map(s=>[+s.dataset.i,
    [...s.getClientRects()].map(r=>[r.x,r.y+r.height/2-12,r.width,24].map(v=>+v.toFixed(1)))])})}
document.body.innerHTML='';
const pre=document.createElement('pre');pre.id='o';pre.textContent=JSON.stringify(out);document.body.append(pre)
</script>"""


def run_page(page: str, chrome: str = CHROME, element: str = "o", wait_ms: int | None = None) -> object:
    """Open a page in Chrome without a window and return the JSON that it writes into an element."""
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "page.html"
        file.write_text(page)
        command = [chrome, "--headless=new", "--disable-gpu", f"--user-data-dir={folder}/profile"]
        command += [f"--virtual-time-budget={wait_ms}"] if wait_ms else []
        command += ["--dump-dom", file.as_uri()]
        dom = subprocess.run(command, capture_output=True, text=True, timeout=300).stdout
    found = re.search(rf'<pre id="{element}">(.*?)</pre>', dom, re.S)
    if not found:
        raise RuntimeError("the page stopped with an error")
    return json.loads(html.unescape(found[1]))


def as_script(value: object) -> str:
    return json.dumps(value).replace("</", "<\\/")


def measure(documents: list[dict]) -> dict[str, list]:
    """id -> per version, a list of (sentence, boxes); a box is x, y, width, height in px."""
    data = [{key: d[key] for key in ("id", "par", "texts")} for d in documents]
    return run_page(PAGE.replace("/*DATA*/", as_script(data)))


def main() -> None:
    documents = [d for d in load_json("data/docs.json") if d["split"] != "train"]
    layouts = measure(documents)
    save_json("data/layout.json", layouts)
    print(len(layouts), "documents measured")


if __name__ == "__main__":
    main()
