"""The layouts of layout.py for other column widths and paragraphs, and boxes of the changed words.

python scripts/layout_more.py       # writes data/layout_more.json
"""

from __future__ import annotations

from layout import as_script, run_page
from lookback.corpus import load_json, save_json

# name -> column width in px, paragraphs: orig, one (whole document) or two (sentences each)
LAYOUTS = {
    "w360": (360, "orig"), "w620": (620, "orig"), "w900": (900, "orig"), "one": (620, "one"), "two": (620, "two"),
}  # fmt: skip
PAGE = """<!doctype html><meta charset=utf-8>
<style>body{margin:0;font:16px/24px Arial}#d{padding:20px}p{margin:0 0 16px}</style>
<div id=d></div><script>
const D=/*DATA*/,LAYOUTS=/*LAYOUTS*/,out={},el=document.getElementById('d');
const box=r=>[r.x,r.y+r.height/2-12,r.width,24].map(v=>+v.toFixed(1));
for(const [name,[width,grouping]] of Object.entries(LAYOUTS)){
  el.style.width=width+'px';out[name]={};
  for(const d of D){
    const last=d.texts[10];
    out[name][d.id]=d.texts.map(tx=>{
      el.innerHTML='';const P={};
      tx.forEach((t,i)=>{
        if(t===null)return;
        const k=d.par[grouping][i];
        if(!P[k]){P[k]=document.createElement('p');el.append(P[k])}
        const s=document.createElement('span');s.textContent=t;s.dataset.i=i;P[k].append(s,' ')});
      return [...el.querySelectorAll('span')].map(s=>{
        const i=+s.dataset.i,row=[i,[...s.getClientRects()].map(box)],words=d.changed[i];
        if(words&&s.textContent===last[i]&&name==='w620'){
          const g=document.createRange();
          g.setStart(s.firstChild,words[0]);g.setEnd(s.firstChild,words[1]);
          row.push([...g.getClientRects()].map(box))}
        return row})})}}
document.body.innerHTML='';
const pre=document.createElement('pre');pre.id='o';pre.textContent=JSON.stringify(out);document.body.append(pre)
</script>"""


def changed_words(before: str | None, after: str | None) -> list[int] | None:
    """Character range from the first to the last word of `after` that differs from `before`."""
    if after is None or before == after:
        return None
    old, new = (before or "").split(" "), after.split(" ")
    shorter, start, end = min(len(old), len(new)), 0, 0
    while start < shorter and old[start] == new[start]:
        start += 1
    while end < shorter - start and old[-1 - end] == new[-1 - end]:
        end += 1
    words = new[start : len(new) - end]
    if not words:  # words were only removed: take the words around the gap
        start = max(0, start - 1)
        words = new[start : start + 2]
    first = len(" ".join(new[:start])) + (1 if start else 0)
    return [first, first + len(" ".join(words))]


def main() -> None:
    data = []
    for d in load_json("data/docs.json"):
        if d["split"] == "train":
            continue
        size = len(d["par"])
        groupings = {"orig": d["par"], "one": [0] * size, "two": [i // 2 for i in range(size)]}
        changed = [changed_words(a, b) for a, b in zip(d["texts"][0], d["texts"][-1], strict=True)]
        data.append({"id": d["id"], "texts": d["texts"], "par": groupings, "changed": changed})
    page = PAGE.replace("/*LAYOUTS*/", as_script(LAYOUTS)).replace("/*DATA*/", as_script(data))
    layouts = run_page(page)
    save_json("data/layout_more.json", layouts)
    main_page = {k: [[row[:2] for row in v] for v in versions] for k, versions in layouts["w620"].items()}
    print("w620 equals data/layout.json:", main_page == load_json("data/layout.json"))


if __name__ == "__main__":
    main()
