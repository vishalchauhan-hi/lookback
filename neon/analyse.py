"""The analysis of the experiment page from the command line (uses the page's own code in Chrome, nothing is uploaded).
python neon/analyse.py <log.json> <gaze csv> <events csv> <output folder> [chrome path]"""

import base64
import http.server
import json
import pathlib
import subprocess
import sys
import tempfile
import threading

H = pathlib.Path(__file__).parent
C = sys.argv[5] if len(sys.argv) > 5 else "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
JS = """<script>(async()=>{const F=await(await fetch('/files')).json(),o={};try{const b=x=>new Promise(r=>{const f=new FileReader;f.onload=()=>r(f.result.split(',')[1]);f.readAsDataURL(x)});
const L=readLog(F.log),D=readGaze(F.gaze,L,readAnchors(F.events));o.modes={};for(const m of['shift','none','scale']){const r=measure(L,D,m);o.modes[m]=summaryJson(r)}
const R=measure(L,D,'shift');o.text={'summary.json':JSON.stringify(summaryJson(R),null,1),'run.svg':figRun(R)};o.bin={'run.png':await b(await png(figRun(R)))};for(let n=1;n<=6;n++){o.text[`task${n}.svg`]=figTask(R,n);o.bin[`task${n}.png`]=await b(await png(figTask(R,n)))}
o.points=R.quality.points}catch(e){o.error=e.message}await fetch('/r',{method:'POST',body:JSON.stringify(o)})})()</script></body>"""
P = (
    (H / "LookBack_Neon_Experiment.html")
    .read_text()
    .replace("default-src 'none'", "default-src 'none'; connect-src 'self'")
    .replace("</body>", JS)
    .encode()
)
files = json.dumps(
    {k: pathlib.Path(f).read_text() for k, f in zip(("log", "gaze", "events"), sys.argv[1:4])}
).encode()
done = threading.Event()
out = {}


class S(http.server.BaseHTTPRequestHandler):
    def log_message(s, *a):
        pass

    def do_GET(s):
        s.send_response(200)
        s.send_header(
            "Content-Type", "application/json" if s.path == "/files" else "text/html; charset=utf-8"
        )
        s.end_headers()
        s.wfile.write(files if s.path == "/files" else P if s.path == "/" else b"")

    def do_POST(s):
        out.update(json.loads(s.rfile.read(int(s.headers["Content-Length"]))))
        s.send_response(200)
        s.end_headers()
        done.set()


v = http.server.ThreadingHTTPServer(("127.0.0.1", 0), S)
threading.Thread(target=v.serve_forever, daemon=True).start()
p = subprocess.Popen(
    [
        C,
        "--headless=new",
        "--no-first-run",
        f"--user-data-dir={tempfile.mkdtemp()}",
        f"http://127.0.0.1:{v.server_port}/",
    ],
    stdout=-3,
    stderr=-3,
)
done.wait(80)
p.terminate()
p.wait()
if not out:
    sys.exit("the page did not answer")
if "error" in out:
    sys.exit("refused: " + out["error"])
O = pathlib.Path(sys.argv[4])
O.mkdir(parents=True, exist_ok=True)
for n, t in out["text"].items():
    (O / n).write_text(t)
for n, b in out["bin"].items():
    (O / n).write_bytes(base64.b64decode(b))
(O / "all_corrections.json").write_text(json.dumps(out["modes"], indent=1))
(O / "dots.json").write_text(json.dumps(out["points"], indent=1))
q = json.loads(out["text"]["summary.json"])
print(json.dumps({k: q[k] for k in q if k != "tasks"}, indent=1))
for t in q["tasks"]:
    print(
        t["task"],
        t["status"],
        "coverage",
        t["coverage_original_pct"],
        t["coverage_revised_pct"],
        "edited",
        t["edited_dwell_before_ms"],
        t["edited_dwell_after_ms"],
        "revisit",
        t["revisit"],
        "correct",
        t["correct"],
    )
