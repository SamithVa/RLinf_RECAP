# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Live browser view and takeover buttons for the Cosmos takeover collector.

The collector publishes each environment's latest camera frames, its value
history and who is in control. The page polls that state and posts clicks:
``cosmos`` hands the environment to Cosmos-Policy, ``student`` returns it,
``back`` rewinds one chunk, ``restart`` rewinds to the first frame, ``save``
accepts a finished episode, and ``pause``/``resume`` hold every environment
between steps. Control clicks apply at the next chunk boundary (at most 16
steps later); rewinds interrupt the running chunk at the next step.
"""

from __future__ import annotations

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cosmos Takeover Live</title><style>
:root{--bg:#f7f6f2;--card:#fff;--ink:#2b2b28;--muted:#8a8980;--student:#2a78d6;
--cosmos:#eb6834;--ok:#2f9e5b;--line:#e3e1da}
@media (prefers-color-scheme:dark){:root{--bg:#1c1c1a;--card:#262624;--ink:#ecebe6;
--muted:#9a9990;--line:#3a3a36}}
body{margin:0;background:var(--bg);color:var(--ink);font:14px system-ui,sans-serif}
header{display:flex;gap:12px;align-items:center;padding:12px 16px;flex-wrap:wrap}
h1{font-size:17px;margin:0 8px 0 0}
#grid{display:grid;gap:12px;padding:0 16px 16px;max-width:1100px;margin:0 auto}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;
padding:10px;border-top:5px solid var(--student)}
.card.cosmos{border-top-color:var(--cosmos)}.card.done .views{opacity:.75}
.views{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.views figure{margin:0}.views figcaption{font-size:12px;color:var(--muted);margin-bottom:4px}
.card img{width:100%;aspect-ratio:1;border-radius:6px;display:block;background:#000}
@media (max-width:600px){.views{grid-template-columns:1fr}}
.meta{display:flex;justify-content:space-between;margin:6px 0;font-size:13px}
.who{font-weight:600}.who.cosmos{color:var(--cosmos)}.who.student{color:var(--student)}
canvas{width:100%;height:110px;display:block}.meta{font-size:15px}
button{padding:9px 14px}
button{font:inherit;padding:6px 10px;border-radius:6px;border:1px solid var(--line);
background:var(--card);color:var(--ink);cursor:pointer}
button.c{background:var(--cosmos);color:#fff;border-color:var(--cosmos)}
button.v{background:var(--ok);color:#fff;border-color:var(--ok)}
button:disabled{opacity:.4;cursor:default}.row{display:flex;gap:6px;margin-top:6px}
.muted{color:var(--muted)}
</style></head><body>
<header><h1>Cosmos takeover — live</h1>
<button id="pause">Pause</button><span id="status" class="muted"></span></header>
<div id="grid"></div>
<script>
const grid=document.getElementById('grid'),cards={};
function post(q){return fetch('/cmd?'+q,{method:'POST'})}
document.getElementById('pause').onclick=()=>post('all=1&action='+
 (document.getElementById('pause').dataset.paused==='1'?'resume':'pause'));
function card(i){
 const d=document.createElement('div');d.className='card';d.innerHTML=
 `<div class="views"><figure><figcaption>Main camera</figcaption><img class="main"></figure>
 <figure><figcaption>Wrist camera</figcaption><img class="wrist"></figure></div><div class="meta"><span class="title"></span><span class="who"></span></div>
 <canvas width="1100" height="180"></canvas>
 <div class="row"><button class="c">Cosmos take over</button>
 <button class="s">Back to student</button></div>
 <div class="row"><button class="b">⟲ Back 16 steps</button><button class="r">Restart episode</button>
 <button class="v">Save &amp; next</button></div><div class="pend muted"></div>`;
 d.querySelector('.c').onclick=()=>post('env='+i+'&action=cosmos');
 d.querySelector('.s').onclick=()=>post('env='+i+'&action=student');
 d.querySelector('.b').onclick=()=>post('env='+i+'&action=back');
 d.querySelector('.r').onclick=()=>post('env='+i+'&action=restart');
 d.querySelector('.v').onclick=()=>post('env='+i+'&action=save');
 grid.appendChild(d);return d}
function plot(cv,v,c){const g=cv.getContext('2d'),W=cv.width,H=cv.height,n=Math.max(v.length,32);
 g.clearRect(0,0,W,H);const css=getComputedStyle(document.documentElement);
 for(let k=0;k<v.length;k++)if(c[k]){g.fillStyle=css.getPropertyValue('--cosmos')+'40';
 g.fillRect(k*W/n,0,W/n+1,H)}
 g.strokeStyle=css.getPropertyValue('--student');g.lineWidth=3;g.beginPath();
 v.forEach((y,k)=>{const X=(k+.5)*W/n,Y=H-4-y*(H-8);k?g.lineTo(X,Y):g.moveTo(X,Y)});g.stroke()}
async function tick(){try{const s=await (await fetch('/state')).json();
 const pb=document.getElementById('pause');pb.dataset.paused=s.paused?'1':'0';
 pb.textContent=s.paused?'Resume':'Pause';
 document.getElementById('status').textContent=
 `episodes done ${s.done}/${s.total} · success ${s.successes}`+(s.paused?' · PAUSED':'');
 s.envs.forEach((e,i)=>{const d=cards[i]||(cards[i]=card(i));
  d.className='card'+(e.cosmos?' cosmos':'')+(e.active?'':' done');
  d.querySelector('img.main').src='/frame/'+i+'/main.jpg?t='+e.step;
  d.querySelector('img.wrist').src='/frame/'+i+'/wrist.jpg?t='+e.step;
  d.querySelector('.title').textContent=
  `task ${e.task} · trial ${e.trial} · step ${e.step}/${s.max_steps}`+(e.active?'':(e.success?' · SUCCESS':' · FAILED'))+
  (e.rewinds?` · ${e.rewinds} rewinds`:'');
  const w=d.querySelector('.who');w.className='who '+(e.cosmos?'cosmos':'student');
  w.textContent=(e.cosmos?'Cosmos':'Student')+` · V=${e.value.toFixed(2)}`;
  d.querySelector('.c').disabled=!e.active||e.cosmos;d.querySelector('.s').disabled=!e.active||!e.cosmos;
  const fin=e.task>=0&&!e.active;
  d.querySelector('.b').disabled=e.task<0;d.querySelector('.r').disabled=e.task<0;
  d.querySelector('.v').disabled=!fin||e.confirmed;
  d.querySelector('.pend').textContent=e.pending&&e.pending.length?`pending: ${e.pending.join(', ')}`:
   (fin&&!e.confirmed?'Episode ended: Save & next, or Back/Restart to try again':'');
  plot(d.querySelector('canvas'),e.values,e.controllers)})}catch(err){}
 setTimeout(tick,250)}
tick();
</script></body></html>"""


class LiveView:
    """Thread-safe state shared between the collector loop and HTTP handlers."""

    def __init__(self, num_envs: int, total: int, max_steps: int = 0) -> None:
        self.lock = threading.Lock()
        self.num_envs = num_envs
        self.total = total
        self.max_steps = max_steps
        self.done = 0
        self.successes = 0
        self.paused = False
        self.frames: list[np.ndarray | None] = [None] * num_envs
        self.envs = [self._blank() for _ in range(num_envs)]
        self.pending: dict[int, list[str]] = {}
        self.confirmed: set[int] = set()

    @staticmethod
    def _blank() -> dict:
        return {
            "task": -1,
            "trial": -1,
            "step": 0,
            "active": False,
            "success": False,
            "cosmos": False,
            "value": 0.0,
            "values": [],
            "controllers": [],
            "rewinds": 0,
        }

    def start_episode(self, i: int, task: int, trial: int) -> None:
        with self.lock:
            self.envs[i] = {
                **self._blank(),
                "task": task,
                "trial": trial,
                "active": True,
            }
            self.pending.pop(i, None)
            self.confirmed.discard(i)

    def chunk(self, i: int, value: float, cosmos: bool) -> None:
        with self.lock:
            env = self.envs[i]
            env["value"], env["cosmos"] = value, cosmos
            env["values"].append(value)
            env["controllers"].append(cosmos)

    def step(self, i: int, frame: np.ndarray, step: int) -> None:
        """Store the latest ``[main | wrist]`` frame pair of one environment."""
        with self.lock:
            self.frames[i] = frame
            self.envs[i]["step"] = step

    def finish(self, i: int, success: bool) -> None:
        with self.lock:
            self.envs[i]["active"] = False
            self.envs[i]["success"] = success
            self.done += 1
            self.successes += int(success)

    def rewind(self, i: int, num_queries: int) -> None:
        """Reopen env ``i`` after a rewind and trim its value history."""

        with self.lock:
            env = self.envs[i]
            if not env["active"]:
                self.done -= 1
                self.successes -= int(env["success"])
            env["active"], env["success"] = True, False
            env["rewinds"] += 1
            del env["values"][num_queries:]
            del env["controllers"][num_queries:]
            self.confirmed.discard(i)

    def confirm(self, i: int) -> None:
        with self.lock:
            if not self.envs[i]["active"]:
                self.confirmed.add(i)

    def all_confirmed(self, ids) -> bool:
        with self.lock:
            return all(int(i) in self.confirmed for i in ids)

    def has_rewind(self) -> bool:
        with self.lock:
            return any(
                command in ("back", "restart")
                for commands in self.pending.values()
                for command in commands
            )

    def take_commands(self) -> dict[int, list[str]]:
        with self.lock:
            commands, self.pending = self.pending, {}
        return commands

    def snapshot(self) -> dict:
        with self.lock:
            envs = [
                {
                    **env,
                    "pending": self.pending.get(i, []),
                    "confirmed": i in self.confirmed,
                }
                for i, env in enumerate(self.envs)
            ]
            return {
                "envs": envs,
                "paused": self.paused,
                "done": self.done,
                "total": self.total,
                "successes": self.successes,
                "max_steps": self.max_steps,
            }

    def jpeg(self, i: int, view: str) -> bytes | None:
        from PIL import Image

        with self.lock:
            frame = self.frames[i] if 0 <= i < self.num_envs else None
        if frame is None or view not in ("main", "wrist"):
            return None
        half = frame.shape[1] // 2
        frame = frame[:, :half] if view == "main" else frame[:, half:]
        buffer = io.BytesIO()
        Image.fromarray(frame).save(buffer, format="JPEG", quality=85)
        return buffer.getvalue()

    def command(self, query: dict[str, list[str]]) -> bool:
        action = query.get("action", [""])[0]
        with self.lock:
            if action in ("pause", "resume"):
                self.paused = action == "pause"
                return True
            if action not in ("cosmos", "student", "back", "restart", "save"):
                return False
            try:
                i = int(query.get("env", ["-1"])[0])
            except ValueError:
                return False
            if not 0 <= i < self.num_envs or self.envs[i]["task"] < 0:
                return False
            active = self.envs[i]["active"]
            if action in ("cosmos", "student") and not active:
                return False
            if action == "save" and active:
                return False
            self.pending.setdefault(i, []).append(action)
            return True

    def serve(self, host: str, port: int) -> ThreadingHTTPServer:
        view = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # silence per-request logs
                pass

            def _send(self, code: int, body: bytes, kind: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                path = urlparse(self.path).path
                if path == "/":
                    self._send(200, PAGE.encode(), "text/html; charset=utf-8")
                elif path == "/state":
                    body = json.dumps(view.snapshot()).encode()
                    self._send(200, body, "application/json")
                elif path.startswith("/frame/") and path.endswith(".jpg"):
                    parts = path[len("/frame/") : -len(".jpg")].split("/")
                    try:
                        index, name = int(parts[0]), parts[1]
                    except (ValueError, IndexError):
                        index, name = -1, ""
                    image = view.jpeg(index, name)
                    if image is None:
                        self._send(404, b"", "text/plain")
                    else:
                        self._send(200, image, "image/jpeg")
                else:
                    self._send(404, b"", "text/plain")

            def do_POST(self) -> None:
                parsed = urlparse(self.path)
                if parsed.path != "/cmd":
                    self._send(404, b"", "text/plain")
                    return
                ok = view.command(parse_qs(parsed.query))
                self._send(200 if ok else 400, b"", "text/plain")

        server = ThreadingHTTPServer((host, port), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server
