"""chat_server.py — tiny HTTP page to talk to a trained brain.

    python -m brain.view.chat_server data/gpt_v2_ft.pt [--port 8765]

Starts a local page at http://127.0.0.1:PORT. The prompt is wrapped as
"Q: <prompt>\\nA:" and the model continues into the answer — the assistant
format the fine-tune was trained on. One-turn: no conversation memory yet.
"""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from brain.model.gpt_model import GPT, GPTConfig, mean_top1_prob
from brain.view.chat_gpt import load_checkpoint

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MedaLM — try it</title>
<style>
  :root {
    --bg: #f1f4f9; --panel: #ffffff; --ink: #1c2333; --muted: #64748b;
    --accent: #4f46e5; --bubble-ai: #ffffff; --bubble-user: #4f46e5;
    --user-ink: #fff; --line: #e2e8f0;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #0d1220; --panel: #161d2e; --ink: #e7eaf3; --muted: #94a3b8;
      --accent: #818cf8; --bubble-ai: #1d2639; --bubble-user: #4f46e5;
      --line: #283250;
    }
  }
  * { box-sizing: border-box; }
  body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background: var(--bg); color: var(--ink); margin: 0; min-height: 100vh; display: flex; flex-direction: column; }
  .wrap { max-width: 52rem; width: 100%; margin: 0 auto; padding: 0 1rem; display: flex; flex-direction: column; flex: 1; }
  header { display: flex; align-items: baseline; gap: .7rem; padding: 1.2rem 0 .2rem; flex-wrap: wrap; }
  .logo { font-size: 1.4rem; font-weight: 700; letter-spacing: -.02em; }
  .logo span { color: var(--accent); }
  .tag { color: var(--muted); font-size: .85rem; }
  button.ghost { margin-left: auto; background: transparent; color: var(--muted); border: 1px solid var(--line); padding: .35rem .7rem; font-size: .8rem; border-radius: .6rem; cursor: pointer; }
  button.ghost:hover { color: var(--ink); border-color: var(--muted); }
  #log { flex: 1; overflow-y: auto; padding: .9rem 0 1rem; display: flex; flex-direction: column; gap: .75rem; }
  .msg { max-width: 86%; padding: .7rem .95rem; border-radius: 1rem; white-space: pre-wrap; overflow-wrap: break-word; line-height: 1.45; font-size: .95rem; }
  .msg.user { align-self: flex-end; background: var(--bubble-user); color: var(--user-ink); border-bottom-right-radius: .25rem; }
  .msg.ai { align-self: flex-start; background: var(--bubble-ai); border: 1px solid var(--line); border-bottom-left-radius: .25rem; box-shadow: 0 1px 2px rgba(0,0,0,.05); }
  .msg.ai.err { border-color: #f87171; color: #b91c1c; }
  .msg .mem { display: block; margin-top: .55rem; padding-top: .55rem; border-top: 1px dashed var(--line); color: var(--muted); font-size: .8rem; font-style: italic; }
  .typing { align-self: flex-start; color: var(--muted); font-size: .9rem; padding: .4rem .2rem; }
  .typing i { display: inline-block; font-style: normal; animation: blink 1.2s infinite; }
  .typing i:nth-child(2) { animation-delay: .2s; }
  .typing i:nth-child(3) { animation-delay: .4s; }
  @keyframes blink { 0%, 80%, 100% { opacity: .2; } 40% { opacity: 1; } }
  .composer { display: flex; gap: .5rem; align-items: flex-end; background: var(--panel); border: 1px solid var(--line); border-radius: 1rem; padding: .5rem .5rem .5rem 1rem; margin-bottom: .9rem; box-shadow: 0 4px 14px rgba(0,0,0,.07); }
  textarea { flex: 1; border: none; outline: none; resize: none; background: transparent; color: var(--ink); font: inherit; font-size: .95rem; line-height: 1.4; padding: .45rem 0; max-height: 8rem; }
  textarea::placeholder { color: var(--muted); }
  #send { border: none; border-radius: .7rem; background: var(--accent); color: #fff; font: inherit; font-weight: 600; padding: .55rem 1.15rem; cursor: pointer; flex-shrink: 0; transition: filter .15s; }
  #send:hover:not(:disabled) { filter: brightness(1.1); }
  #send:disabled { opacity: .5; cursor: default; }
  footer { display: flex; flex-wrap: wrap; gap: .4rem; justify-content: center; padding: .2rem 0 1.2rem; }
  .chip { background: var(--panel); border: 1px solid var(--line); color: var(--muted); font-size: .78rem; padding: .22rem .65rem; border-radius: 999px; }
  .chip b { color: var(--ink); font-weight: 600; }
  .empty { color: var(--muted); text-align: center; margin: auto 0; padding: 1rem 0 2rem; line-height: 1.7; }
  .empty .big { font-size: 1.6rem; margin-bottom: .4rem; }
</style></head><body>
<div class="wrap">
  <header>
    <div class="logo">Meda<span>LM</span></div>
    <div class="tag">local language brain &middot; trained on this computer</div>
    <button class="ghost" id="clear" onclick="clearLog()">clear</button>
  </header>
  <div id="log">
    <div class="empty"><div class="big">&#129504;</div>Ask it anything &mdash; it answers in its own words.<br>The brain runs entirely on this machine: no internet, no cloud,<br>checkpoints and memory are files in this project.</div>
  </div>
  <div class="composer">
    <textarea id="in" rows="1" placeholder="Ask MedaLM a question&hellip; (Enter sends, Shift+Enter for a new line)"></textarea>
    <button id="send" onclick="go()">Send</button>
  </div>
  <footer id="chips"></footer>
</div>
<script>
const log = document.getElementById('log'), inp = document.getElementById('in'), send = document.getElementById('send');
let busyFlag = false;

function chip(label, val) {
  const s = document.createElement('span');
  s.className = 'chip';
  const b = document.createElement('b');
  b.textContent = val;
  s.append(label + ' ', b);
  document.getElementById('chips').appendChild(s);
}
fetch('/card').then(r => r.json()).then(c => {
  const p = c.params >= 1e9 ? (c.params / 1e9).toFixed(2) + 'B' : (c.params / 1e6).toFixed(1) + 'M';
  chip(p + ' params', '');
  chip('window', c.block_size + ' tokens');
  chip('vocab', c.vocab_size);
  chip('val loss', c.val_loss.toFixed(2));
  if (c.memory > 0) chip('memory', c.memory.toLocaleString() + ' facts');
}).catch(() => {});

function bubble(text, who) {
  const m = document.createElement('div');
  m.className = 'msg ' + who;
  const main = [], mems = [];
  for (const line of String(text).split('\n')) {
    if (/^\s*\[memory/.test(line)) mems.push(line.trim());
    else main.push(line);
  }
  m.textContent = main.join('\n');
  for (const s of mems) {
    const d = document.createElement('span');
    d.className = 'mem';
    d.textContent = s;
    m.appendChild(d);
  }
  return m;
}

function typing() {
  const d = document.createElement('div');
  d.className = 'typing';
  d.innerHTML = 'MedaLM is thinking<i>.</i><i>.</i><i>.</i>';
  log.appendChild(d);
  scrollDown();
  return d;
}

function scrollDown() { log.scrollTop = log.scrollHeight; }
function hideEmpty() { const e = log.querySelector('.empty'); if (e) e.remove(); }
function clearLog() { log.innerHTML = ''; hideEmpty(); inp.focus(); }

function go() {
  const t = inp.value.trim();
  if (!t || busyFlag) return;
  busyFlag = true; send.disabled = true;
  hideEmpty();
  log.appendChild(bubble(t, 'user'));
  inp.value = ''; autoGrow(); scrollDown();
  const ty = typing();
  fetch('/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ prompt: t }) })
    .then(r => r.json())
    .then(d => { ty.remove(); log.appendChild(bubble(d.reply || '(no reply)', 'ai')); scrollDown(); })
    .catch(e => {
      ty.remove();
      const b = document.createElement('div');
      b.className = 'msg ai err';
      b.textContent = 'error: ' + e;
      log.appendChild(b); scrollDown();
    })
    .finally(() => { busyFlag = false; send.disabled = false; inp.focus(); });
}

function autoGrow() { inp.style.height = 'auto'; inp.style.height = Math.min(inp.scrollHeight, 130) + 'px'; }

inp.addEventListener('keydown', ev => {
  if (ev.key === 'Enter' && !ev.shiftKey && !ev.isComposing) { ev.preventDefault(); go(); }
});
inp.addEventListener('input', autoGrow);
</script></body></html>
"""


def make_handler(model, tok, ckpt, memory=None, conf=0.45, mem_sim=0.5):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/card":
                self._send({
                    "params": model.num_params(),
                    "block_size": model.cfg.block_size,
                    "vocab_size": model.cfg.vocab_size,
                    "val_loss": ckpt["val_loss"],
                    "memory": len(memory) if memory else 0,
                })
                return
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/chat":
                self._send({"error": "not found"}, 404)
                return
            n = int(self.headers.get("Content-Length", 0))
            try:
                prompt = json.loads(self.rfile.read(n))["prompt"]
            except Exception:
                self._send({"error": "bad json"}, 400)
                return
            with lock:
                # assistant format: the fine-tune saw "Q: ... \\n A: ..."
                seed = tok.encode(f"Q: {prompt}\nA:")
                gen = model.generate(seed, 90, temperature=0.7, top_k=None)
                reply = tok.decode(gen)
            # keep only the answer: stop at the next question or blank line
            cut = reply.find("\nQ:")
            if cut == -1:
                cut = reply.find("\n\n")
            if cut != -1:
                reply = reply[:cut]
            # "when you don't know, ask the memory": consult it when the reply
            # was low-confidence (flat distribution over tokens)
            if memory is not None:
                p = mean_top1_prob(model, gen, start=len(seed))
                if p < conf:
                    hit = memory.answer(prompt, threshold=mem_sim)
                    if hit:
                        reply += f"\n[memory {hit[1]:.2f}] {hit[0]}"
                    else:
                        reply += "\n[memory] nothing relevant stored."
            self._send({"reply": reply})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default="data/gpt_v2_try.pt")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--memory", default="",
                    help="memory brain to consult on low-confidence replies")
    ap.add_argument("--conf", type=float, default=0.45,
                    help="confidence threshold for consulting memory (0..1)")
    ap.add_argument("--mem-sim", type=float, default=0.5,
                    help="minimum similarity for a memory hit")
    args = ap.parse_args()

    model, tok, ckpt = load_checkpoint(args.ckpt)
    print(f"loaded {args.ckpt}: {model.num_params():,} params, "
          f"val loss {ckpt['val_loss']:.3f}")
    memory = None
    if args.memory:
        from brain.model.memory_brain import MemoryBrain
        memory = MemoryBrain.load(args.memory)
        print(f"memory brain {args.memory}: {len(memory)} facts, "
              f"consulted when confidence < {args.conf}")
    server = ThreadingHTTPServer(("127.0.0.1", args.port),
                                 make_handler(model, tok, ckpt, memory=memory,
                                              conf=args.conf, mem_sim=args.mem_sim))
    print(f"point your browser at http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()