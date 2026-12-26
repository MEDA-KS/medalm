"""chat_server.py — tiny HTTP page to talk to a trained brain.

    python -m brain.view.chat_server data/gpt_v2_ft.pt [--port 8765]
                    [--memory data/memory_wiki.pt] [--conf 0.6]

Starts a local page at http://127.0.0.1:PORT. The prompt is wrapped as
"Q: <prompt>\\nA:" and the model continues into the answer — the assistant
format the fine-tune was trained on. One-turn: no conversation memory yet.

The page streams the reply word by word (server-paced SSE), plays soft
sounds on send/reply, offers one-tap follow-up suggestions and has an
animated gradient background — all CSS/JS in the page, no files to serve.
"""

import argparse
import json
import random
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from brain.model.gpt_model import GPT, GPTConfig, mean_top1_prob
from brain.view.chat_gpt import load_checkpoint

STREAM_PACE_MS = 35  # base pace of the word-by-word typing effect

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MedaLM — try it</title>
<style>
  :root {
    --bg: #eef1f8; --panel: rgba(255,255,255,.72); --ink: #1c2333; --muted: #64748b;
    --accent: #4f46e5; --accent2: #7c3aed; --bubble-ai: #ffffff; --bubble-user: linear-gradient(135deg,#4f46e5,#7c3aed);
    --user-ink: #fff; --line: rgba(30,41,59,.12); --shadow: 0 18px 50px rgba(30,41,59,.16);
    --blob1: rgba(99,102,241,.34); --blob2: rgba(168,85,247,.22); --blob3: rgba(14,165,233,.22);
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #0b1020; --panel: rgba(22,29,46,.72); --ink: #e7eaf3; --muted: #94a3b8;
      --accent: #818cf8; --accent2: #a78bfa; --bubble-ai: #1d2639; --line: rgba(148,163,184,.16);
      --shadow: 0 18px 50px rgba(0,0,0,.45);
      --blob1: rgba(99,102,241,.26); --blob2: rgba(168,85,247,.16); --blob3: rgba(14,165,233,.16);
    }
  }
  * { box-sizing: border-box; }
  body {
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    background: var(--bg); color: var(--ink); margin: 0; min-height: 100vh;
    display: flex; flex-direction: column;
    overflow-x: hidden;
  }
  /* animated gradient background: three drifting blobs */
  body::before {
    content: ''; position: fixed; inset: -20%; z-index: -1;
    background:
      radial-gradient(42% 55% at 18% 22%, var(--blob1), transparent 70%),
      radial-gradient(36% 50% at 82% 72%, var(--blob2), transparent 70%),
      radial-gradient(30% 45% at 62% 12%, var(--blob3), transparent 70%);
    animation: drift 26s ease-in-out infinite alternate;
    will-change: transform;
  }
  @keyframes drift {
    from { transform: translate3d(0,0,0) rotate(0deg); }
    to   { transform: translate3d(3.5%, 4%, 0) rotate(7deg); }
  }
  @media (prefers-reduced-motion: reduce) {
    body::before { animation: none; }
    .msg { animation: none !important; }
    .dot { animation: none !important; }
    .caret { display: none; }
  }
  .wrap { max-width: 50rem; width: 100%; margin: 0 auto; padding: 0 1rem; display: flex; flex-direction: column; flex: 1; }
  header { display: flex; align-items: center; gap: .7rem; padding: 1.1rem 0 .4rem; }
  .logo { font-size: 1.35rem; font-weight: 750; letter-spacing: -.02em; }
  .logo span { background: linear-gradient(120deg, var(--accent), var(--accent2)); -webkit-background-clip: text; background-clip: text; color: transparent; }
  .tag { color: var(--muted); font-size: .83rem; }
  .hbtns { margin-left: auto; display: flex; gap: .4rem; }
  button.ghost { background: transparent; color: var(--muted); border: 1px solid var(--line); padding: .38rem .72rem; font-size: .8rem; border-radius: .65rem; cursor: pointer; transition: color .15s, border-color .15s, transform .1s; }
  button.ghost:hover { color: var(--ink); border-color: var(--muted); transform: translateY(-1px); }
  .panel { background: var(--panel); border: 1px solid var(--line); border-radius: 1.15rem; box-shadow: var(--shadow); backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px); display: flex; flex-direction: column; flex: 1; margin-top: .5rem; overflow: hidden; }
  #log { flex: 1; overflow-y: auto; padding: 1.1rem 1.1rem .4rem; display: flex; flex-direction: column; gap: .7rem; scroll-behavior: smooth; }
  .msg { max-width: 88%; padding: .68rem .95rem; border-radius: 1.05rem; white-space: pre-wrap; overflow-wrap: break-word; line-height: 1.45; font-size: .95rem; animation: rise .28s ease-out; }
  @keyframes rise { from { opacity: 0; transform: translateY(7px); } to { opacity: 1; transform: none; } }
  .msg.user { align-self: flex-end; background: var(--bubble-user); color: var(--user-ink); border-bottom-right-radius: .28rem; box-shadow: 0 3px 10px rgba(79,70,229,.28); }
  .msg.ai { align-self: flex-start; background: var(--bubble-ai); border: 1px solid var(--line); border-bottom-left-radius: .28rem; }
  .msg.ai.err { border-color: #f87171; color: #b91c1c; }
  .msg .mem { display: block; margin-top: .55rem; padding-top: .55rem; border-top: 1px dashed var(--line); color: var(--muted); font-size: .8rem; font-style: italic; }
  .caret { display: inline-block; width: .06em; margin-left: 2px; color: var(--accent); animation: caretx 0.9s steps(1) infinite; vertical-align: bottom; }
  @keyframes caretx { 0%,55% { opacity: 1; } 56%,100% { opacity: 0; } }
  .typing { align-self: flex-start; display: flex; align-items: center; gap: .42rem; color: var(--muted); font-size: .88rem; padding: .5rem .3rem; }
  .dots { display: inline-flex; gap: .22rem; }
  .dot { width: .42rem; height: .42rem; border-radius: 50%; background: var(--accent); opacity: .35; animation: bounce 1.15s ease-in-out infinite; }
  .dot:nth-child(2) { animation-delay: .15s; }
  .dot:nth-child(3) { animation-delay: .3s; }
  @keyframes bounce { 0%,60%,100% { transform: translateY(0); opacity: .35; } 30% { transform: translateY(-4px); opacity: 1; } }
  .sugg { align-self: flex-start; display: flex; flex-wrap: wrap; gap: .42rem; max-width: 88%; animation: rise .25s ease-out; padding: 0 .2rem .15rem; }
  .sugg button { background: var(--panel); border: 1px solid var(--line); color: var(--muted); font: inherit; font-size: .82rem; padding: .34rem .8rem; border-radius: 999px; cursor: pointer; transition: color .15s, border-color .15s, transform .1s, box-shadow .15s; }
  .sugg button:hover { color: var(--accent); border-color: var(--accent); transform: translateY(-1px); box-shadow: 0 3px 8px rgba(79,70,229,.18); }
  .composer { display: flex; gap: .5rem; align-items: flex-end; padding: .55rem .6rem .6rem; border-top: 1px solid var(--line); }
  textarea { flex: 1; border: none; outline: none; resize: none; background: transparent; color: var(--ink); font: inherit; font-size: .95rem; line-height: 1.45; padding: .5rem .55rem; max-height: 8rem; }
  textarea::placeholder { color: var(--muted); }
  #send { border: none; border-radius: .8rem; background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #fff; font: inherit; font-weight: 600; padding: .58rem 1.2rem; cursor: pointer; flex-shrink: 0; transition: filter .15s, transform .1s; box-shadow: 0 3px 12px rgba(79,70,229,.32); }
  #send:hover:not(:disabled) { filter: brightness(1.1); transform: translateY(-1px); }
  #send:disabled { opacity: .45; cursor: default; }
  footer { display: flex; flex-wrap: wrap; gap: .4rem; justify-content: center; padding: .25rem 0 1.1rem; }
  .chip { background: var(--panel); border: 1px solid var(--line); color: var(--muted); font-size: .76rem; padding: .22rem .68rem; border-radius: 999px; backdrop-filter: blur(8px); }
  .chip b { color: var(--ink); font-weight: 600; }
  .empty { color: var(--muted); text-align: center; margin: auto 0; padding: 1rem 0 1.6rem; line-height: 1.75; }
  .empty .big { font-size: 2rem; margin-bottom: .35rem; animation: floaty 3.4s ease-in-out infinite; }
  @keyframes floaty { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-6px); } }
  .empty .starter { margin-top: .9rem; display: flex; gap: .5rem; justify-content: center; flex-wrap: wrap; }
  .empty .starter button { background: var(--panel); border: 1px solid var(--line); color: var(--ink); font: inherit; font-size: .84rem; padding: .42rem .95rem; border-radius: 999px; cursor: pointer; transition: transform .12s, border-color .15s, box-shadow .15s; }
  .empty .starter button:hover { transform: translateY(-2px); border-color: var(--accent); box-shadow: 0 4px 12px rgba(79,70,229,.2); }
</style></head><body>
<div class="wrap">
  <header>
    <div class="logo">Meda<span>LM</span></div>
    <div class="tag">local language brain</div>
    <div class="hbtns">
      <button class="ghost" id="mute" onclick="toggleMute()" title="sound">&#128266;</button>
      <button class="ghost" onclick="clearLog()" title="clear conversation">clear</button>
    </div>
  </header>
  <div class="panel">
    <div id="log">
      <div class="empty"><div class="big">&#129504;</div>
        A language brain trained on this computer — it writes every reply itself.<br>
        No internet, no cloud: the model and its memory are just files in this project.
        <div class="starter">
          <button onclick="ask('What can you do?')">&#128075; What can you do?</button>
          <button onclick="ask('Tell me a short story about a robot')">&#128172; Tell me a story</button>
          <button onclick="ask('Who trained you?')">&#129504; Who trained you?</button>
        </div>
      </div>
    </div>
    <div class="composer">
      <textarea id="in" rows="1" placeholder="Ask MedaLM a question&hellip; (Enter sends, Shift+Enter for a new line)"></textarea>
      <button id="send" onclick="sendNow()">Send</button>
    </div>
  </div>
  <footer id="chips"></footer>
</div>
<script>
const log = document.getElementById('log'), inp = document.getElementById('in'), send = document.getElementById('send');
let busy = false, sent = 0;
const SUGGEST = [
  ['Explain that more simply', 'Give an example', 'Is that always true?'],
  ['What are the limits?', 'Give me a different perspective', 'Tell me more'],
  ['Why does that matter?', 'How can I use this?', 'What would you change?'],
];

/* ---------- sound: tiny synthesized blips, no audio files ---------- */
let AC = null, muted = localStorage.getItem('medalm-muted') === '1';
function ac() { if (!AC) AC = new (window.AudioContext || window.webkitAudioContext)(); return AC; }
function beep(f, d, delay) {
  if (muted) return;
  try {
    const c = ac(), t = c.currentTime + (delay || 0);
    const o = c.createOscillator(), v = c.createGain();
    o.type = 'sine'; o.frequency.value = f;
    o.connect(v); v.connect(c.destination);
    v.gain.setValueAtTime(0.045, t);
    v.gain.exponentialRampToValueAtTime(0.0001, t + d);
    o.start(t); o.stop(t + d + 0.03);
  } catch (e) {}
}
function toggleMute() {
  muted = !muted;
  localStorage.setItem('medalm-muted', muted ? '1' : '0');
  document.getElementById('mute').innerHTML = muted ? '&#128263;' : '&#128266;';
}

/* ---------- model card chips ---------- */
function chip(label, val) {
  const s = document.createElement('span');
  s.className = 'chip';
  s.append(label + ' ', document.createTextNode(''));
  const b = document.createElement('b');
  b.textContent = val;
  s.appendChild(b);
  document.getElementById('chips').appendChild(s);
}
fetch('/card').then(r => r.json()).then(c => {
  const p = c.params >= 1e9 ? (c.params / 1e9).toFixed(2) + 'B' : (c.params / 1e6).toFixed(1) + 'M';
  chip(p + ' params', '');
  chip('window', c.block_size + ' tok');
  chip('vocab', c.vocab_size);
  chip('val loss', c.val_loss.toFixed(2));
  if (c.memory > 0) chip('memory', c.memory.toLocaleString() + ' facts');
}).catch(() => {});

/* ---------- DOM helpers ---------- */
function hideEmpty() { const e = log.querySelector('.empty'); if (e) e.remove(); }
function scrollDown() { log.scrollTop = log.scrollHeight; }
function clearLog() {
  hideEmpty();
  const e = document.createElement('div');
  e.className = 'empty';
  e.innerHTML = '<div class="big">&#129504;</div>Fresh start. Ask it anything.';
  log.appendChild(e);
  inp.focus();
}
function bubble(text, who, cls) {
  const m = document.createElement('div');
  m.className = 'msg ' + who + (cls ? ' ' + cls : '');
  m.textContent = text;
  log.appendChild(m);
  scrollDown();
  return m;
}
function typingDots() {
  const d = document.createElement('div');
  d.className = 'typing';
  d.innerHTML = '<span class="dots"><span class="dot"></span><span class="dot"></span><span class="dot"></span></span>MedaLM is thinking&hellip;';
  log.appendChild(d);
  scrollDown();
  return d;
}
function suggestions() {
  const set = SUGGEST[sent % SUGGEST.length];
  const row = document.createElement('div');
  row.className = 'sugg';
  set.forEach(t => {
    const b = document.createElement('button');
    b.textContent = t;
    b.onclick = () => { row.remove(); ask(t); };
    row.appendChild(b);
  });
  log.appendChild(row);
  scrollDown();
}

/* ---------- the word-by-word stream ---------- */
function ask(prompt) {
  const t = String(prompt).trim();
  if (!t || busy) return Promise.resolve();
  busy = true; send.disabled = true;
  hideEmpty();
  bubble(t, 'user');
  inp.value = ''; autoGrow(); scrollDown();
  beep(620, .07);
  const ty = typingDots();

  return fetch('/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ prompt: t })
  }).then(res => {
    if (!res.ok || !res.body) throw new Error('HTTP ' + res.status);
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    ty.remove();
    const m = document.createElement('div');
    m.className = 'msg ai';
    const caret = document.createElement('span');
    caret.className = 'caret';
    caret.textContent = '\u258d';
    m.appendChild(caret);
    log.appendChild(m);
    scrollDown();
    const add = txt => {
      const keep = caret; // caret stays last child; insert before it
      keep.before(document.createTextNode(txt));
      scrollDown();
    };
    function frame(ev) {
      if (ev.type === 'words') add(ev.text);
      else if (ev.type === 'memory') {
        const d = document.createElement('span');
        d.className = 'mem';
        d.textContent = ev.text;
        caret.before(d);
      } else if (ev.type === 'done') done = true;
    }
    let done = false;
    return (function pump() {
      return reader.read().then(({ value, done: closed }) => {
        if (closed) return;
        buf += dec.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf('\n\n')) !== -1) {
          const frameText = buf.slice(0, i); buf = buf.slice(i + 2);
          for (const line of frameText.split('\n')) {
            if (line.startsWith('data: ')) {
              try { frame(JSON.parse(line.slice(6))); } catch (e) {}
            }
          }
        }
        if (done) return;
        return pump();
      });
    })().then(() => { finish(m, caret); });
  }).catch(e => {
    ty.remove();
    const b = document.createElement('div');
    b.className = 'msg ai err';
    b.textContent = 'error: ' + e;
    log.appendChild(b); scrollDown();
  }).finally(() => {
    busy = false; send.disabled = false; inp.focus();
  });
}
function finish(m, caret) {
  caret.remove();
  if (m.textContent.trim() === '') m.textContent = '(no reply)';
  sent++;
  beep(523, .09);
  setTimeout(() => beep(784, .12), 110);
  suggestions();
}

function sendNow() { ask(inp.value.trim()); }
function autoGrow() { inp.style.height = 'auto'; inp.style.height = Math.min(inp.scrollHeight, 130) + 'px'; }
inp.addEventListener('keydown', ev => {
  if (ev.key === 'Enter' && !ev.shiftKey && !ev.isComposing) { ev.preventDefault(); sendNow(); }
});
inp.addEventListener('input', autoGrow);
autoGrow();
</script></body></html>
"""


def make_handler(model, tok, ckpt, memory=None, conf=0.45, mem_sim=0.5, pace=STREAM_PACE_MS):
    lock = threading.Lock()
    rnd = random.Random()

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

        def _event(self, obj):
            line = ("data: " + json.dumps(obj) + "\n\n").encode()
            self.wfile.write(line)
            self.wfile.flush()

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
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                with lock:
                    # assistant format: the fine-tune saw "Q: ... \n A: ..."
                    seed = tok.encode(f"Q: {prompt}\nA:")
                    gen = model.generate(seed, 90, temperature=0.7, top_k=None)
                    reply = tok.decode(gen)
                    prefix = tok.decode(seed)
                    if reply.startswith(prefix):
                        reply = reply[len(prefix):].lstrip()
                    # keep only the answer: stop at the next question/blank line
                    cut = reply.find("\nQ:")
                    if cut == -1:
                        cut = reply.find("\n\n")
                    if cut != -1:
                        reply = reply[:cut]
                    # "when you don't know, ask the memory": low-confidence reply
                    if memory is not None:
                        p = mean_top1_prob(model, gen, start=len(seed))
                        if p < conf:
                            hit = memory.answer(prompt, threshold=mem_sim)
                            if hit:
                                reply += f"\n[memory {hit[1]:.2f}] {hit[0]}"
                            else:
                                reply += "\n[memory] nothing relevant stored."
                main, mems = [], []
                for line in reply.split("\n"):
                    if line.startswith("[memory"):
                        mems.append(line.strip())
                    else:
                        main.append(line)
                parts = re.findall(r"\S+\s*", "\n".join(main)) or ["(no reply)"]
                for i, part in enumerate(parts):
                    self._event({"type": "words", "text": part})
                    if i < len(parts) - 1:
                        time.sleep(pace * (0.6 + rnd.random() * 0.9) / 1000)
                for m in mems:
                    self._event({"type": "memory", "text": m})
                self._event({"type": "done"})
            except (BrokenPipeError, ConnectionResetError):
                pass  # the browser closed the tab mid-stream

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