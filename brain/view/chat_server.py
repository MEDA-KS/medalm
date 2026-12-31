"""chat_server.py — tiny HTTP page to talk to a trained brain.

    python -m brain.view.chat_server data/gpt_v2_ft.pt [--port 8765]
                    [--memory data/memory_wiki.pt] [--conf 0.6]

Starts a local page at http://127.0.0.1:PORT. The prompt is wrapped as
"Q: <prompt>\\nA:" and the model continues into the answer — the assistant
format the fine-tune was trained on. One-turn: no conversation memory yet.

The page streams the reply word by word (server-paced SSE), plays soft
sounds on send/reply, offers one-tap follow-up suggestions and has an
animated gradient background — all CSS/JS in the page, no files to serve.

The chat page and the /doc page are both bilingual (English + Albanian);
a button in the header switches, and the choice is remembered.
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
<title data-i18n="title">MedaLM — try it</title>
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
  button.ghost, a.ghost { background: transparent; color: var(--muted); border: 1px solid var(--line); padding: .38rem .72rem; font-size: .8rem; border-radius: .65rem; cursor: pointer; transition: color .15s, border-color .15s, transform .1s; text-decoration: none; display: inline-flex; align-items: center; }
  button.ghost:hover, a.ghost:hover { color: var(--ink); border-color: var(--muted); transform: translateY(-1px); }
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
  /* ===================== modern UI upgrade ===================== */
  .brand { display: flex; align-items: baseline; gap: .55rem; }
  .logo { font-size: 1.42rem; }
  /* live status pill */
  .status { margin-left: auto; display: flex; align-items: center; gap: .42rem; font-size: .78rem; color: var(--muted); background: var(--panel); border: 1px solid var(--line); padding: .32rem .66rem; border-radius: 999px; user-select: none; }
  .status .sdot { width: .5rem; height: .5rem; border-radius: 50%; background: #22c55e; box-shadow: 0 0 0 3px rgba(34,197,94,.18); transition: background .2s; }
  .status .sdot.thinking { background: #f59e0b; box-shadow: 0 0 0 3px rgba(245,158,11,.2); animation: pulsate 1.1s ease-in-out infinite; }
  @keyframes pulsate { 0%,100% { transform: scale(1); opacity: 1; } 50% { transform: scale(1.55); opacity: .6; } }
  .hbtns { margin-left: 0; gap: .3rem; }
  button.ghost, a.ghost { padding: .42rem .58rem; font-size: .86rem; border-radius: .6rem; }
  /* language dropdown with flags */
  .langsel { position: relative; }
  .langbtn { display: inline-flex; align-items: center; gap: .3rem; }
  .flag { font-size: 1.05rem; line-height: 1; }
  .chev { font-size: .6rem; color: var(--muted); transition: transform .15s; }
  .langsel.open .chev { transform: rotate(180deg); }
  .langmenu { position: absolute; top: calc(100% + .35rem); right: 0; min-width: 9.5rem; background: var(--panel); border: 1px solid var(--line); border-radius: .7rem; box-shadow: var(--shadow); backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px); padding: .3rem; z-index: 20; animation: rise .16s ease-out; }
  .langopt { display: flex; align-items: center; gap: .55rem; width: 100%; background: transparent; border: none; color: var(--ink); font: inherit; font-size: .86rem; padding: .45rem .6rem; border-radius: .5rem; cursor: pointer; text-align: left; }
  .langopt:hover { background: rgba(79,70,229,.12); color: var(--accent); }
  .langopt.active { color: var(--accent); font-weight: 600; }
  .panel { position: relative; }
  /* scroll-to-latest floating button */
  .tobottom { position: absolute; bottom: 5.2rem; right: 1.05rem; width: 2.15rem; height: 2.15rem; border-radius: 50%; border: 1px solid var(--line); background: var(--panel); color: var(--accent); cursor: pointer; box-shadow: 0 6px 18px rgba(30,41,59,.22); font-size: 1rem; display: flex; align-items: center; justify-content: center; opacity: 0; transform: translateY(10px); pointer-events: none; transition: opacity .18s, transform .18s; z-index: 5; }
  .tobottom.show { opacity: 1; transform: none; pointer-events: auto; }
  .tobottom:hover { border-color: var(--accent); transform: translateY(-1px); }
  /* messages: avatar + name, content-sized bubbles */
  .row { display: flex; gap: .55rem; align-items: flex-end; align-self: flex-start; max-width: 92%; }
  .row.user { align-self: flex-end; flex-direction: row-reverse; }
  .avatar { flex-shrink: 0; width: 1.95rem; height: 1.95rem; border-radius: 50%; background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #fff; display: flex; align-items: center; justify-content: center; font-size: .98rem; box-shadow: 0 3px 8px rgba(79,70,229,.3); }
  .msg-stack { display: flex; flex-direction: column; gap: .18rem; min-width: 0; align-items: flex-start; }
  .row.user .msg-stack { align-items: flex-end; }
  .who { font-size: .72rem; color: var(--muted); padding: 0 .35rem; }
  .msg { max-width: 100%; width: fit-content; }
  .msg.ai { position: relative; padding-right: 2.3rem; }
  .msg.ai:hover .copy, .msg.ai:focus-within .copy { opacity: 1; }
  .copy { position: absolute; top: .3rem; right: .3rem; width: 1.6rem; height: 1.6rem; border: none; border-radius: .45rem; background: transparent; color: var(--muted); cursor: pointer; display: flex; align-items: center; justify-content: center; opacity: 0; transition: opacity .15s, background .15s, color .15s; }
  .copy:hover { background: rgba(79,70,229,.12); color: var(--accent); }
  .copy svg { width: .92rem; height: .92rem; }
  @media (hover: none) { .copy { opacity: .55; } }
  /* composer: input shell + circular send */
  .composer { align-items: center; gap: .5rem; padding: .7rem .8rem .5rem; }
  .input-shell { flex: 1; display: flex; align-items: flex-end; gap: .4rem; background: var(--bubble-ai); border: 1px solid var(--line); border-radius: 1.05rem; padding: .4rem .45rem .4rem .9rem; transition: border-color .15s, box-shadow .15s; }
  .input-shell:focus-within { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(79,70,229,.15); }
  textarea { flex: 1; border: none; outline: none; resize: none; background: transparent; color: var(--ink); font: inherit; font-size: .95rem; line-height: 1.45; padding: .35rem 0; max-height: 8rem; margin: 0; }
  #send { width: 2.55rem; height: 2.55rem; min-width: 2.55rem; border: none; border-radius: 50%; background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #fff; cursor: pointer; flex-shrink: 0; display: flex; align-items: center; justify-content: center; padding: 0; transition: filter .15s, transform .1s, opacity .15s; box-shadow: 0 3px 12px rgba(79,70,229,.32); }
  #send svg { width: 1.05rem; height: 1.05rem; }
  #send:hover:not(:disabled) { filter: brightness(1.08); transform: translateY(-1px); }
  #send:disabled { opacity: .42; cursor: default; box-shadow: none; }
  #send.stopping { background: linear-gradient(135deg, #f43f5e, #e11d48); box-shadow: 0 3px 12px rgba(244,63,94,.35); }
  .hint { text-align: center; color: var(--muted); font-size: .72rem; padding: .25rem 0 .55rem; opacity: .8; }
  .chip { background: transparent; backdrop-filter: none; }
  .empty .big { font-size: 2.5rem; }
</style></head><body>
<div class="wrap">
  <header>
    <div class="brand">
      <div class="logo">Meda<span>LM</span></div>
      <div class="tag" data-i18n="tag">local language brain</div>
    </div>
    <div class="status" data-i18n-title="status_title"><span class="sdot" id="sd"></span><span id="sl">ready</span></div>
    <div class="hbtns">
      <button class="ghost" id="mute" onclick="toggleMute()" data-i18n-title="sound">&#128266;</button>
      <button class="ghost" onclick="clearLog()" data-i18n-title="clear_title">&#128465;&#65039;</button>
      <a class="ghost" href="/doc" data-i18n-title="docs_title">&#128214;</a>
      <div class="langsel" id="langsel" data-i18n-title="switch_lang">
        <button class="ghost langbtn" id="langbtn" onclick="toggleLangMenu(event)" aria-haspopup="listbox" aria-expanded="false"><span class="flag" id="langflag">&#127468;&#127463;</span><span class="chev">&#9662;</span></button>
        <div class="langmenu" id="langmenu" role="listbox" hidden>
          <button class="langopt" data-lang="en" onclick="pickLang('en')"><span class="flag">&#127468;&#127463;</span><span>English</span></button>
          <button class="langopt" data-lang="sq" onclick="pickLang('sq')"><span class="flag">&#127462;&#127473;</span><span>Shqip</span></button>
          <button class="langopt" data-lang="de" onclick="pickLang('de')"><span class="flag">&#127465;&#127466;</span><span>Deutsch</span></button>
        </div>
      </div>
    </div>
  </header>
  <div class="panel">
    <button class="tobottom" id="tobottom" data-i18n-title="scroll_down" aria-label="scroll down">&#8595;</button>
    <div id="log">
      <div class="empty"><div class="big">&#129504;</div>
        <div data-i18n-html="empty_html">A language brain trained on this computer — it writes every reply itself.<br>No internet, no cloud: the model and its memory are just files in this project.</div>
        <div class="starter">
          <button onclick="ask(t('start_what'))">&#128075; <span data-i18n="start_what">What can you do?</span></button>
          <button onclick="ask(t('start_story_q'))">&#128172; <span data-i18n="start_story">Tell me a story</span></button>
          <button onclick="ask(t('start_who'))">&#129504; <span data-i18n="start_who">Who trained you?</span></button>
        </div>
      </div>
    </div>
    <div class="composer">
      <div class="input-shell">
        <textarea id="in" rows="1" data-i18n-ph="placeholder" placeholder="Ask MedaLM a question&hellip; (Enter sends, Shift+Enter for a new line)"></textarea>
      </div>
      <button id="send" aria-label="send"></button>
    </div>
    <div class="hint" data-i18n="enter_hint">Enter to send · Shift+Enter for a new line</div>
  </div>
  <footer id="chips"></footer>
</div>
<script>
/* ---------- language: English + Albanian + German, one toggle, remembered ---------- */
const I18N = {
  en: {
    title: "MedaLM — try it", tag: "local language brain",
    sound: "sound", clear_title: "clear conversation", clear: "clear",
    docs: "Docs", docs_title: "how to train your brain", switch_lang: "switch language",
    empty_html: "A language brain trained on this computer — it writes every reply itself.<br>No internet, no cloud: the model and its memory are just files in this project.",
    start_what: "What can you do?", start_story: "Tell me a story",
    start_story_q: "Tell me a short story about a robot", start_who: "Who trained you?",
    placeholder: "Ask MedaLM a question… (Enter sends, Shift+Enter for a new line)",
    send: "Send", fresh: "Fresh start. Ask it anything.", thinking: "MedaLM is thinking…",
    no_reply: "(no reply)", err: "error: ",
    ready: "ready", status_thinking: "thinking", stop: "stop generating",
    copy: "copy", copied: "copied", scroll_down: "scroll to latest",
    enter_hint: "Enter to send · Shift+Enter for a new line",
    status_title: "model status",
    params: "params", window: "window", vocab: "vocab", val_loss: "val loss",
    memory: "memory", facts: "facts",
    s1a: "Explain that more simply", s1b: "Give an example", s1c: "Is that always true?",
    s2a: "What are the limits?", s2b: "Give me a different perspective", s2c: "Tell me more",
    s3a: "Why does that matter?", s3b: "How can I use this?", s3c: "What would you change?"
  },
  sq: {
    title: "MedaLM — provoje", tag: "tru gjuhësor lokal",
    sound: "tingull", clear_title: "pastroni bisedën", clear: "pastro",
    docs: "Dokumentacioni", docs_title: "si ta stërvitësh trurin tënd", switch_lang: "ndërro gjuhën",
    empty_html: "Një tru gjuhësor i stërvitur në këtë kompjuter — ai e shkruan vetë çdo përgjigje.<br>Pa internet, pa re: modeli dhe memoria e tij janë thjesht skedarë në këtë projekt.",
    start_what: "Çfarë mund të bësh?", start_story: "Më trego një histori",
    start_story_q: "Më trego një histori të shkurtër për një robot", start_who: "Kush të stërviti?",
    placeholder: "Bëji një pyetje MedaLM-it… (Enter dërgon, Shift+Enter për rresht të ri)",
    send: "Dërgo", fresh: "Fillim i ri. Pyet çdo gjë.", thinking: "MedaLM po mendon…",
    no_reply: "(pa përgjigje)", err: "gabim: ",
    ready: "gati", status_thinking: "po mendon", stop: "ndalo gjenerimin",
    copy: "kopjo", copied: "u kopjua", scroll_down: "lëviz te e fundit",
    enter_hint: "Enter dërgon · Shift+Enter për rresht të ri",
    status_title: "statusi i modelit",
    params: "parametra", window: "dritare", vocab: "fjalor", val_loss: "humbje validimi",
    memory: "memorje", facts: "fakte",
    s1a: "Shpjegoje më thjeshtë", s1b: "Jep një shembull", s1c: "A është gjithmonë e vërtetë?",
    s2a: "Cilat janë kufijtë?", s2b: "Jep një këndvështrim tjetër", s2c: "Më thuaj më shumë",
    s3a: "Pse ka rëndësi kjo?", s3b: "Si mund ta përdor?", s3c: "Çfarë do të ndryshoje?"
  },
  de: {
    title: "MedaLM — probier's aus", tag: "lokales Sprachgehirn",
    sound: "Ton", clear_title: "Unterhaltung löschen", clear: "löschen",
    docs: "Doku", docs_title: "so trainierst du dein Gehirn", switch_lang: "Sprache wechseln",
    empty_html: "Ein auf diesem Computer trainiertes Sprachgehirn — es schreibt jede Antwort selbst.<br>Kein Internet, keine Cloud: Modell und Gedächtnis sind nur Dateien in diesem Projekt.",
    start_what: "Was kannst du?", start_story: "Erzähl mir eine Geschichte",
    start_story_q: "Erzähl mir eine kurze Geschichte über einen Roboter", start_who: "Wer hat dich trainiert?",
    placeholder: "Stell MedaLM eine Frage… (Enter sendet, Shift+Enter für eine neue Zeile)",
    send: "Senden", fresh: "Neuer Anfang. Frag alles.", thinking: "MedaLM denkt nach…",
    no_reply: "(keine Antwort)", err: "Fehler: ",
    ready: "bereit", status_thinking: "denkt nach", stop: "Generierung stoppen",
    copy: "kopieren", copied: "kopiert", scroll_down: "zum Neuesten scrollen",
    enter_hint: "Enter sendet · Shift+Enter für eine neue Zeile",
    status_title: "Modellstatus",
    params: "Parameter", window: "Fenster", vocab: "Vokabular", val_loss: "Validierungsverlust",
    memory: "Gedächtnis", facts: "Fakten",
    s1a: "Erklär das einfacher", s1b: "Gib ein Beispiel", s1c: "Stimmt das immer?",
    s2a: "Wo sind die Grenzen?", s2b: "Gib mir eine andere Sichtweise", s2c: "Erzähl mir mehr",
    s3a: "Warum ist das wichtig?", s3b: "Wie kann ich das nutzen?", s3c: "Was würdest du ändern?"
  }
};
const LANG_KEY = 'medalm-lang';
function curLang() { return localStorage.getItem(LANG_KEY) || 'en'; }
function t(k) { const L = I18N[curLang()]; return (k in L) ? L[k] : k; }
function applyLang(l) {
  document.documentElement.lang = l;
  document.querySelectorAll('[data-i18n]').forEach(e => { const k = e.getAttribute('data-i18n'); if (k in I18N[l]) e.textContent = I18N[l][k]; });
  document.querySelectorAll('[data-i18n-html]').forEach(e => { const k = e.getAttribute('data-i18n-html'); if (k in I18N[l]) e.innerHTML = I18N[l][k]; });
  document.querySelectorAll('[data-i18n-ph]').forEach(e => { const k = e.getAttribute('data-i18n-ph'); if (k in I18N[l]) e.placeholder = I18N[l][k]; });
  document.querySelectorAll('[data-i18n-title]').forEach(e => { const k = e.getAttribute('data-i18n-title'); if (k in I18N[l]) e.title = I18N[l][k]; });
  const FLAGS = { en: '\u{1F1EC}\u{1F1E7}', sq: '\u{1F1E6}\u{1F1F1}', de: '\u{1F1E9}\u{1F1EA}' };
  const lf = document.getElementById('langflag'); if (lf) lf.textContent = FLAGS[l] || FLAGS.en;
  document.querySelectorAll('.langopt').forEach(o => o.classList.toggle('active', o.getAttribute('data-lang') === l));
  if (typeof drawChips === 'function') drawChips();
  if (typeof syncStatus === 'function') syncStatus();
}
function toggleLangMenu(e) {
  e.stopPropagation();
  const sel = document.getElementById('langsel'), menu = document.getElementById('langmenu');
  const open = !menu.hidden;
  menu.hidden = open;
  sel.classList.toggle('open', !open);
  document.getElementById('langbtn').setAttribute('aria-expanded', String(!open));
}
function pickLang(l) {
  document.getElementById('langmenu').hidden = true;
  document.getElementById('langsel').classList.remove('open');
  document.getElementById('langbtn').setAttribute('aria-expanded', 'false');
  setLang(l);
}
document.addEventListener('click', e => {
  const sel = document.getElementById('langsel');
  if (sel && !sel.contains(e.target)) {
    document.getElementById('langmenu').hidden = true;
    sel.classList.remove('open');
    document.getElementById('langbtn').setAttribute('aria-expanded', 'false');
  }
});
function setLang(l) { localStorage.setItem(LANG_KEY, l); applyLang(l); }

const log = document.getElementById('log'), inp = document.getElementById('in'), send = document.getElementById('send');
let busy = false, sent = 0;
const SUGGEST = [
  ['s1a', 's1b', 's1c'],
  ['s2a', 's2b', 's2c'],
  ['s3a', 's3b', 's3c']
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
let CARD = null;
function chip(labelKey, val) {
  const s = document.createElement('span');
  s.className = 'chip';
  s.appendChild(document.createTextNode(t(labelKey) + ' '));
  const b = document.createElement('b');
  b.textContent = val;
  s.appendChild(b);
  document.getElementById('chips').appendChild(s);
}
function drawChips() {
  const chips = document.getElementById('chips');
  chips.innerHTML = '';
  if (!CARD) return;
  chip('params', CARD.params >= 1e9 ? (CARD.params / 1e9).toFixed(2) + 'B' : (CARD.params / 1e6).toFixed(1) + 'M');
  chip('window', CARD.block_size + ' tok');
  chip('vocab', CARD.vocab_size);
  chip('val_loss', CARD.val_loss.toFixed(2));
  if (CARD.memory > 0) chip('memory', CARD.memory.toLocaleString() + ' ' + t('facts'));
}
fetch('/card').then(r => r.json()).then(c => { CARD = c; drawChips(); }).catch(() => {});

/* ---------- DOM helpers ---------- */
function hideEmpty() { const e = log.querySelector('.empty'); if (e) e.remove(); }
function scrollDown() { log.scrollTop = log.scrollHeight; }
function clearLog() {
  log.innerHTML = '';
  const e = document.createElement('div');
  e.className = 'empty';
  e.innerHTML = '<div class="big">&#129504;</div><div data-i18n-html="fresh"></div>';
  log.appendChild(e);
  applyLang(curLang());
  inp.focus();
  updateSend();
}
function bubble(text, who, cls) {
  const r = document.createElement('div');
  r.className = 'row ' + who;
  if (who === 'ai') {
    const a = document.createElement('div'); a.className = 'avatar'; a.textContent = '\u{1F9E0}';
    const st = document.createElement('div'); st.className = 'msg-stack';
    const nm = document.createElement('div'); nm.className = 'who'; nm.textContent = 'MedaLM';
    const m = document.createElement('div'); m.className = 'msg ai' + (cls ? ' ' + cls : '');
    m.textContent = text;
    st.appendChild(nm); st.appendChild(m);
    r.appendChild(a); r.appendChild(st);
    log.appendChild(r); scrollDown();
    return m;
  }
  const m = document.createElement('div');
  m.className = 'msg user' + (cls ? ' ' + cls : '');
  m.textContent = text;
  r.appendChild(m);
  log.appendChild(r);
  scrollDown();
  return m;
}
function typingDots() {
  const d = document.createElement('div');
  d.className = 'typing';
  d.innerHTML = '<span class="dots"><span class="dot"></span><span class="dot"></span><span class="dot"></span></span>' + t('thinking');
  log.appendChild(d);
  scrollDown();
  return d;
}
function suggestions() {
  const set = SUGGEST[sent % SUGGEST.length].map(k => t(k));
  const row = document.createElement('div');
  row.className = 'sugg';
  set.forEach(label => {
    const b = document.createElement('button');
    b.textContent = label;
    b.onclick = () => { row.remove(); ask(label); };
    row.appendChild(b);
  });
  log.appendChild(row);
  scrollDown();
}

/* ---------- inline SVG icons ---------- */
const ICON_SEND = '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 19V5"/><path d="m5 12 7-7 7 7"/></svg>';
const ICON_STOP = '<svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="2.5"/></svg>';
const ICON_COPY = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';

let ctrl = null, thinking = false;

/* ---------- live status pill ---------- */
function syncStatus() {
  const d = document.getElementById('sd'), l = document.getElementById('sl');
  if (!d || !l) return;
  d.className = thinking ? 'sdot thinking' : 'sdot';
  l.textContent = t(thinking ? 'status_thinking' : 'ready');
}
function setThinking(on) { thinking = on; syncStatus(); }

/* ---------- AI message row (avatar + name + bubble + caret) ---------- */
function aiRow() {
  const r = document.createElement('div'); r.className = 'row ai';
  const a = document.createElement('div'); a.className = 'avatar'; a.textContent = '\u{1F9E0}';
  const st = document.createElement('div'); st.className = 'msg-stack';
  const nm = document.createElement('div'); nm.className = 'who'; nm.textContent = 'MedaLM';
  const m = document.createElement('div'); m.className = 'msg ai';
  const caret = document.createElement('span'); caret.className = 'caret'; caret.textContent = '\u258d';
  m.appendChild(caret);
  st.appendChild(nm); st.appendChild(m);
  r.appendChild(a); r.appendChild(st);
  log.appendChild(r); scrollDown();
  return { m: m, caret: caret };
}
function copyBtn(m) {
  const b = document.createElement('button');
  b.className = 'copy'; b.type = 'button'; b.title = t('copy');
  b.innerHTML = ICON_COPY;
  b.onclick = () => {
    const txt = Array.from(m.childNodes).filter(n => n.nodeType === 3).map(n => n.textContent).join('').trim();
    const done = () => { b.innerHTML = '<span style="font-size:.78rem">&#10003;</span>'; b.title = t('copied'); setTimeout(() => { b.innerHTML = ICON_COPY; b.title = t('copy'); }, 1100); };
    const fallback = () => { const ta = document.createElement('textarea'); ta.value = txt; document.body.appendChild(ta); ta.select(); try { document.execCommand('copy'); } catch (e) {} ta.remove(); done(); };
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(txt).then(done).catch(fallback);
    else fallback();
  };
  return b;
}

/* ---------- the word-by-word stream ---------- */
function ask(prompt) {
  const text = String(prompt).trim();
  if (!text || busy) return Promise.resolve();
  busy = true; ctrl = new AbortController();
  setThinking(true);
  hideEmpty();
  bubble(text, 'user');
  inp.value = ''; autoGrow(); updateSend(); scrollDown();
  beep(620, .07);
  const ty = typingDots();
  let mEl = null, caretEl = null;
  const fail = e => {
    ty.remove();
    if (e && e.name !== 'AbortError') {
      const r = document.createElement('div'); r.className = 'row ai';
      const m = document.createElement('div'); m.className = 'msg ai err';
      m.textContent = t('err') + e;
      r.appendChild(m); log.appendChild(r); scrollDown();
    } else if (mEl) {
      finish(mEl, caretEl);
    }
  };

  return fetch('/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ prompt: text }),
    signal: ctrl.signal
  }).then(res => {
    if (!res.ok || !res.body) throw new Error('HTTP ' + res.status);
    ty.remove();
    const r = aiRow();
    mEl = r.m; caretEl = r.caret;
    const add = txt => { caretEl.before(document.createTextNode(txt)); scrollDown(); };
    function frame(ev) {
      if (ev.type === 'words') add(ev.text);
      else if (ev.type === 'memory') {
        const d = document.createElement('span');
        d.className = 'mem';
        d.textContent = ev.text;
        caretEl.before(d);
      } else if (ev.type === 'done') done = true;
    }
    let done = false;
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    const pump = () => reader.read().then(({ value, done: closed }) => {
      if (closed) return;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf('\n\n')) !== -1) {
        const frameText = buf.slice(0, i); buf = buf.slice(i + 2);
        for (const line of frameText.split('\n')) {
          if (line.startsWith('data: ')) { try { frame(JSON.parse(line.slice(6))); } catch (e) {} }
        }
      }
      if (done) return Promise.resolve();
      return pump();
    });
    return pump().then(() => finish(mEl, caretEl));
  }).catch(fail).finally(() => {
    busy = false; ctrl = null; setThinking(false); updateSend(); inp.focus();
  });
}
function finish(m, caret) {
  caret.remove();
  if (m.textContent.trim() === '') m.textContent = t('no_reply');
  m.appendChild(copyBtn(m));
  sent++;
  beep(523, .09);
  setTimeout(() => beep(784, .12), 110);
  suggestions();
}

function updateSend() {
  const s = send;
  if (busy) {
    s.classList.add('stopping');
    s.innerHTML = ICON_STOP;
    s.disabled = false;
    s.title = t('stop');
  } else {
    s.classList.remove('stopping');
    s.innerHTML = ICON_SEND;
    s.disabled = !inp.value.trim();
    s.title = t('send');
  }
}
function sendNow() {
  if (busy) { if (ctrl) ctrl.abort(); return; }
  ask(inp.value.trim());
}
function autoGrow() { inp.style.height = 'auto'; inp.style.height = Math.min(inp.scrollHeight, 130) + 'px'; }
send.addEventListener('click', sendNow);
inp.addEventListener('keydown', ev => {
  if (ev.key === 'Enter' && !ev.shiftKey && !ev.isComposing) { ev.preventDefault(); sendNow(); }
});
inp.addEventListener('input', () => { autoGrow(); updateSend(); });

/* ---------- scroll-to-latest ---------- */
const toBottom = document.getElementById('tobottom');
toBottom.addEventListener('click', () => { log.scrollTop = log.scrollHeight; });
log.addEventListener('scroll', () => {
  toBottom.classList.toggle('show', log.scrollHeight - log.scrollTop - log.clientHeight > 140);
});

autoGrow();
applyLang(curLang());
syncStatus();
</script></body></html>
"""


DOC_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title data-i18n="title">MedaLM — how to train your language brain</title>
<style>
  :root {
    --bg: #f4f6fb; --panel: #ffffff; --ink: #1c2333; --muted: #64748b;
    --accent: #4f46e5; --accent2: #7c3aed; --line: rgba(30,41,59,.12);
    --shadow: 0 20px 60px rgba(30,41,59,.14);
    --code: #f1f5f9; --code-ink: #0f172a; --ok: #16a34a; --warn: #ca8a04;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #0b1020; --panel: #131b2e; --ink: #e7eaf3; --muted: #94a3b8;
      --accent: #818cf8; --accent2: #a78bfa; --line: rgba(148,163,184,.18);
      --shadow: 0 20px 60px rgba(0,0,0,.5);
      --code: #1e293b; --code-ink: #e2e8f0; --ok: #4ade80; --warn: #fbbf24;
    }
  }
  * { box-sizing: border-box; }
  body {
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    background: var(--bg); color: var(--ink); margin: 0;
    min-height: 100vh; line-height: 1.6;
  }
  .wrap { max-width: 720px; width: 100%; margin: 0 auto; padding: 0 1.2rem; }
  header {
    display: flex; align-items: center; gap: .8rem;
    padding: 1.4rem 0 .6rem; border-bottom: 1px solid var(--line);
    margin-bottom: 1.6rem;
  }
  .logo { font-size: 1.3rem; font-weight: 750; letter-spacing: -.02em; }
  .logo span { background: linear-gradient(120deg, var(--accent), var(--accent2)); -webkit-background-clip: text; background-clip: text; color: transparent; }
  .head-actions { margin-left: auto; display: flex; gap: .6rem; align-items: center; }
  .langbtn { color: var(--muted); text-decoration: none; font-size: .85rem; border: 1px solid var(--line); padding: .3rem .7rem; border-radius: .65rem; cursor: pointer; background: transparent; font-family: inherit; display: inline-flex; align-items: center; gap: .3rem; }
  .langbtn:hover { color: var(--accent); border-color: var(--accent); }
  .langsel { position: relative; }
  .flag { font-size: 1.05rem; line-height: 1; }
  .chev { font-size: .6rem; color: var(--muted); transition: transform .15s; }
  .langsel.open .chev { transform: rotate(180deg); }
  .langmenu { position: absolute; top: calc(100% + .35rem); right: 0; min-width: 9.5rem; background: var(--panel); border: 1px solid var(--line); border-radius: .7rem; box-shadow: var(--shadow); padding: .3rem; z-index: 20; }
  .langopt { display: flex; align-items: center; gap: .55rem; width: 100%; background: transparent; border: none; color: var(--ink); font: inherit; font-size: .86rem; padding: .45rem .6rem; border-radius: .5rem; cursor: pointer; text-align: left; }
  .langopt:hover { background: rgba(79,70,229,.12); color: var(--accent); }
  .langopt.active { color: var(--accent); font-weight: 600; }
  .back { color: var(--muted); text-decoration: none; font-size: .85rem; }
  .back:hover { color: var(--accent); text-decoration: underline; }
  h1 { font-size: 1.9rem; margin: 0 0 .4rem; line-height: 1.25; }
  .subtitle { color: var(--muted); font-size: .95rem; margin: 0 0 1.2rem; }
  .panel { background: var(--panel); border: 1px solid var(--line); border-radius: 1.1rem; box-shadow: var(--shadow); padding: 1.6rem; margin-bottom: 1.6rem; }
  h2 { font-size: 1.25rem; margin: 1.4rem 0 .6rem; color: var(--ink); }
  h2:first-child { margin-top: 0; }
  h3 { font-size: 1.05rem; margin: 1rem 0 .4rem; color: var(--accent); }
  p { margin: 0 0 .8rem; }
  ul, ol { margin: .4rem 0 1rem; padding-left: 1.4rem; }
  li { margin: .35rem 0; }
  code { background: var(--code); color: var(--code-ink); padding: .12rem .35rem; border-radius: .4rem; font-size: .9rem; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }
  pre { background: var(--code); border: 1px solid var(--line); border-radius: .75rem; padding: 1rem 1.2rem; overflow-x: auto; margin: .8rem 0 1.2rem; }
  pre code { background: transparent; padding: 0; color: inherit; font-size: .9rem; }
  .step { display: flex; gap: .8rem; margin: 1rem 0; }
  .num { flex-shrink: 0; width: 2rem; height: 2rem; border-radius: 50%; background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #fff; font-weight: 700; font-size: 1.1rem; display: flex; align-items: center; justify-content: center; }
  .step-body { flex: 1; }
  .note { background: rgba(79,70,229,.08); border-left: 3px solid var(--accent); padding: .75rem 1rem; border-radius: 0 .75rem .75rem 0; margin: .8rem 0; }
  .code-path { color: var(--muted); font-size: .82rem; margin: -.2rem 0 .6rem; }
  .warn { background: rgba(202,138,4,.1); border-left: 3px solid var(--warn); padding: .75rem 1rem; border-radius: 0 .75rem .75rem 0; margin: .8rem 0; }
  .ok { background: rgba(22,163,74,.1); border-left: 3px solid var(--ok); padding: .75rem 1rem; border-radius: 0 .75rem .75rem 0; margin: .8rem 0; }
  table { width: 100%; border-collapse: collapse; margin: .8rem 0 1.2rem; }
  th, td { text-align: left; padding: .55rem .75rem; border-bottom: 1px solid var(--line); font-size: .9rem; }
  th { color: var(--muted); font-weight: 600; }
  .btn { display: inline-block; background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #fff; text-decoration: none; padding: .55rem 1.1rem; border-radius: .75rem; font-weight: 600; font-size: .9rem; margin-top: .6rem; }
  .btn:hover { filter: brightness(1.08); }
  .btn-outline { background: transparent; color: var(--accent); border: 1px solid var(--accent); }
  .btn-outline:hover { background: rgba(79,70,229,.08); }
  footer { color: var(--muted); font-size: .82rem; padding: 1.5rem 0; border-top: 1px solid var(--line); }
</style></head><body>
<div class="wrap">
  <header>
    <div class="logo">Meda<span>LM</span></div>
    <div class="head-actions">
      <div class="langsel" id="langsel" data-i18n-title="switch_lang">
        <button class="langbtn" id="langbtn" onclick="toggleLangMenu(event)" aria-haspopup="listbox" aria-expanded="false"><span class="flag" id="langflag">&#127468;&#127463;</span><span class="chev">&#9662;</span></button>
        <div class="langmenu" id="langmenu" role="listbox" hidden>
          <button class="langopt" data-lang="en" onclick="pickLang('en')"><span class="flag">&#127468;&#127463;</span><span>English</span></button>
          <button class="langopt" data-lang="sq" onclick="pickLang('sq')"><span class="flag">&#127462;&#127473;</span><span>Shqip</span></button>
          <button class="langopt" data-lang="de" onclick="pickLang('de')"><span class="flag">&#127465;&#127466;</span><span>Deutsch</span></button>
        </div>
      </div>
      <a class="back" href="/" data-i18n="back">&#8592; back to chat</a>
    </div>
  </header>

  <h1 data-i18n="h1">How to train your language brain</h1>
  <p class="subtitle" data-i18n="subtitle">A step-by-step guide for students — no prior experience required.</p>

  <div class="panel">
    <h2 data-i18n="what_h2">What is MedaLM?</h2>
    <div data-i18n-html="what_body">
      <p>MedaLM is a small language model (a "brain") that you train on your own computer. It reads text, learns from examples, and then writes replies to your questions — all offline, no internet.</p>
      <p>The model we train here is based on <strong>GPT-2</strong>, the same architecture behind many modern AI assistants. It is small enough to train on a laptop's CPU.</p>
    </div>
  </div>

  <h2 data-i18n="need_h2">What you need</h2>
  <ul data-i18n-html="need_ul">
    <li>Python 3.8 or newer installed</li>
    <li>pip (comes with Python)</li>
    <li>Around 2–4 GB of free disk space</li>
    <li>Patience — training takes minutes to hours depending on your computer</li>
  </ul>
  <div class="note" data-i18n-html="need_note"><strong>No GPU required.</strong> Everything runs on CPU. If you have an NVIDIA GPU with CUDA, PyTorch will use it automatically and train faster.</div>

  <h2 data-i18n="step1_h2">Step 1 — Get the code</h2>
  <div class="step"><div class="num">1</div><div class="step-body" data-i18n-html="step1_body">
    <p>Download the project and enter its folder:</p>
    <pre><code>git clone https://github.com/MEDA-KS/medalm.git
cd medalm</code></pre>
    <p>Install the dependencies:</p>
    <pre><code>pip install -r requirements.txt</code></pre>
    <p>This installs <code>numpy</code> and <code>torch</code> (PyTorch).</p>
  </div></div>

  <h2 data-i18n="step2_h2">Step 2 — Check the install</h2>
  <div class="step"><div class="num">2</div><div class="step-body" data-i18n-html="step2_body">
    <p>Run the tests to make sure everything works:</p>
    <pre><code>python -m pytest</code></pre>
    <p>You should see the tests pass (about 72 tests). If something fails, tell us — don't skip this step.</p>
  </div></div>

  <h2 data-i18n="step3_h2">Step 3 — Train the model</h2>
  <div class="step"><div class="num">3</div><div class="step-body" data-i18n-html="step3_body">
    <p>Training happens in two phases, all from one config file:</p>
    <table>
      <tr><th>Phase</th><th>What it does</th><th>Result</th></tr>
      <tr><td><strong>Pretrain</strong></td><td>Teaches the model how conversation flows by reading dialogue text</td><td><code>data/gpt_v2.pt</code></td></tr>
      <tr><td><strong>Fine-tune</strong></td><td>Teaches the model to answer questions (the <code>Q:</code> / <code>A:</code> format)</td><td><code>data/gpt_v2_ft.pt</code></td></tr>
    </table>
    <p>Run both phases at once:</p>
    <pre><code>python -m brain pipeline run --config configs/pipeline.json</code></pre>
    <div class="warn"><strong>Heads-up:</strong> pretraining takes hours on a laptop CPU. You'll see loss numbers going down — that's good. You can press <kbd>Ctrl+C</kbd> to stop safely; the next run continues where it left off.</div>
  </div></div>

  <h2 data-i18n="step4_h2">Step 4 — Chat with the model</h2>
  <div class="step"><div class="num">4</div><div class="step-body" data-i18n-html="step4_body">
    <p>Start the chat server:</p>
    <pre><code>python -m brain pipeline serve --checkpoint data/gpt_v2_ft.pt --port 8765</code></pre>
    <p>Open <a href="http://127.0.0.1:8765">http://127.0.0.1:8765</a> in your browser and start asking questions.</p>
    <div class="ok"><strong>It's alive!</strong> Your model writes every reply itself — nothing is copied from the internet.</div>
  </div></div>

  <h2 data-i18n="step5_h2">Step 5 — Make it smarter (optional)</h2>
  <div class="step"><div class="num">5</div><div class="step-body" data-i18n-html="step5_body">
    <p>The base model above already works. To make it smarter, turn these levers up:</p>
    <ul>
      <li><strong>More data:</strong> add more dialogue/instruction text to <code>data/dialog_v2.txt</code> or <code>data/alpaca_train.txt</code></li>
      <li><strong>Bigger model:</strong> increase <code>n-layer</code>, <code>n-head</code>, <code>n-embd</code> in <code>configs/pipeline.json</code></li>
      <li><strong>Longer training:</strong> increase <code>max-iters</code> (pretrain) or <code>steps</code> (fine-tune)</li>
      <li><strong>Architecture upgrades:</strong> enable <code>rope</code>, <code>n-kv-heads</code>, or <code>moe</code> in the config</li>
      <li><strong>Self-learning loop:</strong> run <code>python -m brain selflearn step</code> so the model learns from its own verified answers</li>
    </ul>
    <p><a class="btn btn-outline" href="#">Read the full "Making the model smarter" section in README.md</a></p>
  </div></div>

  <h2 data-i18n="code_h2">How the model works — a code tour</h2>
  <p data-i18n-html="code_intro">The model is a single file, <code>brain/model/gpt_model.py</code>. Here are the three most important pieces, with comments that explain what each function and line does.</p>

  <div class="panel">
    <h3 data-i18n="code1_h3">1) The config — the model's blueprints</h3>
    <p class="code-path" data-i18n-html="code1_path">File: <code>brain/model/gpt_model.py</code></p>
    <div data-i18n-html="code1_body">
      <p>Every setting that changes how big or smart the model is lives in one place:</p>
    <pre><code># GPTConfig — the model's blueprints (brain/model/gpt_model.py)
class GPTConfig:
    vocab_size: int = 4096   # how many different "words" it knows
    block_size: int = 256    # max tokens it can look back at once
    n_layer: int = 4         # number of transformer blocks (depth)
    n_head: int = 8          # attention heads per block
    n_embd: int = 256        # width of the "thinking" vector</code></pre>
      <p>Turn these up and the model gets bigger (and slower to train). <code>block_size</code> is memory: how far back it can read in one go.</p>
    </div>
  </div>

  <div class="panel">
    <h3 data-i18n="code2_h3">2) The forward pass — where it "thinks"</h3>
    <p class="code-path" data-i18n-html="code2_path">File: <code>brain/model/gpt_model.py</code> — the <code>GPT.forward</code> method</p>
    <div data-i18n-html="code2_body">
      <p>This function turns input tokens into predictions. It runs every time the model reads text — during training <em>and</em> when you chat.</p>
    <pre><code>def forward(self, idx, targets=None):
    # idx: (B, T) — a batch of B sequences, each T tokens long.
    B, T = idx.shape
    # 1. Look up each token's learned vector table.
    tok = self.token_embedding(idx)          # (B, T, n_embd)
    # 2. Add the position so the model knows which word is where.
    pos = torch.arange(0, T).unsqueeze(0)
    x = tok + self.position_embedding(pos)
    # 3. Run through every transformer block (attention + MLP).
    for block in self.blocks:
        x = block(x)
    # 4. Normalise, then project to a score over every known word.
    x = self.ln_f(x)
    logits = self.lm_head(x)                 # (B, T, vocab_size)
    # 5. If we know the right answer (training), measure how wrong we were.
    if targets is not None:
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                               targets.view(-1))
        return logits, loss
    return logits, None</code></pre>
      <p>The <code>loss</code> is the number training lowers — when it drops, the model's guesses are getting better.</p>
    </div>
  </div>

  <div class="panel">
    <h3 data-i18n="code3_h3">3) generate — how it writes a reply</h3>
    <p class="code-path" data-i18n-html="code3_path">File: <code>brain/model/gpt_model.py</code> — the <code>GPT.generate</code> method</p>
    <div data-i18n-html="code3_body">
      <p>Chatting is a loop: predict one next token, add it, repeat. This is the whole secret behind "it writes each word itself".</p>
    <pre><code>@torch.no_grad()                     # we're predicting, not training
def generate(self, idx, max_new_tokens, temperature=0.8, top_k=None):
    # idx: the prompt as a list of token ids.
    for _ in range(max_new_tokens):         # one new token per step
        # Only feed the last block_size tokens (the window it can see).
        idx_cond = idx[-self.cfg.block_size:]
        logits, _ = self(idx_cond)          # scores for the next token
        logits = logits[:, -1, :]           # we only care about "now"
        # Divide by temperature: low = careful, high = wild/creative.
        logits = logits / max(temperature, 1e-8)
        if top_k is not None:
            # Keep only the top-k candidates, kill the rest.
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")
        probs = torch.softmax(logits, dim=-1)   # scores -> probabilities
        next_id = torch.multinomial(probs, 1)   # sample one token
        idx = torch.cat((idx, next_id), dim=1)  # append and loop again
    return idx[0].tolist()</code></pre>
      <p><code>temperature</code> controls how risky the model is (low = boring but sensible, high = creative but rambling). <code>top_k</code> keeps only the best few choices.</p>
    </div>
  </div>

  <h2 data-i18n="cmds_h2">Key commands — quick reference</h2>
  <div data-i18n-html="cmds_table">
  <table>
    <tr><th>What you want to do</th><th>Command</th></tr>
    <tr><td>Train everything (pretrain + fine-tune)</td><td><code>python -m brain pipeline run --config configs/pipeline.json</code></td></tr>
    <tr><td>Pretrain only</td><td><code>python -m brain pipeline train --config configs/pipeline.json</code></td></tr>
    <tr><td>Fine-tune only</td><td><code>python -m brain pipeline finetune --config configs/pipeline.json</code></td></tr>
    <tr><td>Start the chat server</td><td><code>python -m brain pipeline serve --checkpoint data/gpt_v2_ft.pt --port 8765</code></td></tr>
    <tr><td>Run the tests</td><td><code>python -m pytest</code></td></tr>
    <tr><td>Self-learning step</td><td><code>python -m brain selflearn step</code></td></tr>
  </table>
  </div>

  <h2 data-i18n="files_h2">Where the files live</h2>
  <ul data-i18n-html="files_ul">
    <li><code>configs/pipeline.json</code> — training settings (model size, upgrades, iterations)</li>
    <li><code>data/dialog_v2.txt</code> — the dialogue text the model learns from</li>
    <li><code>data/alpaca_train.txt</code> — question/answer pairs for fine-tuning</li>
    <li><code>data/gpt_v2.pt</code> — the pretrained model checkpoint</li>
    <li><code>data/gpt_v2_ft.pt</code> — the fine-tuned chat model (the one you talk to)</li>
    <li><code>brain/train/train_gpt.py</code> — the training script</li>
    <li><code>brain/view/chat_server.py</code> — the chat page you're using now</li>
  </ul>

  <footer data-i18n-html="footer">
    MedaLM — a language brain trained on this computer. <br>
    Questions? Open an issue on GitHub or ask in the chat.
  </footer>
</div>
<script>
const I18N = {
  en: {
    title: "MedaLM — how to train your language brain",
    h1: "How to train your language brain",
    subtitle: "A step-by-step guide for students — no prior experience required.",
    what_h2: "What is MedaLM?",
    what_body: "<p>MedaLM is a small language model (a \"brain\") that you train on your own computer. It reads text, learns from examples, and then writes replies to your questions — all offline, no internet.</p><p>The model we train here is based on <strong>GPT-2</strong>, the same architecture behind many modern AI assistants. It is small enough to train on a laptop's CPU.</p>",
    need_h2: "What you need",
    need_ul: "<li>Python 3.8 or newer installed</li><li>pip (comes with Python)</li><li>Around 2–4 GB of free disk space</li><li>Patience — training takes minutes to hours depending on your computer</li>",
    need_note: "<strong>No GPU required.</strong> Everything runs on CPU. If you have an NVIDIA GPU with CUDA, PyTorch will use it automatically and train faster.",
    step1_h2: "Step 1 — Get the code",
    step1_body: "<p>Download the project and enter its folder:</p><pre><code>git clone https://github.com/MEDA-KS/medalm.git\ncd medalm</code></pre><p>Install the dependencies:</p><pre><code>pip install -r requirements.txt</code></pre><p>This installs <code>numpy</code> and <code>torch</code> (PyTorch).</p>",
    step2_h2: "Step 2 — Check the install",
    step2_body: "<p>Run the tests to make sure everything works:</p><pre><code>python -m pytest</code></pre><p>You should see the tests pass (about 72 tests). If something fails, tell us — don't skip this step.</p>",
    step3_h2: "Step 3 — Train the model",
    step3_body: "<p>Training happens in two phases, all from one config file:</p><table><tr><th>Phase</th><th>What it does</th><th>Result</th></tr><tr><td><strong>Pretrain</strong></td><td>Teaches the model how conversation flows by reading dialogue text</td><td><code>data/gpt_v2.pt</code></td></tr><tr><td><strong>Fine-tune</strong></td><td>Teaches the model to answer questions (the <code>Q:</code> / <code>A:</code> format)</td><td><code>data/gpt_v2_ft.pt</code></td></tr></table><p>Run both phases at once:</p><pre><code>python -m brain pipeline run --config configs/pipeline.json</code></pre><div class=\"warn\"><strong>Heads-up:</strong> pretraining takes hours on a laptop CPU. You'll see loss numbers going down — that's good. You can press <kbd>Ctrl+C</kbd> to stop safely; the next run continues where it left off.</div>",
    step4_h2: "Step 4 — Chat with the model",
    step4_body: "<p>Start the chat server:</p><pre><code>python -m brain pipeline serve --checkpoint data/gpt_v2_ft.pt --port 8765</code></pre><p>Open <a href='http://127.0.0.1:8765'>http://127.0.0.1:8765</a> in your browser and start asking questions.</p><div class=\"ok\"><strong>It's alive!</strong> Your model writes every reply itself — nothing is copied from the internet.</div>",
    step5_h2: "Step 5 — Make it smarter (optional)",
    step5_body: "<p>The base model above already works. To make it smarter, turn these levers up:</p><ul><li><strong>More data:</strong> add more dialogue/instruction text to <code>data/dialog_v2.txt</code> or <code>data/alpaca_train.txt</code></li><li><strong>Bigger model:</strong> increase <code>n-layer</code>, <code>n-head</code>, <code>n-embd</code> in <code>configs/pipeline.json</code></li><li><strong>Longer training:</strong> increase <code>max-iters</code> (pretrain) or <code>steps</code> (fine-tune)</li><li><strong>Architecture upgrades:</strong> enable <code>rope</code>, <code>n-kv-heads</code>, or <code>moe</code> in the config</li><li><strong>Self-learning loop:</strong> run <code>python -m brain selflearn step</code> so the model learns from its own verified answers</li></ul><p><a class=\"btn btn-outline\" href=\"#\">Read the full \"Making the model smarter\" section in README.md</a></p>",
    code_h2: "How the model works — a code tour",
    code_intro: "The model is a single file, <code>brain/model/gpt_model.py</code>. Here are the three most important pieces, with comments that explain what each function and line does.",
    code1_h3: "1) The config — the model's blueprints",
    code1_path: "File: <code>brain/model/gpt_model.py</code>",
    code1_body: "<p>Every setting that changes how big or smart the model is lives in one place:</p><pre><code># GPTConfig — the model's blueprints (brain/model/gpt_model.py)\nclass GPTConfig:\n    vocab_size: int = 4096   # how many different \"words\" it knows\n    block_size: int = 256    # max tokens it can look back at once\n    n_layer: int = 4         # number of transformer blocks (depth)\n    n_head: int = 8          # attention heads per block\n    n_embd: int = 256        # width of the \"thinking\" vector</code></pre><p>Turn these up and the model gets bigger (and slower to train). <code>block_size</code> is memory: how far back it can read in one go.</p>",
    code2_h3: "2) The forward pass — where it \"thinks\"",
    code2_path: "File: <code>brain/model/gpt_model.py</code> — the <code>GPT.forward</code> method",
    code2_body: "<p>This function turns input tokens into predictions. It runs every time the model reads text — during training <em>and</em> when you chat.</p><pre><code>def forward(self, idx, targets=None):\n    # idx: (B, T) — a batch of B sequences, each T tokens long.\n    B, T = idx.shape\n    # 1. Look up each token's learned vector table.\n    tok = self.token_embedding(idx)          # (B, T, n_embd)\n    # 2. Add the position so the model knows which word is where.\n    pos = torch.arange(0, T).unsqueeze(0)\n    x = tok + self.position_embedding(pos)\n    # 3. Run through every transformer block (attention + MLP).\n    for block in self.blocks:\n        x = block(x)\n    # 4. Normalise, then project to a score over every known word.\n    x = self.ln_f(x)\n    logits = self.lm_head(x)                 # (B, T, vocab_size)\n    # 5. If we know the right answer (training), measure how wrong we were.\n    if targets is not None:\n        loss = F.cross_entropy(logits.view(-1, logits.size(-1)),\n                               targets.view(-1))\n        return logits, loss\n    return logits, None</code></pre><p>The <code>loss</code> is the number training lowers — when it drops, the model's guesses are getting better.</p>",
    code3_h3: "3) generate — how it writes a reply",
    code3_path: "File: <code>brain/model/gpt_model.py</code> — the <code>GPT.generate</code> method",
    code3_body: "<p>Chatting is a loop: predict one next token, add it, repeat. This is the whole secret behind \"it writes each word itself\".</p><pre><code>@torch.no_grad()                     # we're predicting, not training\ndef generate(self, idx, max_new_tokens, temperature=0.8, top_k=None):\n    # idx: the prompt as a list of token ids.\n    for _ in range(max_new_tokens):         # one new token per step\n        # Only feed the last block_size tokens (the window it can see).\n        idx_cond = idx[-self.cfg.block_size:]\n        logits, _ = self(idx_cond)          # scores for the next token\n        logits = logits[:, -1, :]           # we only care about \"now\"\n        # Divide by temperature: low = careful, high = wild/creative.\n        logits = logits / max(temperature, 1e-8)\n        if top_k is not None:\n            # Keep only the top-k candidates, kill the rest.\n            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))\n            logits[logits < v[:, [-1]]] = float(\"-inf\")\n        probs = torch.softmax(logits, dim=-1)   # scores -> probabilities\n        next_id = torch.multinomial(probs, 1)   # sample one token\n        idx = torch.cat((idx, next_id), dim=1)  # append and loop again\n    return idx[0].tolist()</code></pre><p><code>temperature</code> controls how risky the model is (low = boring but sensible, high = creative but rambling). <code>top_k</code> keeps only the best few choices.</p>",
    cmds_h2: "Key commands — quick reference",
    cmds_table: "<table><tr><th>What you want to do</th><th>Command</th></tr><tr><td>Train everything (pretrain + fine-tune)</td><td><code>python -m brain pipeline run --config configs/pipeline.json</code></td></tr><tr><td>Pretrain only</td><td><code>python -m brain pipeline train --config configs/pipeline.json</code></td></tr><tr><td>Fine-tune only</td><td><code>python -m brain pipeline finetune --config configs/pipeline.json</code></td></tr><tr><td>Start the chat server</td><td><code>python -m brain pipeline serve --checkpoint data/gpt_v2_ft.pt --port 8765</code></td></tr><tr><td>Run the tests</td><td><code>python -m pytest</code></td></tr><tr><td>Self-learning step</td><td><code>python -m brain selflearn step</code></td></tr></table>",
    files_h2: "Where the files live",
    files_ul: "<li><code>configs/pipeline.json</code> — training settings (model size, upgrades, iterations)</li><li><code>data/dialog_v2.txt</code> — the dialogue text the model learns from</li><li><code>data/alpaca_train.txt</code> — question/answer pairs for fine-tuning</li><li><code>data/gpt_v2.pt</code> — the pretrained model checkpoint</li><li><code>data/gpt_v2_ft.pt</code> — the fine-tuned chat model (the one you talk to)</li><li><code>brain/train/train_gpt.py</code> — the training script</li><li><code>brain/view/chat_server.py</code> — the chat page you're using now</li>",
    footer: "MedaLM — a language brain trained on this computer. <br>Questions? Open an issue on GitHub or ask in the chat.",
    back: "← back to chat", switch_lang: "switch language"
  },
  sq: {
    title: "MedaLM — si ta stërvitësh trurin tënd",
    h1: "Si ta stërvitësh trurin tënd gjuhësor",
    subtitle: "Udhëzues hap pas hapi për studentë — nuk kërkohet përvojë paraprake.",
    what_h2: "Çfarë është MedaLM?",
    what_body: "<p>MedaLM është një model gjuhësor i vogël (një \"tru\") që e stërvit në kompjuterin tënd. Ai lexon tekst, mëson shembuj, dhe pastaj shkruan përgjigje për pyetjet e tua — gjithçka oflajn, pa internet.</p><p>Modeli që stërvitim këtu bazohet në <strong>GPT-2</strong>, e njëjta arkitekturë që qëndron pas shumë asistentëve modernë të AI-së. Është mjaft i vogël për t'u stërvitur në CPU-në e një laptopi.</p>",
    need_h2: "Çfarë të duhet",
    need_ul: "<li>Python 3.8 ose më i ri i instaluar</li><li>pip (vjen bashkë me Python)</li><li>Rreth 2–4 GB hapësirë të lirë në disk</li><li>Durim — stërvitja zgjat nga minuta në orë, varësisht nga kompjuteri</li>",
    need_note: "<strong>Nuk nevojitet GPU.</strong> Gjithçka punon në CPU. Nëse ke një GPU NVIDIA me CUDA, PyTorch do ta përdorë automatikisht dhe do të stërvitë më shpejt.",
    step1_h2: "Hapi 1 — Merr kodin",
    step1_body: "<p>Shkarko projektin dhe futu në dosjen e tij:</p><pre><code>git clone https://github.com/MEDA-KS/medalm.git\ncd medalm</code></pre><p>Instalo varësitë:</p><pre><code>pip install -r requirements.txt</code></pre><p>Kjo instalon <code>numpy</code> dhe <code>torch</code> (PyTorch).</p>",
    step2_h2: "Hapi 2 — Kontrollo instalimin",
    step2_body: "<p>Ekzekuto testet për t'u siguruar që gjithçka punon:</p><pre><code>python -m pytest</code></pre><p>Duhet të shohësh testet që kalojnë (rreth 72 teste). Nëse diçka dështon, na thuaj — mos e kalo këtë hap.</p>",
    step3_h2: "Hapi 3 — Stërvit modelin",
    step3_body: "<p>Stërvitja ndodh në dy faza, të gjitha nga një skedar konfigurimi:</p><table><tr><th>Faza</th><th>Çfarë bën</th><th>Rezultati</th></tr><tr><td><strong>Pretrain</strong></td><td>I mëson modelit si rrjedh biseda duke lexuar tekst dialogësh</td><td><code>data/gpt_v2.pt</code></td></tr><tr><td><strong>Fine-tune</strong></td><td>I mëson modelit të përgjigjet në pyetje (format <code>Q:</code> / <code>A:</code>)</td><td><code>data/gpt_v2_ft.pt</code></td></tr></table><p>Ekzekuto të dyja fazat njëherësh:</p><pre><code>python -m brain pipeline run --config configs/pipeline.json</code></pre><div class=\"warn\"><strong>Kujdes:</strong> pretrain zgjat orë të tëra në CPU të laptopit. Do të shohësh numrat e loss-it që zbresin — kjo është mirë. Mund të shtypësh <kbd>Ctrl+C</kbd> për ta ndalur pa rrezik; vrapimi tjetër vazhdon aty ku mbeti.</div>",
    step4_h2: "Hapi 4 — Bisedo me modelin",
    step4_body: "<p>Nis serverin e bisedës:</p><pre><code>python -m brain pipeline serve --checkpoint data/gpt_v2_ft.pt --port 8765</code></pre><p>Hap <a href='http://127.0.0.1:8765'>http://127.0.0.1:8765</a> në shfletues dhe fillo të bësh pyetje.</p><div class=\"ok\"><strong>Është gjallë!</strong> Modeli yt e shkruan vetë çdo përgjigje — asgjë nuk kopjohet nga interneti.</div>",
    step5_h2: "Hapi 5 — Bëje më të zgjuar (opsionale)",
    step5_body: "<p>Modeli bazë më sipër tashmë punon. Për ta bërë më të zgjuar, shto këto leva:</p><ul><li><strong>Më shumë të dhëna:</strong> shto më shumë tekst dialogësh/udhëzimesh te <code>data/dialog_v2.txt</code> ose <code>data/alpaca_train.txt</code></li><li><strong>Model më i madh:</strong> rrit <code>n-layer</code>, <code>n-head</code>, <code>n-embd</code> te <code>configs/pipeline.json</code></li><li><strong>Stërvitje më e gjatë:</strong> rrit <code>max-iters</code> (pretrain) ose <code>steps</code> (fine-tune)</li><li><strong>Përmirësime arkitekture:</strong> aktivizo <code>rope</code>, <code>n-kv-heads</code>, ose <code>moe</code> te config</li><li><strong>Laku i vetë-mësimit:</strong> ekzekuto <code>python -m brain selflearn step</code> që modeli të mësohet vetë nga përgjigjet e verifikuara</li></ul><p><a class=\"btn btn-outline\" href=\"#\">Lexo seksionin e plotë \"Making the model smarter\" në README.md</a></p>",
    code_h2: "Si punon modeli — tur kodi",
    code_intro: "Modeli është një skedar i vetëm, <code>brain/model/gpt_model.py</code>. Këtu janë tri pjesët më të rëndësishme, me komente që shpjegojnë çfarë bën secili funksion dhe rresht.",
    code1_h3: "1) Konfigurimi — planet e modelit",
    code1_path: "Skedari: <code>brain/model/gpt_model.py</code>",
    code1_body: "<p>Çdo cilësim që ndryshon sa i madh apo i zgjuar është modeli jeton në një vend të vetëm:</p><pre><code># GPTConfig — planet e modelit (brain/model/gpt_model.py)\nclass GPTConfig:\n    vocab_size: int = 4096   # sa \"fjalë\" të ndryshme njeh\n    block_size: int = 256    # tokenet maksimale që mund t'i shohë prapa\n    n_layer: int = 4         # numri i blloqeve transformer (thellësia)\n    n_head: int = 8          # kokat e vëmendjes për çdo bllok\n    n_embd: int = 256        # gjerësia e vektorit të \"mendimit\"</code></pre><p>Rriti këto dhe modeli bëhet më i madh (dhe më i ngadalshëm për t'u stërvitur). <code>block_size</code> është memorja: sa larg pas mund të lexojë brenda një herë.</p>",
    code2_h3: "2) Forward pass — aty ku \"mendon\"",
    code2_path: "Skedari: <code>brain/model/gpt_model.py</code> — metoda <code>GPT.forward</code>",
    code2_body: "<p>Ky funksion i kthen tokenet hyrëse në parashikime. Ai ekzekutohet çdo herë që modeli lexon tekst — gjatë stërvitjes <em>dhe</em> kur bisedon.</p><pre><code>def forward(self, idx, targets=None):\n    # idx: (B, T) — një grup prej B sekuencash, secila T tokenë.\n    B, T = idx.shape\n    # 1. Shiko tabelën e vektorëve të mësuar për çdo token.\n    tok = self.token_embedding(idx)          # (B, T, n_embd)\n    # 2. Shto pozicionin që modeli të dijë cila fjalë është ku.\n    pos = torch.arange(0, T).unsqueeze(0)\n    x = tok + self.position_embedding(pos)\n    # 3. Kalo nëpër çdo bllok transformer (vëmendje + MLP).\n    for block in self.blocks:\n        x = block(x)\n    # 4. Normalizo, pastaj projekto në pikë mbi çdo fjalë të njohur.\n    x = self.ln_f(x)\n    logits = self.lm_head(x)                 # (B, T, vocab_size)\n    # 5. Nëse e dimë përgjigjen e saktë (stërvitje), mas sa gabuam.\n    if targets is not None:\n        loss = F.cross_entropy(logits.view(-1, logits.size(-1)),\n                               targets.view(-1))\n        return logits, loss\n    return logits, None</code></pre><p><code>loss</code>-i është numri që stërvitja ul — kur bie, hamendjet e modelit po përmirësohen.</p>",
    code3_h3: "3) generate — si e shkruan një përgjigje",
    code3_path: "Skedari: <code>brain/model/gpt_model.py</code> — metoda <code>GPT.generate</code>",
    code3_body: "<p>Biseda është një lak: parashiko një token tjetër, shtoje, përsërite. Ky është i gjithë sekreti pas \"e shkruan vetë çdo fjalë\".</p><pre><code>@torch.no_grad()                     # po parashikojmë, jo po stërvitim\ndef generate(self, idx, max_new_tokens, temperature=0.8, top_k=None):\n    # idx: pyetja si listë të id-ve të tokenëve.\n    for _ in range(max_new_tokens):         # një token i ri për çdo hap\n        # Jep vetëm tokenet e fundit block_size (dritarja që sheh).\n        idx_cond = idx[-self.cfg.block_size:]\n        logits, _ = self(idx_cond)          # pikët për tokenin tjetër\n        logits = logits[:, -1, :]           # na intereson vetëm \"tani\"\n        # Pjesto me temperature: i ulët = i kujdesshëm, i lartë = krijues.\n        logits = logits / max(temperature, 1e-8)\n        if top_k is not None:\n            # Mbaj vetëm top-k kandidatët, elimino pjesën tjetër.\n            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))\n            logits[logits < v[:, [-1]]] = float(\"-inf\")\n        probs = torch.softmax(logits, dim=-1)   # pikë -> probabilitete\n        next_id = torch.multinomial(probs, 1)   # merr një token mostër\n        idx = torch.cat((idx, next_id), dim=1)  # shtoje dhe përsërite\n    return idx[0].tolist()</code></pre><p><code>temperature</code> kontrollon sa i rrezikshëm është modeli (i ulët = i mërzitshëm por i arsyeshëm, i lartë = krijues por që rrëshqet). <code>top_k</code> mban vetëm zgjedhjet më të mira.</p>",
    cmds_h2: "Komandat kryesore — tabelë përmbledhëse",
    cmds_table: "<table><tr><th>Çfarë dëshiron të bësh</th><th>Komanda</th></tr><tr><td>Stërvit gjithçka (pretrain + fine-tune)</td><td><code>python -m brain pipeline run --config configs/pipeline.json</code></td></tr><tr><td>Vetëm pretrain</td><td><code>python -m brain pipeline train --config configs/pipeline.json</code></td></tr><tr><td>Vetëm fine-tune</td><td><code>python -m brain pipeline finetune --config configs/pipeline.json</code></td></tr><tr><td>Nis serverin e bisedës</td><td><code>python -m brain pipeline serve --checkpoint data/gpt_v2_ft.pt --port 8765</code></td></tr><tr><td>Ekzekuto testet</td><td><code>python -m pytest</code></td></tr><tr><td>Hapi i vetë-mësimit</td><td><code>python -m brain selflearn step</code></td></tr></table>",
    files_h2: "Ku ndodhen skedarët",
    files_ul: "<li><code>configs/pipeline.json</code> — cilësimet e stërvitjes (madhësia e modelit, përmirësimet, iteracionet)</li><li><code>data/dialog_v2.txt</code> — teksti i dialogëve nga i cili mëson modeli</li><li><code>data/alpaca_train.txt</code> — çiftet pyetje/përgjigje për fine-tune</li><li><code>data/gpt_v2.pt</code> — pikë-kontrolli i modelit të pretrainuar</li><li><code>data/gpt_v2_ft.pt</code> — modeli i bisedës pas fine-tune (ai me të cilin flet)</li><li><code>brain/train/train_gpt.py</code> — skripti i stërvitjes</li><li><code>brain/view/chat_server.py</code> — faqja e bisedës që po përdor tani</li>",
    footer: "MedaLM — një tru gjuhësor i stërvitur në këtë kompjuter. <br>Keni pyetje? Hap një issue në GitHub ose pyet në chat.",
    back: "← kthehu te chat", switch_lang: "ndërro gjuhën"
  },
  de: {
    title: "MedaLM — so trainierst du dein Sprachgehirn",
    h1: "So trainierst du dein Sprachgehirn",
    subtitle: "Eine Schritt-für-Schritt-Anleitung für Studierende — keine Vorkenntnisse nötig.",
    what_h2: "Was ist MedaLM?",
    what_body: "<p>MedaLM ist ein kleines Sprachmodell (ein „Gehirn\"), das du auf deinem eigenen Computer trainierst. Es liest Text, lernt aus Beispielen und schreibt dann Antworten auf deine Fragen — alles offline, ohne Internet.</p><p>Das Modell, das wir hier trainieren, basiert auf <strong>GPT-2</strong>, derselben Architektur, die hinter vielen modernen KI-Assistenten steckt. Es ist klein genug, um auf der CPU eines Laptops trainiert zu werden.</p>",
    need_h2: "Was du brauchst",
    need_ul: "<li>Python 3.8 oder neuer installiert</li><li>pip (kommt mit Python)</li><li>Etwa 2–4 GB freier Speicherplatz</li><li>Geduld — das Training dauert je nach Computer Minuten bis Stunden</li>",
    need_note: "<strong>Keine GPU nötig.</strong> Alles läuft auf der CPU. Wenn du eine NVIDIA-GPU mit CUDA hast, nutzt PyTorch sie automatisch und trainiert schneller.",
    step1_h2: "Schritt 1 — Code holen",
    step1_body: "<p>Lade das Projekt herunter und wechsle in seinen Ordner:</p><pre><code>git clone https://github.com/MEDA-KS/medalm.git\ncd medalm</code></pre><p>Installiere die Abhängigkeiten:</p><pre><code>pip install -r requirements.txt</code></pre><p>Das installiert <code>numpy</code> und <code>torch</code> (PyTorch).</p>",
    step2_h2: "Schritt 2 — Installation prüfen",
    step2_body: "<p>Führe die Tests aus, um sicherzugehen, dass alles funktioniert:</p><pre><code>python -m pytest</code></pre><p>Du solltest sehen, dass die Tests bestehen (etwa 72 Tests). Wenn etwas fehlschlägt, sag uns Bescheid — überspringe diesen Schritt nicht.</p>",
    step3_h2: "Schritt 3 — Modell trainieren",
    step3_body: "<p>Das Training läuft in zwei Phasen, alles aus einer Konfigurationsdatei:</p><table><tr><th>Phase</th><th>Was sie tut</th><th>Ergebnis</th></tr><tr><td><strong>Pretrain</strong></td><td>Bringt dem Modell bei, wie Gespräche fließen, indem es Dialogtext liest</td><td><code>data/gpt_v2.pt</code></td></tr><tr><td><strong>Fine-tune</strong></td><td>Bringt dem Modell bei, Fragen zu beantworten (das <code>Q:</code> / <code>A:</code>-Format)</td><td><code>data/gpt_v2_ft.pt</code></td></tr></table><p>Führe beide Phasen auf einmal aus:</p><pre><code>python -m brain pipeline run --config configs/pipeline.json</code></pre><div class=\"warn\"><strong>Hinweis:</strong> Das Pretraining dauert auf einer Laptop-CPU Stunden. Du siehst die Verlustwerte sinken — das ist gut. Du kannst mit <kbd>Ctrl+C</kbd> sicher stoppen; der nächste Lauf macht dort weiter, wo er aufgehört hat.</div>",
    step4_h2: "Schritt 4 — Mit dem Modell chatten",
    step4_body: "<p>Starte den Chat-Server:</p><pre><code>python -m brain pipeline serve --checkpoint data/gpt_v2_ft.pt --port 8765</code></pre><p>Öffne <a href='http://127.0.0.1:8765'>http://127.0.0.1:8765</a> in deinem Browser und stelle Fragen.</p><div class=\"ok\"><strong>Es lebt!</strong> Dein Modell schreibt jede Antwort selbst — nichts wird aus dem Internet kopiert.</div>",
    step5_h2: "Schritt 5 — Schlauer machen (optional)",
    step5_body: "<p>Das Basismodell oben funktioniert bereits. Um es schlauer zu machen, dreh diese Hebel hoch:</p><ul><li><strong>Mehr Daten:</strong> füge mehr Dialog-/Anweisungstext zu <code>data/dialog_v2.txt</code> oder <code>data/alpaca_train.txt</code> hinzu</li><li><strong>Größeres Modell:</strong> erhöhe <code>n-layer</code>, <code>n-head</code>, <code>n-embd</code> in <code>configs/pipeline.json</code></li><li><strong>Längeres Training:</strong> erhöhe <code>max-iters</code> (Pretrain) oder <code>steps</code> (Fine-tune)</li><li><strong>Architektur-Upgrades:</strong> aktiviere <code>rope</code>, <code>n-kv-heads</code> oder <code>moe</code> in der Konfiguration</li><li><strong>Selbstlern-Schleife:</strong> führe <code>python -m brain selflearn step</code> aus, damit das Modell aus seinen eigenen verifizierten Antworten lernt</li></ul><p><a class=\"btn btn-outline\" href=\"#\">Lies den vollständigen Abschnitt „Making the model smarter\" in README.md</a></p>",
    code_h2: "Wie das Modell funktioniert — eine Code-Tour",
    code_intro: "Das Modell ist eine einzige Datei, <code>brain/model/gpt_model.py</code>. Hier sind die drei wichtigsten Teile, mit Kommentaren, die erklären, was jede Funktion und Zeile tut.",
    code1_h3: "1) Die Konfiguration — die Baupläne des Modells",
    code1_path: "Datei: <code>brain/model/gpt_model.py</code>",
    code1_body: "<p>Jede Einstellung, die ändert, wie groß oder schlau das Modell ist, lebt an einem Ort:</p><pre><code># GPTConfig — die Baupläne des Modells (brain/model/gpt_model.py)\nclass GPTConfig:\n    vocab_size: int = 4096   # wie viele verschiedene „Wörter\" es kennt\n    block_size: int = 256    # max. Tokens, die es auf einmal zurückblicken kann\n    n_layer: int = 4         # Anzahl der Transformer-Blöcke (Tiefe)\n    n_head: int = 8          # Aufmerksamkeitsköpfe pro Block\n    n_embd: int = 256        # Breite des „Denk\"-Vektors</code></pre><p>Dreh diese hoch und das Modell wird größer (und langsamer zu trainieren). <code>block_size</code> ist das Gedächtnis: wie weit es in einem Zug zurücklesen kann.</p>",
    code2_h3: "2) Der Forward-Pass — wo es „denkt\"",
    code2_path: "Datei: <code>brain/model/gpt_model.py</code> — die Methode <code>GPT.forward</code>",
    code2_body: "<p>Diese Funktion verwandelt Eingabe-Tokens in Vorhersagen. Sie läuft jedes Mal, wenn das Modell Text liest — beim Training <em>und</em> wenn du chattest.</p><pre><code>def forward(self, idx, targets=None):\n    # idx: (B, T) — ein Batch aus B Sequenzen, jede T Tokens lang.\n    B, T = idx.shape\n    # 1. Schlage die gelernte Vektortabelle jedes Tokens nach.\n    tok = self.token_embedding(idx)          # (B, T, n_embd)\n    # 2. Füge die Position hinzu, damit das Modell weiß, welches Wort wo ist.\n    pos = torch.arange(0, T).unsqueeze(0)\n    x = tok + self.position_embedding(pos)\n    # 3. Laufe durch jeden Transformer-Block (Aufmerksamkeit + MLP).\n    for block in self.blocks:\n        x = block(x)\n    # 4. Normalisiere, dann projiziere auf einen Score über jedes bekannte Wort.\n    x = self.ln_f(x)\n    logits = self.lm_head(x)                 # (B, T, vocab_size)\n    # 5. Wenn wir die richtige Antwort kennen (Training), miss, wie falsch wir lagen.\n    if targets is not None:\n        loss = F.cross_entropy(logits.view(-1, logits.size(-1)),\n                               targets.view(-1))\n        return logits, loss\n    return logits, None</code></pre><p>Der <code>loss</code> ist die Zahl, die das Training senkt — wenn sie fällt, werden die Schätzungen des Modells besser.</p>",
    code3_h3: "3) generate — wie es eine Antwort schreibt",
    code3_path: "Datei: <code>brain/model/gpt_model.py</code> — die Methode <code>GPT.generate</code>",
    code3_body: "<p>Chatten ist eine Schleife: sag das nächste Token voraus, füge es hinzu, wiederhole. Das ist das ganze Geheimnis hinter „es schreibt jedes Wort selbst\".</p><pre><code>@torch.no_grad()                     # wir sagen voraus, trainieren nicht\ndef generate(self, idx, max_new_tokens, temperature=0.8, top_k=None):\n    # idx: der Prompt als Liste von Token-IDs.\n    for _ in range(max_new_tokens):         # ein neues Token pro Schritt\n        # Füttere nur die letzten block_size Tokens (das Fenster, das es sieht).\n        idx_cond = idx[-self.cfg.block_size:]\n        logits, _ = self(idx_cond)          # Scores für das nächste Token\n        logits = logits[:, -1, :]           # uns interessiert nur „jetzt\"\n        # Teile durch temperature: niedrig = vorsichtig, hoch = wild/kreativ.\n        logits = logits / max(temperature, 1e-8)\n        if top_k is not None:\n            # Behalte nur die top-k Kandidaten, lösche den Rest.\n            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))\n            logits[logits < v[:, [-1]]] = float(\"-inf\")\n        probs = torch.softmax(logits, dim=-1)   # Scores -> Wahrscheinlichkeiten\n        next_id = torch.multinomial(probs, 1)   # ziehe ein Token als Stichprobe\n        idx = torch.cat((idx, next_id), dim=1)  # hänge an und wiederhole\n    return idx[0].tolist()</code></pre><p><code>temperature</code> steuert, wie riskant das Modell ist (niedrig = langweilig aber vernünftig, hoch = kreativ aber abschweifend). <code>top_k</code> behält nur die besten paar Auswahlmöglichkeiten.</p>",
    cmds_h2: "Wichtige Befehle — Kurzreferenz",
    cmds_table: "<table><tr><th>Was du tun willst</th><th>Befehl</th></tr><tr><td>Alles trainieren (Pretrain + Fine-tune)</td><td><code>python -m brain pipeline run --config configs/pipeline.json</code></td></tr><tr><td>Nur Pretrain</td><td><code>python -m brain pipeline train --config configs/pipeline.json</code></td></tr><tr><td>Nur Fine-tune</td><td><code>python -m brain pipeline finetune --config configs/pipeline.json</code></td></tr><tr><td>Chat-Server starten</td><td><code>python -m brain pipeline serve --checkpoint data/gpt_v2_ft.pt --port 8765</code></td></tr><tr><td>Tests ausführen</td><td><code>python -m pytest</code></td></tr><tr><td>Selbstlern-Schritt</td><td><code>python -m brain selflearn step</code></td></tr></table>",
    files_h2: "Wo die Dateien liegen",
    files_ul: "<li><code>configs/pipeline.json</code> — Trainingseinstellungen (Modellgröße, Upgrades, Iterationen)</li><li><code>data/dialog_v2.txt</code> — der Dialogtext, aus dem das Modell lernt</li><li><code>data/alpaca_train.txt</code> — Frage/Antwort-Paare für das Fine-Tuning</li><li><code>data/gpt_v2.pt</code> — der vortrainierte Modell-Checkpoint</li><li><code>data/gpt_v2_ft.pt</code> — das feingetunte Chat-Modell (das, mit dem du sprichst)</li><li><code>brain/train/train_gpt.py</code> — das Trainingsskript</li><li><code>brain/view/chat_server.py</code> — die Chat-Seite, die du gerade nutzt</li>",
    footer: "MedaLM — ein auf diesem Computer trainiertes Sprachgehirn. <br>Fragen? Öffne ein Issue auf GitHub oder frag im Chat.",
    back: "← zurück zum Chat", switch_lang: "Sprache wechseln"
  }
};
const LANG_KEY = 'medalm-lang';
function curLang() { return localStorage.getItem(LANG_KEY) || 'en'; }
function applyLang(l) {
  document.documentElement.lang = l;
  document.querySelectorAll('[data-i18n]').forEach(e => { const k = e.getAttribute('data-i18n'); if (k in I18N[l]) e.textContent = I18N[l][k]; });
  document.querySelectorAll('[data-i18n-html]').forEach(e => { const k = e.getAttribute('data-i18n-html'); if (k in I18N[l]) e.innerHTML = I18N[l][k]; });
  document.querySelectorAll('[data-i18n-title]').forEach(e => { const k = e.getAttribute('data-i18n-title'); if (k in I18N[l]) e.title = I18N[l][k]; });
  const FLAGS = { en: '\u{1F1EC}\u{1F1E7}', sq: '\u{1F1E6}\u{1F1F1}', de: '\u{1F1E9}\u{1F1EA}' };
  const lf = document.getElementById('langflag'); if (lf) lf.textContent = FLAGS[l] || FLAGS.en;
  document.querySelectorAll('.langopt').forEach(o => o.classList.toggle('active', o.getAttribute('data-lang') === l));
}
function toggleLangMenu(e) {
  e.stopPropagation();
  const sel = document.getElementById('langsel'), menu = document.getElementById('langmenu');
  const open = !menu.hidden;
  menu.hidden = open;
  sel.classList.toggle('open', !open);
  document.getElementById('langbtn').setAttribute('aria-expanded', String(!open));
}
function pickLang(l) {
  document.getElementById('langmenu').hidden = true;
  document.getElementById('langsel').classList.remove('open');
  document.getElementById('langbtn').setAttribute('aria-expanded', 'false');
  setLang(l);
}
document.addEventListener('click', e => {
  const sel = document.getElementById('langsel');
  if (sel && !sel.contains(e.target)) {
    document.getElementById('langmenu').hidden = true;
    sel.classList.remove('open');
    document.getElementById('langbtn').setAttribute('aria-expanded', 'false');
  }
});
function setLang(l) { localStorage.setItem(LANG_KEY, l); applyLang(l); }
applyLang(curLang());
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
            if self.path == "/doc":
                body = DOC_PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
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
