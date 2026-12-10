"""LabAI - Windows window. The brain (RAG, research, memory, graph, tools) runs in Ubuntu/WSL at localhost:9000."""
import json
import os
import re
import subprocess
import threading
import time
import webbrowser
from pathlib import Path
from tkinter import filedialog

import customtkinter as ctk
import requests
from tkinterdnd2 import DND_FILES, TkinterDnD

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
API = "http://127.0.0.1:9000"   # IPv4: the service listens on 127.0.0.1 only; Windows "localhost" tries ::1 first
URL_RE = re.compile(r"https?://[^\s\)\]>\"']+")
VAULT_WIN = str(HERE / "vault")
EXTS = (".pdf", ".docx", ".xlsx", ".xls", ".csv", ".tsv", ".txt", ".md",
        ".py", ".ipynb", ".toml", ".cfg", ".yaml", ".yml", ".json", ".sh")


def backend_status():
    try:
        return requests.get(f"{API}/status", timeout=2).json()
    except Exception:
        return None


def start_backend():
    cmd = (f'{CFG["home"]}/labai/.venv-rag/bin/python '
           f'{CFG["home"]}/labai/app/labai_service.py')
    return subprocess.Popen(["wsl.exe", "-d", CFG["distro"], "--", "bash", "-lc", cmd],
                            creationflags=subprocess.CREATE_NO_WINDOW)


def wsl_win_path(linux_path):
    vault_linux = f"{CFG['home']}/labai/vault"
    if linux_path.startswith(vault_linux):
        return VAULT_WIN + linux_path[len(vault_linux):].replace("/", "\\")
    return rf"\\wsl.localhost\{CFG['distro']}" + linux_path.replace("/", "\\")


class LabAI(ctk.CTk, TkinterDnD.DnDWrapper):
    def __init__(self):
        super().__init__()
        self.TkdndVersion = TkinterDnD._require(self)
        self.title("LabAI")
        self.geometry("1040x760")
        ctk.set_appearance_mode("dark")
        self.proc = None
        self.link_id = 0
        self.last_files = []
        self.code_mode = False

        top = ctk.CTkFrame(self)
        top.pack(fill="x", padx=12, pady=(12, 6))
        self.add_btn = ctk.CTkButton(top, text="Add files", width=120, command=self.add_documents)
        self.add_btn.pack(side="left", padx=(8, 4), pady=8)
        self.research_btn = ctk.CTkButton(top, text="Research", width=100, command=self.start_research)
        self.research_btn.pack(side="left", padx=4, pady=8)
        self.deep_on = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(top, text="full texts", variable=self.deep_on).pack(side="left", padx=6)
        self.level = ctk.CTkOptionMenu(top, width=130,
                                       values=["quick", "thorough", "exhaustive", "overnight"])
        self.level.set("quick")
        self.level.pack(side="left", padx=4)
        self.graph_btn = ctk.CTkButton(top, text="Graph", width=70, command=self.build_graph)
        self.graph_btn.pack(side="left", padx=4)
        ctk.CTkButton(top, text="Reports", width=80, command=self.open_reports).pack(side="left", padx=4)
        ctk.CTkButton(top, text="Memory", width=80, command=self.open_profile).pack(side="left", padx=4)
        self.status = ctk.CTkLabel(top, text="Connecting…", anchor="e")
        self.status.pack(side="right", fill="x", expand=True, padx=8)

        self.chat = ctk.CTkTextbox(self, wrap="word", font=("Segoe UI", 14))
        self.chat.pack(fill="both", expand=True, padx=12, pady=6)
        self.chat.configure(state="disabled")
        tb = self.chat._textbox
        tb.tag_config("link", foreground="#7ab8ff", underline=True)
        tb.tag_config("dim", foreground="#9aa0a6")
        tb.tag_bind("link", "<Enter>", lambda e: tb.configure(cursor="hand2"))
        tb.tag_bind("link", "<Leave>", lambda e: tb.configure(cursor="xterm"))

        bar = ctk.CTkFrame(self)
        bar.pack(fill="x", padx=12, pady=(0, 12))
        self.rag_on = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(bar, text="Use my documents",
                        variable=self.rag_on).pack(side="left", padx=(8, 10))
        self.entry = ctk.CTkEntry(bar, font=("Segoe UI", 14),
                                  placeholder_text="Question  |  /kag question  |  /research topic  |  /remember fact  |  /memory")
        self.entry.pack(side="left", fill="x", expand=True, padx=(0, 8), pady=8)
        self.entry.bind("<Return>", lambda e: self.send())
        self.send_btn = ctk.CTkButton(bar, text="Send", width=90, command=self.send)
        self.send_btn.pack(side="left", padx=(0, 8))

        for w in (self, self.chat._textbox, top, bar):
            w.drop_target_register(DND_FILES)
            w.dnd_bind("<<Drop>>", self.on_drop)

        self.append("LabAI", "Ready. Ask, drop files (PDF, DOCX, XLSX, CSV, TXT), "
                             "or: /kag question · /research topic · /remember fact · /memory")
        threading.Thread(target=self.boot, daemon=True).start()

    # --- backend ---
    def boot(self):
        st = backend_status()
        if st is None:
            self.set_status("Starting the service in Ubuntu… (10–40 s)")
            self.proc = start_backend()
            for _ in range(45):
                time.sleep(2)
                st = backend_status()
                if st is not None:
                    break
        self.show_status(st)

    def refresh(self):
        self.show_status(backend_status())

    def show_status(self, st):
        if st is None:
            txt = "Cannot reach the service (are Ubuntu and Docker running?)"
        elif not st.get("ok"):
            txt = f"Database unavailable: {st.get('error')}"
        else:
            txt = f"Documents: {st['docs']}   |   chunks indexed: {st['fragments']}"
        self.set_status(txt)

    # --- output ---
    def insert_linked(self, text):
        tb = self.chat._textbox
        pos = 0
        for m in URL_RE.finditer(text):
            tb.insert("end", text[pos:m.start()])
            url = m.group(0).rstrip(".,;")
            tag = f"link{self.link_id}"
            self.link_id += 1
            tb.insert("end", url, (tag, "link"))
            tb.tag_bind(tag, "<Button-1>", lambda e, u=url: webbrowser.open(u))
            pos = m.start() + len(url)
        tb.insert("end", text[pos:])

    def append(self, who, text):
        self.chat.configure(state="normal")
        self.chat._textbox.insert("end", f"{who}:\n")
        self.insert_linked(text)
        self.chat._textbox.insert("end", "\n\n")
        self.chat.configure(state="disabled")
        self.chat.see("end")

    def append_line(self, text, tag=None):
        self.chat.configure(state="normal")
        if tag:
            self.chat._textbox.insert("end", text + "\n", tag)
        else:
            self.insert_linked(text)
            self.chat._textbox.insert("end", "\n")
        self.chat.configure(state="disabled")
        self.chat.see("end")

    def append_file_link(self, label, linux_path):
        tb = self.chat._textbox
        self.chat.configure(state="normal")
        tag = f"link{self.link_id}"
        self.link_id += 1
        tb.insert("end", label, (tag, "link"))
        tb.tag_bind(tag, "<Button-1>", lambda e, p=linux_path: os.startfile(wsl_win_path(p)))
        tb.insert("end", "\n\n")
        self.chat.configure(state="disabled")
        self.chat.see("end")

    def set_status(self, text):
        self.after(0, lambda: self.status.configure(text=text))

    # --- files ---
    def on_drop(self, event):
        paths = [Path(p) for p in self.tk.splitlist(event.data)]
        good = [p for p in paths if p.suffix.lower() in EXTS and p.exists()]
        if not good:
            self.append("LabAI", "Supported: PDF, DOCX, XLSX, XLS, CSV, TSV, TXT, MD, PY, IPYNB.")
            return
        self.append("LabAI", "Received: " + ", ".join(p.name for p in good))
        threading.Thread(target=self.upload, args=(good,), daemon=True).start()

    def add_documents(self):
        files = filedialog.askopenfilenames(
            title="Choose files", initialdir=str(Path.home() / "Downloads"),
            filetypes=[("Supported", "*.pdf *.docx *.xlsx *.xls *.csv *.tsv *.txt *.md"),
                       ("All files", "*.*")])
        if files:
            threading.Thread(target=self.upload, args=([Path(f) for f in files],), daemon=True).start()

    def upload(self, paths):
        self.set_status(f"Processing {len(paths)} file(s)…")
        try:
            files = [("files", (p.name, p.read_bytes(), "application/octet-stream")) for p in paths]
            r = requests.post(f"{API}/add", files=files, timeout=1800).json()
            touched = (r.get("added") or []) + (r.get("skipped") or [])
            if touched:
                self.last_files = [Path(n).stem + ".md" for n in touched]
            msg = f"Added {len(r['added'])} file(s)."
            if r.get("skipped"):
                msg += f" Skipped {len(r['skipped'])} (already indexed)."
            if r.get("rejected"):
                msg += f" Rejected: {', '.join(r['rejected'])}."
            if r.get("added"):
                msg += " Try e.g. 'summarise this document'."
        except Exception as e:
            msg = f"Upload error: {e}"
        self.after(0, lambda: self.append("LabAI", msg))
        self.refresh()

    # --- research ---
    def start_research(self, topic=None):
        if topic is None:
            topic = ctk.CTkInputDialog(text="Research topic (English or Polish):",
                                       title="Research").get_input()
        if not topic or not topic.strip():
            return
        topic = topic.strip()
        force = topic.startswith("!")          # /research! topic - always a new research run
        topic = topic.lstrip("!").strip()
        if not topic:
            return
        self.append("You", f"/research{'!' if force else ''} {topic}")
        if force:
            self._launch_research(topic)
            return
        prev_rb = self.research_btn.cget("text")
        self.research_btn.configure(state="disabled", text="Checking…")
        threading.Thread(target=self._route, args=(topic, prev_rb), daemon=True).start()

    def _route(self, topic, prev_rb):
        """Switch: topic already researched -> answer from the library (KAG), new -> research."""
        try:
            d = requests.get(f"{API}/route", params={"topic": topic}, timeout=90).json()
        except Exception as e:
            d = {"route": "research", "reason": f"Router unavailable ({type(e).__name__}) - running research."}
        self.after(0, lambda: self._after_route(topic, d, prev_rb))

    def _after_route(self, topic, d, prev_rb):
        self.research_btn.configure(state="normal", text=prev_rb)
        if d.get("reason"):
            self.append("LabAI", d["reason"])
        if d.get("route") == "kag":
            prev = self.send_btn.cget("text")
            self.send_btn.configure(state="disabled", text="KAG…")
            threading.Thread(target=self.kag_job, args=(topic, prev), daemon=True).start()
        else:
            self._launch_research(topic)

    def _launch_research(self, topic):
        deep = self.deep_on.get()
        self.append("LabAI", f"Starting research ({self.level.get()}" +
                  (", full texts)." if deep else ", abstracts).") + " Progress below:")
        self.research_btn.configure(state="disabled", text="Running…")
        threading.Thread(target=self.research_job, args=(topic, deep), daemon=True).start()

    def research_job(self, topic, deep):
        try:
            r0 = requests.post(f"{API}/research", timeout=60,
                               json={"topic": topic, "deep": deep, "max_docs": 12,
                                     "use_own": self.rag_on.get(),
                                     "level": self.level.get()}).json()
            job = r0.get("job_id")
            if not job:
                self.after(0, lambda m=r0.get("error", "Could not start."):
                           self.append("LabAI", m))
                self.after(0, lambda: self.research_btn.configure(state="normal", text="Research"))
                return
            shown, st, fails = 0, {}, 0
            while True:
                time.sleep(3)
                try:
                    st = requests.get(f"{API}/research/{job}", timeout=120).json()
                    fails = 0
                except Exception:
                    fails += 1
                    if fails >= 20:          # ~1 min without contact
                        self.after(0, lambda: self.append_line(
                            "    (lost contact with the service — research may still be running; "
                            "the report will appear in the vault)", "dim"))
                        break
                    continue
                log = st.get("log", [])
                for line in log[shown:]:
                    self.after(0, lambda l=line: self.append_line(f"    {l}", "dim"))
                shown = len(log)
                if st.get("status") in ("done", "error", "unknown"):
                    break
            if st.get("status") == "done":
                res = st["result"]
                summary = self.section(res["report"], "Summary", "Streszczenie")  # pl-ok: heading of reports written by older versions
                self.after(0, lambda: self.append(
                    "LabAI", f"\nReport ready ({res['n_sources']} sources).\n\n{summary}"))
                _pdf, _md = res.get("pdf_path", ""), res["report_path"]
                _has = False
                try:
                    _has = bool(_pdf) and requests.get(
                        f"{API}/file_exists", params={"path": _pdf}, timeout=10).json().get("ok")
                except Exception:
                    _has = False
                self.after(0, lambda p=_pdf if _has else _md, n="Open report (PDF)"
                           if _has else "Open report (Markdown)": self.append_file_link(n, p))
                self.after(0, lambda: self.append_file_link(
                    "Open report (Markdown)", res["report_path"]))
            else:
                self.after(0, lambda: self.append("LabAI", "\nResearch failed — details above."))
        except Exception as e:
            self.after(0, lambda: self.append("LabAI", f"Research error: {e}"))
        self.after(0, lambda: self.research_btn.configure(state="normal", text="Research"))
        self.refresh()

    @staticmethod
    def section(md, *names):
        for name in names:
            m = re.search(rf"## {name}\s*\n(.*?)(?=\n## |\Z)", md, re.S)
            if m:
                return m.group(1).strip()
        return md[:1500]

    def open_reports(self):
        try:
            os.startfile(wsl_win_path(f"{CFG['home']}/labai/vault/research"))
        except Exception as e:
            self.append("LabAI", f"Cannot open folder: {e}")

    # --- graph ---
    def build_graph(self):
        self.append("LabAI", "Building knowledge graph from new documents…")
        self.graph_btn.configure(state="disabled", text="Running…")
        threading.Thread(target=self.graph_job, daemon=True).start()

    def graph_job(self):
        try:
            job = requests.post(f"{API}/graph/build", timeout=60).json()["job_id"]
            shown, st = 0, {}
            while True:
                time.sleep(5)
                st = requests.get(f"{API}/graph/{job}", timeout=30).json()
                log = st.get("log", [])
                for line in log[shown:]:
                    if line.startswith(("Analysing", "To review", "Done", "Error")):
                        self.after(0, lambda l=line: self.append_line(f"    {l}", "dim"))
                shown = len(log)
                if st.get("status") in ("done", "error", "unknown"):
                    break
            res = st.get("result") or {}
            msg = (f"Graph updated: {res.get('documents', 0)} new documents, "
                   f"{res.get('entities', 0)} entities." if st.get("status") == "done"
                   else "Graph build failed.")
            self.after(0, lambda: self.append("LabAI", msg))
        except Exception as e:
            self.after(0, lambda: self.append("LabAI", f"Graph error: {e}"))
        self.after(0, lambda: self.graph_btn.configure(state="normal", text="Graph"))

    # --- memory ---
    def open_profile(self):
        try:
            os.startfile(wsl_win_path(f"{CFG['home']}/labai/vault/memory/profil.md"))  # pl-ok: existing vault file name
        except Exception as e:
            self.append("LabAI", f"Cannot open profile: {e}")

    def memory_command(self, cmd, arg):
        try:
            if cmd == "remember":
                if not arg:
                    self.append("LabAI", "Usage: /remember <fact to store>")
                    return
                requests.post(f"{API}/memory/fact", json={"text": arg}, timeout=30)
                self.append("LabAI", f"Stored: {arg}")
            elif arg.lower().startswith(("update", "aktualizuj")):  # pl-ok: matches user input
                requests.post(f"{API}/memory/update", timeout=30)
                self.append("LabAI", "Updating profile from recent conversations (in background).")
            else:
                prof = requests.get(f"{API}/memory/profile", timeout=30).json()["profile"]
                self.append("LabAI", re.sub(r"\A---.*?---\s*", "", prof, flags=re.S))
        except Exception as e:
            self.append("LabAI", f"Memory error: {e}")

    # --- streaming chat ---
    def kag_job(self, question, prev_btn):
        """KAG-lite in the background: live log, then the answer with sources (same pattern as research_job)."""
        try:
            r0 = requests.post(f"{API}/kag", json={"question": question}, timeout=30).json()
            job = r0.get("job_id")
            if not job:
                self.after(0, lambda m=r0.get("error", "Could not start KAG."): self.append("LabAI", m))
                return
            shown, st, fails = 0, {}, 0
            while True:
                time.sleep(2)
                try:
                    st = requests.get(f"{API}/kag/{job}", timeout=60).json()
                    fails = 0
                except Exception:
                    fails += 1
                    if fails >= 15:
                        self.after(0, lambda: self.append_line(
                            "    (lost contact with the service)", "dim"))
                        break
                    continue
                log = st.get("log", [])
                for line in log[shown:]:
                    self.after(0, lambda l=line: self.append_line(f"    {l}", "dim"))
                shown = len(log)
                if st.get("status") in ("done", "error", "unknown"):
                    break
            if st.get("status") == "done":
                res = st.get("result") or {}
                text = res.get("answer", "")
                if res.get("sources"):
                    text += "\n\nSources:\n" + "\n".join(res["sources"])
                self.after(0, lambda t=text: self.append("LabAI", t))
            elif st.get("status") in ("error", "unknown"):
                self.after(0, lambda: self.append("LabAI", "KAG failed — details above."))
        except Exception as e:
            self.after(0, lambda m=f"KAG error: {e}": self.append("LabAI", m))
        finally:
            self.after(0, lambda: self.send_btn.configure(state="normal", text=prev_btn))

    def send(self):
        q = self.entry.get().strip()
        if not q:
            return
        self.entry.delete(0, "end")
        low = q.lower()
        if low.startswith("/code"):
            rest = q[len("/code"):].strip()
            if not rest:
                self.code_mode = not self.code_mode
                self.append("LabAI", f"Code mode: {'on' if self.code_mode else 'off'}.")
                return
            self.append("You", q)
            self.send_btn.configure(state="disabled", text="Thinking…")
            threading.Thread(target=self.work_stream, args=(rest, True), daemon=True).start()
            return
        if low.startswith("/queue"):
            rest = q[len("/queue"):].strip()
            self.append("You", q)
            threading.Thread(target=self.queue_cmd, args=(rest,), daemon=True).start()
            return
        if low.startswith("/kag"):
            question = q[len("/kag"):].strip()
            if not question:
                self.append("LabAI", "Usage: /kag <question> — answer from the knowledge graph + library.")
                return
            self.append("You", q)
            prev = self.send_btn.cget("text")
            self.send_btn.configure(state="disabled", text="KAG…")
            threading.Thread(target=self.kag_job, args=(question, prev), daemon=True).start()
            return
        if low.startswith("/research"):
            self.start_research(q[len("/research"):].strip() or None)
            return
        if low.startswith(("/remember", "/zapamietaj")):  # pl-ok: matches user input
            self.append("You", q)
            self.memory_command("remember", q.split(None, 1)[1].strip() if " " in q else "")
            return
        if low.startswith(("/memory", "/pamiec")):  # pl-ok: matches user input
            self.append("You", q)
            self.memory_command("memory", q.split(None, 1)[1].strip() if " " in q else "")
            return
        self.append("You", q)
        self.send_btn.configure(state="disabled", text="Thinking…")
        threading.Thread(target=self.work_stream, args=(q, self.code_mode), daemon=True).start()

    def queue_cmd(self, rest):
        """/queue [topic | start | list | clear]"""
        try:
            if not rest or rest == "list":
                d = requests.get(f"{API}/queue", timeout=30).json()
                lines = [f"Queue ({'running' if d.get('running') else 'stopped'}):"]
                for i, x in enumerate(d.get("items", []), 1):
                    extra = f" — {x.get('n_sources')} sources" if x.get("n_sources") else ""
                    lines.append(f"  {i}. [{x['status']}] {x['topic']}{extra}")
                if len(lines) == 1:
                    lines.append("  (empty — add: /queue <research topic>)")
                self.after(0, lambda m="\n".join(lines): self.append("LabAI", m))
            elif rest == "start":
                d = requests.post(f"{API}/queue/start", timeout=30).json()
                msg = (f"Queue started ({d['queued']} topics). Reports go to the vault."
                       if d.get("ok") else d.get("error", "failed"))
                self.after(0, lambda m=msg: self.append("LabAI", m))
            elif rest == "clear":
                d = requests.post(f"{API}/queue/clear", timeout=30).json()
                self.after(0, lambda m=f"Removed {d['removed']} finished.":
                           self.append("LabAI", m))
            else:
                d = requests.post(f"{API}/queue/add", timeout=30,
                                  json={"topics": [rest], "level": self.level.get(),
                                        "deep": self.deep_on.get()}).json()
                self.after(0, lambda m=f"Added to queue ({d['queued']} total): {rest}\n"
                           "Start with: /queue start": self.append("LabAI", m))
        except Exception as e:
            self.after(0, lambda m=f"Queue error: {e}": self.append("LabAI", m))

    def focus_for(self, q):
        """Is the question about the most recently uploaded file?"""
        if not self.last_files:
            return ""
        low = q.lower()
        cues = ("ten dokument", "tego dokumentu", "tym dokumencie", "ten plik", "tego pliku",  # pl-ok: matches user input
                "tym pliku", "ten artykuł", "tego artykułu", "tym artykule", "ten pdf",  # pl-ok: matches user input
                "ten tekst", "tej pracy", "tę pracę", "załączon", "wgran", "przesłan",  # pl-ok: matches user input
                "this document", "this file", "this paper", "this pdf", "this text",
                "the document", "the file", "the paper", "attached", "uploaded",
                "ostatni dokument", "ostatnio dodan",  # pl-ok: matches user input
                "last document", "recently added", "latest document")
        return self.last_files[-1] if any(c in low for c in cues) else ""

    def work_stream(self, q, code=False):
        try:
            with requests.post(f"{API}/ask_stream",
                               json={"question": q, "rag": self.rag_on.get(),
                                     "focus": self.focus_for(q), "code": code},
                               stream=True, timeout=600) as r:
                started = False
                for raw in r.iter_lines(decode_unicode=True):
                    if not raw:
                        continue
                    msg = json.loads(raw)
                    if msg["type"] == "meta":
                        if msg.get("tool"):
                            self.after(0, lambda t=msg["tool"]: self.append_line(
                                f"    (tool: {t})", "dim"))
                        if msg.get("entities"):
                            self.after(0, lambda e=msg["entities"]: self.append_line(
                                f"    (from graph: {', '.join(e)})", "dim"))
                    elif msg["type"] == "token":
                        if not started:
                            started = True
                            self.after(0, self.start_answer)
                        self.after(0, lambda t=msg["text"]: self.stream_token(t))
                    elif msg["type"] == "done":
                        self.after(0, lambda s=msg.get("sources_rich") or [],
                                   f=msg.get("file") or "": self.finish_answer(s, f))
        except Exception as e:
            self.after(0, lambda: (self.append("LabAI", f"Error: {e}"),
                                   self.send_btn.configure(state="normal", text="Send")))

    def start_answer(self):
        self.chat.configure(state="normal")
        self.chat._textbox.insert("end", "LabAI:\n")
        self.chat.configure(state="disabled")
        self._answer = ""

    def stream_token(self, text):
        self.chat.configure(state="normal")
        self.chat._textbox.insert("end", text)
        self.chat.configure(state="disabled")
        self.chat.see("end")
        self._answer = getattr(self, "_answer", "") + text

    def finish_answer(self, rich, out_file=""):
        tb = self.chat._textbox
        self.chat.configure(state="normal")
        tb.insert("end", "\n\n")
        if rich:
            tb.insert("end", "Sources:\n")
            for s in rich:
                self.insert_linked(f"[{s['n']}] {s['apa']}")
                if s.get("file"):
                    tag = f"link{self.link_id}"
                    self.link_id += 1
                    tb.insert("end", "   ")
                    tb.insert("end", "open file", (tag, "link"))
                    tb.tag_bind(tag, "<Button-1>", lambda e, p=s["file"]: os.startfile(wsl_win_path(p)))
                tb.insert("end", "\n")
            tb.insert("end", "\n")
        self.chat.configure(state="disabled")
        self.chat.see("end")
        if out_file:
            self.append_file_link("Download revised file", out_file)
        self.send_btn.configure(state="normal", text="Send")


if __name__ == "__main__":
    LabAI().mainloop()