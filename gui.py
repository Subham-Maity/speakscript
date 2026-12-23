"""SpeakScript window: drop videos, press Start, read the English text.

Run `python gui.py`, or build the .exe with build.bat. All the real work is in transcribe.py.
"""
from __future__ import annotations

import json
import os
import sys

# A windowed .exe has no console; libraries that print (model download bars) would crash.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

import queue
import re
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from tkinterdnd2 import DND_FILES, TkinterDnD

import transcribe as core

LANGUAGES = {"Hindi / Hinglish": "hi", "Auto-detect": "auto", "English": "en", "Urdu": "ur",
             "Bengali": "bn", "Tamil": "ta", "Telugu": "te", "Spanish": "es"}


class Stopped(Exception):
    pass


FINISHED = ("done", "already done", "no speech")  # how the status of a finished video starts
SESSION_FILE = core.ROOT / "session.json"  # the video list, kept between runs


class App(TkinterDnD.Tk):
    def __init__(self, session: Path | None = SESSION_FILE) -> None:
        super().__init__()
        self.session = session
        core.load_dotenv(core.ROOT / ".env")
        self.title("SpeakScript - video to simple English")
        self.geometry("1100x680")
        self.minsize(900, 560)

        self.files: dict[str, Path] = {}  # tree row id -> video
        self.results: dict[str, Path] = {}  # tree row id -> main text file
        self.events: queue.Queue = queue.Queue()
        self.stop_flag = threading.Event()
        self.worker: threading.Thread | None = None
        self.model = None

        self.running = False  # from Start until the "end" event
        self.default_output = core.env("OUTPUT_DIR", str(core.ROOT / "output"))
        self.output_dir = tk.StringVar(value=self.default_output)
        lang = core.env("LANGUAGE", "hi")
        self.language = tk.StringVar(value=next((k for k, v in LANGUAGES.items() if v == lang), "Hindi / Hinglish"))
        current = core.pick_provider()
        self.provider = tk.StringVar(value=current[0].name if current else "gemini")
        self.api_key = tk.StringVar()
        self.model_name = tk.StringVar()
        self.timestamps = tk.BooleanVar(value=core.env("TIMESTAMPS").lower() == "true")
        self.hinglish = tk.BooleanVar(value="hinglish" in core.env("EXTRA_OUTPUTS").lower())
        self.redo = tk.BooleanVar(value=False)
        self.no_ai = core.env("NO_AI").lower() == "true"  # the "No API key" tab

        self._build()
        self._key_status()
        self._show_model()
        self._load_session()
        self.drop_target_register(DND_FILES)
        self.dnd_bind("<<Drop>>", lambda e: self.add_paths(self.tk.splitlist(e.data)))
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.after(100, self._poll)

    # ------------------------------------------------------------------ layout

    def _build(self) -> None:
        style = ttk.Style(self)
        style.configure("Treeview", rowheight=24)
        style.configure("Start.TButton", font=("Segoe UI", 11, "bold"), padding=6)

        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="x", padx=10, pady=(8, 0))
        self.tabs.add(ttk.Frame(self.tabs), text="  Translate with AI  ")
        self.tabs.add(ttk.Frame(self.tabs), text="  No API key  ")
        self.tabs.select(int(self.no_ai))

        self.top = top = ttk.Frame(self, padding=(10, 8))
        top.pack(fill="x")
        self.ai_bar = ai_bar = ttk.Frame(top)
        self.no_ai_label = ttk.Label(top, text="No AI: only the speech model on this PC, saved as <name>.original.txt")
        ttk.Label(ai_bar, text="AI").pack(side="left")
        box = ttk.Combobox(ai_bar, textvariable=self.provider, state="readonly", width=11,
                           values=[p.name for p in core.PROVIDERS])
        box.pack(side="left", padx=(4, 8))
        box.bind("<<ComboboxSelected>>", lambda _e: (self._key_status(), self._show_model()))
        ttk.Label(ai_bar, text="API key").pack(side="left")
        ttk.Entry(ai_bar, textvariable=self.api_key, show="*", width=28).pack(side="left", padx=4)
        ttk.Button(ai_bar, text="Save key", command=self.save_key).pack(side="left")
        self.key_label = ttk.Label(ai_bar, text="")
        self.key_label.pack(side="left", padx=8)
        ttk.Label(top, text="Spoken language").pack(side="left", padx=(12, 4))
        ttk.Combobox(top, textvariable=self.language, state="readonly", width=16,
                     values=list(LANGUAGES)).pack(side="left")

        self.model_bar = model = ttk.Frame(self, padding=(10, 0, 10, 8))
        model.pack(fill="x")
        ttk.Label(model, text="Model").pack(side="left")
        ttk.Entry(model, textvariable=self.model_name, width=40).pack(side="left", padx=(4, 8))
        self.model_label = ttk.Label(model, text="", foreground="#666")
        self.model_label.pack(side="left")

        self.opts = opts = ttk.Frame(self, padding=(10, 0))
        opts.pack(fill="x")
        ttk.Checkbutton(opts, text="Timestamps", variable=self.timestamps).pack(side="left")
        self.hinglish_box = ttk.Checkbutton(opts, text="Also Hinglish file", variable=self.hinglish)
        self.hinglish_box.pack(side="left", padx=10)
        ttk.Checkbutton(opts, text="Redo finished videos", variable=self.redo).pack(side="left")
        ttk.Button(opts, text="Open output folder", command=self.open_output).pack(side="right")
        ttk.Button(opts, text="Change...", command=self.choose_output).pack(side="right", padx=4)
        ttk.Label(opts, textvariable=self.output_dir, foreground="#666").pack(side="right", padx=6)

        session = ttk.Frame(self, padding=(10, 8, 10, 0))
        session.pack(fill="x")
        self.session_label = ttk.Label(session, text="")
        self.session_label.pack(side="left")
        self.clear_button = ttk.Button(session, text="Clear session", command=self.clear)
        self.clear_button.pack(side="right")

        panes = ttk.PanedWindow(self, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=10, pady=8)

        left = ttk.Frame(panes)
        panes.add(left, weight=1)
        ttk.Label(left, text="Drag videos or folders anywhere onto this window").pack(anchor="w")
        table = ttk.Frame(left)
        table.pack(fill="both", expand=True, pady=4)
        self.tree = ttk.Treeview(table, columns=("status",), selectmode="extended")
        self.tree.heading("#0", text="Video")
        self.tree.heading("status", text="Progress")
        self.tree.column("#0", width=210)
        self.tree.column("status", width=250)
        scroll = ttk.Scrollbar(table, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", lambda _e: self.show_selected())
        self.tree.bind("<Delete>", lambda _e: self.remove_selected())
        buttons = ttk.Frame(left)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Add videos...", command=self.browse).pack(side="left")
        ttk.Button(buttons, text="Remove", command=self.remove_selected).pack(side="left", padx=4)

        right = ttk.Frame(panes)
        panes.add(right, weight=1)
        bar = ttk.Frame(right)
        bar.pack(fill="x")
        self.text_title = ttk.Label(bar, text="Text (click a finished video)")
        self.text_title.pack(side="left")
        ttk.Button(bar, text="Copy", command=self.copy_text).pack(side="right")
        ttk.Button(bar, text="Show all results", command=self.show_all).pack(side="right", padx=4)
        holder = ttk.Frame(right)
        holder.pack(fill="both", expand=True, pady=4)
        self.text = tk.Text(holder, wrap="word", font=("Segoe UI", 11), padx=8, pady=6, state="disabled")
        ts = ttk.Scrollbar(holder, command=self.text.yview)
        self.text.configure(yscrollcommand=ts.set)
        ts.pack(side="right", fill="y")
        self.text.pack(side="left", fill="both", expand=True)

        bottom = ttk.Frame(self, padding=(10, 0, 10, 10))
        bottom.pack(side="bottom", fill="x", before=panes)  # packed first, so a small window never squeezes it
        self.start_button = ttk.Button(bottom, text="Start", style="Start.TButton", command=self.start)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(bottom, text="Stop", command=self.stop, state="disabled")
        self.stop_button.pack(side="left", padx=6)
        self.retry_button = ttk.Button(bottom, text="Retry failed", command=self.retry_failed, state="disabled")
        self.retry_button.pack(side="left")
        self.progress = ttk.Progressbar(bottom, maximum=100)
        self.progress.pack(side="left", fill="x", expand=True, padx=6)
        self.status = ttk.Label(bottom, text="Ready", width=46)
        self.status.pack(side="left")
        self._show_mode()
        self.tabs.bind("<<NotebookTabChanged>>", lambda _e: self._change_mode())

    def _show_mode(self) -> None:
        """Show the AI settings on the AI tab only."""
        for widget in (self.ai_bar, self.no_ai_label, self.model_bar):
            widget.pack_forget()
        if self.no_ai:
            self.no_ai_label.pack(side="left")
        else:
            self.ai_bar.pack(side="left")
            self.model_bar.pack(fill="x", after=self.top)
        self.hinglish_box.config(state="disabled" if self.no_ai else "normal")

    def _change_mode(self) -> None:
        """Each tab writes its own file, so "done" is worked out again for the tab on screen."""
        no_ai = self.tabs.index("current") == 1
        if no_ai == self.no_ai or self.busy():
            return
        self.no_ai = no_ai
        self._write_env({"NO_AI": "true" if no_ai else "false"})
        self._show_mode()
        self.results.clear()
        for row, video in self.files.items():
            done = self._main_txt(video)
            if done.exists():
                self.results[row] = done
            self.tree.set(row, "status", "already done" if done.exists() else "waiting")
        self.set_text("Text (click a finished video)", "")
        self._session_changed()

    # ------------------------------------------------------------------ session

    def failed_rows(self) -> list[str]:
        return [row for row in self.files if self.tree.set(row, "status").startswith("FAILED")]

    def _load_session(self) -> None:
        """Bring back the list from last time. Half-finished videos go back to waiting."""
        try:
            data = json.loads(self.session.read_text(encoding="utf-8")) if self.session else {}
            videos = [(str(v["path"]), str(v["status"])) for v in data.get("videos", [])]
            folder = str(data.get("output") or "")
        except FileNotFoundError:
            videos, folder = [], ""
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            self.session.replace(self.session.with_suffix(".bad.json"))  # unreadable: keep it, start empty
            videos, folder = [], ""
        if folder:
            self.output_dir.set(folder)
        self.add_paths([path for path, _ in videos], restoring=True)
        saved = dict(videos)
        for row, video in self.files.items():
            if saved.get(str(video), "").startswith(("FAILED", "no speech")):
                self.tree.set(row, "status", saved[str(video)])
        self._session_changed()

    def _session_changed(self) -> None:
        """Save the list and refresh the counts. Called whenever a video is added, removed or finished."""
        failed, done = len(self.failed_rows()), 0
        videos = []
        for row, video in self.files.items():
            status = self.tree.set(row, "status")
            done += status.startswith(FINISHED)
            videos.append({"path": str(video), "status": status})
        left = len(videos) - done - failed
        self.session_label.config(
            text=f"Session: {len(videos)} videos, {done} done, {failed} failed, {left} left (saved automatically)"
            if videos else "Session: empty")
        idle = not self.running
        self.clear_button.config(state="normal" if idle and videos else "disabled")
        self.retry_button.config(text=f"Retry failed ({failed})" if failed else "Retry failed",
                                 state="normal" if idle and failed else "disabled")
        if not self.session:
            return
        folder = self.output_dir.get()
        data = {"output": "" if folder == self.default_output else folder, "videos": videos}
        temp = self.session.with_suffix(".tmp")
        try:
            temp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            temp.replace(self.session)  # swap in one step, so a crash never leaves half a file
        except OSError as e:
            self.status.config(text=f"Could not save the session: {e}")

    # ------------------------------------------------------------------ files

    def add_paths(self, paths, restoring: bool = False) -> None:
        have = {v.stem.lower() for v in self.files.values()}
        ignored = 0
        for raw in paths:
            path = Path(raw)
            found = sorted(path.iterdir()) if path.is_dir() and not restoring else [path]
            for video in found:
                if video.suffix.lower() not in core.VIDEO_EXTS or video.stem.lower() in have:
                    ignored += 1
                    continue
                have.add(video.stem.lower())
                row = self.tree.insert("", "end", text=video.name, values=("waiting",))
                self.files[row] = video
                done = self._main_txt(video)
                if done.exists():
                    self.results[row] = done
                    self.tree.set(row, "status", "already done")
        note = f" ({ignored} ignored: not a video or same name)" if ignored else ""
        if restoring:
            return
        self.status.config(text=f"{len(self.files)} videos{note}")
        self._session_changed()

    def browse(self) -> None:
        kinds = " ".join(f"*{e}" for e in sorted(core.VIDEO_EXTS))
        self.add_paths(filedialog.askopenfilenames(title="Choose videos", filetypes=[("Video / audio", kinds)]))

    def remove_selected(self) -> None:
        if self.busy():
            return
        for row in self.tree.selection():
            self.tree.delete(row)
            self.files.pop(row, None)
            self.results.pop(row, None)
        self._session_changed()

    def clear(self) -> None:
        if self.busy():
            return
        if any(not self.tree.set(row, "status").startswith(FINISHED) for row in self.files) and not messagebox.askyesno(
                "SpeakScript", "Some videos are not done yet. Clear the list anyway?\n\n"
                               "Your videos and finished text files are not deleted."):
            return
        self.tree.delete(*self.tree.get_children())
        self.files.clear()
        self.results.clear()
        self.set_text("Text (click a finished video)", "")
        self.progress["value"] = 0
        self.status.config(text="Ready")
        self._session_changed()

    def _main_txt(self, video: Path) -> Path:
        suffix = ".txt" if not self.no_ai and core.pick_provider() else ".original.txt"
        return Path(self.output_dir.get()) / f"{video.stem}{suffix}"

    # ------------------------------------------------------------------ settings and output

    def _key_status(self) -> None:
        p = next(p for p in core.PROVIDERS if p.name == self.provider.get())
        saved = core.env(p.key_var)
        self.key_label.config(text=f"saved (...{saved[-4:]})" if saved else "no key yet",
                              foreground="#1a7f37" if saved else "#b42318")

    def _show_model(self) -> None:
        p = next(p for p in core.PROVIDERS if p.name == self.provider.get())
        self.model_name.set(p.model)
        self.model_label.config(text=f"default: {p.default_model}")

    def _save_model(self) -> None:
        """Remember the model for this AI; an empty box goes back to the default."""
        p = next(p for p in core.PROVIDERS if p.name == self.provider.get())
        name = self.model_name.get().strip()
        if name != p.model:
            self._write_env({p.model_var: name})
        self._show_model()

    def _write_env(self, values: dict[str, str]) -> None:
        path = core.ROOT / ".env"
        lines = path.read_text(encoding="utf-8-sig").splitlines() if path.is_file() else []
        for name, value in values.items():
            os.environ[name] = value
            pattern = re.compile(rf"^\s*{name}\s*=")
            lines = [x for x in lines if not pattern.match(x)] + [f"{name}={value}"]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def save_key(self) -> None:
        key = self.api_key.get().strip()
        if not key:
            return
        p = next(p for p in core.PROVIDERS if p.name == self.provider.get())
        self._write_env({p.key_var: key, "AI_PROVIDER": p.name})
        self.api_key.set("")
        self._key_status()

    def choose_output(self) -> None:
        folder = filedialog.askdirectory(title="Save text files to")
        if folder:
            self.output_dir.set(str(Path(folder)))
            self._session_changed()

    def open_output(self) -> None:
        folder = Path(self.output_dir.get())
        folder.mkdir(parents=True, exist_ok=True)
        os.startfile(folder)

    def set_text(self, title: str, body: str) -> None:
        self.text_title.config(text=title)
        self.text.config(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", body)
        self.text.config(state="disabled")

    def show_selected(self) -> None:
        rows = self.tree.selection()
        if not rows:
            return
        path = self.results.get(rows[0])
        if path and path.exists():
            self.set_text(path.name, path.read_text(encoding="utf-8"))
        else:
            self.set_text(self.files[rows[0]].name, "No text yet. Press Start.")

    def show_all(self) -> None:
        folder = Path(self.output_dir.get())
        texts = [p for p in sorted(folder.glob("*.txt")) if p.name != "transcribe_log.txt"
                 and p.name.endswith(".original.txt") == self.no_ai] if folder.is_dir() else []
        body = "\n\n".join(f"=== {p.name} ===\n{p.read_text(encoding='utf-8').strip()}" for p in texts)
        self.set_text(f"All results ({len(texts)} files)", body or "The output folder has no text files yet.")

    def copy_text(self) -> None:
        self.clipboard_clear()
        self.clipboard_append(self.text.get("1.0", "end-1c"))

    # ------------------------------------------------------------------ running

    def busy(self) -> bool:
        return self.running

    def retry_failed(self) -> None:
        self.start(self.failed_rows())

    def start(self, rows: list[str] | None = None) -> None:
        """Run every video in the list, or only `rows`."""
        if self.busy():
            return
        if not self.no_ai and self.api_key.get().strip():
            self.save_key()
        if not self.files:
            messagebox.showinfo("SpeakScript", "Drag some videos onto the window first.")
            return
        ai = None
        if not self.no_ai:
            self._save_model()
            os.environ["AI_PROVIDER"] = self.provider.get()
            ai = core.pick_provider()
            if not ai:
                messagebox.showwarning(
                    "SpeakScript", f"No API key for {self.provider.get()}. Paste it and press Save key, "
                                   "or use the No API key tab.")
                return
        os.environ["LANGUAGE"] = LANGUAGES[self.language.get()]
        job = {
            "ai": ai,
            "output": Path(self.output_dir.get()),
            "extras": {"hinglish"} if ai and self.hinglish.get() else set(),
            "timestamps": self.timestamps.get(),
            # A failed video may have left a text file behind, so it is always done again.
            "redo": set(self.files) if self.redo.get() else set(self.failed_rows()),
            "videos": [(row, self.files[row]) for row in (self.files if rows is None else rows)],
        }
        self.stop_flag.clear()
        self.running = True
        self.tabs.tab(int(not self.no_ai), state="disabled")
        self._session_changed()
        self.start_button.config(state="disabled")
        self.stop_button.config(state="normal")
        self.progress["value"] = 0
        self.worker = threading.Thread(target=self._run, args=(job,), daemon=True)
        self.worker.start()

    def stop(self) -> None:
        self.stop_flag.set()
        self.status.config(text="Stopping...")

    def _run(self, job: dict) -> None:
        """Background thread: never touches widgets, only posts events."""
        post = self.events.put
        output: Path = job["output"]
        done = failed = skipped = 0
        started = time.time()
        total = len(job["videos"])

        def log(msg: str) -> None:
            with (output / "transcribe_log.txt").open("a", encoding="utf-8") as f:
                f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")

        try:
            output.mkdir(parents=True, exist_ok=True)
            if self.model is None:
                post(("status", "Loading speech model (first time downloads 1.6 GB)..."))

                class Messages:
                    def print(self, text, *_a, **_k):
                        log(re.sub(r"\[/?[a-z]*\]", "", str(text)))

                self.model, label = core.load_whisper(Messages())
                log(f"speech model: {label}")
                post(("title", f"SpeakScript - {label}"))

            for n, (row, video) in enumerate(job["videos"]):
                if self.stop_flag.is_set():
                    break
                main_txt = output / (f"{video.stem}.txt" if job["ai"] else f"{video.stem}.original.txt")
                if main_txt.exists() and row not in job["redo"]:
                    skipped += 1
                    post(("row", row, "already done", main_txt))
                    continue

                def say(msg: str, pct: float | None = None, row=row, n=n, video=video) -> None:
                    if self.stop_flag.is_set():
                        raise Stopped()
                    percent = pct or 0
                    post(("row", row, f"{percent:.0f}%  {msg}", None))
                    post(("overall", (n + percent / 100) / total * 100, f"{n + 1}/{total}  {video.name}"))

                t0 = time.time()
                try:
                    result = core.process_video(self.model, video, output, job["ai"], job["extras"],
                                                job["timestamps"], say, log)
                    if result is None:
                        skipped += 1
                        post(("row", row, "no speech found", None))
                        continue
                    done += 1
                    post(("row", row, f"done in {time.time() - t0:.0f}s", result[2]))
                    log(f"{video.name}: done, language={result[0]}, lines={result[1]}")
                except Stopped:
                    post(("row", row, "stopped", None))
                    break
                except Exception as e:  # one bad video must not stop the batch
                    failed += 1
                    post(("row", row, f"FAILED: {str(e)[:120]}", None))
                    log(f"{video.name}: FAILED: {e}")
            word = "Stopped" if self.stop_flag.is_set() else "Finished"
            post(("end", f"{word}: {done} done, {skipped} skipped, {failed} failed "
                         f"({(time.time() - started) / 60:.1f} min)"))
        except Exception as e:
            post(("end", f"Error: {str(e)[:200]}"))

    def _poll(self) -> None:
        while not self.events.empty():
            kind, *data = self.events.get()
            if kind == "row":
                row, status, path = data
                if row in self.files:
                    self.tree.set(row, "status", status)
                    if path:
                        self.results[row] = path
                        self.tree.see(row)
                    if not re.match(r"\d+%", status):
                        self._session_changed()
            elif kind == "overall":
                self.progress["value"], text = data
                self.status.config(text=text)
            elif kind == "status":
                self.status.config(text=data[0])
            elif kind == "title":
                self.title(data[0])
            elif kind == "end":
                self.status.config(text=data[0])
                if data[0].startswith("Finished"):
                    self.progress["value"] = 100
                if data[0].startswith("Error"):
                    messagebox.showerror("SpeakScript", data[0])
                self.start_button.config(state="normal")
                self.stop_button.config(state="disabled")
                self.running = False
                self.tabs.tab(int(not self.no_ai), state="normal")
                self._session_changed()
        self.after(100, self._poll)

    def close(self) -> None:
        if self.busy() and not messagebox.askyesno("SpeakScript", "Still working. Close anyway?"):
            return
        self.stop_flag.set()
        self._session_changed()
        self.destroy()


def selftest(video: str, output: str, report: str) -> None:
    """Drive the real window end to end (used to check a build): add, Start, wait, report."""
    app = App(session=None)
    app.output_dir.set(output)
    app.redo.set(True)
    app.add_paths([video])

    def finish() -> None:
        if app.busy() or not app.events.empty() or str(app.start_button["state"]) == "disabled":
            app.after(500, finish)
            return
        row = app.tree.get_children()[0]
        app.tree.selection_set(row)
        app.show_selected()
        app.update()
        lines = [app.title(), app.status.cget("text"), app.tree.set(row, "status"),
                 app.text.get("1.0", "end")[:300]]
        Path(report).write_text("\n".join(lines), encoding="utf-8")
        try:
            from PIL import ImageGrab

            app.attributes("-topmost", True)
            app.update()
            time.sleep(0.5)
            x, y = app.winfo_rootx(), app.winfo_rooty()
            ImageGrab.grab((x, y, x + app.winfo_width(), y + app.winfo_height())).save(report + ".png")
        except ImportError:
            pass
        app.destroy()

    app.after(500, app.start)
    app.after(2000, finish)
    app.mainloop()


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--selftest":
        selftest(*sys.argv[2:])
    else:
        App().mainloop()
