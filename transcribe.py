#!/usr/bin/env python3
"""Video -> simple English script.

Put videos in ./source, run `python transcribe.py`, get one .txt per video in ./output.

  1. Speech is recognised on your own PC with Whisper (faster-whisper, large-v3-turbo)
     plus Silero voice detection, so background music and silence are skipped.
  2. Only the written text is sent to an AI model (whichever key you put in .env),
     which cleans up mis-heard words and translates it into simple English.

Audio never leaves your computer. See README.md for setup.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

# Inside the packaged .exe, settings and output live next to the program.
ROOT = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # no console flashes from the .exe
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".flv", ".wmv", ".mp3", ".wav", ".m4a"}
SAMPLE_RATE = 16_000
LINES_PER_REQUEST = 40


# --------------------------------------------------------------------------- config


def load_dotenv(path: Path) -> None:
    """Minimal .env reader: KEY=value, spaces and quotes allowed. Real env vars win."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip().removeprefix("export ").strip()
        value = value.split(" #", 1)[0].strip().strip('"').strip("'")
        if name and not os.environ.get(name):
            os.environ[name] = value


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, "").strip() or default


@dataclass(frozen=True)
class Provider:
    name: str
    key_var: str
    default_model: str
    url: str
    style: str  # "openai" (chat/completions) or "anthropic" (messages)
    max_tokens: int = 0  # 0 = the provider's own default
    options: tuple = ()  # extra request fields as (name, value) pairs

    @property
    def model_var(self) -> str:
        return f"{self.name.upper()}_MODEL"

    @property
    def model(self) -> str:
        return env(self.model_var) or env("AI_MODEL", self.default_model)


# Order = preference when several keys are set: cheapest good model first.
PROVIDERS = [
    Provider("gemini", "GEMINI_API_KEY", "gemini-2.5-flash-lite",
             "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "openai"),
    Provider("deepseek", "DEEPSEEK_API_KEY", "deepseek-chat",
             "https://api.deepseek.com/chat/completions", "openai"),
    Provider("openai", "OPENAI_API_KEY", "gpt-4.1-mini",
             "https://api.openai.com/v1/chat/completions", "openai"),
    Provider("anthropic", "ANTHROPIC_API_KEY", "claude-haiku-5-5",
             "https://api.anthropic.com/v1/messages", "anthropic"),
    Provider("groq", "GROQ_API_KEY", "llama-3.3-70b-versatile",
             "https://api.groq.com/openai/v1/chat/completions", "openai"),
    # openrouter/free picks a free model by itself, so it works without credit. OpenRouter reserves
    # credit for the longest possible answer, so a paid model needs max_tokens on a small balance.
    Provider("openrouter", "OPENROUTER_API_KEY", "openrouter/free",
             "https://openrouter.ai/api/v1/chat/completions", "openai", max_tokens=8192,
             options=(("reasoning", {"enabled": False}),)),
    # Its models may think first, and thinking counts as output, so leave room for the answer.
    Provider("freemodel", "FREEMODEL_API_KEY", "claude-haiku-5.5",
             "https://freemodel.in/v1/chat/completions", "openai", max_tokens=16000),
]


def pick_provider() -> tuple[Provider, str, str] | None:
    """Return (provider, api_key, model) from .env, or None when no key is set."""
    wanted = env("AI_PROVIDER").lower()
    for p in PROVIDERS:
        if wanted and p.name != wanted:
            continue
        key = env(p.key_var)
        if key:
            return p, key, p.model
    return None


# --------------------------------------------------------------------------- AI text step

PROMPTS = {
    "clean": (
        "You proof-read a speech-to-text transcript. Fix words the recogniser mis-heard or misspelled, "
        "using the surrounding lines for context, and add correct punctuation. Keep the original "
        "language and script; English words the speaker used stay in English letters. "
        "Do NOT translate, summarise, reorder or add anything."
    ),
    "en": (
        "Translate this speech transcript into clear, simple, natural English that anyone can read. "
        "It comes from speech recognition, so use the surrounding lines to fix mis-heard words. "
        "Keep every idea, add nothing, keep the speaker's point of view. If a line is already English, "
        "just tidy it."
    ),
    "hinglish": (
        "Rewrite this Hindi transcript in Hinglish: the SAME words written in Roman (English) letters "
        "the way people type on WhatsApp, e.g. 'Aap kaise ho, aaj hum baat karenge'. Do NOT translate; "
        "English words stay English."
    ),
}
FORMAT_RULE = (
    " The input is ONE video split into numbered lines. Read them all for context, then rewrite each "
    "line on its own: never merge two lines into one, never split or drop a line; a fragment gets a "
    "fragment. "
    'Reply with ONLY a JSON object {"lines": [{"i": <same number>, "t": "<text>"}, ...]} '
    "with exactly one entry for every input number."
)


def _post(url: str, body: dict, headers: dict, timeout: int = 180) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    deadline = time.monotonic() + timeout
    data = b""
    with urllib.request.urlopen(req, timeout=timeout) as r:
        # Some services send blank lines while a slow model works, which never trips the socket timeout.
        while chunk := r.read1(65536):
            data += chunk
            if time.monotonic() > deadline:
                raise TimeoutError(f"no answer after {timeout} seconds")
    return json.loads(data)


def _extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start : end + 1])


HINDI_WORDS = set("hai hain ke ka ki ko aur nahi nahin mein se ho kya aap yeh woh toh bhi karo karna raha".split())


def _not_english(texts) -> bool:
    """True when a "translation" is still Hindi, in Hindi letters or in English letters (Hinglish)."""
    text = " ".join(texts)
    if len(re.findall(r"[\u0900-\u097F\u0600-\u06FF]", text)) > len(text) * 0.2:
        return True
    words = re.findall(r"[a-z]+", text.lower())
    return len(words) >= 8 and sum(w in HINDI_WORDS for w in words) > len(words) * 0.12


def _error_text(body: str) -> str:
    """The readable message inside an API error reply, or the start of the raw reply."""
    try:
        return str(json.loads(body)["error"]["message"])[:300]
    except (ValueError, KeyError, TypeError):
        return body[:300]


def _retry_after(headers) -> float:
    """Seconds the server asks us to wait (rate limit), at most 60; 0 when it does not say."""
    try:
        return min(max(float(headers.get("Retry-After", 0)), 0), 60)
    except (TypeError, ValueError):
        return 0


def ask_ai(provider: Provider, key: str, model: str, task: str, items: list[tuple[int, str]]) -> dict[int, str]:
    """Send numbered lines; return {number: text} for every number the model answered."""
    system = PROMPTS[task] + FORMAT_RULE
    user = json.dumps({"lines": [{"i": i, "t": t} for i, t in items]}, ensure_ascii=False)
    wanted = {i for i, _ in items}
    last_error: Exception | None = None
    options: dict = {"temperature": 0.2, **dict(provider.options)}
    if provider.max_tokens:
        options["max_tokens"] = provider.max_tokens
    for attempt in range(3):
        wait = 2 * (attempt + 1)
        try:
            if provider.style == "anthropic":
                data = _post(
                    provider.url,
                    {"model": model, "max_tokens": 8192, "temperature": 0.2, "system": system,
                     "messages": [{"role": "user", "content": user}]},
                    {"Content-Type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"},
                )
                text = "".join(b.get("text", "") for b in data.get("content", []))
            else:
                data = _post(
                    provider.url,
                    {"model": model, **options,
                     "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
                    {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
                )
                text = data["choices"][0]["message"]["content"]
            got: dict[int, str] = {}
            for row in _extract_json(text)["lines"]:
                if isinstance(row, dict) and "i" in row:
                    i = int(row["i"])
                    value = str(row.get("t", "")).strip()
                    if i in wanted and value:
                        got[i] = value
            if task == "en" and _not_english(got.values()):
                raise ValueError(f"{data.get('model', model)} answered in Hindi, not English")
            return got
        except urllib.error.HTTPError as e:
            detail = _error_text(e.read().decode(errors="replace"))
            last_error = RuntimeError(f"HTTP {e.code} from {provider.name}: {detail}")
            refused = [o for o in ("temperature", "reasoning") if o in options and o in detail.lower()]
            if e.code in (400, 422) and refused:
                for name in refused:
                    del options[name]
                continue  # this model does not take that option: ask again without it
            if e.code in (400, 401, 402, 403, 404, 422):
                break  # bad key / model name / no tokens left: retrying will not help
            wait = max(wait, _retry_after(e.headers))
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            last_error = e
        if attempt < 2:
            time.sleep(wait)
    raise RuntimeError(f"{provider.name} ({model}) failed: {last_error}")


def run_ai(provider, key, model, task, lines, on_batch, allow_missing: bool = False) -> list[str]:
    """Translate/clean all lines. Lines the model drops or merges are re-sent in small groups,
    then one by one, so a single merged line never fails the whole video."""
    items = list(enumerate(lines))
    result: dict[int, str] = {}
    batches = [items[i : i + LINES_PER_REQUEST] for i in range(0, len(items), LINES_PER_REQUEST)]
    for n, batch in enumerate(batches, 1):
        on_batch(n, len(batches))
        result.update(ask_ai(provider, key, model, task, batch))

    for group_size in (5, 1):
        missing = [(i, t) for i, t in items if i not in result]
        if not missing:
            break
        on_batch(len(batches), len(batches))
        for g in range(0, len(missing), group_size):
            result.update(ask_ai(provider, key, model, task, missing[g : g + group_size]))

    still = [i for i, _ in items if i not in result]
    if still and not allow_missing:
        raise RuntimeError(f"{provider.name} gave no answer for {len(still)} of {len(lines)} lines")
    return [result.get(i, t) for i, t in items]


# --------------------------------------------------------------------------- speech step


def ffmpeg_exe() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # bundled ffmpeg from requirements.txt

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg not found. Run: pip install -r requirements.txt")


def load_audio(video: Path):
    import numpy as np

    proc = subprocess.run(
        [ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-i", str(video),
         "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"],
        capture_output=True,
        check=False,
        creationflags=NO_WINDOW,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"could not read audio: {proc.stderr.decode(errors='replace')[-300:]}")
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def cuda_library_dirs() -> list[Path]:
    """Folders that may hold the CUDA libraries: ./cuda next to the program, or the pip
    wheels of this Python (the .exe looks at the Python installed on the PC)."""
    bases = [ROOT / "cuda"]
    if getattr(sys, "frozen", False):
        python = shutil.which("python")
        if python:
            bases.append(Path(python).parent / "Lib" / "site-packages" / "nvidia")
    else:
        try:
            import nvidia  # namespace package from those pip wheels

            bases.extend(Path(p) for p in nvidia.__path__)
        except ImportError:
            pass
    dirs = [d for base in bases if base.is_dir() for d in [*base.glob("*/bin"), *base.glob("*/lib")]]
    return ([ROOT / "cuda"] if (ROOT / "cuda").is_dir() else []) + dirs


def cuda_libraries_ok() -> bool:
    """faster-whisper on GPU needs cuBLAS 12 and cuDNN 9. If they are missing it can hang
    instead of failing, so check that they load before trying the GPU at all."""
    import ctypes

    # Libraries installed with `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12` live inside
    # site-packages; make them findable.
    for lib_dir in cuda_library_dirs():
        os.environ["PATH"] = str(lib_dir) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(lib_dir))

    if sys.platform == "win32":
        names = [["cublas64_12.dll"], ["cudnn_ops64_9.dll", "cudnn64_9.dll"]]
        loader = ctypes.WinDLL
    else:
        names = [["libcublas.so.12"], ["libcudnn_ops.so.9", "libcudnn.so.9"]]
        loader = ctypes.CDLL
    for options in names:
        for lib in options:
            try:
                loader(lib)
                break
            except OSError:
                continue
        else:
            return False
    return True


def load_whisper(console):
    from faster_whisper import WhisperModel

    name = env("WHISPER_MODEL", "large-v3-turbo")
    device = env("WHISPER_DEVICE", "auto").lower()
    if device == "auto":
        try:
            import ctranslate2

            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            device = "cpu"
        if device == "cuda" and not cuda_libraries_ok():
            console.print("[yellow]NVIDIA GPU found, but CUDA 12 / cuDNN 9 libraries are not installed: "
                          "using CPU (see README > Speed to enable the GPU).[/]")
            device = "cpu"
    if device == "cuda":
        # float16 needs a newer GPU; older cards (e.g. GTX 10xx) still run int8 fast.
        error = ""
        import numpy as np

        for compute in ("float16", "int8_float32", "int8"):
            try:
                model = WhisperModel(name, device="cuda", compute_type=compute)
                # Loading can succeed while CUDA libraries are missing; a 1 s test run proves it works.
                list(model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), language="en")[0])
                return model, f"{name} on GPU ({compute})"
            except Exception as e:  # missing CUDA/cuDNN libraries, too little VRAM, ...
                error = str(e)
        console.print(f"[yellow]GPU not usable ({error[:120]}), using CPU instead.[/]")
    return WhisperModel(name, device="cpu", compute_type="int8"), f"{name} on CPU"


def choose_language(model, audio) -> str:
    """Pick the spoken language from 4 speech samples spread over the video.

    Whisper's own guess uses only the first piece of audio and is overconfident on Hinglish:
    it often says "English" and then writes Hindi speech as nonsense English. Treating
    English speech as Hindi still translates fine, the reverse does not, so when Hindi/Urdu
    get any real share the video is transcribed as Hindi. Urdu is the same spoken language
    and is written in Devanagari, which the AI step reads better.
    """
    setting = env("LANGUAGE", "auto").lower()
    if setting != "auto":
        return setting
    try:
        lang, _prob, probs = model.detect_language(audio, vad_filter=True, language_detection_segments=4)
    except Exception:
        return "hi"
    share = dict(probs)
    indic = share.get("hi", 0.0) + share.get("ur", 0.0)
    if lang in ("hi", "ur") or (lang == "en" and indic >= 0.05):
        return "hi"
    return lang


# Whisper stops writing after about 224 tokens per piece and drops the rest of the speech.
TOKEN_LIMIT = 220
# Whisper rejects text that compresses too well, to catch "ha ha ha ha" loops. Its limit (2.4)
# is made for Latin letters: normal text in these scripts already scores about 2.7.
INDIC = {"hi", "ur", "bn", "mr", "ne", "sa", "pa", "gu", "ta", "te", "kn", "ml", "si", "as"}


def _recognise(model, audio, language: str, seconds: int, on_progress) -> tuple[list, bool]:
    """All segments, and whether some piece was cut off at the token limit."""
    duration = len(audio) / SAMPLE_RATE
    stream, _info = model.transcribe(
        audio,
        language=language,
        task="transcribe",
        beam_size=5,
        # Above 0.4 Whisper picks words almost at random.
        temperature=[0.0, 0.2, 0.4],
        compression_ratio_threshold=4.0 if language in INDIC else 2.4,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300, "max_speech_duration_s": 12, "speech_pad_ms": 200},
        # Short pieces: scripts like Devanagari are token-heavy, so long ones hit the limit.
        chunk_length=seconds,
        condition_on_previous_text=False,
    )
    segments, tokens = [], {}
    for s in stream:
        segments.append(s)
        tokens[s.seek] = tokens.get(s.seek, 0) + len(s.tokens)
        on_progress(min(s.end, duration))
    return segments, any(n >= TOKEN_LIMIT for n in tokens.values())


def transcribe(model, audio, on_progress) -> tuple[list[tuple[float, float, str]], str]:
    language = choose_language(model, audio)
    segments, cut_off = _recognise(model, audio, language, 10, on_progress)
    if cut_off:  # very fast speech: once more in shorter pieces
        segments, _ = _recognise(model, audio, language, 6, on_progress)
    duration = len(audio) / SAMPLE_RATE
    lines = []
    for s in segments:
        text = s.text.strip()
        if not text or s.start >= duration - 0.3:
            continue  # text invented after the audio ends
        if s.avg_logprob < -1.2 or (s.no_speech_prob > 0.6 and s.avg_logprob < -0.8):
            continue  # low-confidence text over music / noise
        lines.append((s.start, min(s.end, duration), text))
    on_progress(duration)
    return lines, language


# --------------------------------------------------------------------------- output


def stamp(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"[{h:d}:{m:02d}:{s:02d}]" if h else f"[{m:02d}:{s:02d}]"


def write_txt(path: Path, times, texts: list[str], timestamps: bool) -> None:
    if timestamps:
        body = "\n".join(f"{stamp(t[0])} {x}" for t, x in zip(times, texts))
    else:
        body = " ".join(x for x in texts if x)
    path.write_text(body.strip() + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- one video


def process_video(model, video: Path, output: Path, ai, extras: set[str], timestamps: bool, say, log):
    """Turn one video into text files. `say(message, percent)` reports progress.
    Returns (language, line_count, main_txt), or None when there is no speech."""
    name = video.stem
    main_txt = output / (f"{name}.txt" if ai else f"{name}.original.txt")
    say("reading audio", 1)
    audio = load_audio(video)
    total = max(len(audio) / SAMPLE_RATE, 0.1)
    say(f"listening 0/{total:.0f}s", 5)
    lines, lang = transcribe(
        model, audio, lambda sec: say(f"listening {sec:.0f}/{total:.0f}s", 5 + 65 * sec / total)
    )
    if not lines:
        return None
    times = [(a, b) for a, b, _ in lines]
    original = [t for _, _, t in lines]

    if ai:
        provider, key, ai_model = ai
        try:
            original = run_ai(provider, key, ai_model, "clean", original,
                              lambda i, k: say(f"fixing spelling ({lang}) {i}/{k}", 72),
                              allow_missing=True)
        except RuntimeError as e:
            log(f"{video.name}: clean-up failed, using raw transcript: {e}")
        english = run_ai(provider, key, ai_model, "en", original,
                         lambda i, k: say(f"translating to English {i}/{k}", 82))
        write_txt(main_txt, times, english, timestamps)
        if "hinglish" in extras and lang in ("hi", "ur"):
            hinglish = run_ai(provider, key, ai_model, "hinglish", original,
                              lambda i, k: say(f"writing Hinglish {i}/{k}", 92))
            write_txt(output / f"{name}.hinglish.txt", times, hinglish, timestamps)
    if "original" in extras or not ai:
        write_txt(output / f"{name}.original.txt", times, original, timestamps)
    return lang, len(lines), main_txt


# --------------------------------------------------------------------------- main


def main() -> int:
    load_dotenv(ROOT / ".env")

    ap = argparse.ArgumentParser(description="Turn every video in ./source into a simple English .txt in ./output")
    ap.add_argument("--source", default=env("SOURCE_DIR", str(ROOT / "source")), help="folder with videos")
    ap.add_argument("--output", default=env("OUTPUT_DIR", str(ROOT / "output")), help="folder for .txt files")
    ap.add_argument("--force", action="store_true", help="redo videos that already have a .txt")
    args = ap.parse_args()

    from rich.console import Console
    from rich.panel import Panel
    from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

    console = Console()
    source, output = Path(args.source).resolve(), Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "transcribe_log.txt"

    def log(msg: str) -> None:
        with log_path.open("a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")

    videos = sorted(p for p in source.glob("*") if p.suffix.lower() in VIDEO_EXTS) if source.is_dir() else []
    if not videos:
        console.print(f"[red]No videos found in[/] {source}\nPut .mp4 (or .mov/.mkv/...) files there and run again.")
        return 1

    extras = {x.strip().lower() for x in env("EXTRA_OUTPUTS").split(",") if x.strip()}
    timestamps = env("TIMESTAMPS", "false").lower() in ("1", "true", "yes", "on")
    ai = pick_provider()

    console.print(Panel.fit(
        f"[bold]Video -> simple English script[/]\n"
        f"Videos:      {len(videos)} in {source}\n"
        f"Output:      {output}\n"
        f"AI model:    {f'{ai[0].name} / {ai[2]}' if ai else '[red]none (no API key in .env)[/]'}\n"
        f"Extras:      {', '.join(sorted(extras)) or 'none'}   Timestamps: {'on' if timestamps else 'off'}",
        border_style="cyan",
    ))
    if not ai:
        console.print("[yellow]No AI key found, so English is not possible. Writing the original-language "
                      "transcript (<name>.original.txt) only. Add a key to .env (see .env.example).[/]")

    with console.status("Loading speech model (first run downloads ~1.6 GB)..."):
        model, model_label = load_whisper(console)
    console.print(f"Speech model: [bold]{model_label}[/]\n")
    log(f"start: {len(videos)} videos, speech={model_label}, ai={ai[0].name + '/' + ai[2] if ai else 'none'}")

    done = skipped = failed = 0
    started_all = time.time()
    progress = Progress(
        SpinnerColumn(),
        TextColumn("{task.description}", markup=True),
        BarColumn(bar_width=None),
        TextColumn("{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
        expand=True,
    )
    with progress:
        overall = progress.add_task("[bold]All videos[/]", total=len(videos))
        for n, video in enumerate(videos, 1):
            name = video.stem
            main_txt = output / (f"{name}.txt" if ai else f"{name}.original.txt")
            if main_txt.exists() and not args.force:
                skipped += 1
                progress.console.print(f"[dim]({n}/{len(videos)}) {video.name}: already done, skipped[/]")
                progress.advance(overall)
                continue

            short = video.name if len(video.name) <= 40 else video.name[:37] + "..."
            step = progress.add_task(f"({n}/{len(videos)}) {short}: reading audio", total=100)

            def say(msg: str, pct: float | None = None) -> None:
                progress.update(step, description=f"({n}/{len(videos)}) {short}: {msg}",
                                **({"completed": pct} if pct is not None else {}))

            t0 = time.time()
            try:
                result = process_video(model, video, output, ai, extras, timestamps, say, log)
                if result is None:
                    skipped += 1
                    say("no speech found, skipped", 100)
                    log(f"{video.name}: no speech, skipped")
                    continue
                lang, count, _ = result
                done += 1
                took = time.time() - t0
                say(f"[green]done[/] in {took:.0f}s ({lang}, {count} lines)", 100)
                log(f"{video.name}: done in {took:.0f}s, language={lang}, lines={count}")
            except Exception as e:  # one bad video must not stop the batch
                failed += 1
                say(f"[red]failed: {str(e)[:80]}[/]", 100)
                log(f"{video.name}: FAILED: {e}")
            finally:
                progress.advance(overall)

    mins = (time.time() - started_all) / 60
    colour = "green" if failed == 0 else "yellow"
    console.print(f"\n[{colour}]Finished in {mins:.1f} min: {done} done, {skipped} skipped, {failed} failed.[/]")
    console.print(f"Files are in {output}  (details: {log_path.name})")
    log(f"end: done={done} skipped={skipped} failed={failed}")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
