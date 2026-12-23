# SpeakScript

**Video to simple English script.**

Turn any video (a reel, a lecture, a vlog) into a clean, **simple English** text file. One Python file, one command.

```
source/my-video.mp4   ──►   output/my-video.txt
```

It is built for Hindi / Hinglish videos with background music, and it works for any language Whisper understands (Urdu, Bengali, Tamil, Spanish, ...).

## How it works

1. **Listening (on your PC, free).** [faster-whisper](https://github.com/SYSTRAN/faster-whisper) with the `large-v3-turbo` model writes down what is said. Silero voice detection skips music and silence. The audio is cut into short pieces, so no part of the video is lost.
2. **Clean-up and translation (AI model).** Only the **text** is sent to the AI model whose key you put in `.env`. It fixes mis-heard words, then translates into simple English. Your audio never leaves your computer.

The cost is tiny: about **$0.01 per hour of video** with Gemini Flash-Lite or DeepSeek.

## Setup (once)

You need **Python 3.10+**.

```bash
git clone https://github.com/Subham-Maity/speakscript.git
cd speakscript
pip install -r requirements.txt
```

Then create your `.env` file and add **one** AI key:

```bash
# Windows
copy .env.example .env
# Mac / Linux
cp .env.example .env
```

Open `.env` and paste your key after one of these:

| Key in `.env`        | Model used automatically   | Where to get a key                       | Notes                 |
| -------------------- | -------------------------- | ---------------------------------------- | --------------------- |
| `GEMINI_API_KEY`     | `gemini-2.5-flash-lite`    | https://aistudio.google.com/apikey       | Free tier, cheapest   |
| `DEEPSEEK_API_KEY`   | `deepseek-chat`            | https://platform.deepseek.com/api_keys   | Very cheap, good Hindi |
| `OPENAI_API_KEY`     | `gpt-4.1-mini`             | https://platform.openai.com/api-keys     |                       |
| `ANTHROPIC_API_KEY`  | `claude-haiku-5-5`         | https://console.anthropic.com/           |                       |
| `GROQ_API_KEY`       | `llama-3.3-70b-versatile`  | https://console.groq.com/keys            | Free tier, very fast  |
| `OPENROUTER_API_KEY` | `openrouter/free`          | https://openrouter.ai/keys               | Free, picks a model itself; 50 requests a day |
| `FREEMODEL_API_KEY`  | `claude-haiku-5.5`         | https://freemodel.in/dashboard           | 1M free tokens a month |

If you set more than one key, the first one in this table is used. To choose a provider yourself, set `AI_PROVIDER`; to change its model, set `AI_MODEL` (or one per provider, such as `OPENROUTER_MODEL`). The window app has a **Model** box for this.

`.env` is in `.gitignore`, so **your key is never pushed to GitHub**. Only `.env.example` (no keys) is shared.

## Use

1. Put your videos in the **`source/`** folder.
2. Run:

   ```bash
   python transcribe.py
   ```

3. Collect the results from the **`output/`** folder. Each file has the same name as its video, ending in `.txt`.

While it runs you see the chosen models, a progress bar for each video (reading audio, listening, fixing spelling, translating), and an overall bar.

- **Run it again any time.** Videos that already have a `.txt` are skipped. Use `python transcribe.py --force` to redo them.
- **One video failing does not stop the rest.** The reason is shown on screen and saved in `output/transcribe_log.txt`.
- **No AI key?** You still get `<name>.original.txt`, the transcript in the spoken language.

The first run downloads the speech model (about 1.6 GB) once.

## Window app (drag and drop)

It has two tabs. **Translate with AI** gives simple English and needs a key. **No API key** only runs the speech model on your PC and saves what was said as `<name>.original.txt`, in the spoken language, for you to translate anywhere you like.

Prefer a window to the terminal?

```bash
python gui.py
```

Drag videos or folders onto it, paste your AI key once, press **Start**. Each video shows its own progress; click a finished one to read its text, or press **Show all results**.

- **Retry failed** runs only the videos that failed, for example after your internet dropped.
- **The list is saved automatically** in `session.json`. Close the window any time: next time your videos are back, and the failed ones are still marked.
- **Clear session** empties the list. Your videos and finished text files are not deleted.

To build a Windows program, run `build.bat`. It creates `dist/SpeakScript/SpeakScript.exe` (about 400 MB, keep the whole folder together). Its `.env` and `output/` live in that folder. For GPU speed the .exe uses the CUDA libraries from your installed Python (see Speed), or from a `cuda/` folder next to it.

## Options (`.env`)

| Variable         | Default          | What it does                                                                         |
| ---------------- | ---------------- | ------------------------------------------------------------------------------------ |
| `WHISPER_MODEL`  | `large-v3-turbo` | Speech model: `large-v3` (most accurate, slow), `medium`, `small`, `base` (fastest)    |
| `WHISPER_DEVICE` | `auto`           | `auto` uses an NVIDIA GPU when available, otherwise the CPU; or set `cpu` / `cuda`    |
| `LANGUAGE`       | `auto`           | Spoken language, e.g. `hi`, `en`, `ta`. `auto` samples 4 parts of the video and treats Hindi, Urdu and Hinglish as Hindi. Set `en` only for fully English videos |
| `EXTRA_OUTPUTS`  | (empty)          | Also write `original` (spoken language) and/or `hinglish` (Roman Hindi), e.g. `original,hinglish` |
| `TIMESTAMPS`     | `false`          | `true` puts `[mm:ss]` before each line                                               |
| `SOURCE_DIR`, `OUTPUT_DIR` | `./source`, `./output` | Use other folders                                                        |

Command-line flags: `--source DIR`, `--output DIR`, `--force`.

## Speed

On a normal laptop CPU, a 1-minute video takes about 1 minute. An NVIDIA GPU is 5 to 10 times faster.

The GPU needs the CUDA 12 and cuDNN 9 libraries. The easiest way to get them (about 1 GB):

```bash
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12==9.*
```

The script finds them on its own. If they are missing, it says so and uses the CPU, so it never gets stuck. Older cards such as the GTX 10xx series run in `int8` mode automatically.

## Privacy

- Audio and video stay on your machine.
- Only the transcript text goes to the AI provider you chose, under that provider's terms.
- Keys are read from `.env`, which git ignores.

## Troubleshooting

| Problem                                | Fix                                                                                     |
| -------------------------------------- | --------------------------------------------------------------------------------------- |
| `No videos found`                      | Put the files in `source/`, or pass `--source "path"`                                  |
| `HTTP 401` / `HTTP 403`                | The key is wrong or has no credit; check `.env`                                         |
| `HTTP 402`                             | No tokens or credit left; top up, or choose another AI and press Retry failed           |
| `HTTP 404` / model not found           | The provider renamed its model; set `AI_MODEL` in `.env` to a current one              |
| `HTTP 429`                             | Rate limit on a free key; wait, or add a second provider's key and set `AI_PROVIDER`   |
| Wrong language detected                | Set `LANGUAGE=hi` (or your language) in `.env`, delete that video's `.txt`, run again    |
| Some videos failed                     | In the window, press **Retry failed**. In the terminal, just run `python transcribe.py` again: finished videos are skipped, failed ones are retried |
| Redo one video                         | Delete its `.txt` from `output/` and run again (or `--force` to redo all)                |
| Slow                                   | Use a GPU, or `WHISPER_MODEL=small` (less accurate)                                     |

## License

MIT. See [LICENSE](LICENSE).
