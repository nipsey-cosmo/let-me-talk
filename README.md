# let-me-talk

Tap or hold a button on your phone and talk. The text is typed at the cursor on your PC.

I use it to talk to coding agents in a terminal, but it types into any window that has focus.

The phone is only the mic. Your PC does the transcription with faster-whisper (`large-v3-turbo`) on its own GPU, so no audio leaves your network and there is nothing to pay for. A 30 second prompt takes about half a second on an RTX 4070 SUPER.

## What you need

- Windows 10 or 11
- An NVIDIA GPU
- Python 3.12
- Tailscale on the PC and on the phone

It does not run on macOS or Linux, and there is no CPU mode.

## Setup

```powershell
git clone https://github.com/nipsey-cosmo/let-me-talk
cd let-me-talk
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python server.py --install
tailscale serve --bg 8765
```

`--install` starts the app and adds it to your logon. It runs as `let-me-talk.exe`, so you can find it in Task Manager. The first start downloads the model (about 1.6 GB).

Then open `https://<your-pc>.<your-tailnet>.ts.net` on the phone. Tap once to turn on the mic, then tap or hold to talk. Add the page to your home screen so it opens full screen.

## Using it

- Hold the mic button, talk, let go. Or tap it, talk, tap it again. The text appears on the PC and on the phone.
- A recording stops by itself after 5 minutes, or when you leave the page. What you said until then is typed.
- **Enter** presses Enter on the PC.
- **Clear** (under the text) deletes what you dictated since the last Enter.
- **Undo** (top right) undoes the last utterance, Clear or edit, up to 3 steps. Enter or a focus change on the PC ends the steps.
- **Resend** types the last thing you said again. If it went to a window with no text box, click the right place on the PC, then tap it.
- The picture button sends a screenshot or photo. The PC saves it in `uploads` and pastes its path, so you can talk about it next. Claude Code shows it as `[Image #1]`, other windows show the path. It never presses Enter by itself. If Claude Code asks for permission each time, add the `uploads` folder to `permissions.additionalDirectories` in its settings.
- Tap the text to edit it. The PC retypes only the part you changed.
- "Press Enter after the text" sends each prompt as soon as you let go or tap to stop.
- The screen stays on while the page is open.

## Hotwords

Whisper gets names wrong, e.g. "Postgres" or the name of your project. Copy `hotwords.example.txt` to `hotwords.txt` and put your own words in it, one per line. The file is read on every press, so there is no restart. `hotwords.txt` is gitignored.

## Updates

Add `--auto-update` and the PC pulls new commits from the git remote every 5 minutes, then restarts on them:

```powershell
.venv\Scripts\python server.py --install --auto-update
```

Only turn this on for a repo you control, e.g. your own fork. Whoever can push to that branch can change code that types into your PC.

## Stop or remove

```powershell
taskkill /IM let-me-talk.exe /F
reg delete HKCU\Software\Microsoft\Windows\CurrentVersion\Run /v let-me-talk /f
```

The first line stops it until the next logon. The second line drops it from your logon.

## Security

- The server listens on localhost only. `tailscale serve` is the only way in, so only devices on your tailnet can reach it. Do not use `tailscale funnel`.
- It accepts WebSocket connections and images from its own page only, so no other website can type into your PC.
- Every device on your tailnet can open the page and type. Only share your tailnet with people you trust.

## Limits

- An image goes through the clipboard. Copied text, pictures and files are put back after it, but text loses its styling.
- Clear and Undo delete an image with one Backspace. That is right for `[Image #1]` in Claude Code, but a window that shows the path loses only the last character.
- Images must be PNG or JPEG, up to 15 MB. Images older than 7 days are deleted when a new one arrives.
- Text goes to whichever window has focus on the PC.
- Clear and edit use Backspace, so they only work while that window still has focus.
- Nothing is typed while the PC is locked, or into windows that run as administrator.
- English only by default. Change `LANGUAGE` at the top of `server.py`.

## Development

```powershell
.venv\Scripts\python server.py --once       # one run with a console, no restart loop
.venv\Scripts\python -m unittest -v         # no GPU needed, types nothing; the mic button test needs Node
$env:LET_ME_TALK_E2E = 1; .venv\Scripts\python -m unittest -v   # also runs the real model on sample.wav
```

The settings are constants at the top of `server.py` (model, language, port) and at the top of the script in `index.html` (`TAIL_MS`, `PREROLL_MS`, `TAP_MS`). With no console, the log goes to `server.log`.
