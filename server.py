"""let-me-talk: phone mic -> PC cursor.

The phone page streams 16 kHz PCM over a WebSocket while the mic button is held.
On release the audio is transcribed on the GPU and typed into the focused window.
An image from the phone is saved in uploads/ and its path is pasted there.

Run:  .venv\\Scripts\\python server.py             restarts the server if it exits
      .venv\\Scripts\\python server.py --once      one run, no restart
      .venv\\Scripts\\python server.py --install   start at every logon, as let-me-talk.exe
Add --auto-update to pull new code from the git remote and restart on it.
"""
import asyncio
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from ctypes import wintypes
from datetime import datetime
from pathlib import Path

import numpy as np
from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket

HERE = Path(__file__).resolve().parent
APP = "let-me-talk"
PORT = 8765
RATE = 16000  # what Whisper wants
MODEL = "large-v3-turbo"
LANGUAGE = "en"  # fixed language skips detection: faster, and no wrong guesses on short clips
MAX_SECONDS = 300  # cap on one recording; same as MAX_MS in index.html
MIN_SECONDS = 0.3  # shorter than this has no word in it
MAX_EDIT = 5000  # characters in one edit from the phone
MAX_IMAGE = 15_000_000  # bytes in one image from the phone
UPLOADS = HERE / "uploads"
UPLOAD_DAYS = 7  # older images are deleted when a new one arrives
ENTER_DELAY = 0.15  # terminals read a fast burst as a paste; Enter inside it becomes a newline, not submit
PASTE_DELAY = 0.4  # the window reads the clipboard a moment after Ctrl+V; only then is the old content put back
IMAGE_DELAY = 3  # Claude Code needs up to 2.6 s to show a big image; text typed before that lands in front of it
UPDATE_CHECK = 300  # seconds between looks at the git remote, with --auto-update
NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW}  # without it, each helper command flashes a console

# pythonw (autostart) has no console, so log to a file instead.
# Append, so the reason for a crash is still there after the restart.
if sys.stdout is None:
    sys.stdout = sys.stderr = open(HERE / "server.log", "a", buffering=1, encoding="utf-8")


# --- transcription -----------------------------------------------------------

model = None


def load_model():
    global model
    # ctranslate2 loads cuBLAS/cuDNN by file name, so the pip-installed DLL folders must be on PATH.
    for d in (Path(sys.prefix) / "Lib" / "site-packages" / "nvidia").glob("*/bin"):
        os.environ["PATH"] = f"{d};{os.environ['PATH']}"
        os.add_dll_directory(str(d))
    from faster_whisper import WhisperModel

    model = WhisperModel(MODEL, device="cuda", compute_type="float16")
    # Warm-up, so the first real press is fast. Two calls: the voice filter drops
    # silence before it reaches the GPU, so the second call skips the filter.
    silence = np.zeros(RATE, np.float32)
    transcribe(silence)
    list(model.transcribe(silence, language=LANGUAGE)[0])


def transcribe(audio: np.ndarray) -> str:
    hotwords_file = HERE / "hotwords.txt"  # read every time: edits apply without a restart
    words = hotwords_file.read_text("utf-8").split() if hotwords_file.exists() else []
    segments, _ = model.transcribe(
        audio,
        language=LANGUAGE,
        # Commas and a full stop matter: Whisper copies the style of this list,
        # and a bare word list made it drop sentence punctuation.
        hotwords=", ".join(words) + "." if words else None,
        vad_filter=True,  # stops Whisper inventing text on silence
        condition_on_previous_text=False,
    )
    return " ".join(s.text.strip() for s in segments).strip()


# --- keyboard injection ------------------------------------------------------

INPUT_KEYBOARD, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE = 1, 0x2, 0x4
VK_BACK, VK_RETURN, VK_CONTROL, VK_V = 0x08, 0x0D, 0x11, 0x56
CF_UNICODETEXT, CF_DIB, CF_HDROP = 13, 8, 15  # text, a picture, copied files


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class MOUSEINPUT(ctypes.Structure):  # unused, but it sets the size Windows expects for INPUT
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class INPUT(ctypes.Structure):
    class _U(ctypes.Union):
        _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT)]

    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _U)]


def _key(vk=0, scan=0, flags=0):
    return INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(vk, scan, flags, 0, 0))


def _send(inputs):
    user32 = ctypes.WinDLL("user32")
    user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
    user32.SendInput.restype = wintypes.UINT
    arr = (INPUT * len(inputs))(*inputs)
    if user32.SendInput(len(arr), arr, ctypes.sizeof(INPUT)) != len(arr):
        raise OSError("Windows refused the keystrokes (is the PC locked?)")


def type_text(text: str):
    """Type text into the focused window as Unicode key events.

    Typing, not clipboard paste: it leaves the clipboard alone and works in
    terminals where Ctrl+V does not paste.
    """
    raw = text.encode("utf-16-le")  # UTF-16 units, so emoji and accents survive
    units = [int.from_bytes(raw[i:i + 2], "little") for i in range(0, len(raw), 2)]
    if units:
        _send([_key(scan=u, flags=KEYEVENTF_UNICODE | up) for u in units for up in (0, KEYEVENTF_KEYUP)])


def press_key(vk: int, times: int = 1):
    if times > 0:
        _send([_key(vk=vk, flags=up) for _ in range(times) for up in (0, KEYEVENTF_KEYUP)])


def swap_clipboard(new: dict) -> dict:
    """Put {format: bytes} on the clipboard. Returns the text, picture or files that were there."""
    user32, kernel32 = ctypes.WinDLL("user32"), ctypes.WinDLL("kernel32")
    handle = ctypes.c_void_p  # the ctypes default is 32 bits, which cuts handles short
    user32.OpenClipboard.argtypes = (handle,)
    user32.GetClipboardData.argtypes, user32.GetClipboardData.restype = (wintypes.UINT,), handle
    user32.SetClipboardData.argtypes, user32.SetClipboardData.restype = (wintypes.UINT, handle), handle
    kernel32.GlobalAlloc.argtypes, kernel32.GlobalAlloc.restype = (wintypes.UINT, ctypes.c_size_t), handle
    kernel32.GlobalSize.argtypes, kernel32.GlobalSize.restype = (handle,), ctypes.c_size_t
    kernel32.GlobalLock.argtypes, kernel32.GlobalLock.restype = (handle,), handle
    kernel32.GlobalUnlock.argtypes = (handle,)
    for _ in range(20):  # another program can hold it for a moment
        if user32.OpenClipboard(None):
            break
        time.sleep(0.02)
    else:
        raise OSError("Another program is using the clipboard. Try again.")
    try:
        old = {}
        # ponytail: other formats (e.g. the styling of copied rich text) are lost; add them here if that matters.
        for fmt in (CF_UNICODETEXT, CF_DIB, CF_HDROP):
            mem = user32.IsClipboardFormatAvailable(fmt) and user32.GetClipboardData(fmt)
            if mem:
                old[fmt] = ctypes.string_at(kernel32.GlobalLock(mem), kernel32.GlobalSize(mem))
                kernel32.GlobalUnlock(mem)
        user32.EmptyClipboard()
        for fmt, data in new.items():
            mem = kernel32.GlobalAlloc(0x2, len(data))  # GMEM_MOVEABLE; Windows owns it after SetClipboardData
            ctypes.memmove(kernel32.GlobalLock(mem), data, len(data))
            kernel32.GlobalUnlock(mem)
            if not user32.SetClipboardData(fmt, mem):
                raise OSError("Windows refused the clipboard text")
        return old
    finally:
        user32.CloseClipboard()


def paste(text: str):
    """Paste text with Ctrl+V. Claude Code turns a pasted image path into [Image #1], but not a typed one."""
    old = swap_clipboard({CF_UNICODETEXT: (text + "\0").encode("utf-16-le")})
    try:
        _send([_key(vk=VK_CONTROL), _key(vk=VK_V), _key(vk=VK_V, flags=KEYEVENTF_KEYUP),
               _key(vk=VK_CONTROL, flags=KEYEVENTF_KEYUP)])
        time.sleep(PASTE_DELAY)
    finally:
        swap_clipboard(old)


def foreground() -> int:
    return ctypes.WinDLL("user32").GetForegroundWindow()


# --- draft -------------------------------------------------------------------
# The text this server typed since the last Enter or Clear. The phone shows it
# and can edit or clear it. The PC side is changed with Backspace, which is only
# safe while the window that received the text still has focus.

draft = ""
draft_window = None
last = ""  # the last thing heard, kept after Enter or a focus change so Resend can type it again
history = []  # earlier drafts, newest last, for Undo. Emptied with the draft on Enter or a focus change.
UNDO_STEPS = 3

# An image in the draft is one private-use character: MARK + its place in `images`.
# One character, because one Backspace deletes a whole [Image #1] in Claude Code.
# In a window that shows the path instead, that Backspace deletes too little, never too much.
images = []  # paths of the images in the draft and its undo steps
MARK = 0xE000
ANY_MARK = "[\ue000-\uf8ff]"


def phone_draft() -> dict:
    """The draft as the phone shows it, with [Image 1] for an image."""
    text = re.sub(ANY_MARK, lambda m: f"[Image {ord(m[0]) - MARK + 1}]", draft)
    return {"draft": text, "undo": bool(history)}


def from_phone(text: str) -> str:
    """Turn an edit from the phone back into draft text."""
    # Control characters would act as keys (Tab, Enter), so they become spaces. The phone never sends a raw mark.
    text = re.sub(rf"[\x00-\x1f\x7f]|{ANY_MARK}", " ", text)
    return re.sub(r"\[Image (\d{1,4})\]",
                  lambda m: chr(MARK + int(m[1]) - 1) if 1 <= int(m[1]) <= len(images) else m[0], text)


def type_draft(text: str):
    window = foreground()
    parts = [p for p in re.split(f"({ANY_MARK})", text) if p]
    for i, part in enumerate(parts):
        if re.fullmatch(ANY_MARK, part):
            paste(images[ord(part) - MARK])
            if i < len(parts) - 1:
                time.sleep(IMAGE_DELAY)
                if foreground() != window:
                    raise OSError("The PC focus moved to another window, so the rest of the text was not typed")
        else:
            type_text(part)


def forget():
    """End the draft: the text on the PC stays, but can no longer be edited or undone."""
    global draft
    draft = ""
    history.clear()
    images.clear()


def check_focus():
    """Text in another window belongs to an earlier draft: leave it there."""
    global draft_window
    if draft_window != foreground():
        forget()
        draft_window = foreground()


def save_step():
    history.append(draft)
    del history[:-UNDO_STEPS]


def undo():
    """Put the draft back to what it was before the last utterance, Clear or edit."""
    if not history:
        return "Nothing to undo"
    note = replace_draft(history[-1], save=False)
    if history:  # a focus change inside replace_draft can empty it
        history.pop()
    return note


def resend(enter: bool):
    """Type the last transcription again, e.g. after it went to a window with no text box."""
    if not last:
        return "Nothing to resend"
    if last.strip('"').startswith(str(UPLOADS)):
        return add_image_to_draft(last)
    add_to_draft(last, enter)


def add_image_to_draft(path: str):
    check_focus()
    if path not in images:
        images.append(path)
    # No Enter: the words about the image come next. No space either: it would land in front of a big image
    # (see IMAGE_DELAY), and the next utterance brings its own.
    add_to_draft(chr(MARK + images.index(path)), False, end="")
    return "Image added"


def add_to_draft(text: str, enter: bool, end=" "):
    global draft, draft_window
    check_focus()
    if draft and not draft[-1].isspace():
        text = " " + text  # after an image, or an edit that removed the trailing space
    if enter:
        type_text(text)
        time.sleep(ENTER_DELAY)
        press_key(VK_RETURN)
        forget()  # submitted text cannot be taken back
    else:
        type_draft(text + end)  # the space lets the next utterance continue the line
        save_step()  # after typing: if that fails, there is nothing to undo
        draft += text + end
    draft_window = foreground()


def replace_draft(new: str, save=True):
    """Turn the typed draft into `new` with the fewest keystrokes. Clear is replace_draft("")."""
    global draft, draft_window
    if draft and draft_window != foreground():
        if new:
            raise OSError("The PC focus moved to another window. Click back into it, then edit.")
        forget()  # Clear cannot delete text in a window that lost focus
        return "The PC focus moved, so the text there was left alone"
    if save and new != draft:
        save_step()
    keep = len(os.path.commonprefix([draft, new]))
    # ponytail: one Backspace per code point. A multi-part emoji can need more; count graphemes if that matters.
    press_key(VK_BACK, len(draft) - keep)
    type_draft(new[keep:])
    draft = new
    draft_window = foreground()


def press_enter():
    press_key(VK_RETURN)
    forget()


# --- web ---------------------------------------------------------------------

LOCAL_ORIGINS = {f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"}
_tailscale_origin = None


def tailscale_origin():
    """https://<this-pc>.<tailnet>.ts.net, asked from Tailscale once and then cached."""
    global _tailscale_origin
    if _tailscale_origin is None:
        exe = shutil.which("tailscale") or r"C:\Program Files\Tailscale\tailscale.exe"
        try:
            out = subprocess.run([exe, "status", "--json", "--peers=false"],
                                 capture_output=True, text=True, timeout=5, **NO_WINDOW).stdout
            name = json.loads(out)["Self"]["DNSName"].rstrip(".")
            _tailscale_origin = f"https://{name}" if name else None
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
            pass
    return _tailscale_origin


def origin_allowed(origin) -> bool:
    # WebSockets ignore the same-origin policy: without this check, any web page open
    # on this PC could connect to localhost and type into the focused window.
    # The match is exact, because anyone can host a page on some other *.ts.net name.
    return origin is not None and (origin in LOCAL_ORIGINS or origin == tailscale_origin())


def handle(pcm: bytes, rate: int, enter: bool):
    """Transcribe one recording and type it. Returns a note for the phone, or None."""
    audio = np.frombuffer(pcm[:len(pcm) // 2 * 2], np.int16).astype(np.float32) / 32768
    if rate != RATE:
        # ponytail: linear resample with no low-pass filter. Only browsers that refuse a
        # 16 kHz AudioContext get here; use scipy.signal.resample_poly if they sound bad.
        n = int(len(audio) * RATE / rate)
        audio = np.interp(np.arange(n) * (rate / RATE), np.arange(len(audio)), audio).astype(np.float32)
    if len(audio) < RATE * MIN_SECONDS:
        return "Nothing heard"
    started = time.perf_counter()
    text = transcribe(audio)
    print(f"{len(audio) / RATE:.1f}s of audio -> {len(text)} chars in {time.perf_counter() - started:.2f}s")
    if not text:
        return "Nothing heard"
    global last
    last = text  # before typing: if typing fails, Resend still has it
    add_to_draft(text, enter)


def add_image(data: bytes):
    """Save an image and paste its path: terminals take text, and coding agents open an image from its path."""
    # The bytes decide the type, not the name or the header that the sender chose.
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        suffix = ".png"
    elif data.startswith(b"\xff\xd8\xff"):
        suffix = ".jpg"
    else:
        raise ValueError("Only PNG and JPEG images work")
    UPLOADS.mkdir(exist_ok=True)
    for old in UPLOADS.iterdir():
        try:
            if old.stat().st_mtime < time.time() - UPLOAD_DAYS * 86400:
                old.unlink()
        except OSError:
            pass  # open in another program: the next image tries again
    path = UPLOADS / f"{datetime.now():%Y%m%d-%H%M%S-%f}{suffix}"
    path.write_bytes(data)
    global last
    last = f'"{path}"' if " " in str(path) else str(path)  # before typing, as in handle()
    return add_image_to_draft(last)


async def perform(action, *args) -> dict:
    """Run a keyboard action off the event loop. Returns the message that tells the phone the new draft."""
    try:
        result = {"type": "draft", "note": await asyncio.to_thread(action, *args)}
    except Exception as e:  # report to the phone; do not drop the connection
        print(f"error: {e!r}")
        result = {"type": "error", "error": str(e)}
    return {**result, **phone_draft()}


async def image(request):
    """One image as the raw request body. A POST, not the WebSocket: a slow upload there blocks the keep-alive."""
    if not origin_allowed(request.headers.get("origin")):
        return Response(status_code=403)
    data, size = bytearray(), 0
    async for chunk in request.stream():  # read to the end even when too big, or the phone never sees the reply
        size += len(chunk)
        if size <= MAX_IMAGE:
            data += chunk
    if size > MAX_IMAGE:
        return JSONResponse({"type": "error", "error": f"The image is over {MAX_IMAGE // 1_000_000} MB", **phone_draft()})
    return JSONResponse(await perform(add_image, bytes(data)))


async def ws_endpoint(ws: WebSocket):
    if not origin_allowed(ws.headers.get("origin")):
        await ws.close(code=1008)
        return
    await ws.accept()
    await ws.send_json({"type": "draft", **phone_draft()})

    async def run(action, *args):
        await ws.send_json(await perform(action, *args))

    # ponytail: one buffer per connection and no transcription queue. Fine for one phone.
    buf, rate, recording = bytearray(), RATE, False
    while True:
        msg = await ws.receive()
        if msg["type"] == "websocket.disconnect":
            return
        if msg.get("bytes") is not None:
            if recording and len(buf) < MAX_SECONDS * rate * 2:
                buf += msg["bytes"]
            continue
        try:
            cmd = json.loads(msg["text"])
            kind = cmd["type"]
        except (ValueError, KeyError, TypeError):
            await ws.close(code=1003)
            return
        if kind == "start":
            try:
                rate = int(cmd.get("rate", RATE))
            except (ValueError, TypeError):
                rate = 0
            if not 8000 <= rate <= 96000:
                await ws.close(code=1003)
                return
            buf.clear()
            recording = True
        elif kind == "stop" and recording:
            recording = False
            await run(handle, bytes(buf), rate, cmd.get("enter") is True)
        elif kind == "enter":
            await run(press_enter)
        elif kind == "resend":
            await run(resend, cmd.get("enter") is True)
        elif kind == "undo":
            await run(undo)
        elif kind == "clear":
            await run(replace_draft, "")
        elif kind == "edit":
            text = cmd.get("text")
            if not isinstance(text, str) or len(text) > MAX_EDIT:
                await ws.close(code=1003)
                return
            await run(replace_draft, from_phone(text))


async def index(request):
    return FileResponse(HERE / "index.html", headers={"Cache-Control": "no-cache"})


async def font(request):
    return FileResponse(HERE / "fonts" / "hanken-grotesk-latin.woff2", headers={"Cache-Control": "max-age=31536000"})


@asynccontextmanager
async def lifespan(app):
    await asyncio.to_thread(load_model)
    print(f"ready on http://127.0.0.1:{PORT}")
    yield


app = Starlette(routes=[
    Route("/", index),
    Route("/fonts/hanken-grotesk-latin.woff2", font),
    Route("/image", image, methods=["POST"]),
    WebSocketRoute("/ws", ws_endpoint),
], lifespan=lifespan)

# --- running it: restart loop, updates, autostart ----------------------------

def pull_update() -> bool:
    """Fast-forward this checkout to its upstream branch. True if new code arrived."""
    def git(*args):
        return subprocess.run(["git", "-C", str(HERE), *args], capture_output=True, text=True, timeout=120,
                              env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, **NO_WINDOW).stdout.strip()
    try:
        before = git("rev-parse", "HEAD")
        git("pull", "--ff-only", "--quiet")  # changes nothing when offline, diverged, or a local edit is in the way
        return git("rev-parse", "HEAD") != before
    except (OSError, subprocess.SubprocessError):
        return False  # no git, or it hung


def supervise(auto_update: bool):
    """Run the server as a child process and start it again whenever it exits."""
    # ponytail: if this loop itself is killed, nothing restarts until the next logon.
    script = str(Path(__file__).resolve())

    def restart_self():  # this loop is code too, so new code needs a new loop
        subprocess.Popen([sys.executable, script, *sys.argv[1:]])

    if auto_update and pull_update():
        return restart_self()
    delay = 3
    while True:
        started = time.monotonic()
        child = subprocess.Popen([sys.executable, script, "--once"])
        while True:
            try:
                code = child.wait(UPDATE_CHECK if auto_update else None)
                break
            except subprocess.TimeoutExpired:
                if pull_update():
                    print("new code pulled; restarting")
                    # /T takes the whole tree: under a plain venv, `child` is only a launcher for the real Python.
                    subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"], capture_output=True, **NO_WINDOW)
                    return restart_self()
        # A server that dies young (port taken, broken GPU driver) gets a longer wait each time.
        delay = 3 if time.monotonic() - started > 60 else min(delay * 2, 300)
        print(f"server exited with code {code}; restart in {delay}s")
        time.sleep(delay)


def named_python() -> Path:
    """Make .venv\\Scripts\\let-me-talk.exe, a Python that Task Manager shows under that name."""
    if sys.prefix == sys.base_prefix:
        sys.exit("Run --install with the Python of the project's virtual environment.")
    base, exe = Path(sys.base_prefix), Path(sys.prefix) / "Scripts" / f"{APP}.exe"
    try:
        # A real copy of pythonw.exe and its DLLs. The venv's own pythonw.exe is only a launcher,
        # and both show as "Python" in Task Manager.
        shutil.copy2(base / "pythonw.exe", exe)
        for dll in (*base.glob("python3*.dll"), *base.glob("vcruntime*.dll")):
            shutil.copy2(dll, exe.parent)
    except PermissionError:
        sys.exit(f"{APP} is running. Stop it first:  taskkill /IM {APP}.exe /F")
    # Task Manager shows the file description ("Python") when there is one,
    # so remove the version resource from the copy. Then it shows the file name.
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.BeginUpdateResourceW.restype = wintypes.HANDLE
    kernel32.BeginUpdateResourceW.argtypes = (wintypes.LPCWSTR, wintypes.BOOL)
    kernel32.UpdateResourceW.argtypes = (wintypes.HANDLE, wintypes.LPVOID, wintypes.LPVOID, wintypes.WORD,
                                         wintypes.LPVOID, wintypes.DWORD)
    kernel32.EndUpdateResourceW.argtypes = (wintypes.HANDLE, wintypes.BOOL)
    for language in (0x0409, 0):  # US English in python.org builds; neutral as a second try
        # One update session per try: a failed delete spoils the whole session.
        handle = kernel32.BeginUpdateResourceW(str(exe), False)
        deleted = kernel32.UpdateResourceW(handle, 16, 1, language, None, 0)  # 16 = RT_VERSION, 1 = its id
        kernel32.EndUpdateResourceW(handle, not deleted)
        if deleted:
            break
    return exe


def install():
    """Start now and at every logon."""
    import winreg

    command = [str(named_python()), str(Path(__file__).resolve()), *(a for a in sys.argv[1:] if a != "--install")]
    run_key = r"Software\Microsoft\Windows\CurrentVersion\Run"
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, run_key, 0, winreg.KEY_SET_VALUE) as key:
        winreg.SetValueEx(key, APP, 0, winreg.REG_SZ, subprocess.list2cmdline(command))
    subprocess.Popen(command)
    print(f"{APP} is running now and starts at every logon. The log is {HERE / 'server.log'}")


if __name__ == "__main__":
    if "--install" in sys.argv:
        install()
    elif "--once" in sys.argv:
        import uvicorn

        # Localhost only. `tailscale serve` is the one way in from other devices.
        uvicorn.run(app, host="127.0.0.1", port=PORT)
    else:
        supervise("--auto-update" in sys.argv)
