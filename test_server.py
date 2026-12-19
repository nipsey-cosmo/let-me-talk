"""Run:  .venv\\Scripts\\python -m unittest -v

The first tests stub the speech model and the keyboard, so they need no GPU and type nothing.
The last one runs the real model on sample.wav; set LET_ME_TALK_E2E=1 to enable it.
"""
import os
import shutil
import subprocess
import tempfile
import time
import unittest
import wave
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import server

OK = {"origin": f"http://127.0.0.1:{server.PORT}"}
SECOND = np.zeros(server.RATE, np.int16).tobytes()  # one second of 16 kHz audio
BACK, ENTER = server.VK_BACK, server.VK_RETURN


class FakeKeyboard(unittest.TestCase):
    """Replaces the keyboard and the focused window. `self.keys` records every keystroke request."""

    def setUp(self):
        self.keys = []
        self.window = 1  # change it to simulate a focus change on the PC
        fakes = {
            # Like the real ones, they send nothing for empty text or zero presses.
            "type_text": lambda text: text and self.keys.append(text),
            "press_key": lambda vk, times=1: times > 0 and self.keys.append((vk, times)),
            "paste": lambda text: self.keys.append(("paste", text)),
            "foreground": lambda: self.window,
            "ENTER_DELAY": 0,
            "IMAGE_DELAY": 0,
            "draft": "",
            "draft_window": None,
            "last": "",
            "history": [],
            "images": [],
        }
        for name, fake in fakes.items():
            p = patch.object(server, name, fake)
            p.start()
            self.addCleanup(p.stop)


class ProtocolTest(FakeKeyboard):
    def setUp(self):
        super().setUp()
        self.client = TestClient(server.app)  # no `with`: the model is not loaded
        self.heard = ["hello world"]  # what the fake model returns, in order; the last one repeats
        p = patch.object(server, "transcribe", lambda audio: self.heard.pop(0) if len(self.heard) > 1 else self.heard[0])
        p.start()
        self.addCleanup(p.stop)

    @contextmanager
    def phone(self, headers=OK):
        with self.client.websocket_connect("/ws", headers=headers) as ws:
            self.hello = ws.receive_json()
            yield ws

    def say(self, ws, *chunks, rate=server.RATE, enter=False):
        ws.send_json({"type": "start", "rate": rate})
        for chunk in chunks or (SECOND,):
            ws.send_bytes(chunk)
        ws.send_json({"type": "stop", "enter": enter})
        return ws.receive_json()

    def ask(self, ws, **message):
        ws.send_json(message)
        return ws.receive_json()

    # --- dictation ---

    def test_speech_is_typed_and_becomes_the_draft(self):
        self.heard = ["hello world", "again"]
        with self.phone() as ws:
            self.assertEqual(self.hello, {"type": "draft", "draft": "", "undo": False})
            self.assertEqual(self.say(ws), {"type": "draft", "draft": "hello world ", "undo": True, "note": None})
            self.assertEqual(self.say(ws)["draft"], "hello world again ")
        self.assertEqual(self.keys, ["hello world ", "again "])

    def test_enter_toggle_submits_and_empties_the_draft(self):
        with self.phone() as ws:
            self.assertEqual(self.say(ws, enter=True)["draft"], "")
        self.assertEqual(self.keys, ["hello world", (ENTER, 1)])  # no trailing space before Enter

    def test_audio_length_reaches_the_model(self):
        seen = []
        with patch.object(server, "transcribe", lambda audio: seen.append(len(audio)) or "x"):
            with self.phone() as ws:
                self.say(ws, SECOND, SECOND)
                self.say(ws, SECOND)  # the buffer was reset
                self.say(ws, np.zeros(48000, np.int16).tobytes(), rate=48000)  # resampled to 16 kHz
                ws.send_bytes(SECOND)  # audio outside a hold is ignored
                self.say(ws, SECOND)
        self.assertEqual(seen, [32000, 16000, 16000, 16000])

    def test_accidental_tap_and_silence_type_nothing(self):
        self.heard = [""]
        with self.phone() as ws:
            self.assertEqual(self.say(ws, SECOND[:3200])["note"], "Nothing heard")
            self.assertEqual(self.say(ws), {"type": "draft", "draft": "", "undo": False, "note": "Nothing heard"})
        self.assertEqual(self.keys, [])

    # --- Enter, Clear, edit ---

    def test_enter_button_presses_enter_and_starts_a_new_draft(self):
        with self.phone() as ws:
            self.say(ws)
            self.assertEqual(self.ask(ws, type="enter")["draft"], "")
            self.assertEqual(self.say(ws)["draft"], "hello world ")
        self.assertEqual(self.keys, ["hello world ", (ENTER, 1), "hello world "])

    def test_clear_backspaces_exactly_what_was_typed(self):
        with self.phone() as ws:
            self.say(ws)
            self.assertEqual(self.ask(ws, type="clear")["draft"], "")
            self.assertEqual(self.ask(ws, type="clear")["draft"], "")  # nothing left: no keys
        self.assertEqual(self.keys, ["hello world ", (BACK, 12)])

    def test_edit_retypes_only_the_changed_tail(self):
        with self.phone() as ws:
            self.say(ws)
            self.assertEqual(self.ask(ws, type="edit", text="hello there")["draft"], "hello there")
            # The edit removed the trailing space, so the next utterance brings its own.
            self.assertEqual(self.say(ws)["draft"], "hello there hello world ")
        self.assertEqual(self.keys, ["hello world ", (BACK, 6), "there", " hello world "])

    def test_edit_turns_control_characters_into_spaces(self):
        with self.phone() as ws:
            self.assertEqual(self.ask(ws, type="edit", text="a\nb\tc")["draft"], "a b c")

    def test_focus_change_protects_the_other_window(self):
        with self.phone() as ws:
            self.say(ws)
            self.window = 2
            reply = self.ask(ws, type="edit", text="changed")
            self.assertEqual((reply["type"], reply["draft"]), ("error", "hello world "))
            reply = self.ask(ws, type="clear")  # forgets the draft, deletes nothing
            self.assertEqual(reply["draft"], "")
            self.assertIn("left alone", reply["note"])
        self.assertEqual(self.keys, ["hello world "])

    def test_speech_after_a_focus_change_starts_a_new_draft(self):
        with self.phone() as ws:
            self.say(ws)
            self.window = 2
            self.assertEqual(self.say(ws)["draft"], "hello world ")
            self.assertEqual(self.ask(ws, type="clear")["draft"], "")
        self.assertEqual(self.keys, ["hello world ", "hello world ", (BACK, 12)])

    def test_draft_survives_a_reconnect(self):
        with self.phone() as ws:
            self.say(ws)
        with self.phone():
            self.assertEqual(self.hello["draft"], "hello world ")

    def test_resend_types_the_last_text_again_in_the_new_window(self):
        with self.phone() as ws:
            self.assertEqual(self.ask(ws, type="resend")["note"], "Nothing to resend")
            self.say(ws, enter=True)  # went to a window with no text box; the draft is gone
            self.window = 2  # the user clicks into the right window
            self.assertEqual(self.ask(ws, type="resend")["draft"], "hello world ")
            self.assertEqual(self.ask(ws, type="resend", enter=True)["draft"], "")
        self.assertEqual(self.keys, ["hello world", (ENTER, 1), "hello world ", "hello world", (ENTER, 1)])

    def test_resend_works_after_typing_failed(self):
        with patch.object(server, "type_text", side_effect=OSError("locked")):
            with self.phone() as ws:
                self.assertEqual(self.say(ws)["type"], "error")
        with self.phone() as ws:
            self.assertEqual(self.ask(ws, type="resend")["draft"], "hello world ")
        self.assertEqual(self.keys, ["hello world "])

    def test_back_restores_a_clear_then_steps_back_through_utterances(self):
        self.heard = ["one", "two"]
        with self.phone() as ws:
            self.say(ws)
            self.say(ws)
            self.assertEqual(self.ask(ws, type="clear")["draft"], "")
            self.assertEqual(self.ask(ws, type="undo")["draft"], "one two ")  # the cleared text comes back
            self.assertEqual(self.ask(ws, type="undo")["draft"], "one ")  # then the last utterance goes
            self.assertEqual(self.ask(ws, type="undo")["draft"], "")
            self.assertEqual(self.ask(ws, type="undo")["note"], "Nothing to undo")
        self.assertEqual(self.keys, ["one ", "two ", (BACK, 8), "one two ", (BACK, 4), (BACK, 4)])

    def test_back_restores_an_edit(self):
        with self.phone() as ws:
            self.say(ws)
            self.ask(ws, type="edit", text="hello there")
            self.assertEqual(self.ask(ws, type="undo")["draft"], "hello world ")

    def test_back_keeps_only_the_last_steps(self):
        self.heard = ["a", "b", "c", "d", "e"]
        with self.phone() as ws:
            for _ in self.heard[:]:
                self.say(ws)
            drafts = [self.ask(ws, type="undo")["draft"] for _ in range(server.UNDO_STEPS + 1)]
        self.assertEqual(drafts, ["a b c d ", "a b c ", "a b ", "a b "])  # the 4th step was dropped

    def test_enter_and_focus_change_end_the_back_steps(self):
        with self.phone() as ws:
            self.say(ws)
            self.ask(ws, type="enter")
            self.assertEqual(self.ask(ws, type="undo")["note"], "Nothing to undo")
            self.say(ws)
            self.window = 2  # the text is in another window now: Back must not touch it
            self.assertEqual(self.ask(ws, type="undo")["note"], "The PC focus moved, so the text there was left alone")
            self.assertEqual(self.ask(ws, type="undo")["note"], "Nothing to undo")
        self.assertEqual(self.keys, ["hello world ", (ENTER, 1), "hello world "])

    # --- failures and the trust boundary ---

    def test_phone_is_told_when_undo_has_a_step(self):
        with self.phone() as ws:
            self.assertTrue(self.say(ws)["undo"])
            self.assertFalse(self.ask(ws, type="undo")["undo"])
            self.assertTrue(self.say(ws)["undo"])
        with self.phone() as ws:
            self.assertTrue(self.hello["undo"])  # still there after a reconnect
            self.assertFalse(self.ask(ws, type="enter")["undo"])

    def test_keyboard_failure_is_reported_and_connection_survives(self):
        with patch.object(server, "type_text", side_effect=OSError("locked")):
            with self.phone() as ws:
                self.assertEqual(self.say(ws), {"type": "error", "error": "locked", "draft": "", "undo": False})
                self.assertEqual(self.say(ws)["type"], "error")

    def test_foreign_origins_are_refused(self):
        # A page on another site, a look-alike ts.net host, and a client with no Origin.
        with patch.object(server, "tailscale_origin", lambda: "https://pc.tail1234.ts.net"):
            for headers in ({"origin": "https://evil.example"}, {"origin": "https://evil.tail9999.ts.net"}, {}):
                with self.assertRaises(WebSocketDisconnect):
                    with self.client.websocket_connect("/ws", headers=headers):
                        pass
            with self.phone({"origin": "https://pc.tail1234.ts.net"}) as ws:
                self.assertEqual(self.ask(ws, type="enter")["type"], "draft")
        self.assertEqual(self.keys, [(ENTER, 1)])

    def test_bad_messages_close_the_connection(self):
        too_long = '{"type": "edit", "text": "%s"}' % ("x" * (server.MAX_EDIT + 1))
        for bad in ("not json", '{"type": "start", "rate": 5}', '{"type": "start", "rate": "x"}', "[]",
                    '{"type": "edit"}', '{"type": "edit", "text": 5}', too_long):
            with self.phone() as ws:
                ws.send_text(bad)
                with self.assertRaises(WebSocketDisconnect):
                    ws.receive_json()
        self.assertEqual(self.keys, [])

    # --- images ---

    PNG = b"\x89PNG\r\n\x1a\n" + b"pixels"

    @contextmanager
    def uploads(self, name="uploads"):
        with tempfile.TemporaryDirectory() as tmp, patch.object(server, "UPLOADS", Path(tmp, name)):
            yield server.UPLOADS

    def send_image(self, data=PNG, headers=OK):
        return self.client.post("/image", content=data, headers=headers)

    def test_image_is_saved_and_its_path_joins_the_draft(self):
        with self.uploads() as folder, self.phone() as ws:
            reply = self.send_image().json()
            saved, = folder.iterdir()
            self.assertEqual((saved.suffix, saved.read_bytes()), (".png", self.PNG))
            self.assertEqual(reply, {"type": "draft", "draft": "[Image 1]", "undo": True, "note": "Image added"})
            self.assertEqual(self.say(ws)["draft"], "[Image 1] hello world ")
            self.ask(ws, type="undo")
            self.assertEqual(self.ask(ws, type="undo")["draft"], "")
        # Nothing is typed right after the image. One Backspace deletes it.
        self.assertEqual(self.keys, [("paste", str(saved)), " hello world ", (BACK, 13), (BACK, 1)])

    def test_two_images_keep_their_order_through_undo_and_edit(self):
        with self.uploads(), self.phone() as ws:
            self.send_image()
            self.say(ws)
            self.assertEqual(self.send_image().json()["draft"], "[Image 1] hello world [Image 2]")
            one, two = [k for k in self.keys if k[0] == "paste"]
            self.assertNotEqual(one, two)
            self.keys.clear()
            self.ask(ws, type="clear")
            self.assertEqual(self.ask(ws, type="undo")["draft"], "[Image 1] hello world [Image 2]")
            self.assertEqual(self.keys, [(BACK, 15), one, " hello world ", two])
            self.keys.clear()
            # The second image is kept when the words before it change. An unknown number is plain text.
            reply = self.ask(ws, type="edit", text="[Image 1] hello [Image 2] [Image 9] \ue000")
            self.assertEqual(reply["draft"], "[Image 1] hello [Image 2] [Image 9]  ")
            self.assertEqual(self.keys, [(BACK, 7), two, " [Image 9]  "])

    def test_focus_change_while_an_image_loads_stops_the_rest(self):
        with self.uploads(), self.phone() as ws:
            self.send_image()
            self.say(ws)
            self.ask(ws, type="clear")
            self.keys.clear()
            with patch.object(server, "paste", lambda path: setattr(self, "window", 2)):
                self.assertEqual(self.ask(ws, type="undo")["type"], "error")
        self.assertEqual(self.keys, [])

    def test_images_are_numbered_from_one_after_enter(self):
        with self.uploads(), self.phone() as ws:
            self.send_image()
            self.ask(ws, type="enter")
            self.assertEqual(self.send_image().json()["draft"], "[Image 1]")
        self.assertEqual(len({k for k in self.keys if k[0] == "paste"}), 2)  # two different files

    def test_image_path_with_a_space_is_quoted(self):
        with self.uploads("my uploads") as folder:
            self.send_image(b"\xff\xd8\xff" + b"pixels")
            saved, = folder.iterdir()
        self.assertEqual((saved.suffix, self.keys[0]), (".jpg", ("paste", f'"{saved}"')))

    def test_resend_pastes_an_image_again_without_enter(self):
        with self.uploads(), self.phone() as ws:
            self.send_image()
            self.window = 2
            self.assertEqual(self.ask(ws, type="resend", enter=True)["draft"], "[Image 1]")
        self.assertEqual(self.keys[0], self.keys[1])
        self.assertEqual(len(self.keys), 2)

    def test_bad_images_are_not_saved(self):
        with self.uploads() as folder, patch.object(server, "MAX_IMAGE", 100):
            for bad in (b"", b"MZ program", b"<svg onload=x>", self.PNG + b"x" * 100):
                self.assertEqual(self.send_image(bad).json()["type"], "error")
            for headers in ({"origin": "https://evil.example"}, {}):
                with patch.object(server, "tailscale_origin", lambda: "https://pc.tail1234.ts.net"):
                    self.assertEqual(self.send_image(headers=headers).status_code, 403)
            self.assertFalse(folder.exists())
        self.assertEqual(self.keys, [])

    def test_old_images_are_deleted(self):
        with self.uploads() as folder:
            folder.mkdir()
            for name, days in (("old.png", server.UPLOAD_DAYS + 1), ("recent.png", server.UPLOAD_DAYS - 1)):
                (folder / name).touch()
                os.utime(folder / name, (time.time() - days * 86400,) * 2)
            self.send_image()
            names = {f.name for f in folder.iterdir()}
        self.assertNotIn("old.png", names)
        self.assertIn("recent.png", names)
        self.assertEqual(len(names), 2)

    def test_page_is_served(self):
        self.assertIn("Tap or hold to talk", self.client.get("/").text)
        self.assertEqual(self.client.get("/fonts/hanken-grotesk-latin.woff2").content[:4], b"wOF2")


# Runs the page's own script with a fake page, clock and PC connection.
MIC_BUTTON_TEST = r"""
const assert = require('node:assert');
const src = require('node:fs').readFileSync('index.html', 'utf8').match(/<script>([\s\S]*)<\/script>/)[1];

function page() {
  let now = 1000, cap;
  const sent = [], els = {};
  const el = () => ({ on: {}, dataset: {}, value: '', style: { setProperty() {} }, blur() {}, setPointerCapture() {},
    addEventListener(type, fn) { this.on[type] = fn; } });
  const win = el();
  const doc = { ...el(), body: el(), getElementById: (id) => (els[id] ??= el()) };
  class WS { constructor() { this.readyState = 1; } send(m) { sent.push(JSON.parse(m).type); } }
  const timer = (fn, ms) => { if (ms > 1000) return cap = fn; fn(); };   // the tail runs at once
  const fakes = { document: doc, window: win, navigator: {}, WebSocket: WS, location: {}, performance: { now: () => now },
    localStorage: { getItem() {}, setItem() {} }, setTimeout: timer, clearTimeout(t) { if (t === cap) cap = null; },
    matchMedia: () => ({ matches: false }) };
  const reply = new Function(...Object.keys(fakes), src +
    ";ctx = { resume() {}, sampleRate: 16000 }; ws.onopen(); return () => ws.onmessage({ data: '{\"draft\":\"\"}' });")(...Object.values(fakes));
  const fire = (type) => els.mic.on[type]({ preventDefault() {}, pointerId: 1, key: ' ' });
  return { sent, reply, fire, win, status: () => els.status.textContent, cap: () => cap(),
    down: () => fire('pointerdown'), wait: (ms) => { now += ms; },
    up: () => { fire('pointerup'); fire('lostpointercapture'); } };   // browsers send both
}
const take = ['start', 'stop'];
let p;

p = page(); p.down(); p.wait(300); p.up();                       // a hold ends on release
assert.deepEqual(p.sent, take);

p = page(); p.down(); p.wait(299); p.up();                       // a tap goes on
assert.deepEqual(p.sent, ['start']);
assert.equal(p.status(), 'Listening. Tap to stop');
p.wait(9000); p.down(); assert.deepEqual(p.sent, take);          // the second tap ends it
p.reply(); p.wait(900); p.up(); assert.deepEqual(p.sent, take);  // its release does nothing
p.down(); p.wait(300); p.up();                                   // and the button works again
assert.deepEqual(p.sent, [...take, ...take]);

p = page(); p.fire('keydown'); p.fire('keyup'); p.fire('keydown'); p.fire('keyup');
assert.deepEqual(p.sent, take);

p = page(); p.down(); p.down(); assert.deepEqual(p.sent, ['start']);            // a second finger during a hold
p = page(); p.down(); p.fire('pointercancel'); assert.deepEqual(p.sent, take);  // a lost finger is not a tap
p = page(); p.down(); p.up(); p.win.on.blur(); assert.deepEqual(p.sent, take);  // the user left the page
p = page(); p.down(); p.up(); p.cap(); assert.deepEqual(p.sent, take);          // a forgotten tap
"""


@unittest.skipUnless(shutil.which("node"), "needs Node")
class MicButtonTest(unittest.TestCase):
    def test_tap_and_hold(self):
        run = subprocess.run(["node", "-"], input=MIC_BUTTON_TEST, cwd=Path(__file__).parent,
                             capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(run.returncode, 0, run.stderr)


class UpdateTest(unittest.TestCase):
    def test_pull_update_takes_new_commits_and_nothing_else(self):
        def git(cwd, *args):
            subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                           cwd=cwd, check=True, capture_output=True)

        def publish(text):
            (origin / "a.txt").write_text(text)
            git(origin, "add", ".")
            git(origin, "commit", "-qm", text)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            origin, clone = Path(tmp, "origin"), Path(tmp, "clone")
            origin.mkdir()
            git(origin, "init", "-q", "-b", "main")
            publish("one")
            git(tmp, "clone", "-q", str(origin), str(clone))
            with patch.object(server, "HERE", clone):
                self.assertFalse(server.pull_update())  # nothing new
                publish("two")
                self.assertTrue(server.pull_update())
                self.assertEqual((clone / "a.txt").read_text(), "two")
                self.assertFalse(server.pull_update())
                # A local edit in the way: no update, and the edit survives.
                (clone / "a.txt").write_text("mine")
                publish("three")
                self.assertFalse(server.pull_update())
                self.assertEqual((clone / "a.txt").read_text(), "mine")
            with patch.object(server, "HERE", Path(tmp)):  # not a git repo
                self.assertFalse(server.pull_update())


@unittest.skipUnless(os.environ.get("LET_ME_TALK_E2E"), "set LET_ME_TALK_E2E=1 to run the real model")
class RealModelTest(FakeKeyboard):
    def test_sample_wav_reaches_the_keyboard(self):
        with wave.open(str(Path(__file__).parent / "sample.wav")) as w:
            self.assertEqual((w.getframerate(), w.getnchannels(), w.getsampwidth()), (16000, 1, 2))
            pcm = w.readframes(w.getnframes())
        with TestClient(server.app) as client:  # `with` loads the model
            with client.websocket_connect("/ws", headers=OK) as ws:
                ws.receive_json()
                ws.send_json({"type": "start", "rate": 16000})
                ws.send_bytes(pcm)
                ws.send_json({"type": "stop"})
                draft = ws.receive_json()["draft"]
        self.assertIn("refactor", draft.lower())
        self.assertIn("postgres", draft.lower())
        self.assertEqual(self.keys, [draft])


if __name__ == "__main__":
    unittest.main()
