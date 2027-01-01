"""GTK4/libadwaita push-to-talk desktop app for Broco.

Run with Ubuntu's system Python so PyGObject/libadwaita do not need to be
installed into the uv virtualenv:

    /usr/bin/python3 -m broco.voice.desktop
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

try:
    import gi

    gi.require_version("Gtk", "4.0")
    gi.require_version("Adw", "1")
    from gi.repository import Adw, Gdk, Gio, GLib, Gtk
except (ImportError, ValueError) as exc:  # pragma: no cover - depends on system packages
    print(
        "Broco Voice requires GTK4/libadwaita for Python. Install:\n"
        "  sudo apt install python3-gi gir1.2-gtk-4.0 gir1.2-adw-1",
        file=sys.stderr,
    )
    raise SystemExit(1) from exc

from broco.voice.client import (
    AudioRecorder,
    BackendClient,
    VoiceClientError,
    play_wav,
)

VOICE_DIR = Path(__file__).resolve().parent
CSS_PATH = VOICE_DIR / "assets" / "voice.css"
ICON_PATH = VOICE_DIR.parent / "static" / "broco.svg"


class VoiceController:
    """Owns the push-to-talk UI and background audio/HTTP work."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self.client = BackendClient.from_env()
        self.recorder = AudioRecorder()
        self.conversation_id: int | None = None
        self.recording = False
        self.busy = False
        self.window: Any = None
        self.talk_button: Any = None
        self.status_label: Any = None
        self.transcript_label: Any = None
        self.reply_label: Any = None
        self.spinner: Any = None

    def build_window(self) -> None:
        window = Adw.ApplicationWindow(application=self.app)
        window.set_title("Broco Voice")
        window.set_default_size(420, 360)
        window.connect("close-request", self._on_close)
        self.window = window

        header = Adw.HeaderBar()
        title_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        if ICON_PATH.is_file():
            icon = Gtk.Image.new_from_file(str(ICON_PATH))
            icon.set_pixel_size(22)
            title_box.append(icon)
        title_label = Gtk.Label(label="Broco Voice")
        title_label.add_css_class("title")
        title_box.append(title_label)
        header.set_title_widget(title_box)

        new_button = Gtk.Button.new_from_icon_name("document-new-symbolic")
        new_button.set_tooltip_text("New conversation")
        new_button.add_css_class("flat")
        new_button.connect("clicked", self._on_new_clicked)
        header.pack_end(new_button)

        main_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        main_box.set_margin_top(18)
        main_box.set_margin_bottom(20)
        main_box.set_margin_start(24)
        main_box.set_margin_end(24)

        self.talk_button = Gtk.Button()
        self.talk_button.add_css_class("talk-button")
        self.talk_button.set_halign(Gtk.Align.CENTER)
        self.talk_button.set_size_request(112, 112)
        self.talk_button.set_tooltip_text("Click to start or stop recording")
        mic_icon = Gtk.Image.new_from_icon_name("audio-input-microphone-symbolic")
        mic_icon.set_pixel_size(44)
        self.talk_button.set_child(mic_icon)
        self.talk_button.connect("clicked", self._on_talk_clicked)
        main_box.append(self.talk_button)

        self.spinner = Gtk.Spinner()
        self.spinner.set_halign(Gtk.Align.CENTER)
        self.spinner.set_visible(False)
        main_box.append(self.spinner)

        self.status_label = Gtk.Label(label="Checking backend...")
        self.status_label.add_css_class("status-label")
        self.status_label.set_wrap(True)
        self.status_label.set_justify(Gtk.Justification.CENTER)
        main_box.append(self.status_label)

        card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        card.add_css_class("card")
        card.set_margin_top(4)

        you_label = Gtk.Label(label="YOU")
        you_label.add_css_class("section-title")
        you_label.set_halign(Gtk.Align.START)
        card.append(you_label)

        self.transcript_label = Gtk.Label(label="Your words will appear here.")
        self.transcript_label.add_css_class("transcript")
        self.transcript_label.set_wrap(True)
        self.transcript_label.set_selectable(True)
        self.transcript_label.set_xalign(0.0)
        card.append(self.transcript_label)

        broco_label = Gtk.Label(label="BROCO")
        broco_label.add_css_class("section-title")
        broco_label.set_halign(Gtk.Align.START)
        broco_label.set_margin_top(6)
        card.append(broco_label)

        self.reply_label = Gtk.Label(label="The reply will appear here.")
        self.reply_label.add_css_class("reply")
        self.reply_label.set_wrap(True)
        self.reply_label.set_selectable(True)
        self.reply_label.set_xalign(0.0)
        card.append(self.reply_label)

        main_box.append(card)

        toolbar = Adw.ToolbarView()
        toolbar.add_top_bar(header)
        toolbar.set_content(main_box)
        window.set_content(toolbar)

    def start_backend_check(self) -> None:
        threading.Thread(target=self._check_backend, daemon=True).start()

    def _check_backend(self) -> None:
        if not self.client.health():
            self._ui_call(
                lambda: self._set_status(
                    "Backend offline — start broco-web or use scripts/broco-voice",
                    error=True,
                )
            )
            return
        try:
            status = self.client.status()
        except VoiceClientError as exc:
            message = str(exc)
            self._ui_call(lambda: self._set_status(message, error=True))
            return
        stt_ok = bool(status.get("stt_available"))
        tts_ok = bool(status.get("tts_available"))
        if not stt_ok or not tts_ok:
            self._ui_call(
                lambda: self._set_status(
                    "Voice dependencies missing — run: uv pip install -e '.[voice]'",
                    error=True,
                )
            )
            return
        self._ui_call(lambda: self._set_status("Ready — click the mic to talk"))

    def _ui_call(self, callback: Callable[[], None]) -> None:
        def run() -> bool:
            callback()
            return False

        GLib.idle_add(run)

    def _set_status(
        self,
        text: str,
        *,
        recording: bool = False,
        busy: bool = False,
        error: bool = False,
    ) -> None:
        self.status_label.set_text(text)
        if error:
            self.status_label.add_css_class("error")
        else:
            self.status_label.remove_css_class("error")
        if recording:
            self.talk_button.add_css_class("recording")
        else:
            self.talk_button.remove_css_class("recording")
        self.talk_button.set_sensitive(not busy)
        self.spinner.set_visible(busy)
        if busy:
            self.spinner.start()
        else:
            self.spinner.stop()

    def _show_error(self, message: str) -> None:
        self.busy = False
        self.recording = False
        self._set_status(f"Error: {message}", error=True)

    def _on_talk_clicked(self, _button: Any) -> None:
        if self.busy:
            return
        if not self.recording:
            try:
                self.recorder.start()
            except VoiceClientError as exc:
                self._show_error(str(exc))
                return
            self.recording = True
            self._set_status("Listening — click again to stop", recording=True)
            return
        self.recording = False
        self.busy = True
        self._set_status("Transcribing...", busy=True)
        threading.Thread(target=self._process_turn, daemon=True).start()

    def _process_turn(self) -> None:
        try:
            wav_bytes = self.recorder.stop()
            transcript = self.client.transcribe(wav_bytes)
            self._ui_call(lambda: self._show_transcript(transcript))
            self._ui_call(lambda: self._set_status("Thinking...", busy=True))
            reply, conversation_id = self.client.chat(
                transcript, self.conversation_id
            )
            if conversation_id is not None:
                self.conversation_id = conversation_id
            self._ui_call(lambda: self._show_reply(reply))

            status = self.client.status()
            if bool(status.get("tts_available")):
                self._ui_call(lambda: self._set_status("Speaking...", busy=True))
                audio = self.client.speak(reply)
                play_wav(audio)

            self.busy = False
            self._ui_call(lambda: self._set_status("Ready — click the mic to talk"))
        except Exception as exc:
            message = str(exc)
            self._ui_call(lambda: self._show_error(message))

    def _show_transcript(self, text: str) -> None:
        self.transcript_label.set_text(text or "(no speech recognized)")

    def _show_reply(self, text: str) -> None:
        self.reply_label.set_text(text or "(empty reply)")

    def _on_new_clicked(self, _button: Any) -> None:
        if self.busy:
            return
        if self.recording:
            self.recorder.cancel()
            self.recording = False
        self.conversation_id = None
        self.transcript_label.set_text("Your words will appear here.")
        self.reply_label.set_text("The reply will appear here.")
        self._set_status("Ready — click the mic to talk")

    def _on_close(self, _window: Any) -> bool:
        if self.recording:
            self.recorder.cancel()
            self.recording = False
        return False


def main() -> int:
    app = Adw.Application(
        application_id="org.broco.Voice",
        flags=Gio.ApplicationFlags.DEFAULT_FLAGS,
    )
    holder: dict[str, VoiceController] = {}

    def activate(application: Any) -> None:
        style = Adw.StyleManager.get_default()
        style.set_color_scheme(Adw.ColorScheme.FORCE_DARK)
        if CSS_PATH.is_file():
            provider = Gtk.CssProvider()
            provider.load_from_path(str(CSS_PATH))
            display = Gdk.Display.get_default()
            if display is not None:
                Gtk.StyleContext.add_provider_for_display(
                    display,
                    provider,
                    Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
                )
        controller = VoiceController(application)
        controller.build_window()
        holder["controller"] = controller
        controller.window.present()
        controller.start_backend_check()

    app.connect("activate", activate)
    result = app.run(list(sys.argv))
    return int(result) if isinstance(result, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
