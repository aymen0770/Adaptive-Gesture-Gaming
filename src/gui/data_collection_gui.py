"""

Data Collection GUI:
Interface graphique mas2oula 3la gestion ta3 data collection w recording
__init__(): ينشئ Recorder yinitializi l etat ybni l interface w ychaghel l camera
_build_interface(): ybni header, camera preview, tracking card, gesture card, recording card w status bar
_configure_style(): yحدد colors, fonts, buttons w progress bar
_start_camera(): ينشئ HandCollector w ycha3lh
_update_camera(): tet3ayet kol 15ms, tjib frame men collector, w tmdha lel Recorder ida kant lecture ناجحة
Ila frame raja3et None, taffichi warning w matmdhach lel Recorder (Camera Failure)
_show_frame(): yrsam landmarks ta3 l yed w يعرض video
_update_tracking_information(): yupdati FPS, nombre ta3 lyadin, selected hand w features size
_start_recording(): yebda recording w y7fed gesture name/label bach maytbdelch pendant recording
_stop_recording(): ywa9ef recording w y7fed partial sequence
_cancel_recording(): ycancel recording w يصفر progress
_handle_completed_sample(): yzid gesture name w label f metadata w yactive bouton Save, bla ma ysave f disque
_save_last_sequence(): yesta3mel DataManager bach ysave sequence w ymn3 duplication ida save naj7
_refresh_display(): ysync l interface m3a state ta3 Recorder
_schedule(): yprogrammi next camera update
_on_close(): ycancel recording, ywa9ef updates, yliberi camera w ybl3 window


Run from the project root:
    python -m src.gui.data_collection_gui
"""

import math
import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageDraw, ImageFont, ImageTk

from src.data_collection.collector import HandCollector
from src.data_collection.data_manager import DataManager
from src.data_collection.gesture_config import GESTURE_CLASSES, get_gesture_label
from src.data_collection.recorder import Recorder, RecorderState

# ============================================================
# Design tokens
# ============================================================

BG = "#0E1621"        # window background
PANEL = "#152030"     # cards
TILE = "#1B2A3D"      # stat tiles, chips, trough
TILE_HOVER = "#243752"
STAGE = "#08101A"     # video stage
BORDER = "#24364B"
TEXT = "#E8EEF5"
MUTED = "#8CA0B6"
TEAL = "#2DD4BF"      # tracking OK / selection / primary
AMBER = "#F5B544"     # countdown / warnings
RED = "#F0566A"       # recording / errors
BLUE = "#5B8DEF"      # neutral information
INK = "#07131B"       # dark text on bright fills

FONT = "Segoe UI"
SIDE_WIDTH = 350

STATUS_COLORS = {"info": BLUE, "ok": TEAL, "warn": AMBER, "error": RED}


class DataCollectionGUI:

    def __init__(self, root):
        self.root = root
        root.title("Hand Gesture Data Collection")
        root.geometry("1240x820")
        root.minsize(1040, 720)
        root.configure(bg=BG)

        self.is_closing = False
        self.after_id = None
        self.preview_image = None
        self.collector = None
        self.data_manager = None  # created lazily on first save
        self._fonts = {}

        self.recorder = Recorder(
            sequence_length=30, feature_dim=126, countdown_seconds=3.0
        )
        self.recording_gesture = None  # snapshot taken when recording starts
        self.last_sample = None
        self.last_saved = False

        self.selected_gesture = tk.StringVar(value=GESTURE_CLASSES[0])

        self._configure_style()
        self._build_interface()

        root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._start_camera()

    # ========================================================
    # Style
    # ========================================================

    def _configure_style(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure(".", background=BG, foreground=TEXT, font=(FONT, 10))
        style.configure("TFrame", background=BG)

        labels = {
            "Title.TLabel": (BG, TEXT, (FONT, 19, "bold")),
            "Subtitle.TLabel": (BG, MUTED, (FONT, 9)),
            "CardTitle.TLabel": (PANEL, TEXT, (FONT, 11, "bold")),
            "Card.TLabel": (PANEL, TEXT, (FONT, 10)),
            "Muted.TLabel": (PANEL, MUTED, (FONT, 9)),
            "Countdown.TLabel": (PANEL, AMBER, (FONT, 20, "bold")),
            "TileCaption.TLabel": (TILE, MUTED, (FONT, 9)),
            "TileValue.TLabel": (TILE, TEXT, (FONT, 15, "bold")),
            "Status.TLabel": (BG, MUTED, (FONT, 9)),
        }
        for name, (bg, fg, font) in labels.items():
            style.configure(name, background=bg, foreground=fg, font=font)

        # Buttons
        def button(name, bg, hover, fg):
            style.configure(
                name, background=bg, foreground=fg, borderwidth=0,
                relief="flat", focuscolor=bg, focusthickness=0,
                padding=(12, 10), font=(FONT, 10, "bold"),
            )
            style.map(
                name,
                background=[("disabled", TILE), ("active", hover)],
                foreground=[("disabled", "#566A80")],
            )

        button("Start.TButton", TEAL, "#5BE3D2", INK)
        button("Stop.TButton", AMBER, "#F8C873", INK)
        button("Cancel.TButton", "#3A2A36", "#53323F", RED)
        button("Save.TButton", BLUE, "#7BA3F5", "white")

        # Gesture chips
        style.configure(
            "Chip.Toolbutton", background=TILE, foreground=TEXT,
            borderwidth=0, relief="flat", focuscolor=TILE,
            padding=(8, 8), anchor="center", font=(FONT, 10),
        )
        style.map(
            "Chip.Toolbutton",
            background=[("selected", TEAL), ("active", TILE_HOVER)],
            foreground=[("selected", INK)],
            font=[("selected", (FONT, 10, "bold"))],
        )

        # Progress bars
        for name, color in (("Idle", TEAL), ("Rec", RED)):
            style.configure(
                f"{name}.Horizontal.TProgressbar", troughcolor=TILE,
                background=color, lightcolor=color, darkcolor=color,
                bordercolor=TILE, thickness=10,
            )

    # ========================================================
    # Layout
    # ========================================================

    def _build_interface(self):
        self._build_status_bar()

        main = ttk.Frame(self.root, padding=(22, 16, 22, 4))
        main.pack(fill=tk.BOTH, expand=True)

        self._build_header(main)

        content = ttk.Frame(main)
        content.pack(fill=tk.BOTH, expand=True, pady=(14, 0))
        content.columnconfigure(0, weight=1)
        content.columnconfigure(1, minsize=SIDE_WIDTH)
        content.rowconfigure(0, weight=1)

        self._build_preview(content)

        side = ttk.Frame(content)
        side.grid(row=0, column=1, sticky="nsew", padx=(16, 0))
        self._build_tracking_card(side)
        self._build_gesture_card(side)
        self._build_recording_card(side)

        self._on_gesture_selected()
        self._set_progress(0)
        self._refresh_display()

    def _card(self, parent, title):
        """Bordered panel; returns the inner frame to fill."""
        card = tk.Frame(
            parent, bg=PANEL, highlightbackground=BORDER, highlightthickness=1
        )
        card.pack(fill=tk.X, pady=(0, 12))
        inner = tk.Frame(card, bg=PANEL)
        inner.pack(fill=tk.BOTH, expand=True, padx=16, pady=(12, 14))
        ttk.Label(inner, text=title, style="CardTitle.TLabel").pack(
            anchor="w", pady=(0, 10)
        )
        return inner

    def _build_header(self, parent):
        header = ttk.Frame(parent)
        header.pack(fill=tk.X)

        titles = ttk.Frame(header)
        titles.pack(side=tk.LEFT)
        ttk.Label(titles, text="Hand gesture data collection",
                  style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            titles,
            text="Record labeled hand-landmark sequences for the gesture model",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 0))

        self.camera_status_label = tk.Label(
            header, text="Camera initializing", bg=AMBER, fg=INK,
            font=(FONT, 9, "bold"), padx=14, pady=5,
        )
        self.camera_status_label.pack(side=tk.RIGHT)

    def _build_preview(self, parent):
        card = tk.Frame(
            parent, bg=PANEL, highlightbackground=BORDER, highlightthickness=1
        )
        card.grid(row=0, column=0, sticky="nsew")

        # The stage's own size drives the video size (no feedback loop).
        self.preview_box = tk.Frame(card, bg=STAGE)
        self.preview_box.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.preview_label = tk.Label(
            self.preview_box, text="Starting the camera...", bg=STAGE,
            fg=MUTED, font=(FONT, 12), justify=tk.CENTER, wraplength=520,
        )
        self.preview_label.place(relx=0.5, rely=0.5, anchor="center")

    def _build_tracking_card(self, parent):
        inner = self._card(parent, "Tracking")

        grid = tk.Frame(inner, bg=PANEL)
        grid.pack(fill=tk.X)
        grid.columnconfigure(0, weight=1, uniform="tile")
        grid.columnconfigure(1, weight=1, uniform="tile")

        self.fps_label = self._tile(grid, "Frames per second", 0, 0, "0.0")
        self.hands_label = self._tile(grid, "Hands in view", 0, 1, "0")
        self.selected_hand_label = self._tile(grid, "Selected hand", 1, 0, "None")
        self.features_label = self._tile(grid, "Features per frame", 1, 1, "0")

    @staticmethod
    def _tile(parent, caption, row, col, value):
        tile = tk.Frame(parent, bg=TILE, padx=12, pady=8)
        tile.grid(
            row=row, column=col, sticky="ew", pady=3,
            padx=(0, 4) if col == 0 else (4, 0),
        )
        ttk.Label(tile, text=caption, style="TileCaption.TLabel").pack(anchor="w")
        label = ttk.Label(tile, text=value, style="TileValue.TLabel")
        label.pack(anchor="w")
        return label

    def _build_gesture_card(self, parent):
        inner = self._card(parent, "Gesture")

        chips = tk.Frame(inner, bg=PANEL)
        chips.pack(fill=tk.X)
        chips.columnconfigure(0, weight=1, uniform="chip")
        chips.columnconfigure(1, weight=1, uniform="chip")

        for index, name in enumerate(GESTURE_CLASSES):
            ttk.Radiobutton(
                chips,
                text=name.replace("_", " "),
                value=name,
                variable=self.selected_gesture,
                command=self._on_gesture_selected,
                style="Chip.Toolbutton",
            ).grid(
                row=index // 2, column=index % 2, sticky="ew", pady=3,
                padx=(0, 4) if index % 2 == 0 else (4, 0),
            )

        info = tk.Frame(inner, bg=PANEL)
        info.pack(fill=tk.X, pady=(8, 0))
        self.selected_gesture_label = ttk.Label(info, style="Card.TLabel")
        self.selected_gesture_label.pack(side=tk.LEFT)
        self.gesture_id_label = ttk.Label(info, style="Muted.TLabel")
        self.gesture_id_label.pack(side=tk.RIGHT)

    def _build_recording_card(self, parent):
        inner = self._card(parent, "Recording")

        top = tk.Frame(inner, bg=PANEL)
        top.pack(fill=tk.X)
        self.state_badge = tk.Label(
            top, text="Idle", bg=TILE, fg=MUTED,
            font=(FONT, 9, "bold"), padx=12, pady=4,
        )
        self.state_badge.pack(side=tk.LEFT)
        self.countdown_label = ttk.Label(top, text="", style="Countdown.TLabel")
        self.countdown_label.pack(side=tk.RIGHT)

        self.progress_label = ttk.Label(inner, style="Muted.TLabel")
        self.progress_label.pack(anchor="w", pady=(12, 4))
        self.recording_progress = ttk.Progressbar(
            inner, orient=tk.HORIZONTAL, mode="determinate",
            maximum=self.recorder.sequence_length,
            style="Idle.Horizontal.TProgressbar",
        )
        self.recording_progress.pack(fill=tk.X)

        buttons = tk.Frame(inner, bg=PANEL)
        buttons.pack(fill=tk.X, pady=(14, 0))
        self.start_button = self._button(buttons, "Start", "Start.TButton",
                                         self._start_recording, 0)
        self.stop_button = self._button(buttons, "Stop", "Stop.TButton",
                                        self._stop_recording, 1)
        self.cancel_button = self._button(buttons, "Cancel", "Cancel.TButton",
                                          self._cancel_recording, 2)

        self.save_button = ttk.Button(
            inner, text="Save sequence", style="Save.TButton",
            command=self._save_last_sequence, state=tk.DISABLED,
        )
        self.save_button.pack(fill=tk.X, pady=(8, 0))

        self.save_result_label = ttk.Label(
            inner, text="Record a sequence to save it.",
            style="Muted.TLabel", wraplength=SIDE_WIDTH - 60, justify=tk.LEFT,
        )
        self.save_result_label.pack(anchor="w", pady=(10, 0))

    @staticmethod
    def _button(parent, text, style, command, column):
        parent.columnconfigure(column, weight=1, uniform="btn")
        button = ttk.Button(parent, text=text, style=style, command=command)
        button.grid(row=0, column=column, sticky="ew",
                    padx=(0 if column == 0 else 3, 0 if column == 2 else 3))
        return button

    def _build_status_bar(self):
        bar = tk.Frame(self.root, bg=BG, highlightbackground=BORDER,
                       highlightthickness=0)
        bar.pack(side=tk.BOTTOM, fill=tk.X)
        tk.Frame(bar, bg=BORDER, height=1).pack(fill=tk.X)

        row = tk.Frame(bar, bg=BG)
        row.pack(fill=tk.X, padx=22, pady=8)
        self.status_dot = tk.Label(row, text="●", bg=BG, fg=BLUE,
                                   font=(FONT, 10))
        self.status_dot.pack(side=tk.LEFT)
        self.status_label = ttk.Label(row, text="Starting...",
                                      style="Status.TLabel")
        self.status_label.pack(side=tk.LEFT, padx=(8, 0))

    # ========================================================
    # Small UI helpers
    # ========================================================

    def _set_status(self, text, level="info"):
        self.status_label.config(text=text)
        self.status_dot.config(fg=STATUS_COLORS[level])

    def _set_camera_status(self, text, color):
        self.camera_status_label.config(text=text, bg=color)

    def _set_progress(self, frame_count):
        total = self.recorder.sequence_length
        frame_count = max(0, min(int(frame_count), total))

        self.recording_progress.configure(value=frame_count)
        self.progress_label.config(text=f"{frame_count} of {total} frames")

    def _on_gesture_selected(self):
        gesture = self.selected_gesture.get()

        try:
            label = get_gesture_label(gesture)
        except ValueError as error:
            self._set_status(f"Gesture selection error: {error}", "error")
            return

        self.selected_gesture_label.config(text=gesture.replace("_", " "))
        self.gesture_id_label.config(text=f"Label {label}")

    def _refresh_display(self):
        """Sync badge, countdown, progress and buttons with the Recorder."""
        state = self.recorder.state
        idle = state == RecorderState.IDLE
        counting = state == RecorderState.COUNTDOWN
        recording = state == RecorderState.RECORDING

        if counting:
            self.state_badge.config(text="Get ready", bg=AMBER, fg=INK)
            self.countdown_label.config(
                text=f"{self.recorder.countdown_remaining:.1f} s"
            )
        elif recording:
            self.state_badge.config(text="● Recording", bg=RED, fg="white")
            self.countdown_label.config(text="")
        else:
            self.state_badge.config(text="Idle", bg=TILE, fg=MUTED)
            self.countdown_label.config(text="")

        self.recording_progress.configure(
            style=("Rec" if recording else "Idle") + ".Horizontal.TProgressbar"
        )

        # While idle, progress keeps showing the last sample.
        if not idle:
            self._set_progress(self.recorder.current_frame_count)

        self.start_button.configure(state=tk.NORMAL if idle else tk.DISABLED)
        self.stop_button.configure(state=tk.NORMAL if recording else tk.DISABLED)
        self.cancel_button.configure(state=tk.DISABLED if idle else tk.NORMAL)

    # ========================================================
    # Camera loop
    # ========================================================

    def _schedule(self, delay_ms):
        self.after_id = self.root.after(delay_ms, self._update_camera)

    def _start_camera(self):
        try:
            self.collector = HandCollector(hand_index=0)
            self.collector.start()
        except Exception as error:
            self._set_camera_status("Camera unavailable", RED)
            self._set_status(f"Camera initialization failed: {error}", "error")
            self.preview_label.config(
                text=f"The camera could not be started.\n\n{error}"
            )
            if self.collector is not None:
                self.collector.release()
                self.collector = None
            return

        self._set_camera_status("Camera connected", TEAL)
        self._set_status("Camera and hand tracking are active.", "ok")
        self._update_camera()

    def _update_camera(self):
        """Read one frame, feed the recorder, and refresh the display."""
        if self.is_closing or self.collector is None:
            return

        try:
            data = self.collector.get_frame()

            # A failed camera read is NOT a missing-hand frame:
            # it must not be passed to Recorder.update().
            if data is None:
                self._set_status("Could not read a camera frame.", "warn")
                self._refresh_display()
                self._schedule(100)
                return

            sample = self.recorder.update(
                features=data["features"],
                hand_present=data["hand_detected"],
                timestamp_ms=data["timestamp_ms"],
                frame_id=data["frame_id"],
            )
            if sample is not None:
                self._handle_completed_sample(sample)

            self._show_frame(data)
            self._update_tracking_information(data)
            self._refresh_display()
            self._schedule(15)

        except Exception as error:
            self._set_status(f"Tracking/recording error: {error}", "error")
            self._schedule(100)

    def _show_frame(self, data):
        frame = data["frame"]
        self.collector.draw_hands(frame, data["hands"])

        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        # Fit inside the stage while keeping the aspect ratio.
        box_w = max(self.preview_box.winfo_width(), 320)
        box_h = max(self.preview_box.winfo_height(), 240)
        scale = min(box_w / image.width, box_h / image.height)
        image = image.resize(
            (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
            Image.Resampling.BILINEAR,
        )

        self._draw_overlay(image, data)

        self.preview_image = ImageTk.PhotoImage(image=image)
        self.preview_label.config(image=self.preview_image, text="")

    # ========================================================
    # Video overlay
    # ========================================================

    def _font(self, size):
        if size not in self._fonts:
            font = None
            for name in ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"):
                try:
                    font = ImageFont.truetype(name, size)
                    break
                except OSError:
                    continue
            if font is None:
                try:
                    font = ImageFont.load_default(size)
                except TypeError:
                    font = ImageFont.load_default()
            self._fonts[size] = font
        return self._fonts[size]

    def _badge(self, draw, xy, text, fill, text_color="white", size=16):
        font = self._font(size)
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        pad_x, pad_y = 12, 7
        x, y = xy
        width, height = right - left, bottom - top

        draw.rounded_rectangle(
            [x, y, x + width + 2 * pad_x, y + height + 2 * pad_y],
            radius=(height + 2 * pad_y) // 2, fill=fill,
        )
        draw.text((x + pad_x - left, y + pad_y - top), text,
                  font=font, fill=text_color)

    def _draw_overlay(self, image, data):
        """Draw recording state and hand status on the displayed image."""
        draw = ImageDraw.Draw(image)
        width, height = image.size
        margin = 14
        state = self.recorder.state

        if state == RecorderState.RECORDING:
            self._badge(
                draw, (margin, margin),
                f"REC  {self.recorder.current_frame_count}/"
                f"{self.recorder.sequence_length}",
                RED,
            )
        elif state == RecorderState.COUNTDOWN:
            self._badge(draw, (margin, margin), "Get ready", AMBER, INK)

            radius = int(min(width, height) * 0.13)
            cx, cy = width // 2, height // 2
            draw.ellipse(
                [cx - radius, cy - radius, cx + radius, cy + radius],
                fill=STAGE, outline=AMBER, width=5,
            )
            draw.text(
                (cx, cy),
                str(max(1, math.ceil(self.recorder.countdown_remaining))),
                font=self._font(int(radius * 1.2)), fill=TEXT, anchor="mm",
            )

        if data["hand_detected"]:
            self._badge(draw, (margin, height - margin - 36),
                        f"{data['handedness']} hand tracked", TEAL, INK, 14)
        else:
            self._badge(draw, (margin, height - margin - 36),
                        "No hand detected", "#3A2F1A", AMBER, 14)

    def _update_tracking_information(self, data):
        self.fps_label.config(text=f"{data['fps']:.1f}")
        self.hands_label.config(text=str(data["hand_count"]))

        if data["hand_detected"]:
            hand_text, dim = data["handedness"], len(data["features"])
        else:
            hand_text, dim = "None", 0

        self.selected_hand_label.config(text=hand_text)
        self.features_label.config(text=str(dim))

    # ========================================================
    # Recording controls
    # ========================================================

    def _start_recording(self):
        if self.is_closing or self.recorder.state != RecorderState.IDLE:
            return

        gesture = self.selected_gesture.get()

        if not self.recorder.start():
            self._set_status("The recorder is not ready to start.", "warn")
            return

        # Snapshot the class: changing it mid-recording must not relabel it.
        self.recording_gesture = gesture
        self.last_sample = None
        self.last_saved = False

        self.save_button.configure(state=tk.DISABLED)
        self.save_result_label.config(text="Recording in progress. Saving is unavailable.")
        self._set_status(f"Countdown started for {gesture}.", "info")
        self._set_progress(0)
        self._refresh_display()

    def _stop_recording(self):
        """Stop an active recording and keep its partial sample."""
        if self.recorder.state != RecorderState.RECORDING:
            return

        sample = self.recorder.stop()

        if sample is not None:
            self._handle_completed_sample(sample)
        else:
            self.recording_gesture = None
            self._set_status("Recording stopped. No sample was produced.", "warn")

        self._refresh_display()

    def _cancel_recording(self):
        """Cancel countdown/recording and discard its buffers."""
        if not self.recorder.cancel():
            return

        self.recording_gesture = None
        self._set_status("Recording cancelled. The current sequence was discarded.", "warn")
        self._set_progress(0)
        self._refresh_display()

    def _handle_completed_sample(self, sample):
        """Attach the snapshotted gesture to the sample (nothing is written yet)."""
        gesture = self.recording_gesture
        sample.metadata["gesture_name"] = gesture
        sample.metadata["gesture_label"] = get_gesture_label(gesture)

        self.recording_gesture = None
        self.last_sample = sample
        self.last_saved = False

        self.save_button.configure(state=tk.NORMAL)
        self.save_result_label.config(text=f"Ready to save: {gesture.replace('_', ' ')}")
        self._set_progress(sample.frame_count)

        kind = "complete" if sample.is_complete else "partial"
        self._set_status(
            f"Captured a {kind} sequence for {gesture}: "
            f"{sample.frame_count}/{sample.expected_frames} frames, "
            f"{sample.valid_frames} with a hand. Not saved yet.",
            "ok" if sample.is_complete else "warn",
        )
        self._refresh_display()

    def _save_last_sequence(self):
        """Save the latest sample once, using its snapshotted gesture."""
        sample = self.last_sample

        if sample is None or self.last_saved:
            return

        try:
            if self.data_manager is None:
                self.data_manager = DataManager()

            result = self.data_manager.save_sequence(
                sample, sample.metadata["gesture_name"]
            )
        except Exception as error:
            # Keep the sample so the user can retry.
            self.save_result_label.config(text=f"Save failed: {error}")
            self._set_status(f"Could not save the sequence: {error}", "error")
            return

        self.last_saved = True
        self.save_button.configure(state=tk.DISABLED)
        self.save_result_label.config(
            text=(
                f"Saved {result['sequence_id']}\n"
                f"{result['gesture'].replace('_', ' ')} "
                f"(label {result['gesture_label']})"
            )
        )
        self._set_status(
            f"Saved to {result['npz_path']} and {result['json_path']}", "ok"
        )

    # ========================================================
    # Shutdown
    # ========================================================

    def _on_close(self):
        if self.is_closing:
            return

        self.is_closing = True
        self.recorder.cancel()  # unfinished sequences are discarded

        if self.after_id is not None:
            try:
                self.root.after_cancel(self.after_id)
            except tk.TclError:
                pass
            self.after_id = None

        if self.collector is not None:
            try:
                self.collector.release()
            except Exception as error:
                print(f"Resource release error: {error}")
            self.collector = None

        self.preview_image = None
        self.root.destroy()


def main():
    root = tk.Tk()
    DataCollectionGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
