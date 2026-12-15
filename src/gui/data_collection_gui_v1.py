"""Data Collection GUI (Tkinter).

- Live webcam preview with hand landmarks.
- Gesture selection.
- Recorder integration: countdown, recording, stop, cancel, progress.
- Saving of the last sequence through DataManager.
- Camera and GUI updates stay on Tkinter's main thread.

Run from the project root:
    python -m src.gui.data_collection_gui
"""

import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

from src.data_collection.collector import HandCollector
from src.data_collection.data_manager import DataManager
from src.data_collection.gesture_config import GESTURE_CLASSES, get_gesture_label
from src.data_collection.recorder import Recorder, RecorderState

WRAP = 230


class DataCollectionGUI:

    def __init__(self, root):
        self.root = root
        root.title("Hand Gesture Data Collection System")
        root.geometry("1100x850")
        root.minsize(900, 700)

        self.is_closing = False
        self.after_id = None
        self.preview_image = None
        self.collector = None
        self.data_manager = None  # created lazily on first save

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
    # Interface
    # ========================================================

    def _configure_style(self):
        style = ttk.Style(self.root)

        if "clam" in style.theme_names():
            style.theme_use("clam")

        style.configure("Title.TLabel", font=("Segoe UI", 20, "bold"))
        style.configure("Subtitle.TLabel", font=("Segoe UI", 10))
        style.configure("Section.TLabel", font=("Segoe UI", 12, "bold"))
        style.configure("Countdown.TLabel", font=("Segoe UI", 16, "bold"))
        style.configure(
            "Recording.TLabel",
            font=("Segoe UI", 10, "bold"),
            foreground="#c62828",
        )

    def _add(self, widget, pady=4):
        """Place a widget in the next row of the info panel."""
        widget.grid(row=self._row, column=0, sticky="ew", pady=pady)
        self._row += 1
        return widget

    def _label(self, text, style=None, pady=4):
        options = {"style": style} if style else {}
        return self._add(
            ttk.Label(self.info_frame, text=text, wraplength=WRAP, **options),
            pady,
        )

    def _separator(self):
        self._add(ttk.Separator(self.info_frame, orient=tk.HORIZONTAL), pady=8)

    def _build_interface(self):
        main = ttk.Frame(self.root, padding=15)
        main.pack(fill=tk.BOTH, expand=True)

        # Header
        header = ttk.Frame(main)
        header.pack(fill=tk.X, pady=(0, 15))
        ttk.Label(
            header, text="Hand Gesture Data Collection", style="Title.TLabel"
        ).pack(pady=(5, 3))
        ttk.Label(
            header,
            text=(
                "Real-Time Personalized Dynamic Hand Gesture "
                "Recognition Using Deep Learning for 3D Adventure Games"
            ),
            style="Subtitle.TLabel",
            wraplength=950,
            justify=tk.CENTER,
        ).pack()

        # Content: preview (left) + info panel (right)
        content = ttk.Frame(main)
        content.pack(fill=tk.BOTH, expand=True)
        content.columnconfigure(0, weight=3)
        content.columnconfigure(1, weight=1)
        content.rowconfigure(0, weight=1)

        preview_frame = ttk.LabelFrame(content, text="Camera Preview", padding=10)
        preview_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.preview_label = ttk.Label(
            preview_frame,
            text="Initializing camera...",
            anchor=tk.CENTER,
            font=("Segoe UI", 12),
        )
        self.preview_label.pack(fill=tk.BOTH, expand=True)

        self.info_frame = ttk.LabelFrame(
            content, text="Tracking Information", padding=15
        )
        self.info_frame.grid(row=0, column=1, sticky="nsew")
        self.info_frame.columnconfigure(0, weight=1)
        self._row = 0

        # Tracking info
        self.camera_status_label = self._label("Camera: Initializing", pady=8)
        self._separator()
        self.fps_label = self._label("FPS: 0.0", pady=6)
        self.hands_label = self._label("Detected Hands: 0", pady=6)
        self.selected_hand_label = self._label("Selected Hand: None", pady=6)
        self.features_label = self._label("Feature Dimension: 0", pady=6)

        # Gesture selection
        self._separator()
        self._label("Gesture Selection", style="Section.TLabel", pady=(4, 8))
        combobox = self._add(
            ttk.Combobox(
                self.info_frame,
                textvariable=self.selected_gesture,
                values=GESTURE_CLASSES,
                state="readonly",
            )
        )
        combobox.bind("<<ComboboxSelected>>", self._on_gesture_selected)
        self.selected_gesture_label = self._label("", pady=(8, 4))
        self.gesture_id_label = self._label("", pady=4)

        # Recording
        self._separator()
        self._label("Recording", style="Section.TLabel", pady=(3, 7))
        self.recorder_state_label = self._label("State: IDLE", pady=3)
        self.countdown_label = self._label("", style="Countdown.TLabel", pady=3)
        self.recording_indicator_label = self._label("● Not recording", pady=3)
        self.progress_label = self._label("", pady=(6, 2))
        self.recording_progress = self._add(
            ttk.Progressbar(
                self.info_frame,
                orient=tk.HORIZONTAL,
                mode="determinate",
                maximum=self.recorder.sequence_length,
            ),
            pady=(2, 8),
        )

        buttons = self._add(ttk.Frame(self.info_frame))
        self.start_button = self._button(buttons, "Start", self._start_recording, 0)
        self.stop_button = self._button(buttons, "Stop", self._stop_recording, 1)
        self.cancel_button = self._button(buttons, "Cancel", self._cancel_recording, 2)

        self.save_button = self._add(
            ttk.Button(
                self.info_frame,
                text="Save Sequence",
                command=self._save_last_sequence,
                state=tk.DISABLED,
            ),
            pady=(8, 3),
        )
        self.save_result_label = self._label("No sequence ready to save.", pady=(2, 5))

        # Footer
        ttk.Separator(main, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=(12, 8))
        self.status_label = ttk.Label(
            main, text="Status: Initializing...", anchor=tk.W
        )
        self.status_label.pack(fill=tk.X)

        self._on_gesture_selected()
        self._set_progress(0)
        self._refresh_display()

    @staticmethod
    def _button(parent, text, command, column):
        parent.columnconfigure(column, weight=1)
        button = ttk.Button(parent, text=text, command=command)
        button.grid(row=0, column=column, sticky="ew", padx=2)
        return button

    def _on_gesture_selected(self, event=None):
        gesture = self.selected_gesture.get()

        try:
            label = get_gesture_label(gesture)
        except ValueError as error:
            self.status_label.config(text=f"Gesture selection error: {error}")
            return

        self.selected_gesture_label.config(text=f"Selected Gesture: {gesture}")
        self.gesture_id_label.config(text=f"Gesture Label: {label}")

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
            self.camera_status_label.config(text="Camera: Not Available")
            self.status_label.config(text=f"Camera initialization failed: {error}")
            self.preview_label.config(
                text=f"Camera initialization failed.\n\n{error}"
            )
            if self.collector is not None:
                self.collector.release()
                self.collector = None
            return

        self.camera_status_label.config(text="Camera: Connected")
        self.status_label.config(text="Status: Camera and Hand Tracking Active")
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
                self.status_label.config(text="Status: Failed to read camera frame")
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
            self.status_label.config(text=f"Tracking/recording error: {error}")
            self._schedule(100)

    def _show_frame(self, data):
        frame = data["frame"]
        self.collector.draw_hands(frame, data["hands"])

        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image.thumbnail(
            (
                max(self.preview_label.winfo_width(), 640),
                max(self.preview_label.winfo_height(), 480),
            ),
            Image.Resampling.LANCZOS,
        )

        self.preview_image = ImageTk.PhotoImage(image=image)
        self.preview_label.config(image=self.preview_image, text="")

    def _update_tracking_information(self, data):
        self.fps_label.config(text=f"FPS: {data['fps']:.1f}")
        self.hands_label.config(text=f"Detected Hands: {data['hand_count']}")

        if data["hand_detected"]:
            hand_text = data["handedness"]
            dim = len(data["features"])
        else:
            hand_text, dim = "None", 0

        self.selected_hand_label.config(text=f"Selected Hand: {hand_text}")
        self.features_label.config(text=f"Feature Dimension: {dim}")

    # ========================================================
    # Recording controls
    # ========================================================

    def _start_recording(self):
        if self.is_closing or self.recorder.state != RecorderState.IDLE:
            return

        gesture = self.selected_gesture.get()

        if not self.recorder.start():
            self.status_label.config(text="Status: Recorder is not ready to start")
            return

        # Snapshot the class: changing the combobox mid-recording must not relabel it.
        self.recording_gesture = gesture
        self.last_sample = None
        self.last_saved = False

        self.save_button.configure(state=tk.DISABLED)
        self.save_result_label.config(text="Recording in progress; save is unavailable.")
        self.status_label.config(text=f"Status: Countdown started for {gesture}")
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
            self.status_label.config(
                text="Status: Recording stopped; no sample was produced"
            )

        self._refresh_display()

    def _cancel_recording(self):
        """Cancel countdown/recording and discard its buffers."""
        if not self.recorder.cancel():
            return

        self.recording_gesture = None
        self.status_label.config(
            text="Status: Recording cancelled; current sequence discarded"
        )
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
        self.save_result_label.config(text=f"Ready to save: {gesture}")
        self._set_progress(sample.frame_count)

        kind = "completed" if sample.is_complete else "partial"
        self.status_label.config(
            text=(
                f"Status: Sequence {kind} for {gesture} "
                f"({sample.frame_count}/{sample.expected_frames} frames, "
                f"{sample.valid_frames} with hand). Not yet saved to disk."
            )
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
            self.status_label.config(text=f"Status: Data save failed: {error}")
            return

        self.last_saved = True
        self.save_button.configure(state=tk.DISABLED)
        self.save_result_label.config(
            text=(
                f"Saved successfully: {result['sequence_id']}\n"
                f"Gesture: {result['gesture']} (label {result['gesture_label']})"
            )
        )
        self.status_label.config(
            text=(
                f"Status: Sequence saved to "
                f"{result['npz_path']} and {result['json_path']}"
            )
        )

    # ========================================================
    # Display helpers
    # ========================================================

    def _set_progress(self, frame_count):
        total = self.recorder.sequence_length
        frame_count = max(0, min(int(frame_count), total))

        self.recording_progress.configure(value=frame_count)
        self.progress_label.config(text=f"Progress: {frame_count} / {total} frames")

    def _refresh_display(self):
        """Sync labels, indicator, progress and button states with the Recorder."""
        state = self.recorder.state
        self.recorder_state_label.config(text=f"State: {state.value.upper()}")

        idle = state == RecorderState.IDLE
        counting = state == RecorderState.COUNTDOWN
        recording = state == RecorderState.RECORDING

        if counting:
            self.countdown_label.config(
                text=f"Starting in: {self.recorder.countdown_remaining:.1f} s"
            )
            self.recording_indicator_label.configure(
                text="● Waiting for countdown", style="TLabel"
            )
        elif recording:
            self.countdown_label.config(text="")
            self.recording_indicator_label.configure(
                text="● RECORDING", style="Recording.TLabel"
            )
        else:
            self.countdown_label.config(text="")
            self.recording_indicator_label.configure(
                text="● Not recording", style="TLabel"
            )

        # While idle, progress keeps showing the last sample.
        if not idle:
            self._set_progress(self.recorder.current_frame_count)

        self.start_button.configure(state=tk.NORMAL if idle else tk.DISABLED)
        self.stop_button.configure(state=tk.NORMAL if recording else tk.DISABLED)
        self.cancel_button.configure(state=tk.DISABLED if idle else tk.NORMAL)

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
