"""
Data Collection GUI
-------------------
GUI-4:
- Tkinter application window.
- Live webcam preview and hand landmarks.
- Gesture class selection.
- Recorder integration: countdown, recording, stop, cancel, progress.
- Keeps camera and GUI updates on Tkinter's main thread.
"""

import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

from src.data_collection.collector import HandCollector
from src.data_collection.data_manager import DataManager
from src.data_collection.gesture_config import (
    GESTURE_CLASSES,
    get_gesture_label,
)
from src.data_collection.recorder import (
    Recorder,
    RecorderState,
)


class DataCollectionGUI:
    """Main GUI application for hand gesture data collection."""

    def __init__(self, root):
        self.root = root

        # Window configuration
        self.root.title("Hand Gesture Data Collection System")
        self.root.geometry("1100x850")
        self.root.minsize(900, 700)

        # Application state
        self.is_closing = False
        self.after_id = None
        self.preview_image = None
        self.collector = None

        # Recorder state
        self.recorder = Recorder(
            sequence_length=30,
            feature_dim=126,
            countdown_seconds=3.0,
        )
        self.recording_gesture = None
        self.recording_gesture_label = None
        self.last_sequence_sample = None
        self.last_sequence_saved = False
        self.data_manager = None  # Initialized lazily when Save is pressed.
        self.save_in_progress = False

        # Gesture selection state
        self.selected_gesture = tk.StringVar(value=GESTURE_CLASSES[0])

        # Configure style and build interface
        self._configure_style()
        self._build_interface()

        # Handle application closing
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Initialize camera and tracking
        self._start_camera()

    def _configure_style(self):
        """Configure ttk styles."""
        style = ttk.Style(self.root)

        if "clam" in style.theme_names():
            style.theme_use("clam")

        style.configure("Title.TLabel", font=("Segoe UI", 20, "bold"))
        style.configure("Subtitle.TLabel", font=("Segoe UI", 10))
        style.configure("Section.TLabel", font=("Segoe UI", 12, "bold"))
        style.configure(
            "Recording.TLabel",
            font=("Segoe UI", 10, "bold"),
            foreground="#c62828",
        )
        style.configure(
            "Countdown.TLabel",
            font=("Segoe UI", 16, "bold"),
        )

    def _build_interface(self):
        """Create the GUI layout."""
        self.main_frame = ttk.Frame(self.root, padding=15)
        self.main_frame.pack(fill=tk.BOTH, expand=True)

        # Header
        header_frame = ttk.Frame(self.main_frame)
        header_frame.pack(fill=tk.X, pady=(0, 15))

        self.title_label = ttk.Label(
            header_frame,
            text="Hand Gesture Data Collection",
            style="Title.TLabel",
        )
        self.title_label.pack(pady=(5, 3))

        self.subtitle_label = ttk.Label(
            header_frame,
            text=(
                "Real-Time Personalized Dynamic Hand Gesture "
                "Recognition Using Deep Learning for 3D Adventure Games"
            ),
            style="Subtitle.TLabel",
            wraplength=950,
            justify=tk.CENTER,
        )
        self.subtitle_label.pack()

        # Main content
        self.content_frame = ttk.Frame(self.main_frame)
        self.content_frame.pack(fill=tk.BOTH, expand=True)
        self.content_frame.columnconfigure(0, weight=3)
        self.content_frame.columnconfigure(1, weight=1)
        self.content_frame.rowconfigure(0, weight=1)

        # Camera preview
        self.preview_frame = ttk.LabelFrame(
            self.content_frame,
            text="Camera Preview",
            padding=10,
        )
        self.preview_frame.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=(0, 10),
        )

        self.preview_label = ttk.Label(
            self.preview_frame,
            text="Initializing camera...",
            anchor=tk.CENTER,
            font=("Segoe UI", 12),
        )
        self.preview_label.pack(fill=tk.BOTH, expand=True)

        # Tracking and controls panel
        self.info_frame = ttk.LabelFrame(
            self.content_frame,
            text="Tracking Information",
            padding=15,
        )
        self.info_frame.grid(row=0, column=1, sticky="nsew")
        self.info_frame.columnconfigure(0, weight=1)

        self.camera_status_label = ttk.Label(
            self.info_frame,
            text="Camera: Initializing",
            wraplength=220,
        )
        self.camera_status_label.grid(
            row=0, column=0, sticky="w", pady=8
        )

        ttk.Separator(
            self.info_frame,
            orient=tk.HORIZONTAL,
        ).grid(row=1, column=0, sticky="ew", pady=7)

        self.fps_label = ttk.Label(self.info_frame, text="FPS: 0.0")
        self.fps_label.grid(row=2, column=0, sticky="w", pady=6)

        self.hands_label = ttk.Label(
            self.info_frame,
            text="Detected Hands: 0",
        )
        self.hands_label.grid(row=3, column=0, sticky="w", pady=6)

        self.selected_hand_label = ttk.Label(
            self.info_frame,
            text="Selected Hand: None",
            wraplength=220,
        )
        self.selected_hand_label.grid(
            row=4, column=0, sticky="w", pady=6
        )

        self.features_label = ttk.Label(
            self.info_frame,
            text="Feature Dimension: 0",
        )
        self.features_label.grid(
            row=5, column=0, sticky="w", pady=6
        )

        # Gesture selection
        ttk.Separator(
            self.info_frame,
            orient=tk.HORIZONTAL,
        ).grid(row=6, column=0, sticky="ew", pady=10)

        self.gesture_section_label = ttk.Label(
            self.info_frame,
            text="Gesture Selection",
            style="Section.TLabel",
        )
        self.gesture_section_label.grid(
            row=7, column=0, sticky="w", pady=(4, 8)
        )

        self.gesture_combobox = ttk.Combobox(
            self.info_frame,
            textvariable=self.selected_gesture,
            values=GESTURE_CLASSES,
            state="readonly",
        )
        self.gesture_combobox.grid(
            row=8, column=0, sticky="ew", pady=4
        )
        self.gesture_combobox.bind(
            "<<ComboboxSelected>>",
            self._on_gesture_selected,
        )

        self.selected_gesture_label = ttk.Label(
            self.info_frame,
            text="Selected Gesture: Open_Palm",
            wraplength=220,
        )
        self.selected_gesture_label.grid(
            row=9, column=0, sticky="w", pady=(8, 4)
        )

        self.gesture_id_label = ttk.Label(
            self.info_frame,
            text="Gesture Label: 0",
        )
        self.gesture_id_label.grid(
            row=10, column=0, sticky="w", pady=4
        )

        # Recorder controls
        ttk.Separator(
            self.info_frame,
            orient=tk.HORIZONTAL,
        ).grid(row=11, column=0, sticky="ew", pady=10)

        self.recorder_section_label = ttk.Label(
            self.info_frame,
            text="Recording",
            style="Section.TLabel",
        )
        self.recorder_section_label.grid(
            row=12, column=0, sticky="w", pady=(3, 7)
        )

        self.recorder_state_label = ttk.Label(
            self.info_frame,
            text="State: IDLE",
        )
        self.recorder_state_label.grid(
            row=13, column=0, sticky="w", pady=3
        )

        self.countdown_label = ttk.Label(
            self.info_frame,
            text="",
            style="Countdown.TLabel",
        )
        self.countdown_label.grid(
            row=14, column=0, sticky="w", pady=3
        )

        self.recording_indicator_label = ttk.Label(
            self.info_frame,
            text="● Not recording",
        )
        self.recording_indicator_label.grid(
            row=15, column=0, sticky="w", pady=3
        )

        self.progress_label = ttk.Label(
            self.info_frame,
            text="Progress: 0 / 30 frames",
        )
        self.progress_label.grid(
            row=16, column=0, sticky="w", pady=(6, 2)
        )

        self.recording_progress = ttk.Progressbar(
            self.info_frame,
            orient=tk.HORIZONTAL,
            mode="determinate",
            maximum=self.recorder.sequence_length,
            value=0,
        )
        self.recording_progress.grid(
            row=17, column=0, sticky="ew", pady=(2, 8)
        )

        self.recording_buttons_frame = ttk.Frame(self.info_frame)
        self.recording_buttons_frame.grid(
            row=18, column=0, sticky="ew", pady=4
        )
        for column in range(3):
            self.recording_buttons_frame.columnconfigure(
                column, weight=1
            )

        self.start_recording_button = ttk.Button(
            self.recording_buttons_frame,
            text="Start",
            command=self._start_recording,
        )
        self.start_recording_button.grid(
            row=0, column=0, sticky="ew", padx=(0, 3)
        )

        self.stop_recording_button = ttk.Button(
            self.recording_buttons_frame,
            text="Stop",
            command=self._stop_recording,
            state=tk.DISABLED,
        )
        self.stop_recording_button.grid(
            row=0, column=1, sticky="ew", padx=3
        )

        self.cancel_recording_button = ttk.Button(
            self.recording_buttons_frame,
            text="Cancel",
            command=self._cancel_recording,
            state=tk.DISABLED,
        )
        self.cancel_recording_button.grid(
            row=0, column=2, sticky="ew", padx=(3, 0)
        )

        # Save the most recently captured sequence to the dataset.
        self.save_sequence_button = ttk.Button(
            self.info_frame,
            text="Save Sequence",
            command=self._save_last_sequence,
            state=tk.DISABLED,
        )
        self.save_sequence_button.grid(
            row=19, column=0, sticky="ew", pady=(8, 3)
        )

        self.save_result_label = ttk.Label(
            self.info_frame,
            text="No sequence ready to save.",
            wraplength=230,
            justify=tk.LEFT,
        )
        self.save_result_label.grid(
            row=20, column=0, sticky="w", pady=(2, 5)
        )

        # Footer / application status
        ttk.Separator(
            self.main_frame,
            orient=tk.HORIZONTAL,
        ).pack(fill=tk.X, pady=(12, 8))

        self.status_label = ttk.Label(
            self.main_frame,
            text="Status: Initializing...",
            anchor=tk.W,
        )
        self.status_label.pack(fill=tk.X)

        self._on_gesture_selected()
        self._refresh_recorder_controls()

    def _on_gesture_selected(self, event=None):
        """Update the selected gesture and its numerical label."""
        gesture = self.selected_gesture.get()

        try:
            gesture_id = get_gesture_label(gesture)
        except ValueError as error:
            self.status_label.config(
                text=f"Gesture selection error: {error}"
            )
            return

        self.selected_gesture_label.config(
            text=f"Selected Gesture: {gesture}"
        )
        self.gesture_id_label.config(
            text=f"Gesture Label: {gesture_id}"
        )

    def _start_camera(self):
        """Initialize the existing HandCollector."""
        try:
            self.collector = HandCollector(hand_index=0)
            self.collector.start()

            self.camera_status_label.config(text="Camera: Connected")
            self.status_label.config(
                text="Status: Camera and Hand Tracking Active"
            )

            self._update_camera()

        except Exception as error:
            self.camera_status_label.config(
                text="Camera: Not Available"
            )
            self.status_label.config(
                text=f"Camera initialization failed: {error}"
            )
            self.preview_label.config(
                text=(
                    "Camera initialization failed.\n\n"
                    f"{error}"
                )
            )

            if self.collector is not None:
                self.collector.release()
                self.collector = None

    def _update_camera(self):
        """Read, process, record, and display one camera frame."""
        if self.is_closing or self.collector is None:
            return

        try:
            data = self.collector.get_frame()

            # A failed camera read is not a missing-hand frame.
            # Do not pass it to Recorder.update().
            if data is None:
                self.status_label.config(
                    text="Status: Failed to read camera frame"
                )
                self._refresh_recording_display()

                self.after_id = self.root.after(
                    100,
                    self._update_camera,
                )
                return

            # Feed exactly one successfully retrieved camera frame
            # to the Recorder. In IDLE, Recorder.update() is a no-op.
            completed_sample = self.recorder.update(
                features=data["features"],
                hand_present=data["hand_detected"],
                timestamp_ms=data["timestamp_ms"],
                frame_id=data["frame_id"],
            )

            if completed_sample is not None:
                self._handle_completed_sample(completed_sample)

            frame = data["frame"]

            # Draw all detected hands using the existing tracker.
            self.collector.draw_hands(frame, data["hands"])

            # Convert OpenCV BGR image to RGB.
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb_frame)

            # Fit image inside the preview area.
            preview_width = max(self.preview_label.winfo_width(), 640)
            preview_height = max(self.preview_label.winfo_height(), 480)

            image.thumbnail(
                (preview_width, preview_height),
                Image.Resampling.LANCZOS,
            )

            # Convert PIL image to Tkinter image.
            self.preview_image = ImageTk.PhotoImage(image=image)
            self.preview_label.config(
                image=self.preview_image,
                text="",
            )

            self._update_tracking_information(data)
            self._refresh_recording_display()

            # Schedule next frame.
            self.after_id = self.root.after(
                15,
                self._update_camera,
            )

        except Exception as error:
            self.status_label.config(
                text=f"Tracking/recording error: {error}"
            )
            self.after_id = self.root.after(
                100,
                self._update_camera,
            )

    def _update_tracking_information(self, data):
        """Update labels using the latest collector data."""
        self.fps_label.config(text=f"FPS: {data['fps']:.1f}")
        self.hands_label.config(
            text=f"Detected Hands: {data['hand_count']}"
        )

        if data["hand_detected"]:
            self.selected_hand_label.config(
                text=f"Selected Hand: {data['handedness']}"
            )
            self.features_label.config(
                text=f"Feature Dimension: {len(data['features'])}"
            )
        else:
            self.selected_hand_label.config(
                text="Selected Hand: None"
            )
            self.features_label.config(
                text="Feature Dimension: 0"
            )

    def _start_recording(self):
        """Start the Recorder countdown for the selected gesture."""
        if self.is_closing:
            return

        if self.recorder.state != RecorderState.IDLE:
            return

        gesture = self.selected_gesture.get()

        try:
            gesture_label = get_gesture_label(gesture)
        except ValueError as error:
            self.status_label.config(
                text=f"Cannot start recording: {error}"
            )
            return

        started = self.recorder.start()
        if not started:
            self.status_label.config(
                text="Status: Recorder is not ready to start"
            )
            return

        # Snapshot the selected class at recording start.
        # Changing the combobox during a sequence must not relabel it.
        self.recording_gesture = gesture
        self.recording_gesture_label = gesture_label
        self.last_sequence_sample = None
        self.last_sequence_saved = False
        self.save_sequence_button.configure(state=tk.DISABLED)
        self.save_result_label.config(text="Recording in progress; save is unavailable.")

        self.recording_progress.configure(value=0)
        self.progress_label.config(
            text=f"Progress: 0 / {self.recorder.sequence_length} frames"
        )

        self.status_label.config(
            text=f"Status: Countdown started for {gesture}"
        )
        self._refresh_recorder_controls()
        self._refresh_recording_display()

    def _stop_recording(self):
        """Stop an active recording and retain its partial sample."""
        if self.recorder.state != RecorderState.RECORDING:
            return

        sample = self.recorder.stop()

        if sample is not None:
            self._handle_completed_sample(sample)
        else:
            self.recording_gesture = None
            self.recording_gesture_label = None
            self.status_label.config(
                text="Status: Recording stopped; no sample was produced"
            )

        self._refresh_recorder_controls()
        self._refresh_recording_display()

    def _cancel_recording(self):
        """Cancel countdown/recording and discard its current buffers."""
        if self.recorder.state == RecorderState.IDLE:
            return

        cancelled = self.recorder.cancel()

        if cancelled:
            self.recording_gesture = None
            self.recording_gesture_label = None
            self.status_label.config(
                text="Status: Recording cancelled; current sequence discarded"
            )

            self.recording_progress.configure(value=0)
            self.progress_label.config(
                text=f"Progress: 0 / {self.recorder.sequence_length} frames"
            )

        self._refresh_recorder_controls()
        self._refresh_recording_display()

    def _handle_completed_sample(self, sample):
        """
        Retain a completed/partial sample and attach its selected class.

        DataManager integration and disk saving are intentionally deferred
        to GUI-5. This method does not write files.
        """
        if self.recording_gesture is not None:
            sample.metadata["gesture_name"] = self.recording_gesture
            sample.metadata["gesture_label"] = (
                self.recording_gesture_label
            )

        self.last_sequence_sample = sample
        self.last_sequence_saved = False

        gesture_name = sample.metadata.get("gesture_name")
        if gesture_name:
            self.save_sequence_button.configure(state=tk.NORMAL)
            self.save_result_label.config(
                text=f"Ready to save: {gesture_name}"
            )
        else:
            self.save_sequence_button.configure(state=tk.DISABLED)
            self.save_result_label.config(
                text="Cannot save: gesture label is missing from sample metadata."
            )

        gesture_text = (
            self.recording_gesture
            if self.recording_gesture is not None
            else "Unknown"
        )

        self.recording_gesture = None
        self.recording_gesture_label = None

        self.recording_progress.configure(value=sample.frame_count)
        self.progress_label.config(
            text=(
                f"Progress: {sample.frame_count} / "
                f"{sample.expected_frames} frames"
            )
        )

        if sample.is_complete:
            self.status_label.config(
                text=(
                    f"Status: Sequence completed for {gesture_text} "
                    f"({sample.valid_frames} valid hand frames). "
                    "Not yet saved to disk."
                )
            )
        else:
            self.status_label.config(
                text=(
                    f"Status: Partial sequence captured for {gesture_text} "
                    f"({sample.frame_count}/{sample.expected_frames} frames). "
                    "Not yet saved to disk."
                )
            )

        self._refresh_recorder_controls()
        self._refresh_recording_display(sample=sample)

    def _save_last_sequence(self):
        """Save the latest SequenceSample once, using its snapshotted gesture."""
        if self.save_in_progress or self.last_sequence_saved:
            return

        sample = self.last_sequence_sample
        if sample is None:
            self.save_result_label.config(text="No sequence is available to save.")
            return

        gesture = sample.metadata.get("gesture_name")
        stored_label = sample.metadata.get("gesture_label")

        if not gesture:
            self.save_result_label.config(
                text="Save failed: gesture name is missing."
            )
            return

        try:
            expected_label = get_gesture_label(gesture)
            if stored_label != expected_label:
                raise ValueError(
                    "Gesture name and numeric label in sample metadata do not match."
                )

            self.save_in_progress = True
            self.save_sequence_button.configure(state=tk.DISABLED)
            self.save_result_label.config(text="Saving sequence...")

            if self.data_manager is None:
                self.data_manager = DataManager()

            result = self.data_manager.save_sequence(sample, gesture)

            self.last_sequence_saved = True
            self.save_result_label.config(
                text=(
                    f"Saved successfully: {result['sequence_id']}\n"
                    f"Gesture: {result['gesture']} "
                    f"(label {result['gesture_label']})"
                )
            )
            self.status_label.config(
                text=(
                    f"Status: Sequence saved to "
                    f"{result['npz_path']} and {result['json_path']}"
                )
            )

        except Exception as error:
            # Keep the sample available so the user can retry after fixing
            # a path, permission, or validation problem.
            self.save_result_label.config(text=f"Save failed: {error}")
            self.status_label.config(text=f"Status: Data save failed: {error}")
            self.save_sequence_button.configure(state=tk.NORMAL)

        finally:
            self.save_in_progress = False

        if self.last_sequence_saved:
            self.save_sequence_button.configure(state=tk.DISABLED)

    def _refresh_recorder_controls(self):
        """Synchronize button states with the Recorder state."""
        state = self.recorder.state

        if state == RecorderState.IDLE:
            self.start_recording_button.configure(state=tk.NORMAL)
            self.stop_recording_button.configure(state=tk.DISABLED)
            self.cancel_recording_button.configure(state=tk.DISABLED)

        elif state == RecorderState.COUNTDOWN:
            self.start_recording_button.configure(state=tk.DISABLED)
            self.stop_recording_button.configure(state=tk.DISABLED)
            self.cancel_recording_button.configure(state=tk.NORMAL)

        elif state == RecorderState.RECORDING:
            self.start_recording_button.configure(state=tk.DISABLED)
            self.stop_recording_button.configure(state=tk.NORMAL)
            self.cancel_recording_button.configure(state=tk.NORMAL)

    def _refresh_recording_display(self, sample=None):
        """Refresh state, countdown, recording indicator, and progress."""
        state = self.recorder.state
        self.recorder_state_label.config(
            text=f"State: {state.value.upper()}"
        )

        if state == RecorderState.COUNTDOWN:
            remaining = self.recorder.countdown_remaining
            self.countdown_label.config(
                text=f"Starting in: {remaining:.1f} s"
            )
            self.recording_indicator_label.configure(
                text="● Waiting for countdown",
                style="TLabel",
            )
            self._set_progress(self.recorder.current_frame_count)

        elif state == RecorderState.RECORDING:
            self.countdown_label.config(text="")
            self.recording_indicator_label.configure(
                text="● RECORDING",
                style="Recording.TLabel",
            )
            self._set_progress(self.recorder.current_frame_count)

        else:
            self.countdown_label.config(text="")
            self.recording_indicator_label.configure(
                text="● Not recording",
                style="TLabel",
            )

            if sample is not None:
                self._set_progress(sample.frame_count)
            elif self.last_sequence_sample is not None:
                self._set_progress(
                    self.last_sequence_sample.frame_count
                )
            elif self.recording_progress["value"] != 0:
                # Keep the displayed progress after a completed sample
                # unless a new recording has explicitly reset it.
                pass
            else:
                self._set_progress(0)

        self._refresh_recorder_controls()

    def _set_progress(self, frame_count):
        """Update the progress bar and its textual counter."""
        total = self.recorder.sequence_length
        frame_count = max(0, min(int(frame_count), total))

        self.recording_progress.configure(value=frame_count)
        self.progress_label.config(
            text=f"Progress: {frame_count} / {total} frames"
        )

    def _on_close(self):
        """Cancel active recording, stop callbacks, and release resources."""
        if self.is_closing:
            return

        self.is_closing = True

        # Do not retain an unfinished sequence when the window closes.
        if self.recorder.state != RecorderState.IDLE:
            self.recorder.cancel()

        # Stop scheduled GUI updates.
        if self.after_id is not None:
            try:
                self.root.after_cancel(self.after_id)
            except tk.TclError:
                pass
            self.after_id = None

        # Release webcam and MediaPipe resources.
        if self.collector is not None:
            try:
                self.collector.release()
            except Exception as error:
                print(f"Resource release error: {error}")
            self.collector = None

        self.preview_image = None
        self.root.destroy()


def main():
    """Application entry point."""
    root = tk.Tk()
    DataCollectionGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
