
"""
Data Collection GUI
-------------------
GUI-3:
- Tkinter application window.
- Live webcam preview.
- Display all detected hand landmarks.
- Reuse the existing HandCollector.
- Display tracking information.
- Gesture class selection.

Recording and dataset integration will be added later.
"""

import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

from src.data_collection.collector import HandCollector

from src.data_collection.gesture_config import (
    GESTURE_CLASSES,
    get_gesture_label,
)


class DataCollectionGUI:
    """Main GUI application for hand gesture data collection."""

    def __init__(self, root):
        self.root = root

        # Window configuration
        self.root.title("Hand Gesture Data Collection System")
        self.root.geometry("1100x800")
        self.root.minsize(900, 650)

        # Application state
        self.is_closing = False
        self.after_id = None
        self.preview_image = None
        self.collector = None

        # Gesture selection state
        self.selected_gesture = tk.StringVar(
            value=GESTURE_CLASSES[0]
        )

        # Configure style
        self._configure_style()

        # Build interface
        self._build_interface()

        # Handle application closing
        self.root.protocol(
            "WM_DELETE_WINDOW",
            self._on_close
        )

        # Initialize camera and tracking
        self._start_camera()

    def _configure_style(self):
        """Configure ttk styles."""

        style = ttk.Style(self.root)

        if "clam" in style.theme_names():
            style.theme_use("clam")

        style.configure(
            "Title.TLabel",
            font=("Segoe UI", 20, "bold")
        )

        style.configure(
            "Subtitle.TLabel",
            font=("Segoe UI", 10)
        )

        style.configure(
            "Section.TLabel",
            font=("Segoe UI", 12, "bold")
        )

    def _build_interface(self):
        """Create the GUI layout."""

        self.main_frame = ttk.Frame(
            self.root,
            padding=15
        )

        self.main_frame.pack(
            fill=tk.BOTH,
            expand=True
        )

        # -------------------------------
        # Header
        # -------------------------------

        header_frame = ttk.Frame(self.main_frame)
        header_frame.pack(fill=tk.X, pady=(0, 15))

        self.title_label = ttk.Label(
            header_frame,
            text="Hand Gesture Data Collection",
            style="Title.TLabel"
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
            justify=tk.CENTER
        )

        self.subtitle_label.pack()

        # -------------------------------
        # Main content
        # -------------------------------

        self.content_frame = ttk.Frame(self.main_frame)

        self.content_frame.pack(
            fill=tk.BOTH,
            expand=True
        )

        self.content_frame.columnconfigure(0, weight=3)
        self.content_frame.columnconfigure(1, weight=1)
        self.content_frame.rowconfigure(0, weight=1)

        # -------------------------------
        # Camera preview section
        # -------------------------------

        self.preview_frame = ttk.LabelFrame(
            self.content_frame,
            text="Camera Preview",
            padding=10
        )

        self.preview_frame.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=(0, 10)
        )

        self.preview_label = ttk.Label(
            self.preview_frame,
            text="Initializing camera...",
            anchor=tk.CENTER,
            font=("Segoe UI", 12)
        )

        self.preview_label.pack(
            fill=tk.BOTH,
            expand=True
        )

        # -------------------------------
        # Tracking information section
        # -------------------------------

        self.info_frame = ttk.LabelFrame(
            self.content_frame,
            text="Tracking Information",
            padding=15
        )

        self.info_frame.grid(
            row=0,
            column=1,
            sticky="nsew"
        )

        self.info_frame.columnconfigure(0, weight=1)

        self.camera_status_label = ttk.Label(
            self.info_frame,
            text="Camera: Initializing",
            wraplength=220
        )

        self.camera_status_label.grid(
            row=0,
            column=0,
            sticky="w",
            pady=10
        )

        ttk.Separator(
            self.info_frame,
            orient=tk.HORIZONTAL
        ).grid(
            row=1,
            column=0,
            sticky="ew",
            pady=8
        )

        self.fps_label = ttk.Label(
            self.info_frame,
            text="FPS: 0.0"
        )

        self.fps_label.grid(
            row=2,
            column=0,
            sticky="w",
            pady=8
        )

        self.hands_label = ttk.Label(
            self.info_frame,
            text="Detected Hands: 0"
        )

        self.hands_label.grid(
            row=3,
            column=0,
            sticky="w",
            pady=8
        )

        self.selected_hand_label = ttk.Label(
            self.info_frame,
            text="Selected Hand: None",
            wraplength=220
        )

        self.selected_hand_label.grid(
            row=4,
            column=0,
            sticky="w",
            pady=8
        )

        self.features_label = ttk.Label(
            self.info_frame,
            text="Feature Dimension: 0"
        )

        self.features_label.grid(
            row=5,
            column=0,
            sticky="w",
            pady=8
        )

        # -------------------------------
        # Gesture selection section
        # -------------------------------

        ttk.Separator(
            self.info_frame,
            orient=tk.HORIZONTAL
        ).grid(
            row=6,
            column=0,
            sticky="ew",
            pady=12
        )

        self.gesture_section_label = ttk.Label(
            self.info_frame,
            text="Gesture Selection",
            style="Section.TLabel"
        )

        self.gesture_section_label.grid(
            row=7,
            column=0,
            sticky="w",
            pady=(5, 10)
        )

        self.gesture_combobox = ttk.Combobox(
            self.info_frame,
            textvariable=self.selected_gesture,
            values=GESTURE_CLASSES,
            state="readonly"
        )

        self.gesture_combobox.grid(
            row=8,
            column=0,
            sticky="ew",
            pady=5
        )

        self.gesture_combobox.bind(
            "<<ComboboxSelected>>",
            self._on_gesture_selected
        )

        self.selected_gesture_label = ttk.Label(
            self.info_frame,
            text="Selected Gesture: Open_Palm",
            wraplength=220
        )

        self.selected_gesture_label.grid(
            row=9,
            column=0,
            sticky="w",
            pady=(12, 5)
        )

        self.gesture_id_label = ttk.Label(
            self.info_frame,
            text="Gesture Label: 0"
        )

        self.gesture_id_label.grid(
            row=10,
            column=0,
            sticky="w",
            pady=5
        )

        # -------------------------------
        # Footer / application status
        # -------------------------------

        ttk.Separator(
            self.main_frame,
            orient=tk.HORIZONTAL
        ).pack(
            fill=tk.X,
            pady=(12, 8)
        )

        self.status_label = ttk.Label(
            self.main_frame,
            text="Status: Initializing...",
            anchor=tk.W
        )

        self.status_label.pack(fill=tk.X)

        # Initialize gesture information
        self._on_gesture_selected()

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
            self.collector = HandCollector(
                hand_index=0
            )

            self.collector.start()

            self.camera_status_label.config(
                text="Camera: Connected"
            )

            self.status_label.config(
                text="Status: Camera and Hand Tracking Active"
            )

            # Start periodic GUI updates.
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
        """Read, process, and display one camera frame."""

        if self.is_closing:
            return

        if self.collector is None:
            return

        try:
            data = self.collector.get_frame()

            if data is None:
                self.status_label.config(
                    text="Status: Failed to read camera frame"
                )

                self.after_id = self.root.after(
                    100,
                    self._update_camera
                )
                return

            frame = data["frame"]

            # Draw all detected hands using the existing tracker.
            self.collector.draw_hands(
                frame,
                data["hands"]
            )

            # Convert OpenCV BGR image to RGB.
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            image = Image.fromarray(rgb_frame)

            # Fit the image inside the preview area.
            preview_width = max(
                self.preview_label.winfo_width(),
                640
            )

            preview_height = max(
                self.preview_label.winfo_height(),
                480
            )

            image.thumbnail(
                (preview_width, preview_height),
                Image.Resampling.LANCZOS
            )

            # Convert PIL image to Tkinter image.
            self.preview_image = ImageTk.PhotoImage(
                image=image
            )

            self.preview_label.config(
                image=self.preview_image,
                text=""
            )

            # Update tracking information.
            self._update_tracking_information(data)

            # Schedule next frame.
            self.after_id = self.root.after(
                15,
                self._update_camera
            )

        except Exception as error:
            self.status_label.config(
                text=f"Tracking error: {error}"
            )

            self.after_id = self.root.after(
                100,
                self._update_camera
            )

    def _update_tracking_information(self, data):
        """Update labels using the latest collector data."""

        self.fps_label.config(
            text=f"FPS: {data['fps']:.1f}"
        )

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

    def _on_close(self):
        """Release resources and close the application."""

        if self.is_closing:
            return

        self.is_closing = True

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

    app = DataCollectionGUI(root)

    root.mainloop()


if __name__ == "__main__":
    main()
