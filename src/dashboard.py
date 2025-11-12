from __future__ import annotations

import datetime as dt
import logging
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from . import config
from .emotion_detector import EmotionDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


class EmotionDashboard(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Emotion Detection Dashboard")
        self.geometry("960x600")
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self.detector: EmotionDetector | None = None
        self.capture: cv2.VideoCapture | None = None
        self.is_running = False
        self._build_ui()
        self._set_default_paths()

    def _build_ui(self) -> None:
        # Layout frames
        main_frame = ttk.Frame(self, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        controls_frame = ttk.LabelFrame(main_frame, text="Configuration", padding=10)
        controls_frame.pack(fill=tk.X, side=tk.TOP)

        video_frame = ttk.LabelFrame(main_frame, text="Live Feed", padding=5)
        video_frame.pack(fill=tk.BOTH, expand=True, side=tk.LEFT, padx=(0, 10))

        sidebar_frame = ttk.LabelFrame(main_frame, text="Insights", padding=10)
        sidebar_frame.pack(fill=tk.BOTH, expand=False, side=tk.RIGHT)

        # Model path
        ttk.Label(controls_frame, text="Model:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=5)
        self.model_var = tk.StringVar()
        model_entry = ttk.Entry(controls_frame, textvariable=self.model_var, width=60)
        model_entry.grid(row=0, column=1, sticky=tk.W, padx=5, pady=5)
        ttk.Button(controls_frame, text="Browse", command=self._select_model).grid(
            row=0,
            column=2,
            padx=5,
            pady=5,
        )

        # Scaler path
        ttk.Label(controls_frame, text="Scaler:").grid(row=1, column=0, sticky=tk.W, padx=5, pady=5)
        self.scaler_var = tk.StringVar()
        scaler_entry = ttk.Entry(controls_frame, textvariable=self.scaler_var, width=60)
        scaler_entry.grid(row=1, column=1, sticky=tk.W, padx=5, pady=5)
        ttk.Button(controls_frame, text="Browse", command=self._select_scaler).grid(
            row=1,
            column=2,
            padx=5,
            pady=5,
        )

        # Controls
        button_frame = ttk.Frame(controls_frame)
        button_frame.grid(row=0, column=3, rowspan=2, padx=10)

        self.start_button = ttk.Button(button_frame, text="Start", command=self.start_stream)
        self.start_button.grid(row=0, column=0, padx=5)

        self.stop_button = ttk.Button(button_frame, text="Stop", command=self.stop_stream, state=tk.DISABLED)
        self.stop_button.grid(row=0, column=1, padx=5)

        self.status_var = tk.StringVar(value="Status: Idle")
        ttk.Label(controls_frame, textvariable=self.status_var).grid(
            row=2,
            column=0,
            columnspan=4,
            sticky=tk.W,
            padx=5,
            pady=5,
        )

        # Video display
        self.video_label = ttk.Label(video_frame)
        self.video_label.pack(fill=tk.BOTH, expand=True)

        # Sidebar insights
        self.prediction_var = tk.StringVar(value="No predictions yet.")
        ttk.Label(sidebar_frame, text="Latest Prediction:", font=("Segoe UI", 11, "bold")).pack(anchor=tk.W)
        ttk.Label(sidebar_frame, textvariable=self.prediction_var, wraplength=220).pack(anchor=tk.W, pady=(0, 10))

        ttk.Label(sidebar_frame, text="Prediction History:", font=("Segoe UI", 11, "bold")).pack(anchor=tk.W)
        self.history_tree = ttk.Treeview(sidebar_frame, columns=("time", "label", "confidence"), show="headings", height=12)
        self.history_tree.heading("time", text="Time")
        self.history_tree.heading("label", text="Emotion")
        self.history_tree.heading("confidence", text="Confidence")
        self.history_tree.column("time", width=80, anchor=tk.CENTER)
        self.history_tree.column("label", width=100, anchor=tk.CENTER)
        self.history_tree.column("confidence", width=90, anchor=tk.CENTER)
        self.history_tree.pack(fill=tk.BOTH, expand=True)

    def _set_default_paths(self) -> None:
        model_default = config.MODEL_DIR / config.MODEL_FILENAME_TEMPLATE.format(model_name="mlp")
        scaler_default = config.MODEL_DIR / config.SCALER_FILENAME_TEMPLATE.format(model_name="mlp")

        if model_default.exists():
            self.model_var.set(str(model_default))
        if scaler_default.exists():
            self.scaler_var.set(str(scaler_default))

    def _select_model(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Model File",
            filetypes=[("Joblib files", "*.joblib")],
        )
        if path:
            self.model_var.set(path)

    def _select_scaler(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Scaler File",
            filetypes=[("Joblib files", "*.joblib")],
        )
        if path:
            self.scaler_var.set(path)

    def start_stream(self) -> None:
        if self.is_running:
            return

        model_path = Path(self.model_var.get())
        scaler_path = Path(self.scaler_var.get())

        if not model_path.exists() or not scaler_path.exists():
            messagebox.showerror("Missing Files", "Please select valid model and scaler files.")
            return

        try:
            self.detector = EmotionDetector(
                model_path=model_path,
                scaler_path=scaler_path,
                confidence_threshold=0.0,
            )
        except Exception as exc:  # pylint: disable=broad-except
            logger.exception("Failed to initialize detector")
            messagebox.showerror("Initialization Error", str(exc))
            return

        self.capture = cv2.VideoCapture(0)
        if not self.capture.isOpened():
            messagebox.showerror("Camera Error", "Unable to access webcam.")
            return

        self.is_running = True
        self.start_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        self.status_var.set("Status: Streaming")
        self._update_frame()

    def stop_stream(self) -> None:
        if not self.is_running:
            return

        self.is_running = False
        if self.capture and self.capture.isOpened():
            self.capture.release()
        self.capture = None
        self.detector = None
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.status_var.set("Status: Idle")
        self.video_label.config(image="")
        self.video_label.image = None

    def _update_frame(self) -> None:
        if not self.is_running or not self.capture or not self.detector:
            return

        ret, frame = self.capture.read()
        if not ret:
            logger.error("Failed to read frame from camera.")
            self.stop_stream()
            return

        detections = self.detector.detect(frame)
        annotated = frame.copy()
        for detection in detections:
            x, y, w, h = detection.bbox
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
            label_text = detection.label
            if detection.confidence:
                label_text = f"{label_text} ({detection.confidence:.2f})"
            cv2.putText(
                annotated,
                label_text,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        if detections:
            top_detection = max(detections, key=lambda d: d.confidence)
            self.prediction_var.set(
                f"{top_detection.label} ({top_detection.confidence:.2f})"
                if top_detection.confidence
                else top_detection.label
            )
            self._append_history(top_detection)
        else:
            self.prediction_var.set("No face detected.")

        rgb_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb_frame)
        image = image.resize((640, 480))
        photo = ImageTk.PhotoImage(image=image)

        self.video_label.config(image=photo)
        self.video_label.image = photo

        self.after(20, self._update_frame)

    def _append_history(self, detection) -> None:
        timestamp = dt.datetime.now().strftime("%H:%M:%S")
        confidence = f"{detection.confidence:.2f}" if detection.confidence else "—"
        self.history_tree.insert("", tk.END, values=(timestamp, detection.label, confidence))

        children = self.history_tree.get_children()
        if len(children) > 25:
            self.history_tree.delete(children[0])

    def on_close(self) -> None:
        self.stop_stream()
        self.destroy()


def main() -> None:
    app = EmotionDashboard()
    app.mainloop()


if __name__ == "__main__":
    main()

