"""Download the object-detection model used by EduSense."""

from pathlib import Path


MODEL_PATH = Path(__file__).resolve().with_name("yolov8n.pt")


def main() -> int:
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Ultralytics is not installed. Run: pip install -r requirements.txt")
        return 1

    try:
        model = YOLO(str(MODEL_PATH))
    except Exception as exc:
        print(f"Unable to download {MODEL_PATH.name}: {exc}")
        return 1

    model_path = Path(getattr(model, "ckpt_path", MODEL_PATH)).resolve()
    print(f"YOLOv8 model is ready: {model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
