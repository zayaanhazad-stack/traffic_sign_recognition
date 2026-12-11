"""Run webcam inference. Use main.py for independent GTSRB test metrics."""

import argparse
from pathlib import Path

import cv2
from PIL import Image

from inference import Predictor, default_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint())
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.75)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("Threshold must be between 0 and 1.")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint missing: {args.checkpoint}. Run python main.py first.")

    predictor = Predictor(args.checkpoint)
    camera = cv2.VideoCapture(args.camera)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Could not open camera {args.camera}.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Could not read a webcam frame.")

            height, width = frame.shape[:2]
            side = min(height, width) // 2
            x, y = (width - side) // 2, (height - side) // 2
            crop = frame[y:y + side, x:x + side]
            image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            label, confidence = predictor.predict(image)
            text = f"{label} ({confidence:.1%})" if confidence >= args.threshold else "Low confidence"
            cv2.rectangle(frame, (x, y), (x + side, y + side), (0, 255, 0), 2)
            cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow("Traffic sign recognition (Q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
