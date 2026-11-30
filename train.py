"""DiffKD distillation of a Retinexformer low-light enhancer into YOLOv10s with a Light Condition Encoder (LCE).

Pipeline: the frozen Retinexformer teacher enhances the low-light image; the LCE predicts the illumination of the input
(L_low) and of the enhanced image (L_enh); their fusion conditions the KD-Diffusion denoiser and weights the feature
loss; the DiffKD loss pulls the YOLOv10s features towards the teacher features.

Configs (configs/):
    yolov10s-lce.yaml       student with an LCE that FiLM-modulates layers 2/4/6 and stays in the trained model
    retinexformer-lol.yaml  teacher, distilled layer pairs and weights, darkness_weight and light_condition

Usage:
    python train.py                       # student LCE with FiLM (kept in the trained model)
    python train.py --no-film             # plain YOLOv10s student, LCE used only during distillation
    python train.py --data path/to/data.yaml --epochs 100 --batch 8 --device 0
    python train.py --resume runs/distill/<name>/weights/last.pt
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="DiffKD: Retinexformer -> YOLOv10s with LCE")
    parser.add_argument("--data", default="/Users/datnv/Documents/VAL-Lab/DiffKD-Yolo/data/exdark/data.yaml")
    parser.add_argument("--teacher", default=str(ROOT / "configs/retinexformer-lol.yaml"), help="teacher YAML")
    parser.add_argument("--student", default=str(ROOT / "configs/yolov10s-lce.yaml"), help="student model YAML")
    parser.add_argument("--weights", default="yolov10s.pt", help="pretrained student weights")
    parser.add_argument("--no-film", action="store_true", help="plain student; the LCE is used only for distillation")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--dis", type=float, default=None, help="DiffKD loss weight, default 0.1 / batch")
    parser.add_argument("--device", default=None, help="e.g. 0, 0,1 or cpu")
    parser.add_argument("--name", default=None, help="run name")
    parser.add_argument("--resume", default=None, help="last.pt of an interrupted run")
    return parser.parse_args()


def main():
    """Train the student, or resume an interrupted run."""
    args = parse_args()
    if args.resume:  # teacher, configs and hyperparameters are restored from the checkpoint
        YOLO(args.resume).train(resume=True)
        return

    film = not args.no_film
    model = YOLO(args.student) if film else YOLO(args.weights)
    model.train(
        data=args.data,
        pretrained=args.weights if film else True,  # copy pretrained weights into the LCE student (LCE starts fresh)
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        distill_model=args.teacher,
        distill_loss="diffkd",
        # Ultralytics batch-sums both the task and the distillation loss, so 0.1 / batch matches the loss balance of
        # DiffKD-Yolo (loss_weight 0.1). Tune it by comparing dis_loss with the task losses in the training log.
        dis=args.dis if args.dis is not None else 0.1 / args.batch,
        project=str(ROOT / "runs/distill"),
        name=args.name or f"retinexformer_yolov10s_{'film' if film else 'trainonly'}",
    )


if __name__ == "__main__":
    main()
