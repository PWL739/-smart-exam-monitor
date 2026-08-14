"""
YOLO Detection - 使用 ultralytics 运行，不依赖本地 torchvision
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from ultralytics import YOLO


def run(
    weights="yolov5s.pt",
    source="data/images",
    data="data/coco128.yaml",
    imgsz=640,
    conf_thres=0.25,
    iou_thres=0.45,
    max_det=1000,
    device="",
    save_txt=False,
    save_conf=False,
    save_crop=False,
    nosave=False,
    classes=None,
    agnostic_nms=False,
    augment=False,
    project=None,
    name="exp",
    exist_ok=False,
    line_thickness=3,
    hide_labels=False,
    hide_conf=False,
    half=False,
    vid_stride=1,
    **kwargs
):
    """使用 ultralytics YOLO 执行检测"""
    if project is None:
        project = ROOT / "runs" / "detect"

    # 加载模型
    model = YOLO(str(weights))

    # 执行推理
    results = model.predict(
        source=source,
        conf=conf_thres,
        iou=iou_thres,
        imgsz=imgsz,
        device=device or "cpu",
        augment=augment,
        classes=classes,
        agnostic_nms=agnostic_nms,
        save=not nosave,
        save_txt=save_txt,
        save_conf=save_conf,
        save_crop=save_crop,
        project=str(project),
        name=name,
        exist_ok=exist_ok,
        line_thickness=line_thickness,
        hide_labels=hide_labels,
        hide_conf=hide_conf,
        half=half,
        vid_stride=vid_stride,
        verbose=True,
    )

    return results


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default=str(ROOT / "yolov5s.pt"))
    parser.add_argument("--source", type=str, default=str(ROOT / "data/images"))
    parser.add_argument("--data", type=str, default=str(ROOT / "data/coco128.yaml"))
    parser.add_argument("--imgsz", "--img", "--img-size", type=int, default=640)
    parser.add_argument("--conf-thres", type=float, default=0.25)
    parser.add_argument("--iou-thres", type=float, default=0.45)
    parser.add_argument("--max-det", type=int, default=1000)
    parser.add_argument("--device", default="")
    parser.add_argument("--save-txt", action="store_true")
    parser.add_argument("--save-conf", action="store_true")
    parser.add_argument("--save-crop", action="store_true")
    parser.add_argument("--nosave", action="store_true")
    parser.add_argument("--classes", nargs="+", type=int)
    parser.add_argument("--agnostic-nms", action="store_true")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--project", default=None)
    parser.add_argument("--name", default="exp")
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--line-thickness", type=int, default=3)
    parser.add_argument("--hide-labels", action="store_true")
    parser.add_argument("--hide-conf", action="store_true")
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--vid-stride", type=int, default=1)
    opt = parser.parse_args()
    return opt


def main(opt):
    run(**vars(opt))


if __name__ == "__main__":
    opt = parse_opt()
    main(opt)
