import json
import sys

from ultralytics import YOLOWorld

names = json.load(open(sys.argv[1] + "/meta.json"))["names"]
model = YOLOWorld("yolov8l-worldv2.pt")
model.set_classes(names)
model.save(sys.argv[1] + "/detector.pt")
print("detector classes", len(names))
