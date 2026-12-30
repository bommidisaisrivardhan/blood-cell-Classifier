"""Test the trained model on images it was not trained on: python evaluate.py"""
import json
from pathlib import Path

import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torchvision import models, transforms

CLASSES = ["Platelets", "RBC", "WBC"]
TEST = Path(__file__).parent / "dataset" / "test"

# The same preparation as train.py, without the random flips and rotations.
prepare = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_model():
    model = models.resnet18()
    model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
    weights = Path(__file__).parent / "blood_cnn.pth"
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval()


def test_cells():
    """Cut out every labelled cell in the test images."""
    for path in sorted((TEST / "ann").glob("*.json")):
        image = Image.open(TEST / "img" / path.stem).convert("RGB")
        for item in json.loads(path.read_text("utf-8"))["objects"]:
            (x1, y1), (x2, y2) = item["points"]["exterior"][:2]
            if x2 > x1 and y2 > y1:
                yield prepare(image.crop((x1, y1, x2, y2))), CLASSES.index(item["classTitle"])


def main():
    cells, actual = zip(*test_cells())
    model = load_model()
    with torch.inference_mode():
        predicted = torch.cat([model(torch.stack(cells[i:i + 64])).argmax(1)
                               for i in range(0, len(cells), 64)]).tolist()
    print(f"{len(cells)} cells. Rows are actual, columns predicted: {CLASSES}")
    print(confusion_matrix(actual, predicted))
    print(classification_report(actual, predicted, target_names=CLASSES, digits=3))


if __name__ == "__main__":
    main()
