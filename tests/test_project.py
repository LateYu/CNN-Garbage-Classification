"""离线检查数据读取、模型训练、验证和真实样本推理。"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import data
import train
from config import ROOT, CLASSES, CLASS_NAMES
from model import CNN
from predict import load_model, predict_image


class ProjectTests(unittest.TestCase):
    def test_dataset(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "glass").mkdir()
            Image.new("L", (45, 30), 255).save(root / "glass/item.png")
            (root / "split.json").write_text(
                json.dumps({"val": ["glass/item.png"]}), encoding="utf-8")
            with patch.object(data, "DATA_DIR", root), patch.object(data, "OUTPUT_DIR", root):
                image, label = data.GarbageDataset("val")[0]
            self.assertEqual(image.shape, (3, 128, 128))
            self.assertEqual(label, CLASSES.index("glass"))
            self.assertTrue(torch.allclose(image, torch.ones_like(image)))

    def test_shapes(self):
        model = CNN().eval()
        with torch.no_grad():
            features = model.features(torch.zeros(2, 3, 128, 128))
            self.assertEqual(features.shape, (2, 256, 4, 4))
            self.assertEqual(model.classifier(features).shape, (2, 6))

    @patch.object(train, "DEVICE", torch.device("cpu"))
    def test_training_and_validation(self):
        torch.manual_seed(42)
        model = CNN()
        loader = DataLoader(TensorDataset(torch.rand(2, 3, 128, 128),
                                          torch.tensor([0, 1])), batch_size=2)
        before = model.classifier[-1].weight.detach().clone()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        loss, _ = train.train_one_epoch(model, loader, nn.CrossEntropyLoss(), optimizer)
        self.assertGreater(loss, 0)
        self.assertFalse(torch.equal(before, model.classifier[-1].weight))
        snapshot = {k: v.clone() for k, v in model.state_dict().items()}
        loss, acc = train.evaluate(model, loader)
        self.assertFalse(model.training)
        self.assertGreater(loss, 0)
        self.assertTrue(0 <= acc <= 100)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(snapshot[key], value), key)

    def test_prediction(self):
        model = load_model()
        self.assertFalse(model.training)
        with Image.open(ROOT / "images/cardboard5.jpg") as image:
            scores = predict_image(model, image)
        self.assertEqual(set(scores), set(CLASS_NAMES.values()))
        self.assertAlmostEqual(sum(scores.values()), 1.0, places=5)
        self.assertEqual(max(scores, key=scores.get), "纸板")


if __name__ == "__main__":
    unittest.main()
