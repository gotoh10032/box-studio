import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import formats


class AutoDetect(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "任意数据集 %20"

    def put(self, path, text=""):
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")

    def scan(self):
        return formats.scan_dataset(self.root, {}, log=lambda _: None)

    def test_split_and_missing_labels(self):
        self.put("images/train/a.jpg")
        self.put("images/val/b.png")
        self.put("labels/train/a.txt", "3 .5 .5 .2 .3")
        self.put("dataset.yml", "nc: 3\nnames:\n- 苹果\n- orange\n")
        data = self.scan()
        self.assertTrue(data["writable"])
        self.assertEqual([c["name"] for c in data["classes"]],
                         ["苹果", "orange", "class_2", "class_3"])
        self.assertEqual(Path(data["entries"][1]["label_path"]), self.root / "labels/val/b.txt")

    def test_flat_and_polygon(self):
        self.put("images/a.jpg")
        self.put("classes.txt", "猫\n狗")
        self.assertEqual(self.scan()["classes"][1]["name"], "狗")
        self.put("labels/a.txt", "1 0 0 1 0 1 1 0 1")
        self.assertFalse(self.scan()["writable"])

    def test_class_folders(self):
        self.put("A/one.jpg")
        self.put("B/two.png")
        data = self.scan()
        self.assertEqual([c["name"] for c in data["classes"]], ["A", "B"])
        self.assertEqual([e["expect_id"] for e in data["entries"]], [0, 1])

    def test_coco(self):
        self.put("images/train017/a.jpg")
        self.put("annotations/instances_train017.json", json.dumps({
            "categories": [{"id": 7, "name": "leaf"}],
            "images": [{"id": 1, "file_name": "a.jpg", "width": 80, "height": 60}],
            "annotations": [{"image_id": 1, "category_id": 7, "bbox": [1, 2, 10, 20]}]
        }))
        data = self.scan()
        self.assertFalse(data["writable"])
        self.assertEqual(data["entries"][0]["split"], "train017")
        self.assertEqual(data["classes"][0]["name"], "leaf")
        self.assertEqual(len(data["entries"][0]["boxes"]), 1)


if __name__ == "__main__":
    unittest.main()
