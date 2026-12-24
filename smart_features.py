import csv
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np

FRUIT_CATALOG = {
    "apple": {"price": 30, "kcal": 52, "carbs": 14, "sugar": 10},
    "banana": {"price": 10, "kcal": 89, "carbs": 23, "sugar": 12},
    "orange": {"price": 20, "kcal": 47, "carbs": 12, "sugar": 9},
    "mango": {"price": 40, "kcal": 60, "carbs": 15, "sugar": 14},
    "grapes": {"price": 35, "kcal": 69, "carbs": 18, "sugar": 16},
    "watermelon": {"price": 50, "kcal": 30, "carbs": 8, "sugar": 6},
    "strawberry": {"price": 45, "kcal": 32, "carbs": 8, "sugar": 5},
    "pineapple": {"price": 60, "kcal": 50, "carbs": 13, "sugar": 10},
}

DEFAULT_META = {"price": 25, "kcal": 55, "carbs": 14, "sugar": 10}


def estimate_freshness(frame, x1, y1, x2, y2):
    """Simple OpenCV HSV heuristic (demo only; real prod ke liye fine-tuned classifier use karein)."""
    crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
    if crop.size == 0:
        return "Unknown", (200, 200, 200)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    dark_ratio = float(np.mean((v < 65) & (s < 120)))
    brown_ratio = float(np.mean((h >= 8) & (h <= 22) & (s > 80) & (v < 140)))

    if dark_ratio > 0.35 or brown_ratio > 0.40:
        return "Check/Rotten", (0, 0, 255)
    if dark_ratio > 0.18 or brown_ratio > 0.22:
        return "Ripe/Aging", (0, 165, 255)
    return "Fresh", (0, 220, 0)


class SmartFruitSession:
    def __init__(self, log_dir="exports"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        self.cart = {}       # fruit -> qty
        self.inventory = {}  # fruit -> total scanned count
        self.nutrition_log = []

    def get_meta(self, label_name):
        key = label_name.strip().lower()
        return FRUIT_CATALOG.get(key, DEFAULT_META)

    def add_to_cart(self, label_name, freshness="Fresh"):
        key = label_name.strip().lower()
        meta = self.get_meta(key)
        self.cart[key] = self.cart.get(key, 0) + 1
        self.inventory[key] = self.inventory.get(key, 0) + 1
        self.nutrition_log.append({
            "time": datetime.now().isoformat(timespec="seconds"),
            "fruit": key,
            "freshness": freshness,
            "price": meta["price"],
            "kcal": meta["kcal"],
        })

    def total_bill(self):
        return sum(self.cart[k] * self.get_meta(k)["price"] for k in self.cart)

    def total_calories(self):
        return sum(item["kcal"] for item in self.nutrition_log)

    def export_all(self):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = self.log_dir / f"inventory_{stamp}.csv"
        txt_path = self.log_dir / f"receipt_{stamp}.txt"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["fruit", "inventory_count", "cart_qty", "unit_price", "subtotal"])
            all_keys = sorted(set(self.inventory) | set(self.cart))
            for k in all_keys:
                price = self.get_meta(k)["price"]
                qty = self.cart.get(k, 0)
                writer.writerow([k, self.inventory.get(k, 0), qty, price, qty * price])

        lines = [
            f"AI FRUIT SCANNER RECEIPT - {datetime.now():%Y-%m-%d %H:%M:%S}",
            "-" * 44,
        ]
        for k, qty in self.cart.items():
            price = self.get_meta(k)["price"]
            lines.append(f"{k:14s} x{qty:<3d}  Rs.{qty * price}")
        lines.extend([
            "-" * 44,
            f"Total Bill: Rs.{self.total_bill()}",
            f"Approx Calories Logged: {self.total_calories()} kcal",
        ])
        txt_path.write_text("\n".join(lines), encoding="utf-8")
        return csv_path, txt_path