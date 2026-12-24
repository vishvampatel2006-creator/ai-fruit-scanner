# AI Fruit Scanner

Real-time webcam fruit scanner built with OpenCV, Ultralytics YOLO-World (`yolov8s-worldv2.pt` with `yolov8n.pt` fallback), and a modular smart-session layer (`smart_features.py`) for practical retail, inventory, and diet workflows.

## Key Features
- **30+ Fruit Detection:** Open-vocabulary prompts with Indian/English alias labels (e.g., Banana, Apple, Mango, Papaya, Guava, Pomegranate, Sapota, Dragon Fruit).
- **Freshness Heuristic:** OpenCV HSV color/darkness check on detected crops (`Fresh`, `Ripe/Aging`, `Check/Rotten`).
- **Nutrition & Pricing Overlay:** Displays estimated unit price (`Rs.`) and calories (`kcal`) alongside confidence scores.
- **Billing Cart & Inventory:** Add detected items (`a`), clear the session (`c`), and track live totals on the HUD.
- **Exports:** Saves timestamped CSV inventory logs and text receipts under `exports/` (`e`).

## Project Structure
- `scanner.py` — Webcam loop, YOLO-World inference, HUD overlay, and keyboard controls.
- `smart_features.py` — Fruit catalog metadata, HSV freshness estimator, `SmartFruitSession`, and CSV/receipt exporters.
- `.gitignore` — Excludes `venv/`, `__pycache__/`, `exports/`, and model weights (`*.pt`).

## Setup & Run
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install ultralytics opencv-python numpy
python scanner.py
