import cv2
from ultralytics import YOLO

from smart_features import SmartFruitSession, estimate_freshness

# Tumhari 30+ fruits ki mapping (prompt key -> display label)
FRUIT_ALIAS_MAP = {
    "banana": "Banana (Kela)",
    "apple": "Apple (Seb)",
    "papaya": "Papaya (Papita)",
    "guava": "Guava (Amrood)",
    "pomegranate": "Pomegranate (Anar)",
    "sapota": "Sapota / Chikoo",
    "coconut": "Coconut (Nariyal)",
    "sweet lime": "Sweet Lime / Mosambi",
    "mango": "Mango (Aam)",
    "watermelon": "Watermelon (Tarbooz)",
    "muskmelon": "Muskmelon (Kharbooza)",
    "lychee": "Lychee (Litchi)",
    "jackfruit": "Jackfruit (Kathal)",
    "java plum": "Java Plum / Jamun",
    "ice apple": "Palm Fruit / Taadgola",
    "wood apple": "Wood Apple / Bael",
    "falsa": "Falsa (Phalsa)",
    "orange": "Orange (Santra)",
    "grapes": "Grapes (Angoor)",
    "indian gooseberry": "Amla",
    "custard apple": "Custard Apple (Sitaphal)",
    "jujube": "Indian Jujube / Ber",
    "strawberry": "Strawberry",
    "kiwi": "Kiwi",
    "kinnow": "Kinnow",
    "pear": "Pear (Nashpati)",
    "plum": "Plum (Aloo Bukhara)",
    "peach": "Peach (Aadoo)",
    "cherry": "Cherry",
    "dragon fruit": "Dragon Fruit (Kamalam)",
    "avocado": "Avocado (Makhan Phal)",
    "pineapple": "Pineapple (Ananas)",
    "fig": "Fig (Anjeer)",
    "mulberry": "Mulberry (Shahtoot)",
}

COCO_FALLBACK_CLASSES = {"apple", "banana", "orange"}
CONF_THRESHOLD = 0.35


def load_scanner_model():
    try:
        world_model = YOLO("yolov8s-worldv2.pt")
        world_model.set_classes(list(FRUIT_ALIAS_MAP.keys()))
        print("Loaded YOLO-World (30+ fruit prompts active).")
        return world_model, True
    except Exception as exc:
        print(f"YOLO-World unavailable ({exc}). Falling back to yolov8n.pt.")
        fallback_model = YOLO("yolov8n.pt")
        return fallback_model, False


model, is_world_model = load_scanner_model()

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Webcam open nahi hua.")
    exit()

session = SmartFruitSession()
last_detection = None  # (raw_key, label_name, freshness)
status_msg = "Ready"

print("Scanner started! [a] Add to cart | [c] Clear cart | [e] Export CSV/Receipt | [q] Quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    results = model.predict(frame, conf=CONF_THRESHOLD, stream=True, verbose=False)

    best_match = None  # (conf, raw_key, label_name, (x1, y1, x2, y2))

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            raw_name = model.names[cls_id].lower()
            conf = float(box.conf[0])

            if is_world_model:
                if raw_name not in FRUIT_ALIAS_MAP:
                    continue
                raw_key = raw_name
                label_name = FRUIT_ALIAS_MAP[raw_name]
            else:
                if raw_name not in COCO_FALLBACK_CLASSES or conf <= 0.50:
                    continue
                raw_key = raw_name
                label_name = FRUIT_ALIAS_MAP.get(raw_name, raw_name.capitalize())

            if best_match is None or conf > best_match[0]:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                best_match = (conf, raw_key, label_name, (x1, y1, x2, y2))

    if best_match is not None:
        conf, raw_key, label_name, (x1, y1, x2, y2) = best_match
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        freshness, f_color = estimate_freshness(frame, x1, y1, x2, y2)
        meta = session.get_meta(raw_key)
        last_detection = (raw_key, label_name, freshness)

        cv2.rectangle(frame, (x1, y1), (x2, y2), f_color, 2)
        text_y = y1 - 10 if y1 - 10 > 20 else min(h - 10, y1 + 25)
        box_text = f"{label_name} {conf * 100:.1f}% | {freshness} | Rs.{meta['price']} | {meta['kcal']}kcal"
        cv2.putText(
            frame,
            box_text,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            f_color,
            2,
        )

    # Top HUD bar (cart, bill, calories, shortcuts)
    cart_count = sum(session.cart.values())
    hud = (
        f"Cart:{cart_count} | Bill:Rs.{session.total_bill()} | "
        f"Kcal:{session.total_calories()} | [a]Add [c]Clear [e]Export [q]Quit"
    )
    cv2.rectangle(frame, (0, 0), (w, 42), (25, 25, 25), -1)
    cv2.putText(frame, hud, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    if status_msg:
        cv2.putText(frame, status_msg, (12, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

    cv2.imshow("AI Fruit Scanner", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break
    elif key == ord("a"):
        if last_detection is not None:
            raw_key, label_name, freshness = last_detection
            session.add_to_cart(raw_key, freshness=freshness)
            status_msg = f"Added {label_name} ({freshness}) -> Bill Rs.{session.total_bill()}"
            print(status_msg)
        else:
            status_msg = "Koi fruit detect nahi hua — pehle frame mein fruit rakho."
    elif key == ord("c"):
        session.cart.clear()
        session.nutrition_log.clear()
        status_msg = "Cart aur calorie log clear kar diya gaya."
        print(status_msg)
    elif key == ord("e"):
        csv_p, txt_p = session.export_all()
        status_msg = f"Exported: {txt_p.name}"
        print(f"Saved: {csv_p} and {txt_p}")

cap.release()
cv2.destroyAllWindows()