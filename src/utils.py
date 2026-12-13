FRUIT_EMOJI = {
    "apple": "🍎", "banana": "🍌", "grape": "🍇", "grapes": "🍇",
    "orange": "🍊", "strawberry": "🍓", "mango": "🥭", "pineapple": "🍍",
    "watermelon": "🍉", "lemon": "🍋", "cherry": "🍒", "peach": "🍑",
    "pear": "🍐", "kiwi": "🥝", "coconut": "🥥", "tomato": "🍅",
    "blueberry": "🫐", "avocado": "🥑",
    "date": "🌴", "guava": "🍈", "pomegranate": "🍎", "sapodilla": "🥝",
}


def emoji_for(label):
    key = str(label).lower().split()[0] if label else ""
    return FRUIT_EMOJI.get(key, "🍽️")


def pretty(label):
    return str(label).replace("_", " ").title()


def draw_label(frame, label, conf):
    """Draws a banner with the prediction on an OpenCV BGR frame."""
    import cv2
    ok = label not in ("Unknown", "...")
    color = (80, 200, 120) if ok else (60, 60, 230)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 56), (25, 25, 25), -1)
    text = f"{pretty(label)}  {conf * 100:.0f}%" if label != "..." else "Looking..."
    cv2.putText(frame, text, (14, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
    return frame
