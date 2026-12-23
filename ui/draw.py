import cv2


def draw_faces(rgb, results):
    """Return a copy of the image with a box and label on every face."""
    image = rgb.copy()
    for i, face in enumerate(results, start=1):
        x, y, w, h = face["box"]
        label = f"{i}: {face['emotion']} {face['confidence']:.0%}"
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(image, label, (x, max(y - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return image
