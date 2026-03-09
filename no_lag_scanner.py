import cv2
from ultralytics import YOLO
from python_listener import LoadCellReader


def run_trolley():

    # Load YOLO model
    model = YOLO('best_trolley.pt')

    # Start camera
    cap = cv2.VideoCapture(0)

    # Reduce resolution for faster inference
    cap.set(3, 640)
    cap.set(4, 480)

    # Initialize load cell
    scale = LoadCellReader(port='COM5')

    scanned_dictionary = {}
    previous_detections = set()

    print("System Ready. Press 't' to Tare the scale. Press 'q' to quit.")

    while True:

        # Read frame
        ret, frame = cap.read()
        if not ret:
            print("Camera error")
            break

        # Resize frame for faster YOLO processing
        frame = cv2.resize(frame, (640, 480))

        # Get latest weight from Arduino
        current_weight = scale.update_weight()

        # Run YOLO detection
        results = model(frame, verbose=False)

        current_detections = set()

        for r in results:
            for box in r.boxes:

                confidence = float(box.conf[0])

                if confidence > 0.60:

                    class_id = int(box.cls[0])
                    item_name = model.names[class_id]

                    current_detections.add(item_name)

        # Detect new items
        new_items = current_detections - previous_detections

        for item in new_items:

            print(f"\n✅ Seen: {item} | Weight: {current_weight} g")

            # Store in dictionary
            scanned_dictionary[item] = current_weight

        previous_detections = current_detections

        # Draw YOLO boxes
        annotated_frame = results[0].plot()

        # Display weight
        cv2.putText(
            annotated_frame,
            f"Weight: {current_weight} g",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # Show window
        cv2.imshow("Smart Trolley", annotated_frame)

        # Keyboard control
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('t'):
            scale.tare_scale()

    cap.release()
    cv2.destroyAllWindows()

    return scanned_dictionary


if __name__ == "__main__":

    final_cart = run_trolley()

    print("\nFinal Cart:")
    print(final_cart)
