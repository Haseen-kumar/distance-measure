import cv2
import mediapipe as mp
import math

# Initialize mediapipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils
mp_handedness = mp.solutions.hands.Hands

# Camera
cap = cv2.VideoCapture(0)

# Calibration variable
pixels_per_cm = None
calibrated = False

def calculate_distance(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    index_tips = {}
    hand_labels = []

    if result.multi_hand_landmarks and result.multi_handedness:
        for hand_landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
            lm = hand_landmarks.landmark
            hand_label = handedness.classification[0].label  # 'Left' or 'Right'

            index_tip = (int(lm[8].x * w), int(lm[8].y * h))
            thumb_tip = (int(lm[4].x * w), int(lm[4].y * h))

            index_tips[hand_label] = index_tip
            hand_labels.append((hand_label, index_tip))

            # Calibration logic (thumb to index = known object)
            if not calibrated:
                ref_px = calculate_distance(index_tip, thumb_tip)
                if ref_px != 0:
                    object_real_cm = 6.5  # Default ref size: index to thumb = 6.5cm
                    pixels_per_cm = ref_px / object_real_cm

            # Draw landmarks and label
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            cv2.putText(frame, f"{hand_label} Hand", (index_tip[0], index_tip[1]-20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

        # Measure distance if both hands visible
        if 'Left' in index_tips and 'Right' in index_tips and pixels_per_cm:
            pt1, pt2 = index_tips['Left'], index_tips['Right']
            px_dist = calculate_distance(pt1, pt2)
            cm_dist = px_dist / pixels_per_cm
            m_dist = cm_dist / 100

            cv2.line(frame, pt1, pt2, (0, 255, 0), 2)
            midpoint = ((pt1[0] + pt2[0]) // 2, (pt1[1] + pt2[1]) // 2)
            cv2.putText(frame, f"{cm_dist:.2f} cm / {m_dist:.2f} m", midpoint,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # Calibration instructions
    if not calibrated:
        cv2.putText(frame, "Calibration: Hold thumb and index ~6.5cm apart. Press 'c' to calibrate.",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.imshow("Advanced Finger Distance System", frame)
    key = cv2.waitKey(1)

    if key == ord('c'):
        if pixels_per_cm:
            calibrated = True
            print("✅ Calibration Complete: 1 cm = {:.2f} pixels".format(pixels_per_cm))
    elif key == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
