import cv2
import mediapipe as mp
import math

# Initialize MediaPipe hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=2,
                       min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Start camera
cap = cv2.VideoCapture(0)

def calculate_distance(p1, p2):
    return math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)

while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    index_points = []  # Store index finger tip of both hands
    reference_length_px = None

    if result.multi_hand_landmarks and len(result.multi_hand_landmarks) >= 2:
        for hand_landmarks in result.multi_hand_landmarks:
            lm = hand_landmarks.landmark
            index_tip = int(lm[8].x * w), int(lm[8].y * h)
            thumb_tip = int(lm[4].x * w), int(lm[4].y * h)

            # For scale: distance between thumb and index on same hand
            current_ref_length = calculate_distance(index_tip, thumb_tip)

            if reference_length_px is None or current_ref_length > reference_length_px:
                reference_length_px = current_ref_length

            index_points.append(index_tip)
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        if len(index_points) == 2:
            # Distance between index fingers
            dist_px = calculate_distance(index_points[0], index_points[1])

            if reference_length_px is not None and reference_length_px != 0:
                # Assuming thumb to index = 6.5 cm in real life
                cm_per_pixel = 6.5 / reference_length_px
                dist_cm = dist_px * cm_per_pixel
                dist_m = dist_cm / 100

                # Draw line and distance
                cv2.line(frame, index_points[0], index_points[1], (0, 255, 0), 2)
                midpoint = ((index_points[0][0] + index_points[1][0]) // 2,
                            (index_points[0][1] + index_points[1][1]) // 2)
                cv2.putText(frame, f"{dist_cm:.2f} cm / {dist_m:.2f} m", midpoint,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    cv2.imshow("Index Finger Distance (cm)", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # Press ESC to quit
        break

cap.release()
cv2.destroyAllWindows()
