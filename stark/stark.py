import cv2
import math
import mediapipe as mp
import pygame

# Constants
AUDIO_FILE = "highway_to_hell.mp3"
CONFIDENCE = 0.75

# Global variables
mp_hands = mp.solutions.hands # Load the pre-trained hands model
mp_drawing = mp.solutions.drawing_utils # Access to hand visualization

# Pygame variables for sound control
pygame.mixer.init()
pygame.mixer.music.load(AUDIO_FILE)


def initHands():
    # Initialize MediaPipe Hands
    return mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=CONFIDENCE,
        min_tracking_confidence=CONFIDENCE
    )


def init_camera():
    # Start webcam
    return cv2.VideoCapture(0)


def live_tracking(camera, hands):

    playing = False

    while camera.isOpened():
        success, frame = camera.read()
        if not success:
            break

        # Flip the image horizontally for a mirror-like view
        frame = cv2.flip(frame, 1)


        # Convert BGR (OpenCV) to RGB (MediaPipe)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process frame
        results = hands.process(rgb_frame)

        # Draw hand landmarks
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

        # Display some information on distance between hands
        if results.multi_hand_landmarks:
            # Check to make sure both hands are detected
            if len(results.multi_hand_landmarks) == 2:
                
                # Get the landmarks for each hand
                right_hand_landmarks = results.multi_hand_landmarks[0].landmark
                left_hand_landmarks = results.multi_hand_landmarks[1].landmark

                # Left hand open is status indicator for operations
                left_hand_open = hand_open(left_hand_landmarks) # Left hand
                if left_hand_open:
                    # Operations for starting and pausing the recording
                    right_hand_open = hand_open(right_hand_landmarks)
                    if right_hand_open:
                        if not playing:
                            pygame.mixer.music.play(start=3.0)
                            playing = True
                        print("Recording: ON. L Open, R Open.", end="\r", flush=True)
                    else:
                        if playing:
                            pygame.mixer.music.stop()
                            playing = False
                        print("Recording: OFF L Open, R Close", end="\r", flush=True)

                else:
                    print("Recording: N/A L Close, R ----", end="\r", flush=True)

        # Display the frame
        cv2.imshow('Hand Tracking', frame)

        # Exit on ESC key
        if cv2.waitKey(5) & 0xFF == 27:
            break


def calculate_distance(point_1: list, point_2: list):
    if not point_1 or not point_2:
        return -1

    # 0 index is the wrist, 5 is base of index finger, and 8 is the tip of the index finger
    x_difference = pow(point_1.x - point_2.x, 2)
    y_difference = pow(point_1.y - point_2.y, 2)
    z_difference = pow(point_1.z - point_2.z, 2)
    distance = math.sqrt(x_difference + y_difference + z_difference)
    return round(distance, 4)


def hand_open(hand_landmarks: list):
    if len(hand_landmarks) != 21:
        return False

    # Check if the hand is open
    palm_distance = calculate_distance(hand_landmarks[0], hand_landmarks[5])
    finger_distance = calculate_distance(hand_landmarks[5], hand_landmarks[8])

    # Closer distances mean wrist to base is same as base to tip of finger (i.e. hand is open)
    return round(abs(palm_distance - finger_distance), 4) < 0.05


def cleanup(camera):
    camera.release()
    cv2.destroyAllWindows()


def main():
    # Initialize camera and hands
    camera = init_camera()
    hands = initHands()

    # Start live tracking
    live_tracking(camera=camera, hands=hands)

    # Cleanup
    cleanup(camera)


if __name__ == "__main__":
    main()