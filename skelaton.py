import time
import cv2
import numpy as np
import mediapipe as mp
import pyautogui


# ---------------------------- CONSTANTS ----------------------------
LANDMARKER_PATH = "pose_landmarker_lite.task"
GREEN = (0, 255, 0)
POINTS_RADIUS = 5


def press_space():
    pyautogui.press("space")


# ! Do not change this class
# * install the extentsion of "Better Comments" to see these comments highlighted
class Detector:
    def __init__(self):
        BaseOptions = mp.tasks.BaseOptions
        PoseLandmarker = mp.tasks.vision.PoseLandmarker
        PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=LANDMARKER_PATH),
            running_mode=VisionRunningMode.VIDEO,
        )
        self.pose_landmarker = PoseLandmarker
        self.options = options
        # * if you have a second camera and you want to use it instead, use 1
        self.cap: cv2.VideoCapture = cv2.VideoCapture(0)

    def get_frame(self) -> np.ndarray:
        if self.cap != None:
            success, frame = self.cap.read()
            if not success:
                print("Failed capturing from camera")
                exit(1)
            return frame

    def get_recording_time(self):
        return int(self.cap.get(cv2.CAP_PROP_POS_MSEC))

    def destroy_cap(self):
        self.cap.release()


def game_loop(detector: Detector):
    """
    @param[in] detector: you shouldn't change this argument
    """
    with detector.pose_landmarker.create_from_options(detector.options) as landmarker:
        while detector.cap.isOpened():  # you can change this condition
            frame = detector.get_frame()
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            timestamp = detector.get_recording_time()
            result = landmarker.detect_for_video(mp_image, timestamp)

            # Example usage: draw points if detected
            if result.pose_landmarks:
                """
                About the foramt, `result.pose_landmarks` is a 2d array, each index is a pose
                Therefore, accessing `result.pose_landmarks[0]` is the pose of one person, [1] is a pose of different person
                Pose is just a list of 33 points and each index match to specific point in your body.
                For example, result.pose_landmarks[0][0] is your nose.
                you can find on the internet which body part corresponds to each index
                notice that no matter how much of your pose is seen, the list always has len = 33
                each `NormalizedLandmark` point has the fields (this is a strict subset)
                x: in [0,1], should be scaled
                y: in [0,1], should be scaled

                TODO: This is the main area you should change
                """
                left_elbow = result.pose_landmarks[13]
                left_wrist = result.pose_landmarks[15]
                for landmark in result.pose_landmarks[0]:
                    # Convert normalized coordinates to pixels
                    h, w, _ = frame.shape
                    x, y = int(landmark.x * w), int(landmark.y * h)
                    # Draw a small circle at the point
                    cv2.circle(frame, (x, y), POINTS_RADIUS, GREEN, cv2.FILLED)
            frame = cv2.flip(
                frame, 1
            )  # this mirrors the image, if you want to change it back just comment this line
            cv2.imshow("MediaPipe Tasks Pose", frame)

            # pressing 'q' exits the program
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        # safe exit
        detector.destroy_cap()
        cv2.destroyAllWindows()


def main():
    detector = Detector()
    game_loop(detector)


if __name__ == "__main__":
    main()
