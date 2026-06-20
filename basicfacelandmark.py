import cv2
import mediapipe as mp 

model_path = "face_landmarker.task"

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
)

cam = cv2.VideoCapture(2)
cam.set(3, 1280)#setting width 
cam.set(4, 720)#setting height

with FaceLandmarker.create_from_options(options) as landmarker:
    while cam.isOpened():
        success, frame = cam.read()
        if not success:break

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result= landmarker.detect(mp_image)

        if result.face_landmarks:
            for face in result.face_landmarks:
                for lm in face:
                    h, w, _ = frame.shape

                    cx, cy = int(lm.x * w),int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 5, (0, 255, 0), cv2.FILLED)


        cv2.imshow("Landmark Show", cv2.flip(frame, 1))
        if cv2.waitKey(1) & 0xFF == ord("q"): 
            break
cam.release
cv2.destroyAllWindows