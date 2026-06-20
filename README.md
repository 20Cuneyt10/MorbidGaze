# MorbidGaze
In this project we will explore MediaPipe's Face Landmark model if you are interested in MediaPipe you can check out my other project about Hand Landmarks https://github.com/20Cuneyt10/MorbidVisuals.

But if you have no idea what MediaPipe is here is a short explanation 

MediaPipe is an open source framework with many libraries developed by Google for several artificial intelligence and machine learning solutions. These solutions range from generative artificial intelligence, real-time computer vision, natural language processing and audio techniques.

Today we will be meddling with MediaPipes Face Landmark model you can see basicfacelandmark.py for basic visualization of the landmarks that we are given or read the text below for a explanation of our code to use MediaPipe and or helper library Opencv we need to download them through pip. But before installing your libraries i highly recommend you to open a virtual enviroment
```bash
python -m venv yourvenvname #optional but recommended
source /path/to/your/venv/activate.yourterminal #fish/ps1/csh or just plain activatre if you are on windows 
python -m pip install opencv-python
```
OpenCV is a library of programming functions mainly for real-time computer vision. We will use it to get our camera feed and displaying the Landmarks in real time

After we can start by creating our python script and importing our libraries.
```python
import cv2
import mediapipe as mp 
```
Then we need to setup our enviroment for MediaPipe
```python

model_path = "face_landmarker.task"

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,# Specifies running in single frame mode
)

cam = cv2.VideoCapture(2)
cam.set(3, 1280)#setting width 
cam.set(4, 720)#setting height
```
You need a .tasks model from google to use the Face Landmarks functions you can get the model through 
```python
wget -q https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```
If you want to learn more about configuration you can look in https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker

With opencv we get our camera feed and set our width and height.
Them we meed to actually use the options we choose and we do so with
```python
with FaceLandmarker.create_from_options(options) as landmarker:
```
Then we do a check to see if we have our face in the frame so we dont run our code when the face isn't on the frame and run into errors.
This part is also where we send the image to MediaPipe and draw circles on the landmarks.
```python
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
```
We use the height and width of our frame(as h and w)and we multiply them with the points that MediaPipe gives us(lm.x and lm.y for our case).We do this because mediapipe gives us coordinates relative to the frame so you dont get pixels you get values such as 0.2,0.3(0-1).
then we use the cv2.circle function to draw the landmarks this is a quick explanation of the cv2.circle function
![circle function](image3.png)
then we can display our frame,add a stopping and cleanup logic at the end.
```python
        cv2.imshow("Show Video", cv2.flip(frame, 1))
        if cv2.waitKey(1) & 0xFF == ord('q'): break

cam.release()
cv2.destroyAllWindows()
```
We now have a script where we can calculate the locations and display our hand landmarks accurately. In our next script we will use these landmarks to do some funny things.
