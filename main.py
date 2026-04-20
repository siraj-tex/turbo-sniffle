import cv2
import numpy as np
import os 
import json
import pygame
import time

def run_recognition():
    # Initialize Pygame Mixer
    pygame.mixer.pre_init(44100, -16, 2, 2048)
    pygame.mixer.init()
    
    sound_file = "uth jaa.mp3"
    alarm_playing = False

    # Startup Test
    if os.path.exists(sound_file):
        print("[DEBUG] Running startup audio test...")
        pygame.mixer.music.load(sound_file)
        pygame.mixer.music.play()
        time.sleep(1)
        pygame.mixer.music.stop()

    # Initialize Haar Cascades
    faceCascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    eyeCascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

    # Recognition Setup
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    if not os.path.exists('trainer/trainer.yml'):
        print("\n [ERROR] Training file not found. Please run trainer.py first.")
        return
    recognizer.read('trainer/trainer.yml')

    # Font and Setup
    font = cv2.FONT_HERSHEY_SIMPLEX
    names = {}
    if os.path.exists("names.json"):
        with open("names.json", "r") as f:
            names = json.load(f)

    # Initialize Webcam
    cam = cv2.VideoCapture(0)
    cam.set(3, 640)
    cam.set(4, 480)

    print("\n [INFO] Starting Instant Alarm System. Press 'ESC' to exit.")

    while True:
        ret, img = cam.read()
        if not ret: break

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 1. Detect Faces
        faces = faceCascade.detectMultiScale( 
            gray,
            scaleFactor = 1.2,
            minNeighbors = 5,
            minSize = (100, 100),
        )

        face_present = False
        eyes_detected = False

        for(x,y,w,h) in faces:
            face_present = True
            cv2.rectangle(img, (x,y), (x+w,y+h), (0,255,0), 2)
            
            # Recognition
            id_num, confidence = recognizer.predict(gray[y:y+h,x:x+w])
            name = names.get(str(id_num), "Unknown") if confidence < 100 else "Unknown"
            cv2.putText(img, str(name), (x+5,y-5), font, 1, (255,255,255), 2)

            # 2. Eye Detection
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = img[y:y+h, x:x+w]
            eyes = eyeCascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            
            if len(eyes) > 0:
                eyes_detected = True
                for (ex, ey, ew, eh) in eyes:
                    cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 255), 1)

        # INSTANT ALARM LOGIC
        # If face is there but eyes are not seen -> ALARM!!
        if face_present and not eyes_detected:
            if not alarm_playing:
                if os.path.exists(sound_file):
                    pygame.mixer.music.load(sound_file)
                    pygame.mixer.music.play(-1) # Loop
                    alarm_playing = True
            cv2.putText(img, "EYES CLOSED - WAKE UP!", (100, 250), font, 1.2, (0, 0, 255), 4)
        else:
            if alarm_playing:
                pygame.mixer.music.stop()
                alarm_playing = False

        # Status Overlay
        status_text = "STATUS: SAFE" if eyes_detected else "STATUS: EYES NOT SEEN"
        status_color = (0, 255, 0) if eyes_detected else (0, 0, 255)
        cv2.putText(img, status_text, (10, 30), font, 0.7, status_color, 2)
        
        cv2.imshow('Instant Alarm System', img) 

        k = cv2.waitKey(10) & 0xff
        if k == 27:
            break

    # Cleanup
    print("\n [INFO] Exiting Program")
    pygame.mixer.music.stop()
    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_recognition()
