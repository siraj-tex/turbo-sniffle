import cv2
import os

def register_user():
    # Load Haar Cascade for face detection
    face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    # Create samples directory
    samples_dir = "samples"
    if not os.path.exists(samples_dir):
        os.makedirs(samples_dir)

    face_id = input("\nEnter user id (number only) and press <return> ==>  ")
    name = input("Enter user name and press <return> ==>  ")
    
    # Store name mapping
    import json
    names_file = "names.json"
    names = {}
    if os.path.exists(names_file):
        with open(names_file, "r") as f:
            names = json.load(f)
    names[str(face_id)] = name
    with open(names_file, "w") as f:
        json.dump(names, f)

    print("\n [INFO] Initializing face capture. Look the camera and wait ...")
    
    # Initialize webcam
    cam = cv2.VideoCapture(0)
    cam.set(3, 640) # set video width
    cam.set(4, 480) # set video height

    count = 0
    while(True):
        ret, img = cam.read()
        if not ret: break
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, 1.3, 5)

        for (x,y,w,h) in faces:
            cv2.rectangle(img, (x,y), (x+w,y+h), (255,0,0), 2)     
            count += 1

            # Save the captured image into the samples folder
            cv2.imwrite(f"{samples_dir}/User.{str(face_id)}.{str(count)}.jpg", gray[y:y+h,x:x+w])
            cv2.imshow('Registering Face', img)

        k = cv2.waitKey(100) & 0xff # Press 'ESC' for exiting video
        if k == 27:
            break
        elif count >= 30: # Take 30 face samples and stop video
             break

    print("\n [INFO] Successfully captured face samples. Exiting Program")
    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    register_user()
