import cv2
import mediapipe as mp
import time
import numpy as np

mp_hands=mp.solutions.hands
hands=mp_hands.Hands(min_detection_confidence=0.7,min_tracking_confidence=0.7)
mp_draw=mp.solutions.drawing_utils

filters=[
    None,
    'GRAYSCALE',
    'SEPIA',
    'NEGATIVE',
    'BLUR'
]

current_filter=0

cap=cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

last_action_time=0
debounce_time=1;

def apply_filter(frame,filter_type):
    if filter_type=='GRAYSCALE':
        return cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    elif filter_type=='SEPIA':
        kernel=np.array([[0.272,0.534,0.131],
                         [0.349,0.686,0.168],
                         [0.393,0.769,0.189]])
        sepia_frame=cv2.transform(frame,kernel)
        sepia_frame=np.clip(sepia_frame,0,255)
        return sepia_frame.astype(np.uint8)

    elif filter_type=='NEGATIVE':
        return cv2.bitwise_not(frame)
    elif filter_type=='BLUR':
        return cv2.GaussianBlur(frame,(15,15),0)
    return frame

while True:
    success, image=cap.read()
    if not success:
        print("Error: Could not read frame.")
        break
    image=cv2.flip(image,1)
    rgb_image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    result=hands.process(rgb_image)
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(image,hand_landmarks,mp_hands.HAND_CONNECTIONS)
        thumb_tip=hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
        index_tip=hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
        middle_tip=hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
        ring_tip=hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
        pinky_tip=hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]
        h,w,c=image.shape
        thumb_x, thumb_y=int(thumb_tip.x*w), int(thumb_tip.y*h)
        index_x, index_y=int(index_tip.x*w), int(index_tip.y*h)
        middle_x, middle_y=int(middle_tip.x*w), int(middle_tip.y*h)
        ring_x, ring_y=int(ring_tip.x*w), int(ring_tip.y*h)
        pinky_x, pinky_y=int(pinky_tip.x*w), int(pinky_tip.y*h)
        cv2.circle(image,(thumb_x,thumb_y),10,(255,0,0),cv2.FILLED)
        cv2.circle(image,(index_x,index_y),10,(0,255,0),cv2.FILLED)
        cv2.circle(image,(middle_x,middle_y),10,(0,0,255),cv2.FILLED)
        cv2.circle(image,(ring_x,ring_y),10,(255,255,0),cv2.FILLED)
        cv2.circle(image,(pinky_x,pinky_y),10,(255,0,255),cv2.FILLED)
        
        current_time=time.time()

        if abs(thumb_y - index_y) < 40 and abs(thumb_x - index_x) < 40:
            if current_time - last_action_time > debounce_time:
                cv2.putText(image, "Picture Captured", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                last_action_time = current_time
                cv2.imwrite(f"captured_{int(current_time)}.jpg", image)
                print("Picture saved")
        elif abs(middle_y - ring_y) < 40 and abs(middle_x - ring_x) < 40:
            if current_time - last_action_time > debounce_time:
                current_filter=(current_filter+1)%len(filters)
                last_action_time=current_time
                print(f"Filter changed to {list(filters)[current_filter]}")
    filtered_image=apply_filter(image,list(filters)[current_filter])

    if filters[current_filter]=='GRAYSCALE':
        cv2.imshow("Hand Gesture Controlled Photo app",filtered_image)      
    else:
        cv2.imshow("Hand Gesture Controlled Photo app",filtered_image)  
    if cv2.waitKey(1)&0xFF==27:
        break
cap.release()
cv2.destroyAllWindows()