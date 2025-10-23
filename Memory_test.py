import cv2
from ultralytics import YOLO
import time
import torch
import numpy as np
import States 
NUMBER_OF_CARDS = 4
STATE = 0
model = YOLO("640Best.pt")
model.to('cuda')

def main_loop():

    model = YOLO("640Best.pt")
    model.to('cuda')
    torch.cuda.empty_cache()
    print("Warming up model...")
    dummy_frame = torch.zeros((1, 3, 960, 960)).cuda()
    for _ in range(3):
        _ = model.predict(dummy_frame, verbose=False)
    print("Model ready")
    print("Loading Camera Buffer")
    cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 5)  # buffer to get latest frames
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)  # Resolution Request
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 30)  # FPS Request
    print("Camera Ready")
    # ---------------------------------------------------------- Main Loop -------------------------------------------------------------------------
    while True:
        ret, frame = cap.read()
        if not ret:
            print("couldn't read frame(camera Unplugged?)")
            break
        results = model.predict(source=frame, conf=0.8, device='cuda', verbose=False)
        r = results[0]
        if STATE == 0
            Initilize(NUMBER_OF_CARDS)

def Initilize(NUMBER_OF_CARDS):
    Card_count = 0
    while Card_count != NUMBER_OF_CARDS:
        print("searching frame")
        # frame = States.capture_image()
        frame = cv2.imread("WIN_20251023_15_16_28_Pro.jpg")
        detections, annotated  = States.annoateframe(frame)
        # cv2.imshow("Annotated Frame", annotated)
        for i in range(len(detections.conf)):
            if int(detections[i].cls.item()) == 40:
                Card_count += 1
            if Card_count == NUMBER_OF_CARDS:
                cards = States.RecordPos(detections,)
    print("initialization Complete all card detected ")
    return cards

cards = Initilize(NUMBER_OF_CARDS)
for i in range(len(cards)):
    print(cards[i].ID)
    print(cards[i].poly)



# frame = States.capture_image()
# frame =cv2.imread("WIN_20251023_15_16_28_Pro.jpg")
# obb , annotated = States.annoateframe(frame)

# cv2.imshow("Annotated Frame", annotated)
# cv2.waitKey(0)
# cv2.destroyAllWindows()
