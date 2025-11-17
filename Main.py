import cv2
from ultralytics import YOLO
import time
import torch
import numpy as np
import States
import helper
Current_state = 0
model = YOLO("640Best.pt")
model.to('cuda')
cards = []



def main_loop(Current_state, cards):
    # ---------------------------------------------------------- SetUp -------------------------------------------------------------------------
    torch.cuda.empty_cache()
    print("Warming up model...")
    dummy_frame = torch.zeros((1, 3, 960, 960)).cuda()
    for _ in range(3):
        _ = model.predict(dummy_frame, verbose=False)
    print("Model ready")
    print("Loading Camera Buffer")
    cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # buffer to get latest frames
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)  # Resolution Request
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 30)  # FPS Request
    print("Camera Ready")
    flipdata = States.flip()
    # ---------------------------------------------------------- Main Loop -------------------------------------------------------------------------
    while True:
        ret, frame = cap.read()
        if not ret:
            print("couldn't read frame(camera Unplugged?)")
            break
        results = model.track(source=frame, conf=0.8, device='cuda',persist=True,tracker = "botsort.yaml", verbose=False)
        r = results[0]
        annotated_frame = frame.copy()
        if Current_state > 0:
            helper.Display(cards, annotated_frame)
            cards = States.UpdatePos(r.obb, cards)
        if Current_state == 0:
            Current_state, cards  = States.Initilize(r.obb,Current_state, cards)
        elif Current_state == 1:
            Current_state, cards, flipdata = States.Flipcheck(r.obb,Current_state,model,cards, flipdata)
        elif Current_state ==2:
            Current_state, cards, flipdata = States.Flipback(r.obb, cards, Current_state, flipdata)

            



def Tracker(detections, cards):
    for i in range(len(detections.conf)):
        if int(detections[i].cls.item()) == 40:
            poly1 = detections[i].xyxyxyxy[i].cpu().numpy().astype(int).reshape(4, 2)
            ans = (None,None)
            for j in range(len(cards)):
                temp = np.mean(poly1 - cards[j].poly)
                if temp < ans[0] or ans[0] == None:
                    ans[0] = temp
                    ans[1] = j  
            cards[ans[j]].poly = ans[0]

# MAIN CODE STARTS HERE

main_loop(Current_state, cards)

