import cv2
from ultralytics import YOLO
import torch
import numpy as np
import States
import helper



def main_loop():
    # ---------------------------------------------------------- SetUp -------------------------------------------------------------------------
    Current_state = 0
    model = YOLO("640Best.pt")
    model.to('cuda')
    cards = []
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
            cards = helper.UpdatePos(r.obb, cards)
            helper.Display(cards, annotated_frame)   
        if Current_state == 0:
            Current_state, cards  = States.Initilize(r.obb,Current_state, cards, model)
        elif Current_state == 1:
            Current_state, cards, flipdata = States.Flipcheck(r.obb,Current_state,model,cards, flipdata)
        elif Current_state ==2:
            Current_state, cards, flipdata = States.Flipback(r.obb, cards, Current_state, flipdata)

# MAIN CODE STARTS HERE

main_loop()

