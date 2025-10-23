import cv2
from ultralytics import YOLO
import time
import torch
import numpy as np
import States 
NUMBER_OF_CARDS = 4
Current_state = 0
model = YOLO("640Best.pt")
model.to('cuda')
cards = []
flip_count = 0
flip1value = None
flip2value = None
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
        if Current_state == 0:
            Initilize(r.obb,Current_state, cards)
        elif Current_state == 1:
            Flipcheck(r.obb,Current_state)

def Initilize(detections, Current_state, cards):
    Card_count = 0
    if Card_count != NUMBER_OF_CARDS:
        print("searching frame")
        for i in range(len(detections.conf)):
            if int(detections[i].cls.item()) == 40:
                Card_count += 1
    if Card_count == NUMBER_OF_CARDS:
        cards = States.RecordPos(detections)
        print("initialization Complete all card detected ")
        Current_state = 1
        return
    return
def Flipcheck(detections,Current_state, model = YOLO("640Best.pt")):
    #TODO need to have dummy check so no funny buisness can happend
    global flip_count
    global flip1value
    global flip2value
    if flip_count == 2:
        print("2 cards flipped")
        Current_state = 2
        return
    for i in range(len(detections.conf)):
        if int(detections[i].cls.item()) != 40 and int(detections[i].cls.item()) != flip1value or flip2value :
            if flip1value == None:
                flip1value = int(detections[i].cls.item())
            else:
                flip2value = int(detections[i].cls.item())
            flip_count += 1
            cls_id = int(detections.cls[i].item())
            cls_name = model.names.get(cls_id, str(cls_id))
            print(f"you flipped at {cls_name}")
    return


def Tracker(detections):
    global cards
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
main_loop(Current_state, cards)


# frame = States.capture_image()
# frame =cv2.imread("WIN_20251023_15_16_28_Pro.jpg")
# obb , annotated = States.annoateframe(frame)

# cv2.imshow("Annotated Frame", annotated)
# cv2.waitKey(0)
# cv2.destroyAllWindows()
# cards = Initilize(NUMBER_OF_CARDS)
# for i in range(len(cards)):
#     print(cards[i].ID)
#     print(cards[i].poly)