import cv2
from ultralytics import YOLO
import time
import torch
import numpy as np
NUMBER_OF_CARDS = 4
Master_List = None
model = YOLO("640Best.pt")
model.to('cuda')
# def annoateframe (frame, model = YOLO("640Best.pt")):
#     results = model.predict(source=frame, conf=0.8, device='cuda', verbose=False)
#     r = results[0]
#     annotated = r.plot()
#     # return annotated
#     # return r.obb
#     return r.obb, annotated

def capture_image(save_path=None, cam_index=0):
    cap = cv2.VideoCapture(cam_index, cv2.CAP_MSMF)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise RuntimeError("Failed to capture image from camera.")
    return frame

    

class card_list:
    def __init__(self):
        self.ID = None
        self.matched = None
        self.poly = None
        self.value = None
        self.poly_value = None
        self.linked = False
"Cards list contains amount of inital cards in index 0"

def RecordPos(detections, cards= []):
    """
    Cards is a list that contains the total amount of cards  
    """
    count = 0
    for i in range(len(detections.conf)):
        if int(detections[i].cls.item()) == 40:
            new_card = card_list()
            new_card.poly = detections.xyxyxyxy[i].cpu().numpy().astype(int).reshape(4, 2)
            new_card.ID = count
            count += 1
            cards.append(new_card)
    return cards
def UpdatePos(detections, cards):
    for i in range(len(detections.conf)):
        pass
    pass

def Assignment(detections,cards):
    value_list = None # fist is the value second is poly
    for i in range(len(cards)):
        cards.Linked 
    #updating card_back positions
    for i in range(len(detections.conf)):
        if detections[i].id == 51:
            poly1 = detections[i].xyxyxyxy[i].cpu().numpy().astype(int).reshape(4, 2)
            ans = (None,None)
            for j in range(len(cards)):
                temp = np.mean(poly1 - cards[j+1].poly)
                if temp < ans[0] or ans[0] == None:
                    ans[0] = temp
                    ans[1] = j  
            cards[ans[j+1]].poly = ans[0]
            cards[ans[j+1]].linked = True
        else:
            value_list.append(detections.cls[i].item())
            value_list.append(detections[i].xyxyxyxy[i].cpu().numpy().astype(int).reshape(4, 2))
    for i in range(len((value_list/2))):
        pass



                