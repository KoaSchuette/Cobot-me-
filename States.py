import cv2
from ultralytics import YOLO
import time
import torch
import numpy as np
NUMBER_OF_CARDS = 3
Master_List = None
model = YOLO("640Best.pt")
model.to('cuda')
class flipdate:
    def __init__(self):
        self.flip1value = None
        self.flip2value = None
        self.flip_count = 0
class card_list:
    def __init__(self):
        self.ID = None
        self.YoloID = None
        self.matched = None
        self.poly = None
        self.value = None
        self.poly_value = None
        self.flipped = False
        self.linked = False
    def __repr__(self):
        poly_str = ""
        poly_value_str = ""
        if isinstance(self.poly, np.ndarray):
            poly_str = "\n        " + "\n        ".join([f"({x}, {y})" for x, y in self.poly])
        else:
            poly_str = str(self.poly)
        if isinstance(self.poly_value, np.ndarray):
            poly_value_str = "\n        " + "\n        ".join([f"({x}, {y})" for x, y in self.poly_value])
        else:
            poly_value_str = str(self.poly_value)
        
        return (
            f"card_list(\n"
            f"    ID={self.ID},\n"
            f"    YoloID={self.YoloID},\n"
            f"    value={self.value},\n"
            f"    poly_value={self.poly_value},\n"
            f"    matched={self.matched},\n"
            f"    flipped={self.flipped},\n"
            f"    linked={self.linked},\n"
            f"    poly={poly_str}\n"
            f"    poly_value={poly_value_str}\n"
            f")"
        )

def Initilize(detections, Current_state, cards):
    Card_count = 0
    print("searching frame")
    if Card_count != NUMBER_OF_CARDS:  
        for i in range(len(detections.conf)):
            if int(detections[i].cls.item()) == 40:
                Card_count += 1
    if Card_count == NUMBER_OF_CARDS:
        cards = RecordPos(detections, cards)
        print("initialization Complete all card detected ")
        Current_state = 1
    return Current_state, cards



def RecordPos(detections, cards):
    count = 0
    for i in range(len(detections.conf)):
        if int(detections[i].cls.item()) == 40:
            new_card = card_list()
            new_card.poly = detections.xyxyxyxy[i].cpu().numpy().astype(int).reshape(4, 2)
            new_card.ID = count
            new_card.YoloID = int(detections.id[i].item()) if detections.id is not None else 0
            count += 1
            cards.append(new_card)
    print(cards)
    return cards
def UpdatePos(detections, cards):
    for i in range(len(detections.conf)):
        pass
    pass

def Assignment(detections,cards):
    value_list = None #first is the value second is poly
    for i in range(len(cards)):
        cards.Linked =False 
    #updating card_back positions
    for i in range(len(detections.conf)):
        if int(detections[i].cls.item()) == 40:
            poly1 = detections[i].xyxyxyxy[i].cpu().numpy().astype(int).reshape(4, 2)
            ans = [None,None]
            for j in range(len(cards)):
                temp = np.mean(poly1 - cards[j].poly)
                if temp < ans[0] or ans[0] is None:
                    ans[0] = temp
                    ans[1] = j  
            cards[ans[j]].poly = ans[0]
            cards[ans[j]].linked = True
        else:
            value_list.append(detections.cls[i].item())
            value_list.append(detections.xyxyxyxy[i].cpu().numpy().astype(int).reshape(4, 2))
    for i in range(len((value_list/2))):
        pass


def Flipcheck(detections,Current_state, model, cards):
    #TODO need to have dummy check so no funny buisness can happend
    #TODO Get rid of global variables
    global flip_count
    global flip1value
    global flip2value
    total_detection_id = 0
    if flip_count == 2:
        print("2 cards flipped")
        Current_state = 2
        return Current_state, cards
    for i in range(len(detections.conf)):
        if int(detections[i].cls.item()) == 40:
            total_detection_id += (int(detections.id[i].item()))
    for i in range(len(detections.conf)):
        if int(detections[i].cls.item()) != 40 and int(detections[i].cls.item()) != flip1value or flip2value :
            total_cards_id = sum(card.YoloID for card in cards if not card.flipped)
            missing_id = total_cards_id - total_detection_id
            
            if flip1value == None:
                flip1value = int(detections[i].cls.item())
            else:
                flip2value = int(detections[i].cls.item())
            flip_count += 1
            cls_id = int(detections.cls[i].item())
            cls_name = model.names.get(cls_id, str(cls_id))
            for card in cards:
                if card.YoloID == missing_id:
                    card.flipped = True
                    card.value = cls_id
                    card.ploy_value = detections.xyxyxyxy[i].cpu().numpy().astype(int).reshape(4, 2)
            print(f"you flipped at {cls_name} which was card {card.ID}")
    return Current_state, cards

def flipback(detections, cards, Current_state, flipdata):
    for i in range(len(detections.conf)):
        if flipdata.flip1value 
    