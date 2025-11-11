import cv2
from ultralytics import YOLO
import time
import torch
import numpy as np
import helper
import math
NUMBER_OF_CARDS = 3
Master_List = None

class flip:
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
def UpdatePos(detections, cards): #Use YOLO.ID to update position
    for i in range(len(detections.conf)):
        cls_id = int(detections[i].cls.item())
        if  cls_id !=  40:
            continue
        yolo_id = (int(detections.id[i].item()))
        for card in cards:
            if card.YoloID == yolo_id:
                card.poly = (detections.xyxyxyxy[i].cpu().numpy().reshape(4, 2))
    return cards

def Assignment(detections,cards):
    value_list = None #first is the value second is poly
    for i in range(len(cards)):
        cards.Linked =False 
    #updating card_back positions
    for i in range(len(detections.conf)):
        if int(detections[i].cls.item()) == 40:
            poly1 = detections[i].xyxyxyxy[i].cpu().numpy().reshape(4, 2)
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
            value_list.append(detections.xyxyxyxy[i].cpu().numpy().reshape(4, 2))
    for i in range(len((value_list/2))):
        pass


def Flipcheck(detections,Current_state, model, cards, flipdata):
    #TODO need to have dummy check so no funny buisness can happend
    #TODO Get rid of global variables
    total_detection_id = set()
    if flipdata.flip_count == 2:
        print("2 cards flipped")
        Current_state = 2
        return Current_state, cards, flipdata
    # make a set of all the ids of card back on the image
    for i in range(len(detections.conf)):
        if int(detections[i].cls.item()) == 40:
            total_detection_id.add(int(detections.id[i].item()))
    # look through the frame for none card body classes if it finds one find what card back it links to
    for i in range(len(detections.conf)):
        cls_id = int(detections[i].cls.item())
        if cls_id not in (40, flipdata.flip1value, flipdata.flip2value):
            if flipdata.flip1value == None:
                flipdata.flip1value = int(detections[i].cls.item())
            else:
                flipdata.flip2value = int(detections[i].cls.item())
            flipdata.flip_count += 1
            total_cards_id = [card.YoloID for card in cards if not card.flipped]
            missing_id = [y for y in total_cards_id if y not in total_detection_id]
            if len(missing_id)> 1:
                poly_value = detections.xyxyxyxy[i].cpu().numpy().reshape(4,2)
                cards = helper.Comparisson_method(poly_value, cards, missing_id, cls_id)
            
            cls_name = model.names.get(cls_id, str(cls_id)) # just for print statment none essential
# TODO need to change how card value is linked to card to poly box overlap to handel two flipps at the same time DONE
# TODO if there is no overlap we switch to the closest center of mass DONE
# TODO then cycle through the set some how link missing id to the card 
# TESTING IS NOW REQUIRED

            for card in cards:
                if card.YoloID == missing_id:
                    card.flipped = True
                    card.value = cls_id
                    card.poly_value = detections.xyxyxyxy[i].cpu().numpy().reshape(4, 2)
            print(f"you flipped at {cls_name} which was card {card.ID}")
    return Current_state, cards, flipdata

# def flipback(detections, cards, Current_state, flipdata):
#     for i in range(len(detections.conf)):
#         if flipdata.flip1value
    