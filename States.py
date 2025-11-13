from ultralytics import YOLO
import numpy as np
import helper
from card_list import card_list
NUMBER_OF_CARDS = 4
Master_List = None

class flip:
    def __init__(self):
        self.flip1value = None
        self.flip2value = None
        self.flip_count = 0


def Initilize(detections, Current_state, cards):
    Card_count = 0
    print("searching frame")
    if Card_count != NUMBER_OF_CARDS:  
        for i in range(len(detections.conf)):
            if int(detections[i].cls.item()) == 40:
                Card_count += 1
    if Card_count == NUMBER_OF_CARDS:
        cards = helper.RecordPos(detections, cards)
        print("initialization Complete all card detected ")
        Current_state = 1
    return Current_state, cards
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
                missing_id_list = list(missing_id)
                poly_value = detections.xyxyxyxy[i].cpu().numpy().reshape(4,2)
                cards = helper.Center_Point_Comparison(cards, poly_value, missing_id_list, cls_id)
            else: #if only one card is flipped at a time we can just update instantly
                missing_id_int, = missing_id
                for card in cards:
                    if card.YoloID == missing_id_int:
                        card.flipped = True
                        card.value = cls_id
                        card.poly_value = detections.xyxyxyxy[i].cpu().numpy().reshape(4, 2)
                    cls_name = model.names.get(cls_id, str(cls_id))
                    print(f"you flipped at {cls_name} which was card {card.ID}")
             # just for print statment none essential
# TODO need to change how card value is linked to card to poly box overlap to handel two flipps at the same time DONE
# TODO if there is no overlap we switch to the closest center of mass DONE
# TODO then cycle through the set some how link missing id to the card 
# TESTING IS NOW REQUIRED
            
    return Current_state, cards, flipdata

# def flipback(detections, cards, Current_state, flipdata):
#     for i in range(len(detections.conf)):
#         if flipdata.flip1value
    