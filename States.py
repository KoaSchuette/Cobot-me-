from ultralytics import YOLO
import numpy as np
import helper
from card_list import card_list
NUMBER_OF_CARDS = 4
Master_List = None

class flip:
    def __init__(self):
        self.flip1value = None
        self.card1 = None
        self.flip2value = None
        self.card2 = None
        self.flip_count = 0


def Initilize(detections, Current_state, cards, model):
    Card_count = 0
    print("searching frame")
    if Card_count != NUMBER_OF_CARDS:  
        for i in range(len(detections.conf)):
            if int(detections[i].cls.item()) == 40:
                Card_count += 1
    if Card_count == NUMBER_OF_CARDS:
        cards = helper.RecordPos(detections, cards, model)
        print("initialization Complete all card detected ")
        Current_state = 1
    return Current_state, cards

def Flipcheck(detections,Current_state, model, cards, flipdata):
    #TODO need to have dummy check so no funny buisness can happend
    total_detection_id = set()
    if flipdata.flip_count == 2:
        print("2 cards flipped")
        flipdata.flip_count = 0
        Current_state = 2
        return Current_state, cards, flipdata
    # make a set of all the ids of card back on the image
    #TODO this can be simplified
    for i in range(len(detections.conf)):
        if int(detections[i].cls.item()) == 40:
            total_detection_id.add(int(detections.id[i].item()))
    # look through the frame for none card body classes if it finds one find what card back it links to
    for i in range(len(detections.conf)):
        cls_id = int(detections[i].cls.item())
        if cls_id not in (40, flipdata.flip1value, flipdata.flip2value):
            Yolo_id = int(detections[i].id.item())
            if flipdata.flip1value == None:
                flipdata.flip1value = cls_id
            else:
                flipdata.flip2value = cls_id
            total_cards_id = [card.YoloID for card in cards if not card.flipped]
            missing_id = [y for y in total_cards_id if y not in total_detection_id]
            poly_value = detections.xyxyxyxy[i].cpu().numpy().reshape(4,2)
            if len(missing_id)> 1:
                flipdata.flip_count += 1
                missing_id_list = list(missing_id)
                print("detected two cards were flipped simultaneously")
                index_new = helper.Center_Point_Comparison(cards, poly_value, missing_id_list)
                for card in cards:
                    if card.YoloID == missing_id_list[index_new]:
                        if flipdata.card1 == None:
                            flipdata.card1 = card.ID
                        else:
                            flipdata.card2 = card.ID
                        card.poly_value = poly_value
                        card.valueID[0]=Yolo_id
                        card.value = cls_id
                        card.flipped = True
                        cls_name = model.names.get(cls_id, str(cls_id))
                        print(f"you flipped at {cls_name} which was card {card.ID}")
                missing_id_list.remove(missing_id_list[index_new])
            else: #if only one card is flipped at a time we can just update instantly
                flipdata.flip_count += 1
                missing_id_int, = missing_id
                for card in cards:
                    if card.YoloID == missing_id_int:
                        if flipdata.card1 == None:
                            flipdata.card1 = card.ID
                        else:
                            flipdata.card2 = card.ID
                        card.flipped = True
                        card.value = cls_id
                        card.poly_value = poly_value
                        card.valueID[0] = Yolo_id
                        cls_name = model.names.get(cls_id, str(cls_id))
                        print(f"you flipped at {cls_name} which was card {card.ID}")            
    return Current_state, cards, flipdata



def Flipback(detections, cards, Current_state, flipdata):
    # bug fixes need to be made to the center point linking and the code need to be cleaned up for the flip functions all that need to be fixed before moving on the update pos
    if flipdata.flip_count == 2:
        flipdata.__init__() #clear flipdata by recalling making everything none again
        Current_state = 1
        return Current_state, cards, flipdata
    # TODO change this to set and set subtraction only the existing_ids is a set 
    detection_ids = {int(d.id.item()) for d in detections if int(d.cls.item()) == 40}    
    existing_ids = {card.YoloID for card in cards if not card.flipped}
    new_ids = detection_ids - existing_ids
    new_ids_list = list(new_ids)
    if len(new_ids) > 0:
        classes = {int(c) for c in detections.cls}
        content1 = flipdata.flip1value not in classes
        content2 = flipdata.flip2value not in classes
        if content1 ^ content2:
            if content1:
                cards[flipdata.card1].YoloID, = new_ids
                cards[flipdata.card1].flipped = False
                print(f"card {cards[flipdata.card1].ID} has been flipped back")
                flipdata.flip_count += 1
                flipdata.flip1value = 40
            if content2:
                cards[flipdata.card2].YoloID, = new_ids
                cards[flipdata.card2].flipped = False 
                flipdata.flip_count += 1
                flipdata.flip2value = 40
                print(f"card {cards[flipdata.card2].ID} has been flipped back")
        elif (content1 and content2) and (flipdata.flip_count == 0):
            # change this to sets more efficient
            total_cards_id = [card.YoloID for card in cards]
            missing_ids = [id for id in total_cards_id if id not in existing_ids]
            if len(new_ids) < 2:
                return Current_state, cards, flipdata #can i swap this to continue and it wont change anything 
            print("detected two cards were flipped simultaneously")  
            for i in range(len(detections.conf)):
                if int(detections[i].id.item()) in new_ids_list:
                    poly_value = detections.xyxyxyxy[i].cpu().numpy().reshape(4,2)
                    new_YoloID = int(detections[i].id.item())
                    index_new = helper.Center_Point_Comparison(cards, poly_value, missing_ids,)
                    for card in cards:
                        if card.YoloID == missing_ids[index_new]:
                            print(f"card {card.ID} was flipped back old YoloID was {card.YoloID} now its {new_YoloID}")
                            card.YoloID = new_YoloID
                            card.poly_value = poly_value
                            card.flipped = False
                            missing_ids.remove(missing_ids[index_new])
                            new_ids_list.remove(new_YoloID)
                            break
                    continue
            flipdata.flip_count = 2
    return Current_state, cards, flipdata                
        
            