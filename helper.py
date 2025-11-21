import cv2
import numpy as np
import math
from card_list import card_list

def Center_Point_Comparison(cards, poly_value, missing_id_list):
    """
    Takes an unknown poly and links to the missing_id/ the ID the disapeared when a flip happened
    
    """
    result = []
    for id in missing_id_list:
        for card in cards:
            if card.YoloID == id:
                value_center_x = poly_value[:, 0].mean()
                value_center_y = poly_value[:, 1].mean()
                card_center_x = card.poly[:,0].mean()
                card_center_y = card.poly[:,1].mean()
                x = value_center_x - card_center_x
                y = value_center_y - card_center_y
                dist = math.hypot(x,y)
                result.append(dist)
                break                          
    index_new = result.index(min(result))
    return index_new
def RecordPos(detections, cards, model):
    card_list.model = model
    count = 0
    for i in range(len(detections.conf)):
        if int(detections[i].cls.item()) == 40:
            new_card = card_list()
            new_card.poly = detections.xyxyxyxy[i].cpu().numpy().reshape(4, 2)
            new_card.display_poly = detections.xyxyxyxy[i].cpu().numpy().astype(int).reshape(4, 2)
            new_card.ID = count
            new_card.YoloID = int(detections.id[i].item()) if detections.id is not None else 0
            count += 1
            cards.append(new_card)
    print(cards)
    return cards

def Display(cards, annotated_frame):
    for card in cards:
        if card.flipped:
            # need to add the poly_values bounding box
            poly_val = card.poly_value.astype(int)
            cv2.polylines(annotated_frame, [poly_val], isClosed=True,color=(0,255,0), thickness=2)
            x_min, y_min = poly_val[:,0].min(), poly_val[:,1].min()
            text = f"ID:{card.ID}{card.value}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated_frame, (x_min, y_min - th - 6), (x_min + tw + 6, y_min), (255,0,0), -1)
            cv2.putText(annotated_frame, text, (x_min + 3, y_min - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)
        cv2.polylines(annotated_frame, [card.display_poly], isClosed=True, color=(255,0,0), thickness =2)
        x_min, y_min = card.display_poly[:,0].min(), card.display_poly[:,1].min()
        text = f"ID:{card.ID} {card.value}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(annotated_frame, (x_min, y_min - th - 6), (x_min + tw + 6, y_min), (255,0,0), -1)
        cv2.putText(annotated_frame, text, (x_min + 3, y_min - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)
        cv2.imshow("Visual Display",annotated_frame)
        cv2.waitKey(1)
        
def UpdatePos(detections, cards): #Use YOLO.ID to update position   
    for i in range(len(detections.conf)):
        cls_id = int(detections[i].cls.item())
        Yolo_id = int(detections[i].id.item())
        poly = detections.xyxyxyxy[i].cpu().numpy().reshape(4, 2)
        for card in cards:
            if card.miss_count > 3:
                detection_ids = {int(d.id.item()) for d in detections}    
                known_ids = {(
                        card.valueID[0] if card.flipped else card.YoloID,
                        card.valueID[1] if card.flipped else None)
                        for card in cards}
                new_id = known_ids-detection_ids
                new_id = list(new_id)
                # need to make a new function to link the new yolo ID to the 
            if cls_id != 40:
                if card.valueID[0] == Yolo_id  and card.valueID[1] == None:#link the other value detection to the card this is done after flip detect just is case it is not visable
                    matching_ids = {int(detection.id.item()) for detection in detections if int(detection.cls.item()) == card.value }
                    matching_detection = (matching_ids-{card.valueID[0]})
                    if len(matching_detection) == 1:
                        card.valueID[1], = matching_detection
                if card.valueID[0] == Yolo_id:
                    card.poly_value = poly
                    card.miss_count = 0
                    break
                elif card.valueID[1] == Yolo_id:
                    card.poly_value2 = poly
                    card.miss_count = 0
                    break
            elif card.YoloID == Yolo_id:
                card.poly = poly
                card.display_poly = poly.astype(int)
                card.miss_count = 0
                break
            card.miss_count += 1
            
    return cards
def Update_YoloID(detections, cards):
    

                
            


# PLEASE IMPLETMENT THIS ONCE UPDATE POS IS DONE
def Set_Data_Flipcheck(cards, missing_id, flipdata, poly_value, Yolo_id, model, cls_id):
    for card in cards:
        if card.YoloID == missing_id:
            if flipdata.card1 == None:
                flipdata.card1 = card.ID
            else:
                flipdata.card2 == card.ID
            card.poly_value = poly_value
            card.value[0] = Yolo_id
            card.flipped = True
            card.value = cls_id
            print(f"you flipped at {card.value_name} which was card {card.ID}")
            return cards
            
            # i would like to store the cls name as well as the value in the data class so adding a automatic way to add to do this 
            # coming back to this later to clean up flipdata code
            
            