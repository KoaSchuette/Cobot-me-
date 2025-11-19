import cv2
import numpy as np
import math
from card_list import card_list

# ** NOT IN USE **
def polygon_iou(poly1, poly2):
    #
    p1 = np.array(poly1, dtype=np.int32)
    p2 = np.array(poly2, dtype=np.int32)

    # create masks big enough to hold both polygons
    min_x = min(p1[:,0].min(), p2[:,0].min())
    min_y = min(p1[:,1].min(), p2[:,1].min())
    max_x = max(p1[:,0].max(), p2[:,0].max())
    max_y = max(p1[:,1].max(), p2[:,1].max())

    size = (max_y - min_y + 1, max_x - min_x + 1)
    mask1 = np.zeros(size, dtype=np.uint8)
    mask2 = np.zeros(size, dtype=np.uint8)

    # shift polygons so they fit inside mask
    p1_shift = p1 - [min_x, min_y]
    p2_shift = p2 - [min_x, min_y]

    cv2.fillPoly(mask1, [p1_shift], 1)
    cv2.fillPoly(mask2, [p2_shift], 1)

    inter = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    return inter / (union + 1e-6)


def Comparisson_method(poly_value,cards,missing_id,cls_id):
    invalid = 0
    missing_id_list = list(missing_id)
    result = []
    for id in missing_id_list:
        for card in cards:
            if card.YoloID == id:
                if polygon_iou(poly_value,card.poly) == 0:
                    invalid += 1   
                    continue                             
            result.append(polygon_iou(poly_value,card.poly))
    if invalid != len(missing_id_list):
        index_new = result.index(max(result))
        
        for card in cards:
            if card.YoloID == missing_id_list[index_new]:
                card.poly_value = poly_value
                card.value = cls_id
                card.flipped = True
                missing_id_list.remove(missing_id_list[index_new])
                return cards
        else:
            return Center_Point_Comparison(cards, poly_value,poly_value, missing_id_list)

def Center_Point_Comparison(cards, poly_value, missing_id_list):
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
def RecordPos(detections, cards):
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
            pass
        cv2.polylines(annotated_frame, [card.display_poly], isClosed=True, color=(255,0,0), thickness =2)
        x_min, y_min = card.display_poly[:,0].min(), card.display_poly[:,1].min()
        text = f"ID:{card.ID} {card.value}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(annotated_frame, (x_min, y_min - th - 6), (x_min + tw + 6, y_min), (255,0,0), -1)
        cv2.putText(annotated_frame, text, (x_min + 3, y_min - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)
        cv2.imshow("Visual Display",annotated_frame)
        cv2.waitKey(1)
        
def UpdatePos(detections, cards): #Use YOLO.ID to update position
    # TODO NEED TO UPDATE THIS SO ONE ITS ON THE HELPER FILE AND IT UPDATES VALUE POS WHEN THE ARE FLIPPED
    # may need to add two value poly to the class so that they can both be update we will only use the first one for calculations to reduce complexity
    # need to fix this   
    for i in range(len(detections.conf)):
        cls_id = int(detections[i].cls.item())
        Yolo_id = int(detections[i].id.item())
        poly = detections.xyxyxyxy[i].cpu().numpy().reshape(4, 2)
        for card in cards:
            if card.flipped:
                if Yolo_id == card.valueID[0] and card.valueID[1] == None:#link the other value detection to the card this is done after flip detect just is case it is not visable
                    matching_ids = {int(detection.id.item()) for detection in detections if int(detection.cls.item()) == card.value }
                    card.value[1], = (matching_ids-{card.valueID[0]})
                if Yolo_id == card.valueID[0]:
                    card.polyvalue = poly
                elif Yolo_id == card.valueID[1]:
                    card.polyvalue2 = poly
            if card.YoloID == Yolo_id:
                card.poly = (detections.xyxyxyxy[i].cpu().numpy().reshape(4, 2))
                card.display_poly = (detections.xyxyxyxy[i].cpu().numpy().astype(int).reshape(4, 2))
    return cards