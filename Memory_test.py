import cv2
from ultralytics import YOLO
import time
import torch
import numpy as np
import States 
NUMBER_OF_CARDS = 4
model = YOLO("640Best.pt")
model.to('cuda')


def Initilize(NUMBER_OF_CARDS):
    Complete = True
    while Card_count != NUMBER_OF_CARDS:
        frame = States.capture_image()
        detections = States.annoateframe(frame)
        for i in range(len(detections.conf)):
            if int(detections.cls.item()) == 40:
                Card_count =+1
            if Card_count == NUMBER_OF_CARDS:
                cards = States.RecordPos(detections,cards)
    print("initialization Complete all card detected ")