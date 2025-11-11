import cv2
import numpy as np




def polygon_iou(poly1, poly2):
    # cv2 expects int32 for contours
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