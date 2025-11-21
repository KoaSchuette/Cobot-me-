import numpy as np

class card_list:
    model = None

    
    def __init__(self):
        # interal ID
        self.ID = None
        
        # Yolo ID set by the built in tracker
        self.YoloID = None
        
        # for game logic(chloe)
        self.matched = None
        self.flipped = False
        self.linked = False

        # all the bounding box 
        self.poly = None
        self.display_poly = None
        self.poly_value = None
        self.poly_value2 = None
        self.predict_poly = None
        
        # cards value
        self.value = None
        self.value_name = None
        # value detection YoloID
        self.valueID = [None, None]
        
        #edit counter
        self.miss_count = 0

    def __repr__(self):
        
        # this need to be fixed/ improved i hate it still idk why
        poly_str = ""
        poly_value_str = ""
        display_poly_str = ""
        if isinstance(self.poly, np.ndarray):
            poly_str = "\n        " + "\n        ".join([f"({x}, {y})" for x, y in self.poly])
        else:
            poly_str = str(self.poly)
        if isinstance(self.poly_value, np.ndarray):
            poly_value_str = "\n        " + "\n        ".join([f"({x}, {y})" for x, y in self.poly_value])
        else:
            poly_value_str = str(self.poly_value)
        if isinstance(self.display_poly, np.ndarray):
            display_poly_str = "\n        " + "\n        ".join([f"({x}, {y})" for x, y in self.display_poly])
        else:
            display_poly_str = str(self.display_poly)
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
            f"    display_poly={display_poly_str}\n"
            f")"
        )

    @property
    def value(self):
        return self._value
    @value.setter
    def value(self, cls_id):
        self.value = cls_id
        if card_list.model is not None:
            self.value_name = card_list.model.names.get(cls_id, str(cls_id))
        else:
            self.value_name = str(cls_id)