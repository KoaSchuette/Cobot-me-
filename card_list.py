import numpy as np

class card_list:
    def __init__(self):
        self.ID = None
        self.YoloID = None
        self.matched = None
        self.poly = None
        self.predict_poly = None
        self.value = None
        self.poly_value = None
        self.poly_value2 = None
        self.valueID = [None, None]
        self.flipped = False
        self.linked = False
        self.display_poly = None
    def __repr__(self):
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