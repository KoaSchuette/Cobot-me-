State Machine
    - gpu warm up 
    - take photo
    - Run phot through model
    - * ADD funny busy checker that run and validates the master list after each frame to make sure our data matches note will only run after Initialize
    State 0
        Initialize
            - Record all initial POS and YOLO IDs
            - fill in Cards list
    State 1 
        FlipCheck -> Moves to next state once two cards have been flipped
            - Link the value found to the flipped cards
            - Note* be able to handle flipping card simultaneously by calculating overlap and if no overlap use distance of center of Bounding box
        Update POS
            - Use YOLO.ID to update card POS and write to Cards list

    State 2 
        Flipback -> Moves to next state once all cards have been flipped onto their backs
            - ensure only card backs are detected
            - when card is flipped back ensure new YOLO.ID is updated to the card in cards list
        Update POS
    State 3 (ROBOT TURN) -> Chloe code


    array([[      558.7,      250.95],
       [     596.72,      250.85],
       [     596.61,       211.3],
       [      558.6,       211.4]], dtype=float32)

    array([[     710.63,      421.82],
       [     830.35,      325.13],
       [     667.71,      123.75],
       [     547.98,      220.44]], dtype=float32)