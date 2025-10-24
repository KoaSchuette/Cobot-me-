def annoateframe (frame, model = YOLO("640Best.pt")):
    results = model.predict(source=frame, conf=0.8, device='cuda', verbose=False)
    r = results[0]
    annotated = r.plot()
    # return annotated
    # return r.obb
    return r.obb, annotated

def capture_image(save_path=None, cam_index=0):
    cap = cv2.VideoCapture(cam_index, cv2.CAP_MSMF)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise RuntimeError("Failed to capture image from camera.")
    return frame