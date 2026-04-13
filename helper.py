from ultralytics import YOLO
import time
import streamlit as st
import cv2
import settings
import numpy as np


def load_model(model_path):
    model = YOLO(model_path)
    return model


def classify_waste_type(detected_items):
    recyclable_items = set(detected_items) & set(settings.RECYCLABLE)
    non_recyclable_items = set(detected_items) & set(settings.NON_RECYCLABLE)
    hazardous_items = set(detected_items) & set(settings.HAZARDOUS)

    return recyclable_items, non_recyclable_items, hazardous_items


def remove_dash_from_class_name(class_name):
    return class_name.replace("_", " ")


def _display_detected_frames(model, st_frame, image):
    image = cv2.resize(image, (640, int(640 * (9 / 16))))
    # Create fresh sidebar containers each run
    rec_box = st.sidebar.empty()
    nonrec_box = st.sidebar.empty()
    haz_box = st.sidebar.empty()
    # Run YOLO
    res = model.predict(image, conf=0.6)
    names = model.names
    detected_items = set()

    for result in res:
        for c in result.boxes.cls:
            detected_items.add(names[int(c)])
    # Show result image
    res_plotted = res[0].plot()
    st_frame.image(res_plotted, channels="BGR")
    recyclable_items, non_recyclable_items, hazardous_items = classify_waste_type(detected_items)

    if recyclable_items:
        detected_items_str = "\n- ".join(remove_dash_from_class_name(item) for item in recyclable_items)
        rec_box.markdown(
            f"<div class='stRecyclable'>Recyclable items:\n\n- {detected_items_str}</div>",
            unsafe_allow_html=True
        )
    if non_recyclable_items:
        detected_items_str = "\n- ".join(remove_dash_from_class_name(item) for item in non_recyclable_items)
        nonrec_box.markdown(
            f"<div class='stNonRecyclable'>Non-Recyclable items:\n\n- {detected_items_str}</div>",
            unsafe_allow_html=True
        )
    if hazardous_items:
        detected_items_str = "\n- ".join(remove_dash_from_class_name(item) for item in hazardous_items)
        haz_box.markdown(
            f"<div class='stHazardous'>Hazardous items:\n\n- {detected_items_str}</div>",
            unsafe_allow_html=True
        )


def play_image_upload(model):
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Convert uploaded file to OpenCV image (BGR)
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if image is None:
            st.error("Failed to read the uploaded image.")
            return

        st_frame = st.empty()
        _display_detected_frames(model, st_frame, image)