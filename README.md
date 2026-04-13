# Intelligent waste segregation system

This project demonstrates waste detection using a YOLOv8 (You Only Look Once) object detection model. It identifies recyclable, non-recyclable, and hazardous waste items from uploaded images.

Our datasets used to train:
https://universe.roboflow.com/ai-project-i3wje/waste-detection-vqkjo/dataset/9

## Setup

**Install Dependencies:**

```bash
pip install uv
#create a virtual environment
uv venv --python 3.11
#activate the virtual environment
.venv\Scripts\activate
#dependencies installation
uv pip install -r requirements.txt
```

**Run the Application**

```bash
uv run streamlit run app.py
```

Open your web browser and navigate to the provided URL (usually http://localhost:8501). You will see the Waste Detection app.

## Project Structure

- `app.py`: Main application file containing Streamlit UI and orchestration logic.
- `helper.py`: Helper functions for waste detection and image processing using the YOLO model.
- `settings.py`: Configuration settings, including model paths, waste type classifications, and other configurations.
- `train.py`: Model training script for fine-tuning the YOLOv8 model on waste detection dataset.

## Waste Classification System

The system classifies detected waste items into three categories:

- **RECYCLABLE** (5 types): `cardboard_box`, `can`, `plastic_bottle_cap`, `plastic_bottle`, `reuseable_paper`
- **NON_RECYCLABLE** (11 types): `plastic_bag`, `scrap_paper`, `stick`, `plastic_cup`, `snack_bag`, `plastic_box`, `straw`, `plastic_cup_lid`, `scrap_plastic`, `cardboard_bowl`, `plastic_cultery`
- **HAZARDOUS** (6 types): `battery`, `chemical_spray_can`, `chemical_plastic_bottle`, `chemical_plastic_gallon`, `light_bulb`, `paint_bucket`

## Screenshots

![screenshot2](screenshot2.png)

## Architecture & Implementation Details

### System Architecture

The application follows a modular architecture with clear separation of concerns:

```
Streamlit UI (app.py)
    ↓
Helper Functions (helper.py)
    ↓
YOLOv8 Model (weights/best.pt)
    ↓
Configuration (settings.py)
```

### Component Documentation

#### 1. **settings.py** - Configuration Management

Centralized configuration file that manages:

- **Model Path**: Points to the pre-trained YOLOv8 model (`weights/best.pt`)
- **Waste Classifications**: Defines three categories of waste with their respective items

Key variables:

```python
MODEL_DIR = ROOT / 'weights'
DETECTION_MODEL = MODEL_DIR / 'best.pt'
RECYCLABLE = ['cardboard_box', 'can', 'plastic_bottle_cap', ...]
NON_RECYCLABLE = ['plastic_bag', 'scrap_paper', ...]
HAZARDOUS = ['battery', 'chemical_spray_can', ...]
```

#### 2. **helper.py** - Core Detection Logic

This module contains the core detection and classification pipeline:

**load_model(model_path)**

- Loads the pre-trained YOLOv8 model from the specified path
- Returns a YOLO model instance ready for inference
- Called once during app initialization to avoid reloading the model

**classify_waste_type(detected_items)**

- Takes a set of detected item names from the YOLO model output
- Performs set intersection operations to classify items into three categories:
  - Recyclable items: intersection of detected items and RECYCLABLE list
  - Non-recyclable items: intersection of detected items and NON_RECYCLABLE list
  - Hazardous items: intersection of detected items and HAZARDOUS list
- Returns three sets containing classified items

**remove_dash_from_class_name(class_name)**

- Utility function that converts underscored class names to readable format
- Example: `plastic_bottle` → `plastic bottle`
- Used for user-friendly display in the sidebar

**\_display_detected_frames(model, st_frame, image)**

- Core inference and visualization function:
  1. **Image Preprocessing**: Resizes input image to 640×360px (maintaining 16:9 aspect ratio)
  2. **YOLO Inference**: Runs model prediction with 0.6 confidence threshold
     - Only detections with confidence ≥ 0.6 are included
  3. **Item Extraction**: Extracts detected class names from YOLO results
  4. **Classification**: Calls `classify_waste_type()` to categorize detected items
  5. **Visualization**:
     - Displays annotated image with bounding boxes and class labels
     - Updates sidebar with categorized results using custom HTML styling
     - Each category (recyclable, non-recyclable, hazardous) is color-coded

**play_image_upload(model)**

- Main user interaction function:
  1. Provides file uploader widget for JPG/JPEG/PNG images
  2. Converts uploaded file to OpenCV format (BGR color space)
  3. Validates image successfully loaded
  4. Calls `_display_detected_frames()` to perform detection and display results

#### 3. **app.py** - User Interface & Orchestration

Streamlit-based web interface that:

**Page Configuration**

- Sets page title to "Waste Detection"
- Configures the layout and theme

**Custom Styling**

- Defines CSS classes for visual categorization:
  - `.stRecyclable`: Yellow/gold background (RGBA: 233,192,78)
  - `.stNonRecyclable`: Blue background (RGBA: 94,128,173)
  - `.stHazardous`: Red background (RGBA: 194,84,85)
- Ensures consistent, intuitive visual feedback

**Model Initialization**

- Loads the YOLO model with error handling
- Displays user-friendly error messages if model loading fails
- Prevents application crashes due to missing model files

**User Interaction Flow**

1. User sees title and instructions
2. User uploads an image via file uploader
3. Image is processed by helper functions
4. Results displayed with annotations and categorization
5. Sidebar shows colored categories with detected items

#### 4. **train.py** - Model Training Pipeline

Script for training and exporting the YOLOv8 model:

**Training Process**

```python
model = YOLO('yolov8n.yaml')  # Initialize nano YOLOv8 from architecture
model = YOLO('yolov8n.pt')     # Load pre-trained weights
results = model.train(data=path, epochs=50)  # Train for 50 epochs
results = model.val()           # Validate on test set
success = model.export(format='onnx')  # Export to ONNX format
```

**Key Steps**

- Uses YOLOv8 Nano (smallest/fastest variant) for resource efficiency
- Trains on waste detection dataset from Roboflow (50 epochs)
- Validates model performance on separate validation set
- Exports model to ONNX format for potential deployment on edge devices

### Data Flow

```
User uploads image
    ↓
Image converted to OpenCV format
    ↓
Image resized to 640×360
    ↓
YOLOv8 inference (confidence ≥ 0.6)
    ↓
Detected items extracted
    ↓
Set intersection with waste categories
    ↓
Results displayed with color-coded categories
```

### Key Technologies & Libraries

- **Ultralytics YOLOv8**: Real-time object detection model
- **Streamlit**: Web framework for interactive ML applications
- **OpenCV (cv2)**: Image processing and manipulation
- **NumPy**: Array operations for image data
- **Roboflow**: Dataset hosting and version control

## Contributors

| Name         | Linkedin Profile                                                   | Role      |
| ------------ | ------------------------------------------------------------------ | --------- |
| Anisha Swain | [anisha-swain](https://www.linkedin.com/in/anisha-swain-81594a360) | Developer |

## References

- [Streamlit Documentation](https://docs.streamlit.io/)
- [Ultralytics YOLOv8 Documentation](https://docs.ultralytics.com/)
- [YOLOv8 GitHub Repository](https://github.com/ultralytics/ultralytics)
- [Roboflow Dataset](https://universe.roboflow.com/ai-project-i3wje/waste-detection-vqkjo/dataset/9)
