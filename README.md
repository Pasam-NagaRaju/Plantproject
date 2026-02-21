# PlantCare AI – Advanced Plant Disease Detection Using Transfer Learning

Web application for classifying plant diseases from leaf images using MobileNetV2 (transfer learning) and the New Plant Diseases Dataset.

## Concepts Covered

- **Neural Networks & CNNs** – Convolutional layers for image classification  
- **Transfer Learning** – Reusing pre-trained ImageNet knowledge  
- **MobileNetV2** – Efficient architecture (depthwise separable convolutions)  
- **Overfitting & Regularization** – Dropout layers  
- **Optimizers** – Adam (lr=1e-4)  
- **Flask** – Web backend and API  

## Features

- **38 disease classes** (Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato)
- **~95% validation accuracy** on New Plant Diseases Dataset
- **Instant detection** with MobileNetV2
- **Remedies & prevention** per disease
- **14 plant species** supported

## Setup

1. **Python 3.10 or 3.11 (64-bit)** recommended for TensorFlow.

2. **Create a virtual environment:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate   # Windows
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Model:**
   - Download the [New Plant Diseases Dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)
   - Train using `plant Disease Detection.ipynb`
   - Or place a pre-trained `mobilenetv2_best.keras` in the project root

## Run

```bash
python app.py
```

Open http://localhost:5000

## Project Flow

1. **User interface** – Access app and open upload page  
2. **Image selection** – Choose or capture leaf image  
3. **Image processing** – Preprocess and resize to 224×224  
4. **Model prediction** – MobileNetV2 inference  
5. **Result display** – Disease class and recommendations  

## Project Structure

```
Plant project/
├── app.py                    # Flask backend
├── config.py                 # 38 classes & remedies
├── requirements.txt
├── mobilenetv2_best.keras     # Trained model
├── plant Disease Detection.ipynb
├── static/
│   ├── images/
│   └── style.css
├── templates/
│   ├── base.html, home.html, upload.html, result.html, about.html
└── uploads/
```

## Dataset

- **New Plant Diseases Dataset** (Kaggle)
- 87,000+ RGB images
- 38 classes (healthy + diseased)
- 256×256 → resized to 224×224 for MobileNetV2
