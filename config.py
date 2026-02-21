"""
PlantCare AI - Configuration
New Plant Diseases Dataset: 38 classes (alphabetical order from flow_from_directory)
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'mobilenetv2_best.keras')
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB
IMG_SIZE = 224  # MobileNetV2 input size

# 38 classes - New Plant Diseases Dataset (alphabetical order from flow_from_directory)
DISEASE_CLASSES = [
    'Apple___Apple_scab',
    'Apple___Black_rot',
    'Apple___Cedar_apple_rust',
    'Apple___healthy',
    'Blueberry___healthy',
    'Cherry___Powdery_mildew',
    'Cherry___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight',
    'Corn_(maize)___healthy',
    'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)',
    'Peach___Bacterial_spot',
    'Peach___healthy',
    'Pepper,_bell___Bacterial_spot',
    'Pepper,_bell___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Raspberry___healthy',
    'Soybean___healthy',
    'Squash___Powdery_mildew',
    'Strawberry___Leaf_scorch',
    'Strawberry___healthy',
    'Tomato___Bacterial_spot',
    'Tomato___Early_blight',
    'Tomato___Late_blight',
    'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy',
]

# Remedies - generic fallback for classes not explicitly listed
_DEFAULT_REMEDY = {
    'description': 'Consult an agricultural expert for precise diagnosis and treatment.',
    'remedies': ['Isolate affected plants to prevent spread', 'Consult with an agricultural expert', 'Apply appropriate treatment', 'Monitor other plants for similar symptoms'],
    'pesticides': ['Copper-based fungicides', 'Broad-spectrum fungicide (e.g., Mancozeb)'],
    'prevention': 'Use certified disease-free seeds; practice crop rotation; maintain healthy growing conditions.',
}

def get_remedy(label):
    """Get remedy info for a disease class. Uses specific entry or fallback."""
    r = DISEASE_REMEDIES.get(label, _DEFAULT_REMEDY)
    r = {**r, 'pesticides': r.get('pesticides', []), 'healthy_tips': r.get('healthy_tips', r.get('remedies', []))}
    return r


def parse_plant_disease(label):
    """Parse 'Plant___Disease' format into plant_type and disease_name."""
    if '___' in label:
        parts = label.split('___', 1)
        plant = parts[0].replace('_', ' ').replace(',', ',')
        disease = parts[1].replace('_', ' ')
        is_healthy = 'healthy' in disease.lower()
        return plant.strip(), disease.strip(), is_healthy
    return 'Unknown', label.replace('_', ' '), False


# Detailed remedies, pesticides, and care for all 38 disease classes
DISEASE_REMEDIES = {
    'Apple___Apple_scab': {
        'description': 'Fungal disease causing olive-green spots on leaves and fruits.',
        'remedies': ['Isolate affected plants to prevent spread', 'Remove fallen leaves', 'Prune for air circulation', 'Consult an agricultural expert'],
        'pesticides': ['Sulfur spray', 'Captan', 'Thiophanate-methyl'],
        'prevention': 'Plant resistant varieties; apply fungicide during bud break.'
    },
    'Apple___Black_rot': {
        'description': 'Causes dark cankers on branches and frogeye spots on leaves and fruits.',
        'remedies': ['Prune infected branches', 'Remove mummified fruits', 'Sanitize pruning tools', 'Monitor other plants'],
        'pesticides': ['Captan', 'Mancozeb', 'Copper hydroxide'],
        'prevention': 'Sanitize pruning tools; remove dead wood.'
    },
    'Apple___Cedar_apple_rust': {
        'description': 'Orange spots on leaves; requires juniper as alternate host.',
        'remedies': ['Apply fungicides early season', 'Remove nearby junipers if possible', 'Prune for airflow', 'Monitor for reinfection'],
        'pesticides': ['Myclobutanil', 'Propiconazole', 'Tebuconazole'],
        'prevention': 'Plant resistant varieties; maintain 2-mile distance from junipers.'
    },
    'Apple___healthy': {
        'description': 'Your apple plant appears healthy with no visible disease symptoms.',
        'remedies': ['Continue regular care and monitoring'],
        'pesticides': [],
        'healthy_tips': ['Continue regular watering and care', 'Ensure adequate sunlight and nutrients', 'Monitor for any changes in appearance', 'Maintain good air circulation'],
        'prevention': 'Maintain pruning, fertilization, and pest monitoring.'
    },
    'Blueberry___healthy': {
        'description': 'Your blueberry plant appears healthy.',
        'remedies': ['Continue regular care'],
        'pesticides': [],
        'healthy_tips': ['Continue regular watering and care', 'Ensure adequate sunlight and nutrients', 'Monitor for any changes', 'Maintain soil acidity (pH 4.5-5.5)'],
        'prevention': 'Monitor for pests and diseases.'
    },
    'Cherry___Powdery_mildew': {
        'description': 'White powdery coating on leaves and shoots.',
        'remedies': ['Isolate affected plants', 'Prune infected shoots', 'Improve airflow', 'Consult expert'],
        'pesticides': ['Sulfur', 'Potassium bicarbonate', 'Tebuconazole'],
        'prevention': 'Avoid excess nitrogen; ensure good air circulation.'
    },
    'Cherry___healthy': {
        'description': 'Your cherry plant appears healthy.',
        'remedies': ['Continue regular care'],
        'pesticides': [],
        'healthy_tips': ['Continue regular watering and care', 'Ensure adequate sunlight and nutrients', 'Monitor for any changes', 'Maintain good air circulation'],
        'prevention': 'Monitor for pests and diseases.'
    },
    'Tomato___Bacterial_spot': {
        'description': 'Dark, irregular lesions on leaves and fruits caused by bacteria.',
        'remedies': ['Isolate affected plants', 'Remove infected plants', 'Use disease-free seeds', 'Consult expert'],
        'pesticides': ['Copper hydroxide', 'Streptomycin', 'Copper oxychloride'],
        'prevention': 'Avoid overhead watering; ensure good air circulation.'
    },
    'Tomato___Early_blight': {
        'description': 'Target-like concentric rings on leaves; fungal disease.',
        'remedies': ['Remove infected leaves', 'Mulch soil', 'Avoid overhead watering', 'Monitor other plants'],
        'pesticides': ['Chlorothalonil', 'Mancozeb', 'Azoxystrobin'],
        'prevention': 'Water at base; rotate crops; use resistant varieties.'
    },
    'Tomato___Late_blight': {
        'description': 'Rapid blight with water-soaked lesions; affects leaves, stems, fruits.',
        'remedies': ['Destroy infected plants immediately', 'Apply fungicides', 'Use resistant varieties', 'Consult expert'],
        'pesticides': ['Copper fungicides', 'Chlorothalonil', 'Metalaxyl'],
        'prevention': 'Avoid excess moisture; ensure good drainage.'
    },
    'Tomato___Leaf_Mold': {
        'description': 'Yellow upper surface with fuzzy gray mold underneath.',
        'remedies': ['Improve air circulation', 'Reduce humidity', 'Remove infected leaves', 'Ventilate greenhouse'],
        'pesticides': ['Chlorothalonil', 'Copper hydroxide', 'Mancozeb'],
        'prevention': 'Space plants; use drip irrigation; ventilate greenhouses.'
    },
    'Tomato___Septoria_leaf_spot': {
        'description': 'Small circular spots with dark borders on lower leaves.',
        'remedies': ['Remove infected leaves', 'Avoid overhead watering', 'Clean plant debris', 'Monitor plants'],
        'pesticides': ['Chlorothalonil', 'Mancozeb', 'Copper-based fungicides'],
        'prevention': 'Rotate crops; clean up plant debris.'
    },
    'Tomato___Spider_mites Two-spotted_spider_mite': {
        'description': 'Stippling, yellowing, and webbing from mite feeding.',
        'remedies': ['Increase humidity', 'Spray with water', 'Introduce predatory mites', 'Isolate affected plants'],
        'pesticides': ['Neem oil', 'Insecticidal soap', 'Spiromesifen', 'Abamectin'],
        'prevention': 'Avoid dusty conditions; keep plants well-watered.'
    },
    'Tomato___Target_Spot': {
        'description': 'Concentric ring lesions on leaves and stems.',
        'remedies': ['Remove infected foliage', 'Improve airflow', 'Avoid wet foliage', 'Consult expert'],
        'pesticides': ['Chlorothalonil', 'Mancozeb', 'Azoxystrobin'],
        'prevention': 'Rotate crops; avoid planting in wet areas.'
    },
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': {
        'description': 'Viral disease causing leaf curling and yellowing; transmitted by whiteflies.',
        'remedies': ['Control whiteflies', 'Remove infected plants', 'Use resistant varieties', 'Use row covers'],
        'pesticides': ['Imidacloprid (whitefly control)', 'Spinosad', 'Pyrethrin'],
        'prevention': 'Use virus-free transplants; use row covers; manage whiteflies.'
    },
    'Tomato___Tomato_mosaic_virus': {
        'description': 'Mottled, distorted leaves; viral infection.',
        'remedies': ['Remove infected plants', 'Control aphids', 'Sanitize tools', 'Wash hands before handling'],
        'pesticides': ['Imidacloprid (aphid control)', 'No cure for virus – remove infected plants'],
        'prevention': 'Use virus-free seeds; avoid tobacco near plants; wash hands.'
    },
    'Tomato___healthy': {
        'description': 'Your tomato plant appears healthy.',
        'remedies': ['Continue regular care'],
        'pesticides': [],
        'healthy_tips': ['Continue regular watering and care', 'Ensure adequate sunlight and nutrients', 'Monitor for any changes in appearance', 'Maintain good air circulation'],
        'prevention': 'Maintain watering, fertilization, and pest monitoring.'
    },
    'Potato___Early_blight': {
        'description': 'Concentric rings and leaf yellowing on potato foliage.',
        'remedies': ['Remove infected foliage', 'Ensure adequate nutrition', 'Mulch soil', 'Consult expert'],
        'pesticides': ['Chlorothalonil', 'Mancozeb', 'Pyraclostrobin'],
        'prevention': 'Rotate crops; avoid planting near tomatoes.'
    },
    'Potato___Late_blight': {
        'description': 'Rapid necrosis and tuber rot; historically devastating.',
        'remedies': ['Destroy infected plants immediately', 'Harvest healthy tubers early', 'Isolate area', 'Consult expert'],
        'pesticides': ['Copper fungicides', 'Chlorothalonil', 'Metalaxyl', 'Famoxadone'],
        'prevention': 'Use certified seed potatoes; avoid wet foliage.'
    },
    'Potato___healthy': {
        'description': 'Your potato plant appears healthy.',
        'remedies': ['Continue regular care'],
        'pesticides': [],
        'healthy_tips': ['Continue regular watering and care', 'Ensure adequate sunlight and nutrients', 'Monitor for any changes', 'Maintain good air circulation'],
        'prevention': 'Monitor for pests and diseases.'
    },
    'Pepper,_bell___Bacterial_spot': {
        'description': 'Raised, scabby lesions on peppers.',
        'remedies': ['Remove infected plants', 'Use resistant varieties', 'Avoid wet foliage', 'Consult expert'],
        'pesticides': ['Copper hydroxide', 'Streptomycin', 'Copper oxychloride'],
        'prevention': 'Avoid working with wet plants; use drip irrigation.'
    },
    'Pepper,_bell___healthy': {
        'description': 'Your pepper plant appears healthy.',
        'remedies': ['Continue regular care'],
        'pesticides': [],
        'healthy_tips': ['Continue regular watering and care', 'Ensure adequate sunlight and nutrients', 'Monitor for any changes', 'Maintain good air circulation'],
        'prevention': 'Provide adequate sunlight and drainage.'
    },
    'Corn_(maize)___Common_rust_': {
        'description': 'Reddish-brown pustules on corn leaves.',
        'remedies': ['Isolate affected plants', 'Use resistant hybrids', 'Ensure proper nitrogen', 'Consult expert'],
        'pesticides': ['Propiconazole', 'Tebuconazole', 'Azoxystrobin', 'Trifloxystrobin'],
        'prevention': 'Plant early; use resistant varieties.'
    },
    'Corn_(maize)___Northern_Leaf_Blight': {
        'description': 'Long, elliptical tan lesions on leaves.',
        'remedies': ['Till residues into soil', 'Use resistant varieties', 'Rotate crops', 'Monitor other plants'],
        'pesticides': ['Propiconazole', 'Prothioconazole', 'Trifloxystrobin'],
        'prevention': 'Rotate crops; remove crop debris.'
    },
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': {
        'description': 'Grayish-brown elongated lesions on leaves.',
        'remedies': ['Use resistant hybrids', 'Rotate crops', 'Till residue', 'Consult expert'],
        'pesticides': ['Propiconazole', 'Tebuconazole', 'Azoxystrobin'],
        'prevention': 'Till residue; plant resistant varieties.'
    },
    'Corn_(maize)___healthy': {
        'description': 'Your corn plant appears healthy.',
        'remedies': ['Continue regular care'],
        'pesticides': [],
        'healthy_tips': ['Continue regular watering and care', 'Ensure adequate sunlight and nutrients', 'Monitor for any changes in appearance', 'Maintain good air circulation'],
        'prevention': 'Monitor for pests and diseases.'
    },
    'Grape___Black_rot': {
        'description': 'Brown rot on berries; leaf spots with black fruiting bodies.',
        'remedies': ['Apply fungicides during flowering', 'Remove mummies', 'Improve airflow', 'Consult expert'],
        'pesticides': ['Captan', 'Mancozeb', 'Copper hydroxide'],
        'prevention': 'Prune for air circulation; remove infected material.'
    },
    'Grape___Esca_(Black_Measles)': {
        'description': 'Trunk disease causing leaf discoloration and berry drop.',
        'remedies': ['Remove infected vines', 'Avoid trunk injury', 'Apply wound protectants', 'Consult expert'],
        'pesticides': ['Tebuconazole', 'Sodium arsenite (restricted) – consult expert'],
        'prevention': 'Prune carefully; avoid mechanical injury.'
    },
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': {
        'description': 'Angular brown spots on grape leaves.',
        'remedies': ['Remove infected leaves', 'Improve drainage', 'Avoid overhead watering', 'Monitor plants'],
        'pesticides': ['Copper hydroxide', 'Mancozeb', 'Captan'],
        'prevention': 'Ensure good air circulation; avoid overhead watering.'
    },
    'Grape___healthy': {
        'description': 'Your grape vine appears healthy.',
        'remedies': ['Continue regular care'],
        'pesticides': [],
        'healthy_tips': ['Continue regular watering and care', 'Ensure adequate sunlight and nutrients', 'Monitor for any changes', 'Maintain good air circulation'],
        'prevention': 'Monitor for pests and diseases.'
    },
    'Orange___Haunglongbing_(Citrus_greening)': {
        'description': 'Bacterial disease causing mottled leaves and bitter fruit; vectored by psyllids.',
        'remedies': ['Control Asian citrus psyllid', 'Remove infected trees', 'Report to authorities', 'No cure once infected'],
        'pesticides': ['Imidacloprid', 'Cyantraniliprole (psyllid control)', 'Foliar sprays per local regulations'],
        'prevention': 'Use certified disease-free trees; manage psyllids; report sightings.'
    },
    'Peach___Bacterial_spot': {
        'description': 'Lesions on leaves, twigs, and fruit.',
        'remedies': ['Remove infected tissue', 'Use resistant varieties', 'Avoid overhead irrigation', 'Consult expert'],
        'pesticides': ['Copper hydroxide', 'Streptomycin', 'Oxytetracycline'],
        'prevention': 'Avoid overhead irrigation; promote rapid drying.'
    },
    'Peach___healthy': {
        'description': 'Your peach plant appears healthy.',
        'remedies': ['Continue regular care'],
        'pesticides': [],
        'healthy_tips': ['Continue regular watering and care', 'Ensure adequate sunlight and nutrients', 'Monitor for any changes', 'Maintain good air circulation'],
        'prevention': 'Monitor for pests and diseases.'
    },
    'Raspberry___healthy': {
        'description': 'Your raspberry plant appears healthy.',
        'remedies': ['Continue regular care'],
        'pesticides': [],
        'healthy_tips': ['Continue regular watering and care', 'Ensure adequate sunlight and nutrients', 'Monitor for any changes', 'Maintain good air circulation'],
        'prevention': 'Monitor for pests and diseases.'
    },
    'Soybean___healthy': {
        'description': 'Your soybean plant appears healthy.',
        'remedies': ['Continue regular care'],
        'pesticides': [],
        'healthy_tips': ['Continue regular watering and care', 'Ensure adequate sunlight and nutrients', 'Monitor for any changes', 'Maintain good air circulation'],
        'prevention': 'Monitor for pests and diseases.'
    },
    'Squash___Powdery_mildew': {
        'description': 'White powdery coating on leaves.',
        'remedies': ['Remove infected leaves', 'Improve airflow', 'Reduce humidity', 'Consult expert'],
        'pesticides': ['Sulfur', 'Potassium bicarbonate', 'Tebuconazole', 'Myclobutanil'],
        'prevention': 'Resistant varieties; avoid excess nitrogen.'
    },
    'Strawberry___Leaf_scorch': {
        'description': 'Purple to brown spots on strawberry leaves.',
        'remedies': ['Remove infected leaves', 'Improve drainage', 'Ensure good airflow', 'Consult expert'],
        'pesticides': ['Captan', 'Thiophanate-methyl', 'Boscalid'],
        'prevention': 'Use disease-free plants; avoid overcrowding.'
    },
    'Strawberry___healthy': {
        'description': 'Your strawberry plant appears healthy.',
        'remedies': ['Continue regular care'],
        'pesticides': [],
        'healthy_tips': ['Continue regular watering and care', 'Ensure adequate sunlight and nutrients', 'Monitor for any changes', 'Maintain good air circulation'],
        'prevention': 'Monitor for pests and diseases.'
    },
}
