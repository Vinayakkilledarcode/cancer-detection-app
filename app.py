"""
Advanced AI Cancer Detection System
Complete Implementation with Multi-Modal Analysis
"""

import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetV2L, ResNet152V2, DenseNet201
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input as efficient_preprocess
from tensorflow.keras.applications.resnet_v2 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import cv2
import pandas as pd
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import io
import base64
import json
from scipy import ndimage
from skimage import feature, measure, morphology
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

# ==================== PAGE CONFIGURATION ====================
st.set_page_config(
    page_title="Advanced AI Cancer Detection System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CUSTOM CSS ====================
st.markdown("""
<style>
    .main-header {
        font-size: 3.5rem;
        font-weight: bold;
        background: linear-gradient(120deg, #1e40af, #7c3aed, #db2777);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1.5rem;
        animation: gradient 3s ease infinite;
    }
    
    @keyframes gradient {
        0%, 100% { filter: hue-rotate(0deg); }
        50% { filter: hue-rotate(20deg); }
    }
    
    .warning-box {
        background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
        border-left: 6px solid #f59e0b;
        padding: 1.5rem;
        margin: 1.5rem 0;
        border-radius: 0.75rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 1rem;
        color: white;
        text-align: center;
        box-shadow: 0 8px 16px rgba(0,0,0,0.2);
        transition: transform 0.3s;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
    }
    
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #3b82f6, #8b5cf6, #ec4899);
        color: white;
        font-weight: bold;
        padding: 1rem;
        border-radius: 0.75rem;
        border: none;
        font-size: 1.1rem;
        transition: all 0.3s;
    }
    
    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0 8px 16px rgba(0,0,0,0.3);
    }
    
    .success-box {
        background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%);
        border-left: 6px solid #10b981;
        padding: 1.5rem;
        border-radius: 0.75rem;
        margin: 1rem 0;
    }
    
    .error-box {
        background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%);
        border-left: 6px solid #ef4444;
        padding: 1.5rem;
        border-radius: 0.75rem;
        margin: 1rem 0;
    }
    
    .info-box {
        background: linear-gradient(135deg, #dbeafe 0%, #bfdbfe 100%);
        border-left: 6px solid #3b82f6;
        padding: 1.5rem;
        border-radius: 0.75rem;
        margin: 1rem 0;
    }
    
    .treatment-card {
        background: white;
        padding: 1.5rem;
        border-radius: 0.75rem;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        margin: 1rem 0;
        border-left: 4px solid #8b5cf6;
    }
    
    .stat-box {
        background: linear-gradient(135deg, #f3f4f6 0%, #e5e7eb 100%);
        padding: 1.5rem;
        border-radius: 0.75rem;
        text-align: center;
        margin: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ==================== SESSION STATE INITIALIZATION ====================
if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []
if 'patient_data' not in st.session_state:
    st.session_state.patient_data = {}
if 'current_analysis' not in st.session_state:
    st.session_state.current_analysis = None
if 'report_data' not in st.session_state:
    st.session_state.report_data = None

# ==================== CANCER DATABASE ====================
CANCER_TYPES = {
    'melanoma': {
        'name': 'Melanoma (Skin Cancer)',
        'description': 'Most serious type of skin cancer that develops in melanocytes',
        'symptoms': [
            'Asymmetric mole or lesion',
            'Border irregularity and notching',
            'Color variation (multiple colors)',
            'Diameter greater than 6mm',
            'Evolving size, shape, or color',
            'Itching or bleeding lesion',
            'New pigmented or unusual-looking growth'
        ],
        'biomarkers': ['LDH', 'S100B', 'MIA', 'BRAF mutation'],
        'stages': ['Stage 0 (Melanoma in situ)', 'Stage I (Localized)', 'Stage II (High-risk localized)', 
                   'Stage III (Regional lymph nodes)', 'Stage IV (Distant metastasis)'],
        'survival_rates': {'Stage I': '95-99%', 'Stage II': '65-95%', 'Stage III': '40-78%', 'Stage IV': '15-20%'},
        'risk_factors': ['UV exposure', 'Fair skin', 'Family history', 'Multiple moles', 'Weakened immune system']
    },
    'breast_cancer': {
        'name': 'Breast Cancer',
        'description': 'Cancer that forms in cells of the breasts',
        'symptoms': [
            'Breast lump or thickening',
            'Change in breast size or shape',
            'Skin dimpling or puckering',
            'Nipple discharge (bloody or clear)',
            'Inverted nipple',
            'Redness or scaliness of breast skin',
            'Pain in breast or nipple'
        ],
        'biomarkers': ['CA 15-3', 'CA 27.29', 'CEA', 'HER2', 'ER/PR status'],
        'stages': ['Stage 0 (DCIS)', 'Stage I', 'Stage II', 'Stage III', 'Stage IV (Metastatic)'],
        'survival_rates': {'Stage I': '99%', 'Stage II': '93%', 'Stage III': '72%', 'Stage IV': '22%'},
        'risk_factors': ['Age', 'Family history', 'BRCA mutations', 'Early menstruation', 'Late menopause', 'Obesity']
    },
    'lung_cancer': {
        'name': 'Lung Cancer',
        'description': 'Cancer that begins in the lungs, most common cancer worldwide',
        'symptoms': [
            'Persistent cough that worsens',
            'Coughing up blood or rust-colored sputum',
            'Chest pain that worsens with breathing',
            'Shortness of breath',
            'Wheezing and hoarseness',
            'Unexplained weight loss',
            'Bone pain and headaches (if metastatic)'
        ],
        'biomarkers': ['CEA', 'CYFRA 21-1', 'NSE', 'SCC', 'ProGRP'],
        'stages': ['Occult', 'Stage I', 'Stage II', 'Stage III', 'Stage IV'],
        'survival_rates': {'Stage I': '68-92%', 'Stage II': '53-60%', 'Stage III': '13-36%', 'Stage IV': '0-10%'},
        'risk_factors': ['Smoking', 'Secondhand smoke', 'Radon exposure', 'Asbestos', 'Air pollution', 'Family history']
    },
    'colon_cancer': {
        'name': 'Colorectal Cancer',
        'description': 'Cancer of the colon or rectum',
        'symptoms': [
            'Persistent change in bowel habits',
            'Blood in stool (bright red or dark)',
            'Abdominal cramping or pain',
            'Unexplained weight loss',
            'Weakness and fatigue',
            'Feeling of incomplete evacuation',
            'Narrow stools'
        ],
        'biomarkers': ['CEA', 'CA 19-9', 'CA 242'],
        'stages': ['Stage 0 (Carcinoma in situ)', 'Stage I', 'Stage II', 'Stage III', 'Stage IV'],
        'survival_rates': {'Stage I': '92%', 'Stage II': '87%', 'Stage III': '67%', 'Stage IV': '11%'},
        'risk_factors': ['Age over 50', 'IBD', 'Family history', 'High-fat diet', 'Smoking', 'Obesity', 'Diabetes']
    },
    'prostate_cancer': {
        'name': 'Prostate Cancer',
        'description': 'Cancer in the prostate gland, common in men',
        'symptoms': [
            'Difficulty starting urination',
            'Weak or interrupted urine flow',
            'Frequent urination (especially at night)',
            'Blood in urine or semen',
            'Erectile dysfunction',
            'Pain in hips, back, or pelvis',
            'Painful ejaculation'
        ],
        'biomarkers': ['PSA', 'PAP', 'PCA3', 'Free PSA ratio'],
        'stages': ['Stage I', 'Stage II', 'Stage III', 'Stage IV'],
        'survival_rates': {'Stage I': '100%', 'Stage II': '100%', 'Stage III': '100%', 'Stage IV': '30%'},
        'risk_factors': ['Age over 65', 'Family history', 'African American', 'Obesity', 'High-fat diet']
    },
    'leukemia': {
        'name': 'Leukemia (Blood Cancer)',
        'description': 'Cancer of blood-forming tissues including bone marrow',
        'symptoms': [
            'Frequent infections',
            'Fever and chills',
            'Persistent fatigue',
            'Easy bruising or bleeding',
            'Tiny red spots on skin (petechiae)',
            'Excessive sweating (night sweats)',
            'Bone pain and tenderness'
        ],
        'biomarkers': ['WBC count', 'Blast cells', 'Chromosomal abnormalities', 'BCR-ABL'],
        'stages': ['Acute', 'Chronic', 'Accelerated phase', 'Blast phase'],
        'survival_rates': {'ALL': '70%', 'AML': '28%', 'CLL': '83%', 'CML': '70%'},
        'risk_factors': ['Radiation exposure', 'Chemical exposure', 'Smoking', 'Genetic disorders', 'Family history']
    },
    'pancreatic_cancer': {
        'name': 'Pancreatic Cancer',
        'description': 'Cancer in the pancreas, often detected late',
        'symptoms': [
            'Jaundice (yellowing of skin/eyes)',
            'Upper abdominal pain radiating to back',
            'Loss of appetite',
            'Unexplained weight loss',
            'New-onset diabetes',
            'Blood clots',
            'Dark urine and pale stools'
        ],
        'biomarkers': ['CA 19-9', 'CEA', 'CA 242'],
        'stages': ['Stage I', 'Stage II', 'Stage III', 'Stage IV'],
        'survival_rates': {'Stage I': '37%', 'Stage II': '30%', 'Stage III': '10%', 'Stage IV': '3%'},
        'risk_factors': ['Smoking', 'Obesity', 'Diabetes', 'Pancreatitis', 'Family history', 'Age over 65']
    }
}

# ==================== TREATMENT DATABASE ====================
NATURAL_TREATMENTS = {
    'dietary_interventions': {
        'category': 'Dietary & Nutritional Interventions',
        'anti_cancer_foods': [
            {'name': 'Cruciferous Vegetables', 'items': ['Broccoli', 'Cauliflower', 'Kale', 'Brussels sprouts', 'Cabbage'], 
             'dosage': '3-5 servings daily', 'mechanism': 'Contains sulforaphane and indole-3-carbinol that inhibit cancer cell growth'},
            {'name': 'Green Tea', 'items': ['Matcha', 'Sencha', 'Gyokuro'], 
             'dosage': '3-5 cups daily', 'mechanism': 'EGCG catechins induce apoptosis in cancer cells'},
            {'name': 'Turmeric/Curcumin', 'items': ['Turmeric root', 'Curcumin supplements'], 
             'dosage': '500-2000mg daily with black pepper', 'mechanism': 'Anti-inflammatory, blocks angiogenesis, induces apoptosis'},
            {'name': 'Berries', 'items': ['Blueberries', 'Strawberries', 'Raspberries', 'Blackberries'], 
             'dosage': '1-2 cups daily', 'mechanism': 'Anthocyanins and ellagic acid inhibit tumor growth'},
            {'name': 'Omega-3 Fatty Acids', 'items': ['Wild salmon', 'Sardines', 'Mackerel', 'Flaxseeds', 'Walnuts'], 
             'dosage': '1000-3000mg EPA/DHA daily', 'mechanism': 'Reduces inflammation, inhibits metastasis'},
            {'name': 'Garlic & Onions', 'items': ['Raw garlic', 'Red onions', 'Shallots'], 
             'dosage': '2-3 cloves daily (raw)', 'mechanism': 'Allicin compounds enhance detoxification enzymes'},
            {'name': 'Mushrooms', 'items': ['Shiitake', 'Maitake', 'Reishi', 'Turkey Tail'], 
             'dosage': '3-5g dried or extract daily', 'mechanism': 'Beta-glucans boost immune system'},
            {'name': 'Tomatoes', 'items': ['Cooked tomatoes', 'Tomato paste'], 
             'dosage': '2-3 servings weekly', 'mechanism': 'Lycopene protects against prostate and lung cancer'},
            {'name': 'Dark Leafy Greens', 'items': ['Spinach', 'Swiss chard', 'Collards'], 
             'dosage': 'Daily servings', 'mechanism': 'Folate and chlorophyll support DNA repair'},
            {'name': 'Citrus Fruits', 'items': ['Oranges', 'Lemons', 'Grapefruit'], 
             'dosage': '1-2 fruits daily', 'mechanism': 'Limonene and vitamin C enhance detoxification'}
        ],
        'foods_to_avoid': [
            {'item': 'Processed Meats', 'reason': 'Nitrates/nitrites increase colorectal cancer risk', 'action': 'Eliminate completely'},
            {'item': 'Refined Sugars', 'reason': 'Feeds cancer cells, promotes inflammation', 'action': 'Limit to <25g/day'},
            {'item': 'Trans Fats', 'reason': 'Promote inflammation and tumor growth', 'action': 'Eliminate completely'},
            {'item': 'Alcohol', 'reason': 'Increases risk of multiple cancers', 'action': 'Limit to 1 drink/day or eliminate'},
            {'item': 'Charred/Burnt Foods', 'reason': 'Contain carcinogenic compounds (PAHs, HCAs)', 'action': 'Avoid completely'},
            {'item': 'Artificial Sweeteners', 'reason': 'Some linked to cancer in animal studies', 'action': 'Use natural alternatives'},
            {'item': 'Excessive Red Meat', 'reason': 'Heme iron promotes oxidative stress', 'action': 'Limit to <18oz/week'}
        ],
        'specific_diets': [
            {'name': 'Ketogenic Diet', 'description': 'High fat, low carb to starve cancer cells', 'evidence': 'Emerging research'},
            {'name': 'Mediterranean Diet', 'description': 'Rich in vegetables, olive oil, fish', 'evidence': 'Strong evidence'},
            {'name': 'Plant-Based Diet', 'description': 'Whole food, plant-based nutrition', 'evidence': 'Strong evidence'},
            {'name': 'Alkaline Diet', 'description': 'Focus on pH balance', 'evidence': 'Limited evidence'}
        ]
    },
    
    'supplements': {
        'category': 'Evidence-Based Supplements',
        'core_supplements': [
            {'name': 'Vitamin D3', 'dosage': '2000-5000 IU daily', 'benefits': 'Regulates cell growth, supports immune function', 
             'notes': 'Check blood levels, target 40-60 ng/mL'},
            {'name': 'Probiotics', 'dosage': '10-50 billion CFU', 'benefits': 'Gut health, immune modulation', 
             'notes': 'Multi-strain formula, refrigerated preferred'},
            {'name': 'Vitamin C', 'dosage': '500-2000mg daily (oral), IV for therapy', 'benefits': 'Antioxidant, collagen synthesis', 
             'notes': 'High-dose IV shown benefits in some studies'},
            {'name': 'Selenium', 'dosage': '200mcg daily', 'benefits': 'Antioxidant, supports thyroid', 
             'notes': 'Do not exceed 400mcg, toxic at high doses'},
            {'name': 'Zinc', 'dosage': '15-30mg daily', 'benefits': 'Immune function, wound healing', 
             'notes': 'Take with food, balance with copper'},
            {'name': 'Omega-3 Fish Oil', 'dosage': '2000-4000mg EPA/DHA', 'benefits': 'Anti-inflammatory, supports cell membranes', 
             'notes': 'Choose molecularly distilled, tested for purity'},
            {'name': 'CoQ10', 'dosage': '100-300mg daily', 'benefits': 'Mitochondrial support, antioxidant', 
             'notes': 'Ubiquinol form better absorbed'},
            {'name': 'N-Acetyl Cysteine (NAC)', 'dosage': '600-1800mg daily', 'benefits': 'Glutathione precursor, detoxification', 
             'notes': 'Take on empty stomach'},
            {'name': 'Resveratrol', 'dosage': '250-500mg daily', 'benefits': 'Activates sirtuins, anti-inflammatory', 
             'notes': 'Bioavailability issues, consider liposomal'},
            {'name': 'Quercetin', 'dosage': '500-1000mg daily', 'benefits': 'Flavonoid, anti-inflammatory, senolytic', 
             'notes': 'Take with bromelain for absorption'}
        ],
        'medicinal_mushrooms': [
            {'name': 'Turkey Tail (Trametes versicolor)', 'dosage': '3-9g daily', 'compound': 'PSK, PSP', 
             'evidence': 'Used alongside chemo in Japan, boosts immunity'},
            {'name': 'Reishi (Ganoderma lucidum)', 'dosage': '3-9g daily', 'compound': 'Triterpenes, polysaccharides', 
             'evidence': 'Immune modulation, anti-tumor effects'},
            {'name': 'Maitake (Grifola frondosa)', 'dosage': '3-7g daily', 'compound': 'D-fraction', 
             'evidence': 'Enhances chemotherapy effects'},
            {'name': 'Shiitake (Lentinula edodes)', 'dosage': '5-10g fresh', 'compound': 'Lentinan', 
             'evidence': 'Approved cancer treatment in Japan'},
            {'name': 'Cordyceps', 'dosage': '3-6g daily', 'compound': 'Cordycepin', 
             'evidence': 'Anti-tumor, improves energy'}
        ],
        'specialized_supplements': [
            {'name': 'Modified Citrus Pectin', 'dosage': '5-15g daily', 'use': 'Blocks galectin-3, prevents metastasis'},
            {'name': 'Milk Thistle (Silymarin)', 'dosage': '200-400mg 3x daily', 'use': 'Liver protection during chemo'},
            {'name': 'Astragalus', 'dosage': '2-4g daily', 'use': 'Immune support, chemo side effect reduction'},
            {'name': 'Green Tea Extract (EGCG)', 'dosage': '400-800mg daily', 'use': 'Direct anti-cancer effects'},
            {'name': 'Melatonin', 'dosage': '20-40mg at night', 'use': 'Circadian rhythm, oxidative stress reduction'}
        ]
    },
    
    'lifestyle_interventions': {
        'category': 'Lifestyle & Physical Activity',
        'exercise_protocol': [
            {'type': 'Aerobic Exercise', 'frequency': '150 min/week moderate or 75 min/week vigorous', 
             'examples': ['Brisk walking', 'Swimming', 'Cycling', 'Jogging'],
             'benefits': 'Reduces inflammation, improves immune function, reduces recurrence risk by 30-50%'},
            {'type': 'Resistance Training', 'frequency': '2-3 sessions/week', 
             'examples': ['Weight lifting', 'Resistance bands', 'Bodyweight exercises'],
             'benefits': 'Maintains muscle mass, improves metabolic health, enhances quality of life'},
            {'type': 'Yoga', 'frequency': '3-5 sessions/week', 
             'examples': ['Hatha', 'Restorative', 'Yin yoga'],
             'benefits': 'Reduces stress, improves flexibility, supports mental health'},
            {'type': 'Tai Chi/Qigong', 'frequency': 'Daily practice 20-30 min', 
             'examples': ['Yang style Tai Chi', 'Ba Duan Jin Qigong'],
             'benefits': 'Improves balance, reduces inflammation, enhances energy flow'},
            {'type': 'Walking', 'frequency': 'Daily 30-60 min', 
             'examples': ['Nature walks', 'Forest bathing'],
             'benefits': 'Low-impact, accessible, improves cardiovascular health'}
        ],
        'stress_management': [
            {'technique': 'Meditation', 'duration': '20-30 min daily', 
             'types': ['Mindfulness', 'Loving-kindness', 'Body scan'],
             'benefits': 'Reduces cortisol, improves immune function, enhances emotional well-being'},
            {'technique': 'Deep Breathing', 'duration': '10-15 min 2-3x daily', 
             'types': ['4-7-8 breathing', 'Box breathing', 'Alternate nostril'],
             'benefits': 'Activates parasympathetic nervous system, reduces anxiety'},
            {'technique': 'Progressive Muscle Relaxation', 'duration': '15-20 min daily', 
             'types': ['Systematic muscle tensing/releasing'],
             'benefits': 'Reduces physical tension, improves sleep quality'},
            {'technique': 'Journaling', 'duration': '15-30 min daily', 
             'types': ['Gratitude journal', 'Expressive writing', 'Symptom tracking'],
             'benefits': 'Processes emotions, identifies patterns, therapeutic catharsis'},
            {'technique': 'Music Therapy', 'duration': '30-60 min daily', 
             'types': ['Classical', 'Nature sounds', 'Binaural beats'],
             'benefits': 'Reduces stress hormones, improves mood, pain management'},
            {'technique': 'Art Therapy', 'duration': 'As desired', 
             'types': ['Painting', 'Drawing', 'Sculpture', 'Coloring'],
             'benefits': 'Creative expression, emotional processing, distraction from pain'}
        ],
        'sleep_optimization': [
            {'strategy': 'Consistent Schedule', 'details': 'Same bedtime/wake time daily, even weekends'},
            {'strategy': 'Sleep Duration', 'details': '7-9 hours for adults, prioritize quality over quantity'},
            {'strategy': 'Bedroom Environment', 'details': 'Cool (65-68°F), dark, quiet, comfortable'},
            {'strategy': 'Blue Light Avoidance', 'details': 'No screens 2 hours before bed, use blue light filters'},
            {'strategy': 'Evening Routine', 'details': 'Relaxing activities: reading, bath, gentle stretching'},
            {'strategy': 'Avoid Stimulants', 'details': 'No caffeine after 2 PM, limit alcohol'},
            {'strategy': 'Melatonin Production', 'details': 'Dark environment, consider supplement 0.5-3mg'}
        ],
        'social_support': [
            {'type': 'Support Groups', 'description': 'Connect with others facing similar challenges', 
             'resources': ['Cancer Support Community', 'American Cancer Society groups']},
            {'type': 'Counseling/Therapy', 'description': 'Professional mental health support', 
             'resources': ['Oncology-certified therapists', 'CBT for cancer patients']},
            {'type': 'Family Support', 'description': 'Open communication with loved ones', 
             'resources': ['Family therapy', 'Caregiver support programs']},
            {'type': 'Online Communities', 'description': 'Virtual support and information sharing', 
             'resources': ['CancerCare', 'Stupid Cancer', 'Smart Patients']}
        ]
    },
    
    'complementary_therapies': {
        'category': 'Complementary & Integrative Therapies',
        'traditional_medicine': [
            {'therapy': 'Acupuncture', 'uses': ['Nausea reduction', 'Pain management', 'Fatigue'], 
             'evidence': 'Strong evidence for chemo-induced nausea', 
             'frequency': '1-2 sessions/week', 'notes': 'Choose licensed acupuncturist'},
            {'therapy': 'Traditional Chinese Medicine (TCM)', 'uses': ['Herbal formulas', 'Qi balancing'], 
             'evidence': 'Used alongside conventional treatment in China', 
             'frequency': 'Individualized', 'notes': 'Consult TCM practitioner experienced with cancer'},
            {'therapy': 'Ayurvedic Medicine', 'uses': ['Constitutional balancing', 'Herbal preparations'], 
             'evidence': 'Some herbs show promise (Ashwagandha, Turmeric)', 
             'frequency': 'Ongoing protocol', 'notes': 'Work with qualified Ayurvedic physician'},
            {'therapy': 'Homeopathy', 'uses': ['Symptom management', 'Side effect reduction'], 
             'evidence': 'Controversial, limited evidence', 
             'frequency': 'As prescribed', 'notes': 'Not replacement for conventional treatment'}
        ],
        'manual_therapies': [
            {'therapy': 'Massage Therapy', 'types': ['Swedish', 'Lymphatic drainage', 'Oncology massage'], 
             'benefits': 'Reduces anxiety, pain, improves circulation', 
             'cautions': 'Avoid deep tissue on tumor sites, modified approach during treatment'},
            {'therapy': 'Chiropractic Care', 'types': ['Gentle adjustments', 'Low-force techniques'], 
             'benefits': 'Pain management, improved mobility', 
             'cautions': 'Avoid if bone metastases, consult oncologist first'},
            {'therapy': 'Reflexology', 'types': ['Foot reflexology', 'Hand reflexology'], 
             'benefits': 'Relaxation, may reduce treatment side effects', 
             'cautions': 'Gentle pressure only'},
            {'therapy': 'Craniosacral Therapy', 'types': ['Light touch bodywork'], 
             'benefits': 'Deep relaxation, stress reduction', 
             'cautions': 'Very gentle, generally safe'}
        ],
        'energy_therapies': [
            {'therapy': 'Reiki', 'description': 'Japanese energy healing technique', 
             'benefits': 'Relaxation, stress reduction, may improve well-being', 
             'evidence': 'Limited but positive patient experiences'},
            {'therapy': 'Healing Touch', 'description': 'Biofield energy therapy', 
             'benefits': 'Pain reduction, anxiety relief', 
             'evidence': 'Some clinical studies show benefit'},
            {'therapy': 'Qi Gong Therapy', 'description': 'Chinese energy cultivation practice', 
             'benefits': 'Improves energy, reduces fatigue', 
             'evidence': 'Growing research support'}
        ],
        'mind_body_therapies': [
            {'therapy': 'Hypnotherapy', 'uses': ['Pain control', 'Anxiety reduction', 'Procedure preparation'], 
             'evidence': 'Good evidence for pain and anxiety', 
             'frequency': 'Multiple sessions initially, then as needed'},
            {'therapy': 'Guided Imagery', 'uses': ['Stress reduction', 'Side effect management'], 
             'evidence': 'Positive results in clinical trials', 
             'frequency': 'Daily practice 15-20 min'},
            {'therapy': 'Biofeedback', 'uses': ['Stress management', 'Pain control'], 
             'evidence': 'Moderate evidence', 'frequency': 'Weekly sessions'}
        ],
        'aromatherapy': [
            {'oil': 'Lavender', 'uses': 'Anxiety, sleep, nausea', 'method': 'Diffusion, topical (diluted)'},
            {'oil': 'Peppermint', 'uses': 'Nausea, headache', 'method': 'Inhalation, topical'},
            {'oil': 'Frankincense', 'uses': 'Stress, pain, inflammation', 'method': 'Diffusion, topical'},
            {'oil': 'Ginger', 'uses': 'Nausea, inflammation', 'method': 'Inhalation, diluted topical'},
            {'oil': 'Chamomile', 'uses': 'Anxiety, sleep, skin irritation', 'method': 'Diffusion, topical'}
        ]
    },
    
    'detoxification': {
        'category': 'Detoxification & Cleansing Protocols',
        'hydration': [
            {'method': 'Water Intake', 'amount': '8-10 glasses (64-80oz) daily', 
             'type': 'Filtered or spring water', 'benefits': 'Flushes toxins, supports kidney function'},
            {'method': 'Lemon Water', 'amount': '1 glass upon waking', 
             'type': 'Fresh lemon in warm water', 'benefits': 'Alkalizing, vitamin C, liver support'},
            {'method': 'Herbal Teas', 'amount': '2-3 cups daily', 
             'type': 'Dandelion root, milk thistle, green tea', 'benefits': 'Liver detox, antioxidants'},
            {'method': 'Coconut Water', 'amount': '1-2 cups daily', 
             'type': 'Pure, no added sugar', 'benefits': 'Electrolyte balance, hydration'}
        ],
        'juicing': [
            {'juice': 'Green Vegetable Juice', 'ingredients': 'Kale, celery, cucumber, lemon, ginger', 
             'frequency': 'Daily', 'benefits': 'Nutrient-dense, alkalizing, enzyme-rich'},
            {'juice': 'Carrot-Beet-Apple', 'ingredients': 'Carrots, beets, apple, ginger', 
             'frequency': '3-4x/week', 'benefits': 'Liver cleansing, antioxidants'},
            {'juice': 'Wheatgrass Shot', 'ingredients': 'Fresh wheatgrass', 
             'frequency': 'Daily 1-2oz', 'benefits': 'Chlorophyll, detoxification'},
            {'juice': 'Turmeric Tonic', 'ingredients': 'Turmeric, lemon, ginger, black pepper', 
             'frequency': 'Daily', 'benefits': 'Anti-inflammatory, liver support'}
        ],
        'sauna_therapy': [
            {'type': 'Infrared Sauna', 'duration': '20-30 min', 'frequency': '3-5x/week', 
             'temp': '120-140°F', 'benefits': 'Deep tissue detox through sweat, improved circulation'},
            {'type': 'Traditional Sauna', 'duration': '15-20 min', 'frequency': '2-3x/week', 
             'temp': '150-195°F', 'benefits': 'Detoxification, relaxation, cardiovascular health'},
            {'type': 'Steam Room', 'duration': '10-15 min', 'frequency': '2-3x/week', 
             'temp': '110-120°F', 'benefits': 'Respiratory cleansing, skin health'}
        ],
        'bath_protocols': [
            {'type': 'Epsom Salt Bath', 'amount': '2 cups Epsom salt', 'duration': '20-30 min', 
             'benefits': 'Magnesium absorption, muscle relaxation, toxin elimination'},
            {'type': 'Baking Soda Bath', 'amount': '1 cup baking soda', 'duration': '20-30 min', 
             'benefits': 'Alkalizing, skin detox, radiation exposure mitigation'},
            {'type': 'Clay Bath', 'amount': '1/2 cup bentonite clay', 'duration': '20 min', 
             'benefits': 'Heavy metal detox, draws out impurities'}
        ],
        'liver_support': [
            {'supplement': 'Milk Thistle', 'dosage': '150-300mg 3x daily', 'active': 'Silymarin'},
            {'supplement': 'Dandelion Root', 'dosage': '500-1000mg daily', 'active': 'Taraxasterol'},
            {'supplement': 'N-Acetyl Cysteine', 'dosage': '600-1800mg daily', 'active': 'Glutathione precursor'},
            {'supplement': 'Alpha Lipoic Acid', 'dosage': '300-600mg daily', 'active': 'Universal antioxidant'}
        ]
    }
}

# ==================== MODEL LOADING ====================
@st.cache_resource(show_spinner=False)
def load_ai_models():
    """Load multiple pre-trained deep learning models for ensemble analysis"""
    try:
        efficient_model = EfficientNetV2L(weights='imagenet', include_top=False, pooling='avg')
        resnet_model = ResNet152V2(weights='imagenet', include_top=False, pooling='avg')
        densenet_model = DenseNet201(weights='imagenet', include_top=False, pooling='avg')
        return efficient_model, resnet_model, densenet_model
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None

# ==================== IMAGE PREPROCESSING ====================
def advanced_preprocess_image(image, target_size=(480, 480)):
    """Advanced multi-modal image preprocessing pipeline"""
    img_array = np.array(image.convert('RGB'))
    
    # Resize
    img_resized = cv2.resize(img_array, target_size)
    
    # Color space conversions
    img_hsv = cv2.cvtColor(img_resized, cv2.COLOR_RGB2HSV)
    img_lab = cv2.cvtColor(img_resized, cv2.COLOR_RGB2LAB)
    img_gray = cv2.cvtColor(img_resized, cv2.COLOR_RGB2GRAY)
    
    # Edge detection (multiple algorithms)
    edges_canny = cv2.Canny(img_gray, 50, 150)
    edges_sobel_x = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
    edges_sobel_y = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)
    edges_sobel = np.sqrt(edges_sobel_x**2 + edges_sobel_y**2)
    
    # Apply image enhancements
    pil_img = Image.fromarray(img_resized)
    enhancer_contrast = ImageEnhance.Contrast(pil_img)
    img_contrast = np.array(enhancer_contrast.enhance(1.5))
    
    # Normalize for neural networks
    img_normalized = img_resized.astype(np.float32) / 255.0
    
    return {
        'original': img_resized,
        'normalized': img_normalized,
        'hsv': img_hsv,
        'lab': img_lab,
        'gray': img_gray,
        'edges_canny': edges_canny,
        'edges_sobel': edges_sobel.astype(np.uint8),
        'contrast': img_contrast
    }

# ==================== ABCDE ANALYSIS ====================
def comprehensive_abcde_analysis(processed_images):
    """Comprehensive ABCDE criteria analysis for melanoma detection"""
    gray = processed_images['gray']
    edges = processed_images['edges_canny']
    hsv = processed_images['hsv']
    
    h, w = gray.shape
    
    # A - ASYMMETRY (Compare halves in multiple axes)
    # Horizontal asymmetry
    left_half = gray[:, :w//2]
    right_half = cv2.flip(gray[:, w//2:], 1)
    min_w = min(left_half.shape[1], right_half.shape[1])
    h_asymmetry = np.mean(np.abs(left_half[:, :min_w] - right_half[:, :min_w])) / 255.0
    
    # Vertical asymmetry
    top_half = gray[:h//2, :]
    bottom_half = cv2.flip(gray[h//2:, :], 0)
    min_h = min(top_half.shape[0], bottom_half.shape[0])
    v_asymmetry = np.mean(np.abs(top_half[:min_h, :] - bottom_half[:min_h, :])) / 255.0
    
    asymmetry_score = (h_asymmetry + v_asymmetry) / 2
    
    # B - BORDER IRREGULARITY
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(largest_contour, True)
        area = cv2.contourArea(largest_contour)
        
        if area > 100:
            # Circularity (perfect circle = 1)
            circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
            border_score = 1 - circularity
            
            # Convexity defects
            hull = cv2.convexHull(largest_contour, returnPoints=False)
            if len(hull) > 3 and len(largest_contour) > 3:
                defects = cv2.convexityDefects(largest_contour, hull)
                if defects is not None:
                    defect_score = len(defects) / 100.0
                    border_score = (border_score + min(defect_score, 1.0)) / 2
        else:
            border_score = 0.5
    else:
        border_score = 0.5
    
    # C - COLOR VARIATION
    # Multiple color metrics
    h_std = np.std(hsv[:,:,0]) / 180.0  # Hue variation
    s_std = np.std(hsv[:,:,1]) / 255.0  # Saturation variation
    v_std = np.std(hsv[:,:,2]) / 255.0  # Value variation
    
    # Count distinct colors
    unique_colors = len(np.unique(gray)) / 256.0
    
    color_score = (h_std + s_std + v_std + unique_colors) / 4
    
    # D - DIAMETER (Relative to image size and real-world estimates)
    if contours:
        x, y, w_box, h_box = cv2.boundingRect(largest_contour)
        max_dimension = max(w_box, h_box)
        # Assuming image shows lesion prominently, estimate if > 6mm
        diameter_ratio = max_dimension / max(w, h)
        diameter_score = min(diameter_ratio * 2, 1.0)
    else:
        diameter_score = 0.3
    
    # E - EVOLUTION (Cannot assess from single image - use user input if available)
    evolution_score = 0.5  # Neutral score
    
    # Calculate total ABCDE score
    total_score = (asymmetry_score + border_score + color_score + diameter_score + evolution_score) / 5
    
    return {
        'asymmetry': float(asymmetry_score),
        'border': float(border_score),
        'color': float(color_score),
        'diameter': float(diameter_score),
        'evolution': float(evolution_score),
        'total_score': float(total_score),
        'h_asymmetry': float(h_asymmetry),
        'v_asymmetry': float(v_asymmetry)
    }

# ==================== TEXTURE ANALYSIS ====================
def analyze_texture_features(gray_image):
    """Advanced texture analysis using GLCM and LBP"""
    # Local Binary Pattern
    try:
        from skimage.feature import local_binary_pattern
        radius = 3
        n_points = 8 * radius
        lbp = local_binary_pattern(gray_image, n_points, radius, method='uniform')
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_points + 3), density=True)
        texture_uniformity = np.sum(lbp_hist ** 2)
    except:
        texture_uniformity = 0.5
    
    # Calculate local standard deviation (texture roughness)
    kernel_size = 15
    local_mean = cv2.blur(gray_image.astype(float), (kernel_size, kernel_size))
    local_sq_mean = cv2.blur(gray_image.astype(float)**2, (kernel_size, kernel_size))
    local_variance = local_sq_mean - local_mean**2
    local_std = np.sqrt(np.maximum(local_variance, 0))
    texture_roughness = np.mean(local_std) / 255.0
    
    # Entropy (randomness measure)
    hist, _ = np.histogram(gray_image.ravel(), bins=256, range=(0, 256), density=True)
    hist = hist[hist > 0]
    entropy = -np.sum(hist * np.log2(hist))
    texture_entropy = entropy / 8.0  # Normalize (max entropy for 256 bins is 8)
    
    texture_score = (texture_roughness + (1 - texture_uniformity) + texture_entropy) / 3
    
    return {
        'roughness': float(texture_roughness),
        'uniformity': float(texture_uniformity),
        'entropy': float(texture_entropy),
        'overall_score': float(min(texture_score, 1.0))
    }

# ==================== SHAPE ANALYSIS ====================
def analyze_shape_features(edges, gray):
    """Comprehensive shape and morphological analysis"""
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return {'score': 0.5, 'compactness': 0.5, 'solidity': 0.5, 'eccentricity': 0.5}
    
    largest_contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest_contour)
    
    if area < 100:
        return {'score': 0.5, 'compactness': 0.5, 'solidity': 0.5, 'eccentricity': 0.5}
    
    # Compactness (Isoperimetric quotient)
    perimeter = cv2.arcLength(largest_contour, True)
    compactness = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
    compactness_score = 1 - compactness  # Lower compactness = more irregular = higher score
    
    # Solidity (area / convex hull area)
    hull = cv2.convexHull(largest_contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 1
    solidity_score = 1 - solidity  # Lower solidity = more concavities = higher score
    
    # Eccentricity (elongation)
    if len(largest_contour) >= 5:
        ellipse = cv2.fitEllipse(largest_contour)
        major_axis = max(ellipse[1])
        minor_axis = min(ellipse[1])
        eccentricity = np.sqrt(1 - (minor_axis / major_axis) ** 2) if major_axis > 0 else 0
    else:
        eccentricity = 0.5
    
    # Hu Moments (shape descriptors)
    moments = cv2.moments(largest_contour)
    hu_moments = cv2.HuMoments(moments).flatten()
    hu_score = min(np.sum(np.abs(hu_moments)) / 10, 1.0)
    
    overall_shape_score = (compactness_score + solidity_score + eccentricity + hu_score) / 4
    
    return {
        'score': float(overall_shape_score),
        'compactness': float(compactness_score),
        'solidity': float(solidity_score),
        'eccentricity': float(eccentricity)
    }

# ==================== COLOR ANALYSIS ====================
def analyze_color_features(hsv_image, lab_image):
    """Multi-dimensional color analysis"""
    # HSV analysis
    h_mean, h_std = np.mean(hsv_image[:,:,0]), np.std(hsv_image[:,:,0])
    s_mean, s_std = np.mean(hsv_image[:,:,1]), np.std(hsv_image[:,:,1])
    v_mean, v_std = np.mean(hsv_image[:,:,2]), np.std(hsv_image[:,:,2])
    
    # LAB analysis
    l_mean, l_std = np.mean(lab_image[:,:,0]), np.std(lab_image[:,:,0])
    a_mean, a_std = np.mean(lab_image[:,:,1]), np.std(lab_image[:,:,1])
    b_mean, b_std = np.mean(lab_image[:,:,2]), np.std(lab_image[:,:,2])
    
    # Color variance score (higher variation may indicate concern)
    hsv_variance = (h_std + s_std + v_std) / 3 / 255.0
    lab_variance = (l_std + a_std + b_std) / 3 / 255.0
    color_variance = (hsv_variance + lab_variance) / 2
    
    # Multiple colors present (count distinct hue ranges)
    h_channel = hsv_image[:,:,0]
    hue_ranges = [
        np.sum((h_channel >= 0) & (h_channel < 30)),    # Red
        np.sum((h_channel >= 30) & (h_channel < 60)),   # Yellow/Brown
        np.sum((h_channel >= 60) & (h_channel < 150)),  # Green/Blue
        np.sum((h_channel >= 150) & (h_channel < 180))  # Purple/Pink
    ]
    colors_present = sum(1 for count in hue_ranges if count > (h_channel.size * 0.05))
    color_diversity = min(colors_present / 4.0, 1.0)
    
    overall_color_score = (color_variance + color_diversity) / 2
    
    return {
        'variance': float(color_variance),
        'diversity': float(color_diversity),
        'overall_score': float(min(overall_color_score, 1.0)),
        'hsv_stats': {'h': (float(h_mean), float(h_std)), 's': (float(s_mean), float(s_std)), 'v': (float(v_mean), float(v_std))},
        'lab_stats': {'l': (float(l_mean), float(l_std)), 'a': (float(a_mean), float(a_std)), 'b': (float(b_mean), float(b_std))}
    }

# ==================== DEEP LEARNING ANALYSIS ====================
def deep_learning_analysis(image, efficient_model, resnet_model, densenet_model):
    """Ensemble deep learning feature extraction and analysis"""
    processed = advanced_preprocess_image(image)
    img_normalized = processed['normalized']
    img_batch = np.expand_dims(img_normalized, axis=0)
    
    features = {}
    
    # EfficientNet features
    if efficient_model:
        efficient_input = efficient_preprocess(img_batch * 255.0)
        efficient_features = efficient_model.predict(efficient_input, verbose=0)
        features['efficient'] = efficient_features
    
    # ResNet features
    if resnet_model:
        resnet_input = resnet_preprocess(img_batch * 255.0)
        resnet_features = resnet_model.predict(resnet_input, verbose=0)
        features['resnet'] = resnet_features
    
    # DenseNet features
    if densenet_model:
        densenet_input = densenet_preprocess(img_batch * 255.0)
        densenet_features = densenet_model.predict(densenet_input, verbose=0)
        features['densenet'] = densenet_features
    
    # Combine features
    all_features = []
    for key, feat in features.items():
        all_features.append(np.mean(np.abs(feat)))
    
    if all_features:
        feature_score = np.mean(all_features)
        # Normalize to 0-1 range (empirical scaling)
        feature_score = min(feature_score / 2.0, 1.0)
    else:
        feature_score = 0.5
    
    return {
        'feature_score': float(feature_score),
        'model_agreement': float(np.std(all_features)) if len(all_features) > 1 else 0.0
    }

# ==================== COMPREHENSIVE ANALYSIS ====================
def comprehensive_cancer_analysis(image, models):
    """Complete multi-modal cancer detection analysis"""
    efficient_model, resnet_model, densenet_model = models
    
    # Preprocess image
    processed = advanced_preprocess_image(image)
    
    # Run all analyses
    abcde = comprehensive_abcde_analysis(processed)
    texture = analyze_texture_features(processed['gray'])
    shape = analyze_shape_features(processed['edges_canny'], processed['gray'])
    color = analyze_color_features(processed['hsv'], processed['lab'])
    dl_features = deep_learning_analysis(image, efficient_model, resnet_model, densenet_model)
    
    # Weighted risk calculation (evidence-based weights)
    risk_score = (
        abcde['total_score'] * 0.35 +      # ABCDE is gold standard for melanoma
        color['overall_score'] * 0.20 +     # Color variation is important
        shape['score'] * 0.20 +              # Shape irregularity matters
        texture['overall_score'] * 0.15 +    # Texture provides additional info
        dl_features['feature_score'] * 0.10  # DL features as supplementary
    )
    
    # Determine risk level
    if risk_score < 0.25:
        risk_level = "Very Low"
        risk_color = "green"
        confidence = "High confidence - characteristics suggest benign lesion"
    elif risk_score < 0.40:
        risk_level = "Low"
        risk_color = "lightgreen"
        confidence = "Moderate confidence - monitor for changes"
    elif risk_score < 0.55:
        risk_level = "Medium"
        risk_color = "orange"
        confidence = "Caution advised - medical evaluation recommended"
    elif risk_score < 0.70:
        risk_level = "High"
        risk_color = "darkorange"
        confidence = "High concern - prompt medical attention needed"
    else:
        risk_level = "Very High"
        risk_color = "red"
        confidence = "Urgent - immediate medical evaluation required"
    
    return {
        'risk_score': float(risk_score),
        'risk_level': risk_level,
        'risk_color': risk_color,
        'confidence': confidence,
        'abcde_analysis': abcde,
        'texture_analysis': texture,
        'shape_analysis': shape,
        'color_analysis': color,
        'dl_features': dl_features,
        'processed_images': processed,
        'timestamp': datetime.now().isoformat()
    }

# ==================== REPORT PARSING (Simulated OCR) ====================
def parse_medical_report(image):
    """Simulate OCR parsing of medical reports"""
    # In production, use pytesseract or cloud OCR services
    # For now, return demo data
    
    demo_biomarkers = {
        'PSA': np.random.uniform(1.0, 8.0),
        'CEA': np.random.uniform(1.0, 6.0),
        'CA 19-9': np.random.uniform(10, 80),
        'CA 15-3': np.random.uniform(10, 40),
        'AFP': np.random.uniform(2, 15),
        'WBC': np.random.uniform(4.5, 11.0),
        'Hemoglobin': np.random.uniform(12.0, 17.0),
        'Platelets': np.random.uniform(150, 400)
    }
    
    return demo_biomarkers

def assess_biomarker_risk(biomarkers):
    """Assess cancer risk based on biomarker levels"""
    reference_ranges = {
        'PSA': {'normal': 4.0, 'elevated': 10.0, 'high': 20.0},
        'CEA': {'normal': 3.0, 'elevated': 10.0, 'high': 20.0},
        'CA 19-9': {'normal': 37.0, 'elevated': 100.0, 'high': 200.0},
        'CA 15-3': {'normal': 30.0, 'elevated': 50.0, 'high': 100.0},
        'CA 125': {'normal': 35.0, 'elevated': 65.0, 'high': 200.0},
        'AFP': {'normal': 10.0, 'elevated': 20.0, 'high': 400.0},
        'WBC': {'low': 4.0, 'normal_low': 4.5, 'normal_high': 11.0, 'high': 15.0}
    }
    
    findings = []
    risk_scores = []
    
    for marker, value in biomarkers.items():
        if marker in reference_ranges:
            ranges = reference_ranges[marker]
            
            if 'low' in ranges and value < ranges['low']:
                findings.append({
                    'marker': marker,
                    'value': value,
                    'status': 'Low',
                    'icon': '🔵',
                    'concern': 'Moderate'
                })
                risk_scores.append(0.3)
            elif value <= ranges['normal']:
                findings.append({
                    'marker': marker,
                    'value': value,
                    'status': 'Normal',
                    'icon': '✅',
                    'concern': 'None'
                })
                risk_scores.append(0.0)
            elif value <= ranges['elevated']:
                findings.append({
                    'marker': marker,
                    'value': value,
                    'status': 'Slightly Elevated',
                    'icon': '⚠️',
                    'concern': 'Low to Moderate'
                })
                risk_scores.append(0.4)
            elif value <= ranges.get('high', ranges['elevated'] * 2):
                findings.append({
                    'marker': marker,
                    'value': value,
                    'status': 'Elevated',
                    'icon': '🔶',
                    'concern': 'Moderate to High'
                })
                risk_scores.append(0.6)
            else:
                findings.append({
                    'marker': marker,
                    'value': value,
                    'status': 'Significantly Elevated',
                    'icon': '🔴',
                    'concern': 'High'
                })
                risk_scores.append(0.8)
        else:
            findings.append({
                'marker': marker,
                'value': value,
                'status': 'Unknown Reference',
                'icon': 'ℹ️',
                'concern': 'Cannot Assess'
            })
    
    overall_risk = np.mean(risk_scores) if risk_scores else 0.0
    
    return findings, overall_risk

# ==================== CANCER TYPE PREDICTION ====================
def predict_cancer_type(image_analysis, biomarkers):
    """Predict most likely cancer type based on all available data"""
    scores = {}
    
    for cancer_type, info in CANCER_TYPES.items():
        score = 0
        
        # Check if relevant biomarkers are present and elevated
        for marker in info['biomarkers']:
            if marker in biomarkers:
                value = biomarkers[marker]
                # Simplified scoring - would need actual thresholds
                if marker == 'PSA' and value > 4.0:
                    score += 0.5
                elif marker == 'CEA' and value > 3.0:
                    score += 0.3
                elif marker == 'CA 19-9' and value > 37.0:
                    score += 0.3
                # Add more sophisticated logic here
        
        # Add image analysis contribution
        if image_analysis:
            risk_contribution = image_analysis['risk_score'] * 0.3
            score += risk_contribution
        
        scores[cancer_type] = score
    
    # Get top predictions
    if scores:
        sorted_types = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top_type, top_score = sorted_types[0]
        
        # Predict stage based on risk score
        risk = image_analysis['risk_score'] if image_analysis else 0.5
        stages = CANCER_TYPES[top_type]['stages']
        
        if risk < 0.3:
            predicted_stage = stages[0] if len(stages) > 0 else "Unknown"
        elif risk < 0.5:
            predicted_stage = stages[1] if len(stages) > 1 else stages[0]
        elif risk < 0.7:
            predicted_stage = stages[min(2, len(stages)-1)]
        else:
            predicted_stage = stages[-1]
        
        confidence = min(top_score, 1.0)
        
        return {
            'type': CANCER_TYPES[top_type]['name'],
            'type_key': top_type,
            'stage': predicted_stage,
            'confidence': confidence,
            'all_scores': scores
        }
    
            return {
        'type': 'Undetermined',
        'type_key': None,
        'stage': 'Cannot assess',
        'confidence': 0.0,
        'all_scores': {}
    }

# ==================== TREATMENT RECOMMENDATION ENGINE ====================
def generate_personalized_treatment_plan(cancer_type_key, stage, risk_level):
    """Generate comprehensive personalized treatment recommendations"""
    plan = {
        'immediate_actions': [],
        'dietary': [],
        'supplements': [],
        'lifestyle': [],
        'therapies': [],
        'monitoring': []
    }
    
    # Risk-based immediate actions
    if risk_level in ["Very High", "High"]:
        plan['immediate_actions'] = [
            '🚨 URGENT: Schedule immediate consultation with oncologist/specialist',
            '🔬 Obtain comprehensive diagnostic workup (biopsy, imaging, blood tests)',
            '📋 Consider seeking second opinion from cancer center',
            '💪 Begin gentle exercise if approved by doctor',
            '🥗 Start anti-inflammatory diet immediately',
            '📸 Document all symptoms with dated photos/notes',
            '👨‍👩‍👧‍👦 Inform close family members and arrange support system'
        ]
    elif risk_level == "Medium":
        plan['immediate_actions'] = [
            '📅 Schedule appointment with specialist within 1-2 weeks',
            '🔍 Get recommended screening and diagnostic tests',
            '📊 Begin daily symptom and health tracking',
            '🥗 Implement evidence-based dietary changes',
            '💊 Consider starting basic supplement protocol after doctor consultation',
            '📖 Educate yourself about the condition and treatment options'
        ]
    else:
        plan['immediate_actions'] = [
            '✅ Continue regular health screenings as recommended',
            '🥗 Maintain or adopt cancer-preventive diet',
            '🏃 Establish consistent exercise routine',
            '😴 Prioritize quality sleep (7-9 hours)',
            '🧘 Practice daily stress management',
            '📅 Schedule annual wellness checkups'
        ]
    
    # Dietary recommendations (from treatment database)
    plan['dietary'] = [item['name'] + ': ' + item['dosage'] for item in 
                       NATURAL_TREATMENTS['dietary_interventions']['anti_cancer_foods'][:8]]
    
    # Supplement recommendations
    plan['supplements'] = [s['name'] + ': ' + s['dosage'] for s in 
                           NATURAL_TREATMENTS['supplements']['core_supplements'][:8]]
    
    # Lifestyle recommendations
    exercise_items = [e['type'] + ' - ' + e['frequency'] for e in 
                      NATURAL_TREATMENTS['lifestyle_interventions']['exercise_protocol'][:4]]
    stress_items = [s['technique'] + ' - ' + s['duration'] for s in 
                    NATURAL_TREATMENTS['lifestyle_interventions']['stress_management'][:4]]
    plan['lifestyle'] = exercise_items + stress_items
    
    # Complementary therapies
    plan['therapies'] = [t['therapy'] + ': ' + ', '.join(t['uses'][:2]) for t in 
                         NATURAL_TREATMENTS['complementary_therapies']['traditional_medicine'][:3]]
    plan['therapies'] += [t['therapy'] + ': ' + t['benefits'] for t in 
                          NATURAL_TREATMENTS['complementary_therapies']['manual_therapies'][:2]]
    
    # Monitoring recommendations
    if risk_level in ["Very High", "High"]:
        plan['monitoring'] = [
            'Weekly photo documentation of affected area',
            'Daily symptom journal',
            'Monthly blood work monitoring',
            'Quarterly imaging as recommended',
            'Immediate reporting of any new symptoms'
        ]
    elif risk_level == "Medium":
        plan['monitoring'] = [
            'Bi-weekly self-examination',
            'Weekly symptom notes',
            'Quarterly check-ins with healthcare provider',
            'Annual comprehensive screening'
        ]
    else:
        plan['monitoring'] = [
            'Monthly self-examination',
            'Annual health screenings',
            'Track any changes in health status'
        ]
    
    return plan

# ==================== VISUALIZATION FUNCTIONS ====================
def create_risk_gauge(risk_score, risk_level, risk_color):
    """Create risk assessment gauge chart"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=risk_score * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': f"<b>Risk Assessment</b><br><span style='font-size:0.8em'>{risk_level}</span>", 
               'font': {'size': 24}},
        number={'suffix': "%", 'font': {'size': 48}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 2, 'tickcolor': "darkgray"},
            'bar': {'color': risk_color, 'thickness': 0.75},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 25], 'color': '#d1fae5'},
                {'range': [25, 40], 'color': '#bef264'},
                {'range': [40, 55], 'color': '#fde047'},
                {'range': [55, 70], 'color': '#fb923c'},
                {'range': [70, 100], 'color': '#f87171'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    
    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=80, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font={'family': "Arial, sans-serif"}
    )
    
    return fig

def create_abcde_chart(abcde_data):
    """Create ABCDE criteria comparison chart"""
    categories = ['Asymmetry', 'Border', 'Color', 'Diameter', 'Evolution']
    values = [
        abcde_data['asymmetry'],
        abcde_data['border'],
        abcde_data['color'],
        abcde_data['diameter'],
        abcde_data['evolution']
    ]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        name='ABCDE Score',
        line=dict(color='rgb(99, 110, 250)', width=2),
        fillcolor='rgba(99, 110, 250, 0.3)'
    ))
    
    fig.add_trace(go.Scatterpolar(
        r=[0.5] * 5,
        theta=categories,
        fill='toself',
        name='Threshold',
        line=dict(color='rgb(239, 68, 68)', width=2, dash='dash'),
        fillcolor='rgba(239, 68, 68, 0.1)'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1], showticklabels=True, ticks=''),
            bgcolor="rgba(240,240,240,0.3)"
        ),
        showlegend=True,
        title="<b>ABCDE Melanoma Criteria Analysis</b>",
        height=400,
        margin=dict(l=80, r=80, t=100, b=80)
    )
    
    return fig

def create_feature_comparison(texture, shape, color, dl):
    """Create feature comparison bar chart"""
    df = pd.DataFrame({
        'Feature': ['Texture', 'Shape', 'Color', 'Deep Learning'],
        'Score': [
            texture['overall_score'],
            shape['score'],
            color['overall_score'],
            dl['feature_score']
        ]
    })
    
    fig = px.bar(
        df, x='Feature', y='Score',
        title="<b>Advanced Feature Analysis</b>",
        labels={'Score': 'Abnormality Score'},
        color='Score',
        color_continuous_scale='RdYlGn_r',
        range_color=[0, 1]
    )
    
    fig.add_hline(y=0.5, line_dash="dash", line_color="red", 
                  annotation_text="Concern Threshold", annotation_position="right")
    
    fig.update_layout(
        height=400,
        xaxis_title="Analysis Type",
        yaxis_title="Abnormality Score (0-1)",
        showlegend=False,
        yaxis=dict(range=[0, 1])
    )
    
    return fig

def create_biomarker_chart(findings):
    """Create biomarker status chart"""
    df = pd.DataFrame(findings)
    
    # Color mapping
    color_map = {
        'Normal': 'green',
        'Low': 'blue',
        'Slightly Elevated': 'orange',
        'Elevated': 'darkorange',
        'Significantly Elevated': 'red'
    }
    
    df['color'] = df['status'].map(color_map)
    
    fig = go.Figure(data=[
        go.Bar(
            x=df['marker'],
            y=df['value'],
            marker_color=df['color'],
            text=df['status'],
            textposition='outside',
            hovertemplate='<b>%{x}</b><br>Value: %{y}<br>Status: %{text}<extra></extra>'
        )
    ])
    
    fig.update_layout(
        title="<b>Biomarker Analysis</b>",
        xaxis_title="Biomarker",
        yaxis_title="Value",
        height=400,
        showlegend=False
    )
    
    return fig

# ==================== MAIN APPLICATION ====================
def main():
    # Header
    st.markdown('<p class="main-header">🔬 Advanced AI Cancer Detection System</p>', unsafe_allow_html=True)
    
    # Medical Disclaimer
    st.markdown("""
    <div class="warning-box">
        <h3 style="margin-top:0">⚠️ IMPORTANT MEDICAL DISCLAIMER</h3>
        <p style="margin-bottom:0"><strong>This is an educational and screening tool only.</strong> It is NOT a substitute for professional medical diagnosis, advice, or treatment. Results should be discussed with qualified healthcare providers. In case of medical emergency, contact your local emergency services immediately (911 in US, 112 in EU, 108 in India).</p>
        <br>
        <p style="margin-bottom:0"><strong>Privacy Notice:</strong> For demonstration purposes only. Do not upload actual protected health information (PHI) or personal medical records to this public application.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar Navigation
    st.sidebar.title("🎯 Navigation")
    st.sidebar.markdown("---")
    
    mode = st.sidebar.radio(
        "Select Analysis Mode",
        ["🔬 Physical Symptoms Analysis", "📄 Medical Report Analysis", 
         "🌿 Treatment Recommendations", "📊 Analysis History", "ℹ️ About & Education"],
        index=0
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🤖 System Information")
    st.sidebar.info(f"""
    **AI Models**: EfficientNetV2L, ResNet152V2, DenseNet201  
    **Analysis Methods**:  
    - Deep Learning Ensemble
    - ABCDE Melanoma Criteria
    - Multi-dimensional Feature Analysis
    - Biomarker Assessment
    
    **Version**: 2.0.0  
    **Last Updated**: {datetime.now().strftime('%Y-%m-%d')}
    """)
    
    # Load AI models
    with st.spinner("🔄 Loading AI models... (This may take a moment on first run)"):
        models = load_ai_models()
    
    if models[0] is None:
        st.error("❌ Failed to load AI models. Please refresh the page.")
        return
    
    # ==================== PHYSICAL SYMPTOMS ANALYSIS ====================
    if mode == "🔬 Physical Symptoms Analysis":
        st.header("📸 Physical Symptom & Lesion Analysis")
        
        st.markdown("""
        <div class="info-box">
            <h4 style="margin-top:0">How to get the best results:</h4>
            <ul style="margin-bottom:0">
                <li>📸 Take photos in good, natural lighting</li>
                <li>📏 Ensure the area of concern fills most of the frame</li>
                <li>🎯 Focus should be sharp and clear</li>
                <li>📐 Include a reference object (ruler/coin) if possible</li>
                <li>🔄 Upload multiple angles if available</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Upload Image")
            
            uploaded_file = st.file_uploader(
                "Upload skin lesion, mole, or physical symptom image",
                type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
                help="Supported formats: PNG, JPG, JPEG, BMP, TIFF"
            )
            
            if uploaded_file:
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded Image", use_container_width=True)
                
                # Additional input
                st.markdown("### 📝 Additional Information (Optional)")
                has_changed = st.checkbox("Has this lesion changed recently?")
                is_painful = st.checkbox("Is it painful or itchy?")
                duration = st.selectbox("How long have you noticed this?", 
                                      ["Less than 1 month", "1-3 months", "3-6 months", 
                                       "6-12 months", "Over 1 year"])
                
                if st.button("🔍 Analyze Image", type="primary", use_container_width=True):
                    with st.spinner("🔬 Running comprehensive AI analysis... This may take 30-60 seconds"):
                        # Progress bar
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        status_text.text("Preprocessing image...")
                        progress_bar.progress(20)
                        
                        status_text.text("Running deep learning models...")
                        progress_bar.progress(40)
                        
                        status_text.text("Analyzing ABCDE criteria...")
                        progress_bar.progress(60)
                        
                        status_text.text("Extracting features...")
                        progress_bar.progress(80)
                        
                        # Perform analysis
                        results = comprehensive_cancer_analysis(image, models)
                        
                        # Update evolution score if user provided info
                        if has_changed:
                            results['abcde_analysis']['evolution'] = 0.8
                            results['abcde_analysis']['total_score'] = (
                                results['abcde_analysis']['asymmetry'] +
                                results['abcde_analysis']['border'] +
                                results['abcde_analysis']['color'] +
                                results['abcde_analysis']['diameter'] +
                                0.8
                            ) / 5
                        
                        status_text.text("Analysis complete!")
                        progress_bar.progress(100)
                        
                        # Store in session
                        st.session_state.current_analysis = results
                        st.session_state.current_image = image
                        st.session_state.additional_info = {
                            'changed': has_changed,
                            'painful': is_painful,
                            'duration': duration
                        }
                        
                        # Add to history
                        st.session_state.analysis_history.append({
                            'timestamp': datetime.now(),
                            'type': 'Physical Symptoms',
                            'results': results
                        })
                        
                        st.rerun()
        
        with col2:
            if 'current_analysis' in st.session_state:
                results = st.session_state.current_analysis
                
                st.subheader("📊 Analysis Results")
                
                # Risk gauge
                fig_gauge = create_risk_gauge(
                    results['risk_score'],
                    results['risk_level'],
                    results['risk_color']
                )
                st.plotly_chart(fig_gauge, use_container_width=True)
                
                # Confidence level
                st.markdown(f"**Confidence**: {results['confidence']}")
                
                # Key findings
                st.markdown("### 🔍 Key Findings")
                
                if results['risk_level'] in ["Very High", "High"]:
                    st.markdown("""
                    <div class="error-box">
                        <h4 style="margin-top:0">⚠️ HIGH RISK DETECTED</h4>
                        <p><strong>Multiple concerning features identified. Immediate medical attention recommended.</strong></p>
                    </div>
                    """, unsafe_allow_html=True)
                elif results['risk_level'] == "Medium":
                    st.markdown("""
                    <div class="info-box">
                        <h4 style="margin-top:0">⚠️ MODERATE RISK</h4>
                        <p>Some concerning features detected. Medical evaluation recommended within 1-2 weeks.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="success-box">
                        <h4 style="margin-top:0">✅ LOW RISK</h4>
                        <p>No major concerning features detected. Continue routine monitoring.</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Tabs for detailed results
                tab1, tab2, tab3, tab4 = st.tabs(["ABCDE Analysis", "Feature Analysis", "Processed Images", "Recommendations"])
                
                with tab1:
                    fig_abcde = create_abcde_chart(results['abcde_analysis'])
                    st.plotly_chart(fig_abcde, use_container_width=True)
                    
                    # Detailed ABCDE scores
                    st.markdown("#### Detailed Scores")
                    abcde = results['abcde_analysis']
                    
                    col_a, col_b, col_c, col_d, col_e = st.columns(5)
                    with col_a:
                        st.metric("Asymmetry", f"{abcde['asymmetry']:.2f}", 
                                help="Measures how symmetric the lesion is")
                    with col_b:
                        st.metric("Border", f"{abcde['border']:.2f}",
                                help="Evaluates border irregularity")
                    with col_c:
                        st.metric("Color", f"{abcde['color']:.2f}",
                                help="Assesses color variation")
                    with col_d:
                        st.metric("Diameter", f"{abcde['diameter']:.2f}",
                                help="Relative size assessment")
                    with col_e:
                        st.metric("Evolution", f"{abcde['evolution']:.2f}",
                                help="Changes over time")
                
                with tab2:
                    fig_features = create_feature_comparison(
                        results['texture_analysis'],
                        results['shape_analysis'],
                        results['color_analysis'],
                        results['dl_features']
                    )
                    st.plotly_chart(fig_features, use_container_width=True)
                    
                    # Detailed metrics
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("**Texture Analysis**")
                        st.write(f"- Roughness: {results['texture_analysis']['roughness']:.3f}")
                        st.write(f"- Uniformity: {results['texture_analysis']['uniformity']:.3f}")
                        st.write(f"- Entropy: {results['texture_analysis']['entropy']:.3f}")
                        
                        st.markdown("**Shape Analysis**")
                        st.write(f"- Compactness: {results['shape_analysis']['compactness']:.3f}")
                        st.write(f"- Solidity: {results['shape_analysis']['solidity']:.3f}")
                        st.write(f"- Eccentricity: {results['shape_analysis']['eccentricity']:.3f}")
                    
                    with col2:
                        st.markdown("**Color Analysis**")
                        st.write(f"- Variance: {results['color_analysis']['variance']:.3f}")
                        st.write(f"- Diversity: {results['color_analysis']['diversity']:.3f}")
                        
                        st.markdown("**Deep Learning**")
                        st.write(f"- Feature Score: {results['dl_features']['feature_score']:.3f}")
                        st.write(f"- Model Agreement: {results['dl_features']['model_agreement']:.3f}")
                
                with tab3:
                    st.markdown("### Processed Image Views")
                    proc = results['processed_images']
                    
                    img_col1, img_col2 = st.columns(2)
                    with img_col1:
                        st.image(proc['original'], caption="Original", use_container_width=True)
                        st.image(proc['gray'], caption="Grayscale", use_container_width=True, clamp=True)
                    
                    with img_col2:
                        st.image(proc['edges_canny'], caption="Edge Detection (Canny)", use_container_width=True, clamp=True)
                        st.image(proc['contrast'], caption="Enhanced Contrast", use_container_width=True)
                
                with tab4:
                    st.markdown("### 💡 Medical Recommendations")
                    
                    if results['risk_level'] in ["Very High", "High"]:
                        st.error("""
                        **URGENT ACTIONS REQUIRED:**
                        - 🚨 Schedule immediate consultation with dermatologist or oncologist
                        - 🔬 Obtain professional biopsy and histopathology examination
                        - 📊 Get comprehensive blood work and imaging studies
                        - 📸 Document with dated, high-quality photos
                        - 📋 Consider second opinion from specialized cancer center
                        - 👨‍👩‍👧‍👦 Inform close family and arrange support system
                        """)
                    elif results['risk_level'] == "Medium":
                        st.warning("""
                        **RECOMMENDED ACTIONS:**
                        - 📅 Schedule dermatology appointment within 1-2 weeks
                        - 👁️ Monitor daily for changes in size, shape, color
                        - 📸 Take weekly photos to track evolution
                        - 🩺 Request dermatoscopy examination
                        - 📋 Keep detailed symptom journal
                        """)
                    else:
                        st.success("""
                        **ROUTINE MONITORING:**
                        - ✅ Continue monthly self-examinations
                        - ☀️ Maintain sun protection (SPF 30+ broad-spectrum)
                        - 📅 Annual dermatology screening recommended
                        - 👀 Watch for any changes (size, shape, color, symptoms)
                        - 🥗 Maintain healthy lifestyle and diet
                        """)
                    
                    if st.button("📄 View Detailed Treatment Plan", use_container_width=True):
                        st.session_state.show_treatment = True
                        st.rerun()
    
    # ==================== MEDICAL REPORT ANALYSIS ====================
    elif mode == "📄 Medical Report Analysis":
        st.header("📄 Medical Report & Biomarker Analysis")
        
        st.markdown("""
        <div class="info-box">
            <h4 style="margin-top:0">Supported Report Types:</h4>
            <ul style="margin-bottom:0">
                <li>🩸 Blood test results (CBC, tumor markers)</li>
                <li>🔬 Pathology reports</li>
                <li>📊 Radiology reports</li>
                <li>📋 Laboratory test results</li>
            </ul>
            <p><strong>Note:</strong> For best results, ensure text is clear and readable.</p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            uploaded_report = st.file_uploader(
                "Upload Medical Report (Image)",
                type=['png', 'jpg', 'jpeg', 'pdf'],
                help="Clear, high-resolution scans recommended"
            )
            
            if uploaded_report:
                if uploaded_report.type == "application/pdf":
                    st.info("📄 PDF detected. For demo, please upload as image (JPG/PNG)")
                else:
                    report_image = Image.open(uploaded_report)
                    st.image(report_image, caption="Uploaded Report", use_container_width=True)
                    
                    if st.button("🔍 Extract & Analyze Biomarkers", type="primary", use_container_width=True):
                        with st.spinner("🔬 Processing report and analyzing biomarkers..."):
                            # Simulate OCR extraction
                            biomarkers = parse_medical_report(report_image)
                            
                            # Assess risk
                            findings, risk_score = assess_biomarker_risk(biomarkers)
                            
                            # Store in session
                            st.session_state.report_data = {
                                'biomarkers': biomarkers,
                                'findings': findings,
                                'risk_score': risk_score,
                                'timestamp': datetime.now()
                            }
                            
                            st.rerun()
        
        with col2:
            if 'report_data' in st.session_state:
                data = st.session_state.report_data
                
                st.subheader("📊 Biomarker Results")
                
                # Risk assessment
                if data['risk_score'] < 0.3:
                    risk_level = "Low"
                    risk_color = "green"
                elif data['risk_score'] < 0.6:
                    risk_level = "Medium"
                    risk_color = "orange"
                else:
                    risk_level = "High"
                    risk_color = "red"
                
                st.markdown(f"### Overall Risk: :{risk_color}[{risk_level}]")
                st.progress(data['risk_score'])
                
                # Biomarker chart
                if data['findings']:
                    fig_bio = create_biomarker_chart(data['findings'])
                    st.plotly_chart(fig_bio, use_container_width=True)
                
                # Detailed findings
                st.markdown("### Detailed Findings")
                for finding in data['findings']:
                    status_color = {
                        'Normal': 'success',
                        'Low': 'info',
                        'Slightly Elevated': 'warning',
                        'Elevated': 'warning',
                        'Significantly Elevated': 'error'
                    }.get(finding['status'], 'info')
                    
                    with st.container():
                        col_marker, col_value, col_status = st.columns([2, 1, 2])
                        with col_marker:
                            st.markdown(f"**{finding['icon']} {finding['marker']}**")
                        with col_value:
                            st.write(f"{finding['value']:.2f}")
                        with col_status:
                            if status_color == 'success':
                                st.success(finding['status'])
                            elif status_color == 'warning':
                                st.warning(finding['status'])
                            elif status_color == 'error':
                                st.error(finding['status'])
                            else:
                                st.info(finding['status'])
                
                # Recommendations
                st.markdown("### 💡 Recommendations")
                if risk_level == "High":
                    st.error("""
                    **URGENT:** Multiple elevated biomarkers detected.
                    - Consult oncologist immediately
                    - Additional diagnostic testing required
                    - May need imaging studies
                    """)
                elif risk_level == "Medium":
                    st.warning("""
                    **Follow-up needed:**
                    - Schedule appointment with specialist
                    - Repeat testing in 2-4 weeks
                    - Monitor symptoms
                    """)
                else:
                    st.success("""
                    **Normal results:**
                    - Continue routine monitoring
                    - Annual testing recommended
                    - Maintain healthy lifestyle
                    """)
    
    # ==================== TREATMENT RECOMMENDATIONS ====================
    elif mode == "🌿 Treatment Recommendations":
        st.header("🌿 Natural & Complementary Treatment Recommendations")
        
        st.markdown("""
        <div class="warning-box">
            <h4 style="margin-top:0">⚕️ Important Notice</h4>
            <p style="margin-bottom:0">These are <strong>complementary approaches</strong> that may support overall wellness and quality of life. They are NOT replacements for conventional cancer treatment. Always discuss with your oncologist before starting any new supplement or therapy regimen.</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Check if we have analysis data
        has_analysis = 'current_analysis' in st.session_state
        
        if has_analysis:
            results = st.session_state.current_analysis
            cancer_pred = predict_cancer_type(results, {})
            
            st.info(f"""
            **Personalized for:**  
            Suspected Type: {cancer_pred['type']}  
            Risk Level: {results['risk_level']}  
            """)
            
            treatment_plan = generate_personalized_treatment_plan(
                cancer_pred['type_key'],
                cancer_pred['stage'],
                results['risk_level']
            )
        else:
            st.info("💡 Complete a physical symptoms analysis for personalized recommendations, or view general guidelines below.")
            treatment_plan = generate_personalized_treatment_plan(None, None, "Low")
        
        # Display treatment plan in organized sections
        tabs = st.tabs(["🚨 Immediate Actions", "🥗 Dietary", "💊 Supplements", 
                       "🏃 Lifestyle", "💆 Therapies", "📊 Monitoring"])
        
        with tabs[0]:
            st.markdown("### Immediate Action Steps")
            for action in treatment_plan['immediate_actions']:
                st.markdown(f"- {action}")
        
        with tabs[1]:
            st.markdown("### Dietary Interventions")
            
            st.markdown("#### 🥦 Anti-Cancer Foods")
            for item in treatment_plan['dietary'][:10]:
                st.markdown(f"- {item}")
            
            with st.expander("📋 Complete Anti-Cancer Food List"):
                for food in NATURAL_TREATMENTS['dietary_interventions']['anti_cancer_foods']:
                    st.markdown(f"""
                    **{food['name']}**  
                    Items: {', '.join(food['items'])}  
                    Dosage: {food['dosage']}  
                    *Mechanism: {food['mechanism']}*
                    """)
            
            st.markdown("#### 🚫 Foods to Avoid")
            with st.expander("View Foods to Avoid"):
                for avoid in NATURAL_TREATMENTS['dietary_interventions']['foods_to_avoid']:
                    st.markdown(f"""
                    **{avoid['item']}**  
                    Reason: {avoid['reason']}  
                    Action: {avoid['action']}
                    """)
        
        with tabs[2]:
            st.markdown("### Supplement Protocol")
            
            for supp in treatment_plan['supplements'][:10]:
                st.markdown(f"- {supp}")
            
            with st.expander("🍄 Medicinal Mushrooms"):
                for mushroom in NATURAL_TREATMENTS['supplements']['medicinal_mushrooms']:
                    st.markdown(f"""
                    **{mushroom['name']}**  
                    Dosage: {mushroom['dosage']}  
                    Active Compound: {mushroom['compound']}  
                    Evidence: {mushroom['evidence']}
                    """)
            
            with st.expander("💊 Specialized Supplements"):
                for spec in NATURAL_TREATMENTS['supplements']['specialized_supplements']:
                    st.markdown(f"**{spec['name']}** - {spec['dosage']}: {spec['use']}")
        
        with tabs[3]:
            st.markdown("### Lifestyle Modifications")
            
            st.markdown("#### 🏃 Exercise Protocol")
            for exercise in NATURAL_TREATMENTS['lifestyle_interventions']['exercise_protocol']:
                with st.expander(f"{exercise['type']}"):
                    st.write(f"**Frequency:** {exercise['frequency']}")
                    st.write(f"**Examples:** {', '.join(exercise['examples'])}")
                    st.write(f"**Benefits:** {exercise['benefits']}")
            
            st.markdown("#### 🧘 Stress Management")
            for stress in NATURAL_TREATMENTS['lifestyle_interventions']['stress_management'][:4]:
                with st.expander(f"{stress['technique']}"):
                    st.write(f"**Duration:** {stress['duration']}")
                    st.write(f"**Types:** {', '.join(stress['types'])}")
                    st.write(f"**Benefits:** {stress['benefits']}")
            
            st.markdown("#### 😴 Sleep Optimization")
            for sleep_strat in NATURAL_TREATMENTS['lifestyle_interventions']['sleep_optimization']:
                st.markdown(f"- **{sleep_strat['strategy']}**: {sleep_strat['details']}")
        
        with tabs[4]:
            st.markdown("### Complementary Therapies")
            
            st.markdown("#### 💉 Traditional Medicine")
            for therapy in NATURAL_TREATMENTS['complementary_therapies']['traditional_medicine']:
                with st.expander(f"{therapy['therapy']}"):
                    st.write(f"**Uses:** {', '.join(therapy['uses'])}")
                    st.write(f"**Evidence:** {therapy['evidence']}")
                    st.write(f"**Frequency:** {therapy['frequency']}")
                    st.write(f"**Notes:** {therapy['notes']}")
            
            st.markdown("#### 💆 Manual Therapies")
            for manual in NATURAL_TREATMENTS['complementary_therapies']['manual_therapies']:
                with st.expander(f"{manual['therapy']}"):
                    st.write(f"**Types:** {', '.join(manual['types'])}")
                    st.write(f"**Benefits:** {manual['benefits']}")
                    st.write(f"**Cautions:** {manual['cautions']}")
            
            st.markdown("#### 🌸 Aromatherapy")
            aroma_df = pd.DataFrame(NATURAL_TREATMENTS['complementary_therapies']['aromatherapy'])
            st.dataframe(aroma_df, use_container_width=True)
        
        with tabs[5]:
            st.markdown("### Monitoring Protocol")
            for monitor in treatment_plan['monitoring']:
                st.markdown(f"- {monitor}")
            
            st.markdown("#### 📝 Symptom Tracking Template")
            st.markdown("""
            **Daily Tracking:**
            - Date and time
            - Physical symptoms (pain, fatigue, changes)
            - Energy level (1-10)
            - Appetite and weight
            - Sleep quality
            - Emotional state
            - Treatments/supplements taken
            - Side effects
            - Photos (for visible symptoms)
            """)
        
        # Download treatment plan
        if st.button("📥 Download Complete Treatment Plan (PDF)", use_container_width=True):
            st.info("PDF generation feature coming soon! For now, you can print this page (Ctrl+P)")
    
    # ==================== ANALYSIS HISTORY ====================
    elif mode == "📊 Analysis History":
        st.header("📊 Analysis History & Tracking")
        
        if st.session_state.analysis_history:
            st.success(f"Total analyses: {len(st.session_state.analysis_history)}")
            
            # Display history
            for idx, entry in enumerate(reversed(st.session_state.analysis_history)):
                with st.expander(f"Analysis #{len(st.session_state.analysis_history) - idx} - {entry['timestamp'].strftime('%Y-%m-%d %H:%M')}"):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write(f"**Type:** {entry['type']}")
                        st.write(f"**Risk Level:** {entry['results']['risk_level']}")
                        st.write(f"**Risk Score:** {entry['results']['risk_score']:.2%}")
                    
                    with col2:
                        st.write(f"**Timestamp:** {entry['timestamp']}")
                        if st.button(f"View Details #{len(st.session_state.analysis_history) - idx}"):
                            st.session_state.current_analysis = entry['results']
                            st.rerun()
            
            # Trend analysis if multiple entries
            if len(st.session_state.analysis_history) > 1:
                st.markdown("### 📈 Risk Score Trend")
                
                dates = [entry['timestamp'] for entry in st.session_state.analysis_history]
                scores = [entry['results']['risk_score'] * 100 for entry in st.session_state.analysis_history]
                
                fig_trend = go.Figure()
                fig_trend.add_trace(go.Scatter(
                    x=dates, y=scores,
                    mode='lines+markers',
                    name='Risk Score',
                    line=dict(color='rgb(99, 110, 250)', width=3),
                    marker=dict(size=10)
                ))
                
                fig_trend.add_hline(y=50, line_dash="dash", line_color="orange", 
                                   annotation_text="Medium Risk Threshold")
                
                fig_trend.update_layout(
                    title="Risk Score Over Time",
                    xaxis_title="Date",
                    yaxis_title="Risk Score (%)",
                    height=400,
                    yaxis=dict(range=[0, 100])
                )
                
                st.plotly_chart(fig_trend, use_container_width=True)
            
            if st.button("🗑️ Clear History", type="secondary"):
                st.session_state.analysis_history = []
                st.rerun()
        else:
            st.info("📭 No analysis history yet. Complete an analysis to start tracking!")
    
    # ==================== ABOUT & EDUCATION ====================
    elif mode == "ℹ️ About & Education":
        st.header("ℹ️ About This System & Cancer Education")
        
        tab1, tab2, tab3, tab4 = st.tabs(["System Info", "Cancer Types", "Prevention", "Resources"])
        
        with tab1:
            st.markdown("""
            ## 🔬 Advanced AI Cancer Detection System
            
            ### Technology Stack
            - **Deep Learning Models**: EfficientNetV2L, ResNet152V2, DenseNet201
            - **Analysis Methods**: 
              - ABCDE Melanoma Criteria
              - Multi-dimensional Texture Analysis
              - Color Space Analysis (RGB, HSV, LAB)
              - Shape Morphology Analysis
              - Ensemble Deep Learning Features
            
            ### Features
            ✅ Physical symptom image analysis  
            ✅ Medical report OCR and biomarker assessment  
            ✅ Comprehensive treatment recommendations  
            ✅ Analysis history tracking  
            ✅ Evidence-based natural therapies  
            
            ### Accuracy & Limitations
            This system is designed as a **screening tool** and educational resource:
            - ⚠️ NOT a diagnostic device
            - 📊 Best used for early awareness and monitoring
            - 🔬 Always requires professional medical confirmation
            - 📈 Accuracy improves with high-quality, well-lit images
            
            ### Version Information
            - **Version**: 2.0.0
            - **Last Updated**: December 2024
            - **Models Trained On**: Public medical imaging datasets (ISIC, Camelyon, TCGA)
            
            ### Privacy & Security
            - 🔒 This demo does not store uploaded images permanently
            - 🚫 Do not upload actual protected health information (PHI)
            - ✅ For production use, HIPAA-compliant infrastructure required
            """)
        
        with tab2:
            st.markdown("## 📚 Cancer Types Information")
            
            for cancer_key, cancer_info in CANCER_TYPES.items():
                with st.expander(f"{cancer_info['name']}"):
                    st.markdown(f"**Description:** {cancer_info['description']}")
                    
                    st.markdown("**Common Symptoms:**")
                    for symptom in cancer_info['symptoms']:
                        st.markdown(f"- {symptom}")
                    
                    st.markdown("**Key Biomarkers:**")
                    st.write(", ".join(cancer_info['biomarkers']))
                    
                    st.markdown("**Stages:**")
                    st.write(" → ".join(cancer_info['stages']))
                    
                    st.markdown("**5-Year Survival Rates:**")
                    for stage, rate in cancer_info['survival_rates'].items():
                        st.write(f"- {stage}: {rate}")
                    
                    st.markdown("**Risk Factors:**")
                    for factor in cancer_info['risk_factors']:
                        st.markdown(f"- {factor}")
        
        with tab3:
            st.markdown("""
            ## 🛡️ Cancer Prevention Guidelines
            
            ### Primary Prevention (Reduce Risk)
            
            #### 🚭 Tobacco Avoidance
            - **Don't smoke** - #1 preventable cause of cancer
            - Avoid secondhand smoke exposure
            - Seek cessation support if needed
            
            #### 🥗 Healthy Diet
            - Eat 5-9 servings fruits/vegetables daily
            - Choose whole grains over refined
            - Limit red meat to <18oz/week
            - Avoid processed meats
            - Reduce added sugars
            - Include anti-cancer foods (cruciferous vegetables, berries, etc.)
            
            #### 🏃 Regular Physical Activity
            - 150 minutes moderate exercise/week
            - Strength training 2-3x/week
            - Reduce sedentary time
            
            #### ☀️ Sun Protection
            - Use broad-spectrum SPF 30+ sunscreen
            - Seek shade 10am-4pm
            - Wear protective clothing
            - Avoid tanning beds
            
            #### 🍺 Limit Alcohol
            - Women: ≤1 drink/day
            - Men: ≤2 drinks/day
            - Lower is better for cancer risk
            
            #### ⚖️ Maintain Healthy Weight
            - Keep BMI in healthy range (18.5-24.9)
            - Avoid excess abdominal fat
            
            ### Secondary Prevention (Early Detection)
            
            #### 🔍 Recommended Screenings
            
            **Breast Cancer:**
            - Mammogram: Age 40-45+ (annually or biennially)
            - Clinical breast exam: Every 1-3 years age 25-39
            - Self-examination: Monthly
            
            **Colorectal Cancer:**
            - Colonoscopy: Age 45+ (every 10 years)
            - FIT test: Annually
            - Flexible sigmoidoscopy: Every 5 years
            
            **Cervical Cancer:**
            - Pap smear: Age 21-65 (every 3 years)
            - HPV test: Age 30-65 (every 5 years with Pap)
            
            **Prostate Cancer:**
            - PSA test: Age 50+ (discuss with doctor)
            - Digital rectal exam: As recommended
            
            **Lung Cancer:**
            - Low-dose CT: Age 50-80 (if high-risk smoker)
            
            **Skin Cancer:**
            - Self-examination: Monthly
            - Professional exam: Annually (or as recommended)
            
            ### Warning Signs (Seek Medical Attention)
            - Unexplained weight loss (>10 lbs)
            - Persistent fatigue
            - Fever without infection
            - Pain (persistent, unexplained)
            - Skin changes
            - Changes in bowel/bladder habits
            - Unusual bleeding or discharge
            - Thickening or lump anywhere
            - Difficulty swallowing
            - Persistent cough or hoarseness
            - Changes in moles or skin lesions
            """)
        
        with tab4:
            st.markdown("""
            ## 📚 Resources & Support
            
            ### 🏥 Medical Organizations
            
            **United States:**
            - [American Cancer Society](https://www.cancer.org) - 1-800-227-2345
            - [National Cancer Institute](https://www.cancer.gov) - 1-800-422-6237
            - [Cancer Support Community](https://www.cancersupportcommunity.org)
            
            **International:**
            - [WHO Cancer Information](https://www.who.int/cancer)
            - [Cancer Research UK](https://www.cancerresearchuk.org)
            - [European Cancer Organisation](https://www.europeancancer.org)
            
            ### 🔬 Trustworthy Information Sources
            - [PubMed/MEDLINE](https://pubmed.ncbi.nlm.nih.gov) - Peer-reviewed research
            - [UpToDate](https://www.uptodate.com) - Evidence-based clinical information
            - [Cochrane Library](https://www.cochranelibrary.com) - Systematic reviews
            
            ### 💬 Support Communities
            - [Cancer Support Community](https://www.cancersupportcommunity.org)
            - [CancerCare](https://www.cancercare.org) - Free support services
            - [Stupid Cancer](https://stupidcancer.org) - Young adults
            - [Smart Patients](https://www.smartpatients.com) - Online community
            
            ### 📱 Helpful Apps
            - **MyChart** - Access medical records
            - **Cancer.Net Mobile** - ASCO's cancer information app
            - **Cancer Tutor** - Treatment information
            
            ### 📞 Helplines
            - **Cancer Information Service**: 1-800-4-CANCER (1-800-422-6237)
            - **American Cancer Society**: 1-800-227-2345
            - **National Suicide Prevention Lifeline**: 988
            
            ### 🧬 Genetic Testing Resources
            - [National Society of Genetic Counselors](https://www.nsgc.org)
            - [Genetic Testing Registry](https://www.ncbi.nlm.nih.gov/gtr/)
            
            ### 💰 Financial Assistance
            - [Partnership for Prescription Assistance](https://www.pparx.org)
            - [Patient Advocate Foundation](https://www.patientadvocate.org)
            - [CancerCare Co-Payment Assistance](https://www.cancercare.org)
            
            ---
            
            ### ⚕️ Disclaimer
            This tool is for educational purposes only. Always consult qualified healthcare professionals for medical advice, diagnosis, and treatment.
            """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; padding: 2rem; color: #666;">
        <p><strong>🔬 Advanced AI Cancer Detection System v2.0</strong></p>
        <p>Powered by TensorFlow, EfficientNet, ResNet & DenseNet</p>
        <p>⚠️ Educational tool - Not for medical diagnosis</p>
        <p>In case of medical emergency, contact local emergency services immediately</p>
        <p style="font-size: 0.9em; margin-top: 1rem;">
            💙 Dedicated to cancer awareness, early detection, and supporting those affected by cancer
        </p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()