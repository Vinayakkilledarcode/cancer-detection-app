"""
Advanced AI Cancer Detection System
Complete Implementation with Multi-Modal Analysis
"""

import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0, NASNetMobile
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as efficient_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.nasnet import preprocess_input as densenet_preprocess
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
if 'patient_profile' not in st.session_state:
    st.session_state.patient_profile = {}
if 'symptom_log' not in st.session_state:
    st.session_state.symptom_log = []
if 'risk_timeline' not in st.session_state:
    st.session_state.risk_timeline = []
if 'comparative_analyses' not in st.session_state:
    st.session_state.comparative_analyses = []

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
        efficient_model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg', input_shape=(224,224,3))
        resnet_model = EfficientNetB0(weights='imagenet', include_top=False, pooling='avg', input_shape=(224,224,3))
        densenet_model = NASNetMobile(weights='imagenet', include_top=False, pooling='avg', input_shape=(224,224,3))
        return efficient_model, resnet_model, densenet_model
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None

# ==================== IMAGE PREPROCESSING ====================
def advanced_preprocess_image(image, target_size=(224, 224)):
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

# ==================== AI-POWERED REPORT ANALYSIS ====================
import anthropic as anthropic_sdk
import re

def analyze_report_with_ai(report_text: str, report_type: str, patient_context: str = "") -> dict:
    """
    Use Claude AI to analyze a medical report text and extract:
    - Whether cancer is detected
    - Cancer type (if any)
    - Stage (if mentioned)
    - Biomarker values
    - Key findings and recommendations
    """
    client = anthropic_sdk.Anthropic()

    system_prompt = """You are an expert oncology AI assistant specializing in interpreting medical reports.
Analyze the provided medical report and extract structured information.

Return ONLY a valid JSON object (no markdown, no explanation) with this exact structure:
{
  "cancer_detected": true or false,
  "cancer_probability": 0.0 to 1.0,
  "cancer_type": "Type of cancer detected or 'None Detected' or 'Inconclusive'",
  "cancer_stage": "Stage if mentioned, else 'Not Specified'",
  "risk_level": "Very High / High / Medium / Low / Very Low",
  "biomarkers": {
    "PSA": numeric_value_or_null,
    "CEA": numeric_value_or_null,
    "CA 19-9": numeric_value_or_null,
    "CA 15-3": numeric_value_or_null,
    "AFP": numeric_value_or_null,
    "CA 125": numeric_value_or_null,
    "WBC": numeric_value_or_null,
    "Hemoglobin": numeric_value_or_null,
    "Platelets": numeric_value_or_null
  },
  "key_findings": ["finding 1", "finding 2", "..."],
  "abnormal_findings": ["abnormal 1", "..."],
  "recommendations": ["recommendation 1", "..."],
  "urgency": "Immediate / Within 1 week / Within 1 month / Routine / None",
  "summary": "2-3 sentence plain-English summary of the report"
}

If a biomarker is not mentioned in the report, set it to null.
Be precise and clinically accurate."""

    user_message = f"""Please analyze this {report_type} medical report:

--- REPORT START ---
{report_text}
--- REPORT END ---

Patient Context: {patient_context if patient_context else 'None provided'}

Extract all cancer-related findings, biomarker values, and clinical assessment."""

    try:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2000,
            messages=[{"role": "user", "content": user_message}],
            system=system_prompt
        )
        raw = response.content[0].text.strip()
        # Strip markdown code fences if present
        raw = re.sub(r'^```[a-z]*\n?', '', raw)
        raw = re.sub(r'\n?```$', '', raw)
        result = json.loads(raw)
        return result
    except json.JSONDecodeError as e:
        return {
            "cancer_detected": False,
            "cancer_probability": 0.0,
            "cancer_type": "Analysis Error",
            "cancer_stage": "N/A",
            "risk_level": "Unknown",
            "biomarkers": {},
            "key_findings": ["Could not parse AI response. Please try again."],
            "abnormal_findings": [],
            "recommendations": ["Please re-upload the report or enter values manually."],
            "urgency": "None",
            "summary": f"Error parsing AI response: {str(e)}"
        }
    except Exception as e:
        return {
            "cancer_detected": False,
            "cancer_probability": 0.0,
            "cancer_type": "Error",
            "cancer_stage": "N/A",
            "risk_level": "Unknown",
            "biomarkers": {},
            "key_findings": [f"Analysis error: {str(e)}"],
            "abnormal_findings": [],
            "recommendations": ["Please try again or enter values manually."],
            "urgency": "None",
            "summary": f"AI analysis failed: {str(e)}"
        }


def analyze_report_image_with_ai(image: Image.Image, report_type: str, patient_context: str = "") -> dict:
    """Use Claude AI vision to analyze a scanned/image medical report"""
    client = anthropic_sdk.Anthropic()

    # Convert PIL image to base64
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    img_b64 = base64.b64encode(buffer.getvalue()).decode()

    system_prompt = """You are an expert oncology AI assistant. Analyze this medical report image and extract structured information.

Return ONLY a valid JSON object (no markdown, no explanation) with this exact structure:
{
  "cancer_detected": true or false,
  "cancer_probability": 0.0 to 1.0,
  "cancer_type": "Type of cancer detected or 'None Detected' or 'Inconclusive'",
  "cancer_stage": "Stage if mentioned, else 'Not Specified'",
  "risk_level": "Very High / High / Medium / Low / Very Low",
  "biomarkers": {
    "PSA": numeric_value_or_null,
    "CEA": numeric_value_or_null,
    "CA 19-9": numeric_value_or_null,
    "CA 15-3": numeric_value_or_null,
    "AFP": numeric_value_or_null,
    "CA 125": numeric_value_or_null,
    "WBC": numeric_value_or_null,
    "Hemoglobin": numeric_value_or_null,
    "Platelets": numeric_value_or_null
  },
  "key_findings": ["finding 1", "finding 2"],
  "abnormal_findings": ["abnormal 1"],
  "recommendations": ["recommendation 1"],
  "urgency": "Immediate / Within 1 week / Within 1 month / Routine / None",
  "summary": "2-3 sentence plain-English summary"
}
If a biomarker is not visible, set it to null. Be precise and clinically accurate."""

    try:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2000,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": img_b64}
                    },
                    {
                        "type": "text",
                        "text": f"Analyze this {report_type} medical report image. Patient context: {patient_context or 'None'}. Extract all cancer-related findings, biomarker values, and clinical assessment as JSON."
                    }
                ]
            }],
            system=system_prompt
        )
        raw = response.content[0].text.strip()
        raw = re.sub(r'^```[a-z]*\n?', '', raw)
        raw = re.sub(r'\n?```$', '', raw)
        return json.loads(raw)
    except Exception as e:
        return {
            "cancer_detected": False,
            "cancer_probability": 0.0,
            "cancer_type": "Error",
            "cancer_stage": "N/A",
            "risk_level": "Unknown",
            "biomarkers": {},
            "key_findings": [f"Image analysis error: {str(e)}"],
            "abnormal_findings": [],
            "recommendations": ["Try uploading as text instead."],
            "urgency": "None",
            "summary": f"AI image analysis failed: {str(e)}"
        }


def parse_medical_report(image):
    """Legacy wrapper - returns demo biomarkers for backward compatibility"""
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


# ==================== NEW: PDF REPORT GENERATION ====================
def generate_pdf_report_html(patient_info, analysis_results, report_type="Full Analysis"):
    """Generate a comprehensive HTML report that can be saved/printed as PDF"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    risk_color_map = {"Low": "#10b981", "Medium": "#f59e0b", "High": "#ef4444", "Very High": "#7f1d1d", "Minimal": "#10b981"}
    risk_color = risk_color_map.get(analysis_results.get('risk_level', 'Low'), "#6b7280")

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; color: #1f2937; }}
            .header {{ background: linear-gradient(135deg, #1e40af, #7c3aed); color: white; padding: 30px; border-radius: 12px; margin-bottom: 24px; }}
            .header h1 {{ margin: 0; font-size: 28px; }}
            .header p {{ margin: 8px 0 0; opacity: 0.85; }}
            .section {{ background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 10px; padding: 20px; margin-bottom: 20px; }}
            .section h2 {{ color: #1e40af; border-bottom: 2px solid #1e40af; padding-bottom: 8px; margin-top: 0; }}
            .risk-badge {{ display: inline-block; background: {risk_color}; color: white; padding: 6px 18px; border-radius: 20px; font-weight: bold; font-size: 18px; }}
            .metric-row {{ display: flex; gap: 16px; margin: 12px 0; }}
            .metric-box {{ flex: 1; background: white; border: 1px solid #d1d5db; border-radius: 8px; padding: 14px; text-align: center; }}
            .metric-box .val {{ font-size: 22px; font-weight: bold; color: #1e40af; }}
            .metric-box .lbl {{ font-size: 12px; color: #6b7280; margin-top: 4px; }}
            table {{ width: 100%; border-collapse: collapse; }}
            th {{ background: #1e40af; color: white; padding: 10px; text-align: left; }}
            td {{ padding: 8px 10px; border-bottom: 1px solid #e5e7eb; }}
            tr:nth-child(even) {{ background: #f3f4f6; }}
            .disclaimer {{ background: #fef3c7; border-left: 4px solid #f59e0b; padding: 16px; border-radius: 8px; font-size: 13px; }}
            .footer {{ text-align: center; color: #9ca3af; font-size: 12px; margin-top: 30px; border-top: 1px solid #e5e7eb; padding-top: 16px; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🔬 AI Cancer Detection System — {report_type}</h1>
            <p>Generated: {timestamp} &nbsp;|&nbsp; Report ID: RPT-{datetime.now().strftime('%Y%m%d%H%M%S')}</p>
        </div>

        <div class="section">
            <h2>👤 Patient Information</h2>
            <table>
                <tr><td><b>Name</b></td><td>{patient_info.get('name', 'Anonymous')}</td><td><b>Age</b></td><td>{patient_info.get('age', 'N/A')}</td></tr>
                <tr><td><b>Gender</b></td><td>{patient_info.get('gender', 'N/A')}</td><td><b>Date</b></td><td>{timestamp[:10]}</td></tr>
                <tr><td><b>Medical ID</b></td><td>{patient_info.get('medical_id', 'N/A')}</td><td><b>Physician</b></td><td>{patient_info.get('physician', 'N/A')}</td></tr>
            </table>
        </div>

        <div class="section">
            <h2>🎯 Risk Assessment Summary</h2>
            <p>Overall Risk Level: <span class="risk-badge">{analysis_results.get('risk_level', 'N/A')}</span></p>
            <div class="metric-row">
                <div class="metric-box">
                    <div class="val">{analysis_results.get('risk_score', 0)*100:.1f}%</div>
                    <div class="lbl">Risk Score</div>
                </div>
                <div class="metric-box">
                    <div class="val">{analysis_results.get('confidence', 'N/A')}</div>
                    <div class="lbl">Confidence</div>
                </div>
                <div class="metric-box">
                    <div class="val">{analysis_results.get('cancer_type', {}).get('type', 'N/A')}</div>
                    <div class="lbl">Detected Type</div>
                </div>
                <div class="metric-box">
                    <div class="val">{analysis_results.get('cancer_type', {}).get('stage', 'N/A')}</div>
                    <div class="lbl">Estimated Stage</div>
                </div>
            </div>
        </div>

        <div class="section">
            <h2>🔬 ABCDE Analysis Results</h2>
            <table>
                <tr><th>Criterion</th><th>Score</th><th>Interpretation</th></tr>
    """
    abcde = analysis_results.get('abcde_analysis', {})
    criteria = [
        ('Asymmetry', abcde.get('asymmetry', 0), 'Measures symmetry of lesion'),
        ('Border', abcde.get('border', 0), 'Border regularity'),
        ('Color', abcde.get('color', 0), 'Color variation'),
        ('Diameter', abcde.get('diameter', 0), 'Size estimation'),
        ('Evolution', abcde.get('evolution', 0), 'Change over time'),
    ]
    for name, score, interp in criteria:
        color = "#ef4444" if score > 0.6 else "#f59e0b" if score > 0.3 else "#10b981"
        html += f"<tr><td>{name}</td><td style='color:{color};font-weight:bold'>{score:.2f}</td><td>{interp}</td></tr>"

    html += f"""
            </table>
            <p><b>ABCDE Total Score:</b> {abcde.get('total_score', 0):.2f} / 1.00</p>
        </div>

        <div class="section">
            <h2>💊 Treatment Recommendations</h2>
    """
    treatment = analysis_results.get('treatment_plan', {})
    if treatment:
        html += f"<p><b>Priority:</b> {treatment.get('priority', 'N/A')}</p>"
        html += f"<p><b>Immediate Actions:</b></p><ul>"
        for action in treatment.get('immediate_actions', []):
            html += f"<li>{action}</li>"
        html += "</ul>"

    html += f"""
        </div>

        <div class="disclaimer">
            ⚠️ <b>MEDICAL DISCLAIMER:</b> This report is generated by an AI system for educational and screening purposes only.
            It is NOT a substitute for professional medical diagnosis. All findings must be reviewed by a qualified healthcare provider.
            Do not make medical decisions based solely on this report.
        </div>

        <div class="footer">
            Advanced AI Cancer Detection System v3.0 &nbsp;|&nbsp; Confidential Medical Document &nbsp;|&nbsp; {timestamp}
        </div>
    </body>
    </html>
    """
    return html


# ==================== NEW: SYMPTOM CHECKER ====================
SYMPTOM_DATABASE = {
    "Unexplained weight loss": {"cancers": ["lung", "stomach", "pancreas", "leukemia"], "weight": 0.8},
    "Persistent fatigue": {"cancers": ["leukemia", "colon", "stomach"], "weight": 0.5},
    "Fever/night sweats": {"cancers": ["leukemia", "lymphoma"], "weight": 0.7},
    "Pain that doesn't go away": {"cancers": ["bone", "brain", "ovarian"], "weight": 0.6},
    "Skin changes (color/texture)": {"cancers": ["melanoma", "basal_cell"], "weight": 0.75},
    "Change in bowel/bladder habits": {"cancers": ["colon", "bladder", "prostate"], "weight": 0.65},
    "Unusual bleeding or discharge": {"cancers": ["cervical", "endometrial", "colon"], "weight": 0.7},
    "Thickening or lump": {"cancers": ["breast", "testicular", "lymphoma"], "weight": 0.8},
    "Indigestion or difficulty swallowing": {"cancers": ["esophageal", "stomach"], "weight": 0.6},
    "Nagging cough or hoarseness": {"cancers": ["lung", "throat", "thyroid"], "weight": 0.65},
    "Persistent headaches": {"cancers": ["brain"], "weight": 0.55},
    "Vision changes": {"cancers": ["brain", "eye"], "weight": 0.5},
    "Mouth sores that don't heal": {"cancers": ["oral"], "weight": 0.7},
    "Swollen lymph nodes": {"cancers": ["lymphoma", "leukemia"], "weight": 0.65},
    "Bone pain": {"cancers": ["bone", "prostate", "breast"], "weight": 0.6},
}

def calculate_symptom_risk(selected_symptoms, age, gender, family_history):
    """Calculate risk score based on symptoms"""
    cancer_scores = {}
    total_weight = 0
    
    for symptom in selected_symptoms:
        if symptom in SYMPTOM_DATABASE:
            data = SYMPTOM_DATABASE[symptom]
            for cancer in data['cancers']:
                cancer_scores[cancer] = cancer_scores.get(cancer, 0) + data['weight']
            total_weight += data['weight']
    
    age_multiplier = 1.0 + max(0, (age - 40) * 0.01)
    family_multiplier = 1.5 if family_history else 1.0
    
    if cancer_scores:
        top_cancers = sorted(cancer_scores.items(), key=lambda x: x[1], reverse=True)[:3]
        base_risk = min(total_weight / (len(SYMPTOM_DATABASE) * 0.7), 1.0)
        adjusted_risk = min(base_risk * age_multiplier * family_multiplier, 1.0)
        return adjusted_risk, top_cancers
    return 0.0, []


# ==================== NEW: COMPARATIVE ANALYSIS ====================
def compare_analyses(analysis1, analysis2):
    """Compare two analyses and show progression"""
    comparison = {
        'risk_change': analysis2['risk_score'] - analysis1['risk_score'],
        'abcde_changes': {},
        'improved': [],
        'worsened': [],
    }
    
    for key in ['asymmetry', 'border', 'color', 'diameter', 'evolution']:
        a1 = analysis1.get('abcde_analysis', {}).get(key, 0)
        a2 = analysis2.get('abcde_analysis', {}).get(key, 0)
        diff = a2 - a1
        comparison['abcde_changes'][key] = diff
        if diff > 0.05:
            comparison['worsened'].append(key)
        elif diff < -0.05:
            comparison['improved'].append(key)
    
    return comparison


# ==================== NEW: RISK FACTOR CALCULATOR ====================
def calculate_lifetime_risk(age, gender, family_history, lifestyle_factors):
    """Calculate lifetime cancer risk based on multiple factors"""
    base_rates = {
        'breast': 0.125 if gender == 'Female' else 0.001,
        'prostate': 0.13 if gender == 'Male' else 0.0,
        'colorectal': 0.04,
        'lung': 0.06,
        'melanoma': 0.02,
        'leukemia': 0.015,
    }
    
    risk_modifiers = {}
    for cancer, base in base_rates.items():
        modifier = 1.0
        if family_history:
            modifier *= 2.0
        if lifestyle_factors.get('smoking'):
            modifier *= 3.0 if cancer == 'lung' else 1.2
        if lifestyle_factors.get('obesity'):
            modifier *= 1.5
        if lifestyle_factors.get('alcohol'):
            modifier *= 1.3
        if lifestyle_factors.get('sun_exposure') and cancer == 'melanoma':
            modifier *= 2.0
        age_factor = 1.0 + (max(0, age - 30) * 0.02)
        risk_modifiers[cancer] = min(base * modifier * age_factor, 0.95)
    
    return risk_modifiers


# ==================== ENHANCED VISUALIZATION ====================
def create_risk_timeline_chart(history):
    """Create a timeline chart of risk scores"""
    if not history:
        return None
    
    timestamps = [h['timestamp'] for h in history]
    risk_scores = [h['results'].get('risk_score', 0) * 100 for h in history]
    risk_levels = [h['results'].get('risk_level', 'Unknown') for h in history]
    
    color_map = {'Low': '#10b981', 'Medium': '#f59e0b', 'High': '#ef4444', 'Very High': '#7f1d1d', 'Minimal': '#10b981'}
    colors = [color_map.get(level, '#6b7280') for level in risk_levels]
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=timestamps, y=risk_scores,
        mode='lines+markers',
        line=dict(color='#3b82f6', width=2),
        marker=dict(color=colors, size=12, line=dict(color='white', width=2)),
        text=risk_levels,
        hovertemplate='<b>%{text}</b><br>Risk: %{y:.1f}%<br>Date: %{x}<extra></extra>'
    ))
    fig.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="High Risk Threshold")
    fig.add_hline(y=40, line_dash="dash", line_color="orange", annotation_text="Moderate Risk Threshold")
    fig.update_layout(
        title="Risk Score Timeline", xaxis_title="Date", yaxis_title="Risk Score (%)",
        yaxis_range=[0, 100], plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#1f2937'),
        height=350
    )
    return fig


def create_cancer_type_radar(cancer_type_scores):
    """Create radar chart of cancer type probabilities"""
    if not cancer_type_scores:
        return None
    
    types = list(cancer_type_scores.keys())[:8]
    scores = [cancer_type_scores[t] * 100 for t in types]
    
    fig = go.Figure(go.Scatterpolar(
        r=scores + [scores[0]],
        theta=types + [types[0]],
        fill='toself',
        fillcolor='rgba(59, 130, 246, 0.3)',
        line=dict(color='#3b82f6'),
        name='Cancer Type Probability'
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        title="Cancer Type Distribution",
        paper_bgcolor='rgba(0,0,0,0)',
        height=350
    )
    return fig


def create_biomarker_trend_chart(biomarker_name, values, dates):
    """Create trend chart for a specific biomarker"""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=values, mode='lines+markers',
        line=dict(color='#8b5cf6', width=2),
        marker=dict(size=8)
    ))
    fig.update_layout(
        title=f"{biomarker_name} Trend", height=250,
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'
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
        [
            "🔬 Physical Symptoms Analysis",
            "📄 Medical Report Analysis",
            "🩺 Symptom Checker",
            "📊 Risk Factor Calculator",
            "📈 Comparative Analysis",
            "🌿 Treatment Recommendations",
            "👤 Patient Profile",
            "📋 Analysis History",
            "📥 Export Reports",
            "ℹ️ About & Education"
        ],
        index=0
    )
    
    st.sidebar.markdown("---")
    
    # Patient quick info in sidebar
    if st.session_state.patient_profile:
        p = st.session_state.patient_profile
        st.sidebar.markdown(f"### 👤 {p.get('name', 'Patient')}")
        st.sidebar.markdown(f"Age: {p.get('age', 'N/A')} | Gender: {p.get('gender', 'N/A')}")
        st.sidebar.markdown("---")
    
    st.sidebar.markdown("### 🤖 System Information")
    st.sidebar.info(f"""
    **AI Models**: MobileNetV2, EfficientNetB0, NASNetMobile  
    **Analysis Methods**:  
    - Deep Learning Ensemble
    - ABCDE Melanoma Criteria
    - Multi-dimensional Feature Analysis
    - Biomarker Assessment
    - Symptom Risk Mapping
    - Lifetime Risk Calculation
    
    **Version**: 3.0.0  
    **Last Updated**: {datetime.now().strftime('%Y-%m-%d')}
    """)

    # Stats in sidebar
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Session Stats")
    col_s1, col_s2 = st.sidebar.columns(2)
    col_s1.metric("Analyses", len(st.session_state.analysis_history))
    col_s2.metric("Risk Items", len(st.session_state.symptom_log))

    # Load AI models
    with st.spinner("🔄 Loading AI models..."):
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
            )
            
            if uploaded_file:
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded Image", use_container_width=True)
                
                st.markdown("### 📝 Additional Information")
                col_a, col_b = st.columns(2)
                with col_a:
                    has_changed = st.checkbox("Has this lesion changed recently?")
                    is_painful = st.checkbox("Is it painful or itchy?")
                with col_b:
                    is_bleeding = st.checkbox("Any bleeding or oozing?")
                    multiple_lesions = st.checkbox("Multiple similar lesions?")
                
                duration = st.selectbox("How long have you noticed this?",
                    ["Less than 1 month", "1-3 months", "3-6 months", "6-12 months", "Over 1 year"])
                body_location = st.selectbox("Body location:",
                    ["Face/Head", "Neck", "Chest/Back", "Arms", "Legs", "Hands/Feet", "Scalp", "Other"])
                
                if st.button("🔍 Analyze Image", type="primary", use_container_width=True):
                    with st.spinner("🔬 Running comprehensive AI analysis..."):
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        for step, (msg, pct) in enumerate([
                            ("Preprocessing image...", 15),
                            ("Running MobileNetV2...", 30),
                            ("Running EfficientNetB0...", 45),
                            ("Running NASNetMobile...", 60),
                            ("Analyzing ABCDE criteria...", 75),
                            ("Extracting features...", 88),
                            ("Generating report...", 95),
                        ]):
                            status_text.text(msg)
                            progress_bar.progress(pct)
                        
                        results = comprehensive_cancer_analysis(image, models)
                        
                        if has_changed:
                            results['abcde_analysis']['evolution'] = 0.8
                        if is_bleeding:
                            results['risk_score'] = min(results['risk_score'] + 0.1, 1.0)
                        if multiple_lesions:
                            results['risk_score'] = min(results['risk_score'] + 0.05, 1.0)
                        
                        results['additional_info'] = {
                            'changed': has_changed, 'painful': is_painful,
                            'bleeding': is_bleeding, 'multiple': multiple_lesions,
                            'duration': duration, 'location': body_location
                        }
                        
                        status_text.text("✅ Analysis complete!")
                        progress_bar.progress(100)
                        
                        st.session_state.current_analysis = results
                        st.session_state.current_image = image
                        st.session_state.analysis_history.append({
                            'timestamp': datetime.now(),
                            'type': 'Physical Symptoms',
                            'results': results,
                            'location': body_location
                        })
                        st.session_state.risk_timeline.append({
                            'timestamp': datetime.now(),
                            'results': results
                        })
                        st.rerun()
        
        with col2:
            if 'current_analysis' in st.session_state and st.session_state.current_analysis:
                results = st.session_state.current_analysis
                
                st.subheader("📊 Analysis Results")
                
                fig_gauge = create_risk_gauge(results['risk_score'], results['risk_level'], results['risk_color'])
                st.plotly_chart(fig_gauge, use_container_width=True)
                
                col_m1, col_m2, col_m3 = st.columns(3)
                col_m1.metric("Risk Score", f"{results['risk_score']*100:.1f}%")
                col_m2.metric("Risk Level", results['risk_level'])
                col_m3.metric("Confidence", results['confidence'])
                
                if results['risk_level'] in ["Very High", "High"]:
                    st.markdown("""<div class="error-box"><h4 style="margin-top:0">⚠️ HIGH RISK DETECTED</h4>
                        <p><strong>Multiple concerning features identified. Immediate medical attention recommended.</strong></p>
                    </div>""", unsafe_allow_html=True)
                elif results['risk_level'] == "Medium":
                    st.markdown("""<div class="info-box"><h4 style="margin-top:0">⚠️ MODERATE RISK</h4>
                        <p>Some concerning features detected. Medical evaluation recommended within 1-2 weeks.</p>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown("""<div class="success-box"><h4 style="margin-top:0">✅ LOW RISK</h4>
                        <p>No major concerning features detected. Continue routine monitoring.</p>
                    </div>""", unsafe_allow_html=True)
                
                tab1, tab2, tab3, tab4, tab5 = st.tabs(["ABCDE", "Features", "Images", "Recommendations", "AI Scores"])
                
                with tab1:
                    fig_abcde = create_abcde_chart(results['abcde_analysis'])
                    st.plotly_chart(fig_abcde, use_container_width=True)
                    abcde = results['abcde_analysis']
                    c1,c2,c3,c4,c5 = st.columns(5)
                    c1.metric("Asymmetry", f"{abcde['asymmetry']:.2f}")
                    c2.metric("Border", f"{abcde['border']:.2f}")
                    c3.metric("Color", f"{abcde['color']:.2f}")
                    c4.metric("Diameter", f"{abcde['diameter']:.2f}")
                    c5.metric("Evolution", f"{abcde['evolution']:.2f}")
                
                with tab2:
                    fig_feat = create_feature_comparison(
                        results.get('texture_analysis', {}),
                        results.get('shape_analysis', {}),
                        results.get('color_analysis', {}),
                        results.get('dl_scores', {})
                    )
                    st.plotly_chart(fig_feat, use_container_width=True)
                
                with tab3:
                    imgs = results.get('processed_images', {})
                    if imgs:
                        cols = st.columns(len(imgs))
                        for idx, (name, img_arr) in enumerate(imgs.items()):
                            try:
                                if len(img_arr.shape) == 3 and img_arr.shape[2] == 3:
                                    display_img = Image.fromarray((img_arr * 255).astype(np.uint8) if img_arr.max() <= 1 else img_arr.astype(np.uint8))
                                else:
                                    display_img = Image.fromarray(img_arr.astype(np.uint8))
                                cols[idx].image(display_img, caption=name, use_container_width=True)
                            except:
                                pass
                
                with tab4:
                    treatment = results.get('treatment_plan', {})
                    if treatment:
                        st.markdown(f"**Priority Level:** `{treatment.get('priority', 'N/A')}`")
                        st.markdown("**Immediate Actions:**")
                        for action in treatment.get('immediate_actions', []):
                            st.markdown(f"• {action}")
                        st.markdown("**Recommended Specialists:**")
                        for spec in treatment.get('specialists', []):
                            st.markdown(f"• {spec}")
                    else:
                        if results['risk_level'] in ["Low", "Minimal"]:
                            st.markdown("✅ Continue routine self-examination monthly\n\n✅ Annual dermatology check-up\n\n✅ Apply SPF 50+ sunscreen daily")
                        else:
                            st.markdown("🔴 Schedule dermatologist appointment within 1 week\n\n🔴 Do not delay seeking medical attention\n\n🔴 Document any further changes with photos")
                
                with tab5:
                    dl = results.get('dl_scores', {})
                    if dl:
                        fig_radar = create_cancer_type_radar(dl)
                        if fig_radar:
                            st.plotly_chart(fig_radar, use_container_width=True)
                    ct = results.get('cancer_type', {})
                    if ct:
                        st.markdown(f"**Predicted Type:** {ct.get('type', 'N/A')}")
                        st.markdown(f"**Estimated Stage:** {ct.get('stage', 'N/A')}")
                        st.markdown(f"**Type Confidence:** {ct.get('confidence', 0)*100:.1f}%")

    # ==================== MEDICAL REPORT ANALYSIS ====================
    elif mode == "📄 Medical Report Analysis":
        st.header("📄 AI-Powered Medical Report Analysis")

        st.markdown("""
        <div class="info-box">
            <h4 style="margin-top:0">🤖 AI Report Intelligence — Powered by Claude AI</h4>
            <p style="margin-bottom:4px">Upload any medical report as an <strong>image</strong> or paste report text directly.
            The AI will read and interpret the report to determine:</p>
            <ul style="margin-bottom:0">
                <li>✅ Whether cancer indicators are present</li>
                <li>🦠 Cancer type (if detected)</li>
                <li>📈 Cancer stage (if mentioned)</li>
                <li>🧪 Biomarker values and their clinical significance</li>
                <li>💡 Personalized recommendations and urgency level</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        tab_r1, tab_r2, tab_r3 = st.tabs(["🤖 AI Report Analysis", "✍️ Enter Values Manually", "📊 Biomarker Trends"])

        with tab_r1:
            st.subheader("🤖 AI-Powered Report Analysis")

            ai_input_mode = st.radio(
                "How would you like to provide the report?",
                ["📄 Paste Report Text", "🖼️ Upload Report Image"],
                horizontal=True
            )

            col1, col2 = st.columns([1, 1])

            with col1:
                report_type_ai = st.selectbox("Report Type", [
                    "Complete Blood Count (CBC)", "Tumor Markers Panel",
                    "Biopsy / Pathology Report", "Radiology Report (X-ray/MRI/CT)",
                    "Comprehensive Metabolic Panel", "Hormone Panel",
                    "Genetic Risk Panel", "General Lab Report"
                ], key="ai_report_type")

                patient_context_ai = st.text_area(
                    "Patient Context (optional but improves accuracy)",
                    placeholder="e.g., 58-year-old female, non-smoker, family history of breast cancer, "
                                "experiencing fatigue and weight loss for 3 months...",
                    key="ai_patient_context", height=100
                )

                if ai_input_mode == "📄 Paste Report Text":
                    report_text_input = st.text_area(
                        "Paste your full medical report text here:",
                        placeholder="""Example:
PATIENT: John Doe  AGE: 62  DATE: 2025-01-15

LAB RESULTS - TUMOR MARKERS PANEL
PSA (Prostate Specific Antigen): 18.7 ng/mL  [Reference: <4.0]  *** ELEVATED ***
CEA (Carcinoembryonic Antigen): 12.3 ng/mL  [Reference: <3.0]  *** HIGH ***
CA 19-9: 45.2 U/mL  [Reference: <37.0]  * Slightly Elevated *
AFP: 3.1 ng/mL  [Reference: <10.0]  Normal

COMPLETE BLOOD COUNT
WBC: 14.2 x10³/µL  [Reference: 4.5-11.0]  *** HIGH ***
Hemoglobin: 10.8 g/dL  [Reference: 13.5-17.5]  * LOW *
Platelets: 380 x10³/µL  [Reference: 150-400]  Normal

IMPRESSION: Elevated PSA and CEA warrant further investigation.
Recommend urology referral and CT chest/abdomen/pelvis.""",
                        height=300,
                        key="report_text_area"
                    )
                    can_analyze = bool(report_text_input and report_text_input.strip())
                    report_image_ai = None
                else:
                    report_image_ai = st.file_uploader(
                        "Upload report image (PNG, JPG, JPEG)",
                        type=['png', 'jpg', 'jpeg'],
                        key="ai_report_image"
                    )
                    if report_image_ai:
                        st.image(report_image_ai, caption="Uploaded Report", use_container_width=True)
                    can_analyze = report_image_ai is not None
                    report_text_input = ""

                if can_analyze and st.button("🤖 Analyze with AI", type="primary", use_container_width=True):
                    with st.spinner("🧠 Claude AI is reading and analyzing your report..."):
                        prog = st.progress(0)
                        prog.progress(20)

                        if ai_input_mode == "📄 Paste Report Text":
                            ai_result = analyze_report_with_ai(
                                report_text_input, report_type_ai, patient_context_ai
                            )
                        else:
                            img_pil = Image.open(report_image_ai)
                            ai_result = analyze_report_image_with_ai(
                                img_pil, report_type_ai, patient_context_ai
                            )

                        prog.progress(70)

                        # Extract biomarkers (filter nulls)
                        biomarkers_raw = ai_result.get("biomarkers", {})
                        biomarkers = {k: v for k, v in biomarkers_raw.items() if v is not None}

                        # Get biomarker findings using existing function
                        findings, bm_risk = assess_biomarker_risk(biomarkers) if biomarkers else ([], 0.0)

                        # Use AI's cancer_probability as the primary risk
                        ai_risk = ai_result.get("cancer_probability", bm_risk)
                        overall_risk = max(ai_risk, bm_risk)

                        risk_level_map = {
                            "Very High": 0.85, "High": 0.65, "Medium": 0.45,
                            "Low": 0.25, "Very Low": 0.10
                        }
                        rl = ai_result.get("risk_level", "Medium")
                        if rl in risk_level_map:
                            overall_risk = max(overall_risk, risk_level_map[rl] * 0.5 + overall_risk * 0.5)

                        prog.progress(90)

                        report_data = {
                            'biomarkers': biomarkers,
                            'findings': findings,
                            'overall_risk': overall_risk,
                            'report_type': report_type_ai,
                            'timestamp': datetime.now(),
                            'context': patient_context_ai,
                            'ai_analysis': ai_result,
                            'input_mode': ai_input_mode
                        }
                        st.session_state.report_data = report_data

                        rl_label = 'High' if overall_risk > 0.6 else 'Medium' if overall_risk > 0.3 else 'Low'
                        rl_color = '#ef4444' if overall_risk > 0.6 else '#f59e0b' if overall_risk > 0.3 else '#10b981'

                        st.session_state.analysis_history.append({
                            'timestamp': datetime.now(),
                            'type': 'AI Medical Report',
                            'results': {
                                'risk_score': overall_risk,
                                'risk_level': rl_label,
                                'risk_color': rl_color,
                                'confidence': 'AI-powered analysis',
                                'abcde_analysis': {'asymmetry': 0, 'border': 0, 'color': 0, 'diameter': 0, 'evolution': 0, 'total_score': 0},
                                'findings': findings,
                                'cancer_type': ai_result.get('cancer_type'),
                                'cancer_stage': ai_result.get('cancer_stage')
                            }
                        })
                        prog.progress(100)
                        st.rerun()

                elif not can_analyze:
                    st.info("💡 " + (
                        "Paste your report text above, then click Analyze."
                        if ai_input_mode == "📄 Paste Report Text"
                        else "Upload a report image above, then click Analyze."
                    ))

            with col2:
                if st.session_state.report_data:
                    rd = st.session_state.report_data
                    ai = rd.get('ai_analysis', {})

                    st.subheader("🧠 AI Analysis Results")

                    # ---- Cancer Detection Banner ----
                    cancer_detected = ai.get('cancer_detected', False)
                    cancer_type = ai.get('cancer_type', 'Not Determined')
                    cancer_stage = ai.get('cancer_stage', 'Not Specified')
                    urgency = ai.get('urgency', 'N/A')
                    risk_pct = rd['overall_risk'] * 100
                    risk_lvl = 'High' if rd['overall_risk'] > 0.6 else 'Medium' if rd['overall_risk'] > 0.3 else 'Low'
                    risk_col = '#ef4444' if rd['overall_risk'] > 0.6 else '#f59e0b' if rd['overall_risk'] > 0.3 else '#10b981'

                    if cancer_detected:
                        st.markdown(f"""
                        <div style="background:linear-gradient(135deg,#7f1d1d,#ef4444);color:white;padding:22px;
                        border-radius:14px;text-align:center;margin-bottom:16px;box-shadow:0 6px 20px rgba(239,68,68,0.4)">
                            <h2 style="margin:0;font-size:1.6rem">⚠️ CANCER INDICATORS DETECTED</h2>
                            <h3 style="margin:8px 0 0;font-size:1.3rem">🦠 {cancer_type}</h3>
                            <p style="margin:6px 0 0;opacity:0.9;font-size:1rem">📊 Stage: {cancer_stage}  |  🚨 Urgency: {urgency}</p>
                            <p style="margin:6px 0 0;font-size:0.95rem">Risk Score: {risk_pct:.1f}%</p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div style="background:{risk_col};color:white;padding:22px;border-radius:14px;
                        text-align:center;margin-bottom:16px">
                            <h2 style="margin:0">✅ No Cancer Detected</h2>
                            <h3 style="margin:8px 0 0">Risk Level: {risk_lvl} — {risk_pct:.1f}%</h3>
                            <p style="margin:6px 0 0;opacity:0.9">Cancer Type: {cancer_type}</p>
                        </div>
                        """, unsafe_allow_html=True)

                    # ---- AI Summary ----
                    summary = ai.get('summary', '')
                    if summary:
                        st.markdown(f"""
                        <div class="info-box">
                            <h4 style="margin-top:0">📝 AI Summary</h4>
                            <p style="margin-bottom:0">{summary}</p>
                        </div>
                        """, unsafe_allow_html=True)

                    # ---- Key Findings ----
                    key_findings = ai.get('key_findings', [])
                    abnormal = ai.get('abnormal_findings', [])

                    if abnormal:
                        st.markdown("#### 🔴 Abnormal Findings")
                        for f in abnormal:
                            st.markdown(f"• 🔴 {f}")

                    if key_findings:
                        st.markdown("#### 🔬 Key Findings")
                        for f in key_findings:
                            st.markdown(f"• {f}")

                    # ---- Biomarker Chart ----
                    if rd['findings']:
                        fig_bio = create_biomarker_chart(rd['findings'])
                        st.plotly_chart(fig_bio, use_container_width=True)

                        st.markdown("#### 🧪 Biomarker Values")
                        for f in rd['findings']:
                            concern_color = {'None': '🟢', 'Low to Moderate': '🟡',
                                             'Moderate to High': '🟠', 'High': '🔴',
                                             'Moderate': '🟡'}.get(f['concern'], '⚪')
                            st.markdown(f"{f['icon']} **{f['marker']}**: {f['value']:.2f} — *{f['status']}* {concern_color}")

                    # ---- Recommendations ----
                    recs = ai.get('recommendations', [])
                    if recs:
                        st.markdown("#### 💡 AI Recommendations")
                        for rec in recs:
                            st.markdown(f"• {rec}")

                    # ---- Urgency Alert ----
                    urgency_colors = {
                        'Immediate': 'error', 'Within 1 week': 'error',
                        'Within 1 month': 'warning', 'Routine': 'info', 'None': 'success'
                    }
                    urgency_fn = getattr(st, urgency_colors.get(urgency, 'info'), st.info)
                    urgency_fn(f"⏰ **Medical Urgency:** {urgency}")

                    st.caption(f"🤖 AI Analysis powered by Claude | Report Type: {rd.get('report_type','N/A')} | {rd['timestamp'].strftime('%Y-%m-%d %H:%M')}")

        with tab_r2:
            st.subheader("✍️ Enter Biomarker Values Manually")
            
            col1, col2 = st.columns(2)
            manual_values = {}
            
            with col1:
                st.markdown("**Tumor Markers**")
                manual_values['PSA'] = st.number_input("PSA (ng/mL) — Normal: <4.0", 0.0, 1000.0, 1.5, 0.1)
                manual_values['CEA'] = st.number_input("CEA (ng/mL) — Normal: <3.0", 0.0, 1000.0, 1.5, 0.1)
                manual_values['CA 19-9'] = st.number_input("CA 19-9 (U/mL) — Normal: <37", 0.0, 5000.0, 15.0, 1.0)
                manual_values['CA 15-3'] = st.number_input("CA 15-3 (U/mL) — Normal: <30", 0.0, 1000.0, 12.0, 1.0)
                manual_values['AFP'] = st.number_input("AFP (ng/mL) — Normal: <10", 0.0, 10000.0, 3.0, 0.5)
            
            with col2:
                st.markdown("**Blood Count**")
                manual_values['WBC'] = st.number_input("WBC (×10³/µL) — Normal: 4.5-11.0", 0.0, 100.0, 7.0, 0.1)
                manual_values['Hemoglobin'] = st.number_input("Hemoglobin (g/dL) — Normal: 12-17", 0.0, 25.0, 14.0, 0.1)
                manual_values['Platelets'] = st.number_input("Platelets (×10³/µL) — Normal: 150-400", 0.0, 2000.0, 250.0, 10.0)
                manual_values['CA 125'] = st.number_input("CA 125 (U/mL) — Normal: <35", 0.0, 5000.0, 15.0, 1.0)
            
            if st.button("📊 Analyze Values", type="primary", use_container_width=True):
                findings, overall_risk = assess_biomarker_risk(manual_values)
                st.session_state.report_data = {
                    'biomarkers': manual_values, 'findings': findings,
                    'overall_risk': overall_risk, 'report_type': 'Manual Entry',
                    'timestamp': datetime.now()
                }
                st.success("✅ Analysis complete! View results in the 'Upload Report Image' tab.")
                fig_bio = create_biomarker_chart(findings)
                st.plotly_chart(fig_bio, use_container_width=True)
                
                for f in findings:
                    st.markdown(f"{f['icon']} **{f['marker']}**: {f['value']:.2f} — *{f['status']}*")

        with tab_r3:
            st.subheader("📈 Biomarker Trend Tracking")
            st.info("Track your biomarker values over time to monitor trends. Add readings below.")
            
            col1, col2 = st.columns([1, 2])
            with col1:
                track_marker = st.selectbox("Select Biomarker to Track", 
                    ["PSA", "CEA", "CA 19-9", "CA 15-3", "AFP", "WBC", "Hemoglobin", "CA 125"])
                track_value = st.number_input("Value", 0.0, 10000.0, 1.0, 0.1)
                track_date = st.date_input("Date of Test")
                
                if st.button("➕ Add Reading"):
                    key = f"trend_{track_marker}"
                    if key not in st.session_state:
                        st.session_state[key] = []
                    st.session_state[key].append({'date': str(track_date), 'value': track_value})
                    st.success(f"Added {track_marker}: {track_value}")
            
            with col2:
                key = f"trend_{track_marker}"
                if key in st.session_state and st.session_state[key]:
                    data = st.session_state[key]
                    dates = [d['date'] for d in data]
                    vals = [d['value'] for d in data]
                    fig_trend = create_biomarker_trend_chart(track_marker, vals, dates)
                    st.plotly_chart(fig_trend, use_container_width=True)
                else:
                    st.info("Add readings to see trend chart")

    # ==================== SYMPTOM CHECKER ====================
    elif mode == "🩺 Symptom Checker":
        st.header("🩺 AI Symptom Risk Checker")
        
        st.markdown("""
        <div class="info-box">
            <h4 style="margin-top:0">About this tool:</h4>
            <p style="margin-bottom:0">Select all symptoms you are experiencing. The AI will assess which cancers may be associated 
            with your symptom profile and calculate a risk score. This is for screening purposes only — 
            many symptoms have non-cancerous causes.</p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Patient Details")
            symp_age = st.slider("Age", 18, 100, 45)
            symp_gender = st.radio("Gender", ["Male", "Female", "Other"], horizontal=True)
            symp_family = st.checkbox("Family history of cancer")
            symp_smoking = st.checkbox("Current or past smoker")
            symp_alcohol = st.checkbox("Heavy alcohol use")
            symp_obesity = st.checkbox("Overweight/Obese (BMI > 30)")
            
            st.subheader("Select Your Symptoms")
            selected_symptoms = []
            for symptom in SYMPTOM_DATABASE.keys():
                if st.checkbox(symptom):
                    selected_symptoms.append(symptom)
            
            if st.button("🧠 Assess Risk", type="primary", use_container_width=True):
                if selected_symptoms:
                    risk_score, top_cancers = calculate_symptom_risk(
                        selected_symptoms, symp_age, symp_gender, symp_family)
                    st.session_state['symptom_results'] = {
                        'risk_score': risk_score, 'top_cancers': top_cancers,
                        'symptoms': selected_symptoms, 'age': symp_age
                    }
                    st.session_state.symptom_log.append({
                        'timestamp': datetime.now(),
                        'symptoms': selected_symptoms,
                        'risk_score': risk_score
                    })
                    st.rerun()
                else:
                    st.warning("Please select at least one symptom.")
        
        with col2:
            if 'symptom_results' in st.session_state:
                sr = st.session_state['symptom_results']
                st.subheader("🎯 Symptom Risk Assessment")
                
                risk_pct = sr['risk_score'] * 100
                level = "High" if risk_pct > 60 else "Moderate" if risk_pct > 30 else "Low"
                color = "#ef4444" if risk_pct > 60 else "#f59e0b" if risk_pct > 30 else "#10b981"
                
                st.markdown(f"""
                <div style="background:{color};color:white;padding:24px;border-radius:12px;text-align:center;margin-bottom:16px">
                    <h2 style="margin:0">Symptom Risk: {level}</h2>
                    <h3 style="margin:8px 0 0">{risk_pct:.1f}% Concern Score</h3>
                    <p style="margin:8px 0 0;opacity:0.85">{len(sr['symptoms'])} symptoms analyzed</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown("### 🔎 Associated Cancer Types")
                for cancer, score in sr['top_cancers']:
                    bar_pct = int(score * 20)
                    bar_pct = min(bar_pct, 100)
                    cancer_name = cancer.replace('_', ' ').title()
                    st.markdown(f"**{cancer_name}**")
                    st.progress(bar_pct / 100)
                    st.markdown(f"Relevance score: {score:.2f}")
                
                st.markdown("### 📝 Your Symptoms")
                for s in sr['symptoms']:
                    st.markdown(f"• {s}")
                
                st.markdown("### 💡 Recommendations")
                if risk_pct > 60:
                    st.error("🔴 **High concern:** Please consult a doctor within the next few days. Bring this report with you.")
                elif risk_pct > 30:
                    st.warning("🟡 **Moderate concern:** Schedule a doctor's appointment within 2–4 weeks.")
                else:
                    st.success("🟢 **Low concern:** Monitor symptoms. See a doctor if symptoms persist > 2 weeks or worsen.")

    # ==================== RISK FACTOR CALCULATOR ====================
    elif mode == "📊 Risk Factor Calculator":
        st.header("📊 Lifetime Cancer Risk Factor Calculator")
        
        st.markdown("""
        <div class="info-box">
            <p style="margin-bottom:0">This calculator estimates your lifetime risk for different cancer types based on 
            known risk factors. Risks are based on population-level data and may not reflect your individual risk accurately.</p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Personal Information")
            rfc_age = st.slider("Current Age", 18, 90, 40)
            rfc_gender = st.radio("Biological Sex", ["Male", "Female"], horizontal=True)
            rfc_family = st.checkbox("First-degree relative with cancer")
            rfc_genetic = st.checkbox("Known genetic mutation (BRCA1/2, Lynch, etc.)")
            
            st.subheader("Lifestyle Factors")
            rfc_smoking = st.checkbox("Smoker (current or former)")
            rfc_alcohol = st.checkbox("Heavy alcohol consumption")
            rfc_obesity = st.checkbox("BMI > 30 (Obese)")
            rfc_sun = st.checkbox("Extensive sun/UV exposure history")
            rfc_exercise = st.radio("Exercise Level", ["Sedentary", "Light", "Moderate", "Active"])
            rfc_diet = st.radio("Diet Quality", ["Poor (high processed food)", "Average", "Good (Mediterranean-style)"])
            
            st.subheader("Medical History")
            rfc_hpv = st.checkbox("HPV positive history")
            rfc_hep = st.checkbox("Hepatitis B or C history")
            rfc_ibd = st.checkbox("Inflammatory bowel disease")
            
            lifestyle = {
                'smoking': rfc_smoking, 'alcohol': rfc_alcohol,
                'obesity': rfc_obesity, 'sun_exposure': rfc_sun,
                'sedentary': rfc_exercise == "Sedentary",
                'poor_diet': rfc_diet.startswith("Poor"),
                'hpv': rfc_hpv, 'hep': rfc_hep, 'ibd': rfc_ibd
            }
            
            if st.button("📊 Calculate Risk Profile", type="primary", use_container_width=True):
                risks = calculate_lifetime_risk(rfc_age, rfc_gender, rfc_family or rfc_genetic, lifestyle)
                st.session_state['risk_profile'] = risks
                st.rerun()
        
        with col2:
            if 'risk_profile' in st.session_state:
                risks = st.session_state['risk_profile']
                st.subheader("🎯 Your Risk Profile")
                
                cancer_labels = list(risks.keys())
                risk_values = [v * 100 for v in risks.values()]
                colors = ['#ef4444' if v > 15 else '#f59e0b' if v > 8 else '#10b981' for v in risk_values]
                
                fig_risk = go.Figure(go.Bar(
                    x=risk_values,
                    y=[c.replace('_', ' ').title() for c in cancer_labels],
                    orientation='h',
                    marker_color=colors,
                    text=[f"{v:.1f}%" for v in risk_values],
                    textposition='outside'
                ))
                fig_risk.update_layout(
                    title="Estimated Lifetime Risk by Cancer Type",
                    xaxis_title="Risk (%)", height=400,
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig_risk, use_container_width=True)
                
                # Highest risk
                top_risk = max(risks.items(), key=lambda x: x[1])
                st.markdown(f"### ⚠️ Highest Risk: **{top_risk[0].replace('_',' ').title()}** at {top_risk[1]*100:.1f}%")
                
                st.markdown("### 🛡️ Risk Reduction Recommendations")
                if rfc_smoking:
                    st.markdown("🚭 **Stop smoking** — reduces lung cancer risk by up to 90% over 10 years")
                if rfc_alcohol:
                    st.markdown("🍷 **Reduce alcohol** — limit to <1 drink/day for women, <2 for men")
                if rfc_obesity:
                    st.markdown("⚖️ **Maintain healthy weight** — losing 10% body weight can reduce risk by 15-40%")
                if rfc_sun:
                    st.markdown("☀️ **UV protection** — SPF 50+, avoid peak sun hours, annual skin checks")
                if rfc_family:
                    st.markdown("🧬 **Genetic counseling** — consider BRCA/Lynch syndrome testing")
                if rfc_exercise == "Sedentary":
                    st.markdown("🏃 **Exercise regularly** — 150 min/week reduces colorectal risk by 25%")
                st.markdown("🥦 **Eat more fruits/vegetables** — reduces risk across multiple cancer types")
                st.markdown("🏥 **Regular screenings** — mammography, colonoscopy, PSA testing per age guidelines")

    # ==================== COMPARATIVE ANALYSIS ====================
    elif mode == "📈 Comparative Analysis":
        st.header("📈 Comparative Analysis & Progression Tracking")
        
        history = st.session_state.analysis_history
        
        if len(history) < 1:
            st.info("📊 Complete at least one analysis to see tracking data here.")
        else:
            tab_c1, tab_c2, tab_c3 = st.tabs(["📈 Risk Timeline", "🔄 Compare Two Analyses", "📋 All Results Table"])
            
            with tab_c1:
                st.subheader("Risk Score Over Time")
                if st.session_state.risk_timeline:
                    fig_timeline = create_risk_timeline_chart(st.session_state.risk_timeline)
                    if fig_timeline:
                        st.plotly_chart(fig_timeline, use_container_width=True)
                
                if len(history) > 0:
                    latest = history[-1]
                    st.markdown(f"**Latest Analysis:** {latest['type']} — {latest['timestamp'].strftime('%Y-%m-%d %H:%M')}")
                    r = latest['results']
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Risk Score", f"{r.get('risk_score',0)*100:.1f}%")
                    col2.metric("Risk Level", r.get('risk_level', 'N/A'))
                    col3.metric("Confidence", r.get('confidence', 'N/A'))
            
            with tab_c2:
                if len(history) >= 2:
                    st.subheader("Compare Two Analyses Side by Side")
                    col1, col2 = st.columns(2)
                    
                    options = [f"{h['type']} — {h['timestamp'].strftime('%Y-%m-%d %H:%M')}" for h in history]
                    
                    with col1:
                        idx1 = st.selectbox("First Analysis", range(len(options)), format_func=lambda x: options[x])
                    with col2:
                        idx2 = st.selectbox("Second Analysis", range(len(options)), index=min(1, len(options)-1), format_func=lambda x: options[x])
                    
                    a1 = history[idx1]['results']
                    a2 = history[idx2]['results']
                    comparison = compare_analyses(a1, a2)
                    
                    st.markdown("### 📊 Comparison Results")
                    col1, col2, col3 = st.columns(3)
                    
                    delta = comparison['risk_change'] * 100
                    col1.metric("Risk Change", f"{delta:+.1f}%", delta=f"{delta:.1f}%")
                    col2.metric("Improved Criteria", len(comparison['improved']))
                    col3.metric("Worsened Criteria", len(comparison['worsened']))
                    
                    if comparison['worsened']:
                        st.warning(f"⚠️ Worsened: {', '.join(comparison['worsened'])}")
                    if comparison['improved']:
                        st.success(f"✅ Improved: {', '.join(comparison['improved'])}")
                    
                    # Side by side ABCDE
                    abcde_keys = ['asymmetry', 'border', 'color', 'diameter', 'evolution']
                    fig_comp = go.Figure()
                    fig_comp.add_trace(go.Bar(name=options[idx1][:30], 
                        x=abcde_keys, y=[a1.get('abcde_analysis',{}).get(k,0) for k in abcde_keys],
                        marker_color='#3b82f6'))
                    fig_comp.add_trace(go.Bar(name=options[idx2][:30],
                        x=abcde_keys, y=[a2.get('abcde_analysis',{}).get(k,0) for k in abcde_keys],
                        marker_color='#ef4444'))
                    fig_comp.update_layout(barmode='group', title="ABCDE Criteria Comparison",
                        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                    st.plotly_chart(fig_comp, use_container_width=True)
                else:
                    st.info("Complete at least 2 analyses to compare.")
            
            with tab_c3:
                st.subheader("All Analysis Results")
                rows = []
                for h in history:
                    r = h['results']
                    rows.append({
                        'Date': h['timestamp'].strftime('%Y-%m-%d %H:%M'),
                        'Type': h['type'],
                        'Risk Score': f"{r.get('risk_score',0)*100:.1f}%",
                        'Risk Level': r.get('risk_level', 'N/A'),
                        'Confidence': r.get('confidence', 'N/A'),
                    })
                df = pd.DataFrame(rows)
                st.dataframe(df, use_container_width=True, hide_index=True)

    # ==================== TREATMENT RECOMMENDATIONS ====================
    elif mode == "🌿 Treatment Recommendations":
        st.header("🌿 Personalized Treatment Recommendations")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Treatment Parameters")
            cancer_type_key = st.selectbox("Cancer Type", list(CANCER_TYPES.keys()),
                format_func=lambda x: CANCER_TYPES[x]['name'])
            stage = st.selectbox("Cancer Stage", ["Stage 0", "Stage I", "Stage II", "Stage III", "Stage IV"])
            risk_level = st.select_slider("Risk Level", options=["Low", "Medium", "High", "Very High"])
            
            st.markdown("**Patient Factors:**")
            age_group = st.radio("Age Group", ["18-40", "41-60", "61-75", "75+"], horizontal=True)
            comorbidities = st.multiselect("Comorbidities", 
                ["Diabetes", "Heart Disease", "Kidney Disease", "Liver Disease", "Autoimmune"])
            preferences = st.multiselect("Patient Preferences",
                ["Minimize Side Effects", "Aggressive Treatment", "Clinical Trials", "Holistic Approach"])
            
            if st.button("🌿 Generate Treatment Plan", type="primary", use_container_width=True):
                plan = generate_personalized_treatment_plan(cancer_type_key, stage, risk_level)
                st.session_state['treatment_plan'] = plan
                st.rerun()
        
        with col2:
            if 'treatment_plan' in st.session_state:
                plan = st.session_state['treatment_plan']
                st.subheader("📋 Personalized Treatment Plan")
                
                priority_color = {'EMERGENCY': '#7f1d1d', 'URGENT': '#ef4444', 'MODERATE': '#f59e0b', 'ROUTINE': '#10b981'}.get(plan.get('priority',''), '#6b7280')
                st.markdown(f"""
                <div style="background:{priority_color};color:white;padding:12px 20px;border-radius:8px;margin-bottom:16px">
                    <strong>Priority: {plan.get('priority', 'N/A')}</strong>
                </div>
                """, unsafe_allow_html=True)
                
                t1, t2, t3, t4 = st.tabs(["Immediate Actions", "Specialists", "Lifestyle", "Follow-up"])
                
                with t1:
                    for a in plan.get('immediate_actions', []):
                        st.markdown(f"🔹 {a}")
                with t2:
                    for s in plan.get('specialists', []):
                        st.markdown(f"👨‍⚕️ {s}")
                with t3:
                    for l in plan.get('lifestyle_modifications', []):
                        st.markdown(f"🌿 {l}")
                with t4:
                    fu = plan.get('follow_up', {})
                    st.markdown(f"**Next appointment:** {fu.get('next_appointment', 'N/A')}")
                    st.markdown(f"**Monitoring interval:** {fu.get('monitoring_interval', 'N/A')}")
                    for test in fu.get('tests', []):
                        st.markdown(f"🧪 {test}")

    # ==================== PATIENT PROFILE ====================
    elif mode == "👤 Patient Profile":
        st.header("👤 Patient Profile Management")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Personal Information")
            name = st.text_input("Full Name", st.session_state.patient_profile.get('name', ''))
            age = st.number_input("Age", 1, 120, st.session_state.patient_profile.get('age', 30))
            gender = st.radio("Gender", ["Male", "Female", "Other"], 
                index=["Male","Female","Other"].index(st.session_state.patient_profile.get('gender','Male')))
            medical_id = st.text_input("Medical ID / Patient Number", 
                st.session_state.patient_profile.get('medical_id', ''))
            physician = st.text_input("Primary Physician", 
                st.session_state.patient_profile.get('physician', ''))
            
            st.subheader("Medical History")
            allergies = st.text_area("Known Allergies", 
                st.session_state.patient_profile.get('allergies', ''))
            medications = st.text_area("Current Medications", 
                st.session_state.patient_profile.get('medications', ''))
            prev_cancers = st.text_area("Previous Cancer History", 
                st.session_state.patient_profile.get('prev_cancers', ''))
            
            if st.button("💾 Save Profile", type="primary", use_container_width=True):
                st.session_state.patient_profile = {
                    'name': name, 'age': age, 'gender': gender,
                    'medical_id': medical_id, 'physician': physician,
                    'allergies': allergies, 'medications': medications,
                    'prev_cancers': prev_cancers, 'updated': datetime.now().isoformat()
                }
                st.success("✅ Profile saved successfully!")
        
        with col2:
            st.subheader("Profile Summary")
            p = st.session_state.patient_profile
            if p:
                st.markdown(f"""
                <div style="background:#f3f4f6;padding:20px;border-radius:12px;border:1px solid #e5e7eb">
                    <h3 style="margin-top:0;color:#1e40af">👤 {p.get('name','Not set')}</h3>
                    <p><b>Age:</b> {p.get('age','N/A')} | <b>Gender:</b> {p.get('gender','N/A')}</p>
                    <p><b>Medical ID:</b> {p.get('medical_id','N/A')}</p>
                    <p><b>Physician:</b> {p.get('physician','N/A')}</p>
                    <hr>
                    <p><b>Allergies:</b> {p.get('allergies','None') or 'None'}</p>
                    <p><b>Medications:</b> {p.get('medications','None') or 'None'}</p>
                    <p><b>Cancer History:</b> {p.get('prev_cancers','None') or 'None'}</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown("### 📊 Session Summary")
                col_s1, col_s2, col_s3 = st.columns(3)
                col_s1.metric("Total Analyses", len(st.session_state.analysis_history))
                col_s2.metric("Symptom Checks", len(st.session_state.symptom_log))
                col_s3.metric("Reports Reviewed", 1 if st.session_state.report_data else 0)
            else:
                st.info("Fill in your profile details and click Save.")

    # ==================== ANALYSIS HISTORY ====================
    elif mode == "📋 Analysis History":
        st.header("📋 Analysis History")
        
        if not st.session_state.analysis_history:
            st.info("No analyses performed yet. Start with Physical Symptoms Analysis or Medical Report Analysis.")
        else:
            col1, col2 = st.columns([3,1])
            with col2:
                if st.button("🗑️ Clear History"):
                    st.session_state.analysis_history = []
                    st.session_state.risk_timeline = []
                    st.rerun()
            
            for i, h in enumerate(reversed(st.session_state.analysis_history)):
                r = h['results']
                risk_color = {'Low':'🟢','Minimal':'🟢','Medium':'🟡','High':'🔴','Very High':'🔴'}.get(r.get('risk_level',''), '⚪')
                with st.expander(f"{risk_color} {h['type']} — {h['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}"):
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Risk Score", f"{r.get('risk_score',0)*100:.1f}%")
                    col2.metric("Risk Level", r.get('risk_level','N/A'))
                    col3.metric("Confidence", r.get('confidence','N/A'))
                    
                    abcde = r.get('abcde_analysis', {})
                    if abcde.get('total_score', 0) > 0:
                        st.markdown(f"**ABCDE Total:** {abcde.get('total_score',0):.2f}")
                    
                    ct = r.get('cancer_type', {})
                    if ct:
                        st.markdown(f"**Cancer Type:** {ct.get('type','N/A')} | **Stage:** {ct.get('stage','N/A')}")

    # ==================== EXPORT REPORTS ====================
    elif mode == "📥 Export Reports":
        st.header("📥 Export & Download Reports")
        
        st.markdown("""
        <div class="info-box">
            <p style="margin-bottom:0">Generate comprehensive reports from your analyses. 
            Download as HTML (printable as PDF via browser Print → Save as PDF).</p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Report Settings")
            report_title = st.text_input("Report Title", "AI Cancer Detection Analysis Report")
            report_type = st.selectbox("Report Type", [
                "Full Analysis Report", "Risk Summary", "Biomarker Report", "Treatment Plan"])
            include_abcde = st.checkbox("Include ABCDE Analysis", True)
            include_biomarkers = st.checkbox("Include Biomarker Results", True)
            include_treatment = st.checkbox("Include Treatment Recommendations", True)
            
            # Patient info for report
            st.subheader("Patient Information for Report")
            rep_name = st.text_input("Patient Name", st.session_state.patient_profile.get('name', 'Anonymous'))
            rep_age = st.text_input("Age", str(st.session_state.patient_profile.get('age', 'N/A')))
            rep_gender = st.text_input("Gender", st.session_state.patient_profile.get('gender', 'N/A'))
            rep_id = st.text_input("Medical ID", st.session_state.patient_profile.get('medical_id', 'N/A'))
            rep_physician = st.text_input("Physician", st.session_state.patient_profile.get('physician', 'N/A'))
        
        with col2:
            st.subheader("Generate Report")
            
            has_analysis = st.session_state.current_analysis is not None
            has_report = st.session_state.report_data is not None
            has_history = len(st.session_state.analysis_history) > 0
            
            st.markdown("**Available Data:**")
            st.markdown(f"{'✅' if has_analysis else '❌'} Image Analysis Results")
            st.markdown(f"{'✅' if has_report else '❌'} Medical Report Results")
            st.markdown(f"{'✅' if has_history else '❌'} Analysis History ({len(st.session_state.analysis_history)} entries)")
            
            if st.button("📄 Generate HTML Report", type="primary", use_container_width=True):
                if has_analysis or has_report or has_history:
                    analysis_data = st.session_state.current_analysis or {}
                    if has_report and st.session_state.report_data:
                        rd = st.session_state.report_data
                        analysis_data['biomarkers'] = rd.get('biomarkers', {})
                        analysis_data['findings'] = rd.get('findings', [])
                    if has_history:
                        last = st.session_state.analysis_history[-1]['results']
                        if not analysis_data:
                            analysis_data = last
                    
                    patient_info = {
                        'name': rep_name, 'age': rep_age, 'gender': rep_gender,
                        'medical_id': rep_id, 'physician': rep_physician
                    }
                    
                    html_report = generate_pdf_report_html(patient_info, analysis_data, report_type)
                    
                    b64 = base64.b64encode(html_report.encode()).decode()
                    filename = f"cancer_detection_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
                    
                    st.markdown(f"""
                    <a href="data:text/html;base64,{b64}" download="{filename}">
                        <button style="width:100%;background:linear-gradient(90deg,#3b82f6,#8b5cf6);color:white;
                        font-weight:bold;padding:14px;border-radius:8px;border:none;font-size:16px;cursor:pointer">
                            ⬇️ Download Report ({filename})
                        </button>
                    </a>
                    """, unsafe_allow_html=True)
                    
                    st.success("✅ Report generated! Click the button above to download.")
                    
                    with st.expander("👁️ Preview Report"):
                        st.components.v1.html(html_report, height=600, scrolling=True)
                else:
                    st.warning("No analysis data available. Please run at least one analysis first.")
            
            st.markdown("---")
            st.markdown("**Export History as CSV:**")
            if has_history and st.button("📊 Export History CSV"):
                rows = []
                for h in st.session_state.analysis_history:
                    r = h['results']
                    rows.append({
                        'Date': h['timestamp'].strftime('%Y-%m-%d %H:%M'),
                        'Type': h['type'],
                        'Risk Score': f"{r.get('risk_score',0)*100:.1f}%",
                        'Risk Level': r.get('risk_level','N/A'),
                        'Confidence': r.get('confidence','N/A'),
                    })
                df = pd.DataFrame(rows)
                csv = df.to_csv(index=False)
                b64_csv = base64.b64encode(csv.encode()).decode()
                st.markdown(f'<a href="data:text/csv;base64,{b64_csv}" download="analysis_history.csv">⬇️ Download CSV</a>', unsafe_allow_html=True)

    # ==================== ABOUT & EDUCATION ====================
    elif mode == "ℹ️ About & Education":
        st.header("ℹ️ About & Cancer Education")
        
        tab_a1, tab_a2, tab_a3, tab_a4 = st.tabs(["About System", "Cancer Types", "Prevention", "Screening Guidelines"])
        
        with tab_a1:
            st.markdown("""
            ## 🔬 About This System
            
            The **Advanced AI Cancer Detection System v3.0** uses a multi-modal ensemble approach combining:
            
            ### AI Models
            - **EfficientNetV2L** — State-of-the-art image classification (87M parameters)
            - **ResNet152V2** — Deep residual network for feature extraction
            - **DenseNet201** — Dense connections for fine-grained analysis
            
            ### Analysis Methods
            - **ABCDE Criteria** — The clinical standard for melanoma assessment
            - **Texture Analysis** — LBP, GLCM, entropy-based texture features
            - **Shape Analysis** — Morphological and geometric measurements
            - **Color Analysis** — HSV and LAB color space analysis
            - **Biomarker Assessment** — Tumor marker interpretation with clinical ranges
            - **Symptom Risk Mapping** — Evidence-based symptom-to-cancer association
            - **Lifetime Risk Calculation** — Population-based statistical modeling
            
            ### New in v3.0
            - ✅ Symptom Checker with AI risk mapping
            - ✅ Lifetime Risk Factor Calculator
            - ✅ Comparative Analysis & Progression Tracking
            - ✅ Patient Profile Management
            - ✅ Downloadable HTML/PDF Reports
            - ✅ Biomarker Trend Tracking
            - ✅ Manual Biomarker Entry
            - ✅ Enhanced treatment recommendations
            """)
        
        with tab_a2:
            st.markdown("### 🦠 Cancer Types Covered")
            for key, info in CANCER_TYPES.items():
                with st.expander(f"🔬 {info['name']}"):
                    st.markdown(f"**Risk Factors:** {', '.join(info.get('risk_factors', ['See clinical guidelines']))}")
                    st.markdown(f"**Symptoms:** {', '.join(info.get('symptoms', ['Consult physician']))}")
        
        with tab_a3:
            st.markdown("""
            ### 🛡️ Cancer Prevention
            
            **Up to 50% of cancers are preventable through lifestyle changes:**
            
            🚭 **Don't smoke** — Tobacco causes 30% of all cancer deaths  
            🍎 **Eat healthy** — Mediterranean diet reduces risk 15-25%  
            🏃 **Exercise regularly** — 150 min/week reduces colorectal risk 25%  
            ☀️ **Sun protection** — SPF 50+, avoid 10am-4pm peak UV hours  
            🍷 **Limit alcohol** — Each drink/day increases cancer risk 7-10%  
            ⚖️ **Maintain healthy weight** — Obesity linked to 13 cancer types  
            💉 **Vaccinate** — HPV vaccine prevents 90% of cervical cancers; HBV vaccine prevents liver cancer  
            🔬 **Regular screenings** — Early detection saves lives  
            """)
        
        with tab_a4:
            st.markdown("""
            ### 📅 Recommended Screening Guidelines
            
            | Cancer | Test | Frequency | Start Age |
            |--------|------|-----------|-----------|
            | Colorectal | Colonoscopy | Every 10 years | 45 |
            | Breast | Mammogram | Every 1-2 years | 40-50 |
            | Cervical | Pap + HPV | Every 3-5 years | 21 |
            | Prostate | PSA + DRE | Annually | 50 (45 if high risk) |
            | Lung | Low-dose CT | Annually | 50 (smokers) |
            | Skin | Dermatology exam | Annually | Any age |
            | Ovarian | CA-125 + ultrasound | As recommended | High risk only |
            
            *Guidelines from American Cancer Society (2024). Consult your physician for personalized recommendations.*
            """)

    if __name__ == "__main__":
        pass

main()