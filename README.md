# AI Cancer Detection System

A tool that combines deep learning image analysis with a natural-treatment reference database, meant to help people learn about skin changes and cancer risk — not to diagnose anyone.

## What it does

- **Analyzes photos of skin lesions** using three deep learning models working together (EfficientNetV2L, ResNet152V2, DenseNet201)
- **Applies the ABCDE rule** — the standard clinical checklist for spotting melanoma (Asymmetry, Border, Color, Diameter, Evolution)
- **Reads medical reports** and pulls out biomarkers using OCR, then flags possible risk factors
- **Suggests natural, evidence-based complementary therapies** and dietary approaches
- **Tracks changes over time** so you can compare past and current analyses
- **Includes educational material** on cancer types, prevention, and further resources

## How the analysis works

### Image analysis
1. Runs the image through three different CNN models and combines their results
2. Scores it against the ABCDE criteria
3. Checks texture (roughness, patterns)
4. Checks shape (how round, solid, or irregular it is)
5. Checks color across multiple color models (RGB, HSV, LAB)

### Risk scoring
- Weighs each factor based on clinical research
- Sorts results into five risk levels
- Gives personalized next-step suggestions

## Quick start

### Try it online
Visit: [your deployed URL]

### Run it locally
```bash
# Clone the repo
git clone https://github.com/yourusername/cancer-detection-app.git
cd cancer-detection-app

# Set up a virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Launch the app
streamlit run app.py
```

## What you'll need

- Python 3.9+
- 4GB RAM minimum
- An internet connection (to load the models)

## Important disclaimer

**This is an educational tool only.**

- It is not a medical diagnostic device
- It does not replace professional medical advice
- Always discuss results with a qualified healthcare provider
- In a medical emergency, contact local emergency services right away

## Privacy & security

- The demo version doesn't permanently store your data
- For any real-world/production use, you'd need to add:
  - HIPAA-compliant infrastructure
  - Encryption in transit and at rest
  - User authentication
  - Audit logging
  - A data retention policy

## The models behind it

- **EfficientNetV2L** — a strong general-purpose image classifier
- **ResNet152V2** — deep residual learning, good at picking up fine detail
- **DenseNet201** — densely connected layers that reuse features efficiently

### Datasets used for training

- **ISIC Archive** — skin lesion images
- **Camelyon** — breast cancer pathology slides
- **TCGA** — genomic data across multiple cancer types

## Contributing

1. Fork the repo
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Open a pull request

### Training your own model
```bash
# See train_model.py for the full training pipeline
python train_model.py --dataset ISIC --epochs 50
```

## Support & resources

- Bugs/issues: GitHub Issues
- Docs: [link to docs]
- Community: [link to forum/Discord]

## Citing this project

If you use this in research, please cite:
```
[your citation format]
```

## License

[Your chosen license — MIT, Apache 2.0, etc.]

## Acknowledgments

- The TensorFlow team, for the deep learning frameworks
- Contributors to the medical imaging datasets
- The open-source community

## Roadmap

- [ ] Real-time video analysis
- [ ] Mobile app (iOS/Android)
- [ ] Multi-language support
- [ ] EHR system integration
- [ ] Telemedicine consultation features
- [ ] AI chatbot for Q&A

---

**Version:** 2.0.0
**Last updated:** December 2024
**Maintained by:** [your name/organization]

---

## .streamlit/config.toml

```toml
[theme]
primaryColor = "#6366f1"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f3f4f6"
textColor = "#1f2937"
font = "sans serif"

[server]
maxUploadSize = 200
enableXsrfProtection = true
enableCORS = false
port = 8501

[browser]
gatherUsageStats = false

[runner]
magicEnabled = true
fastReruns = true
```
