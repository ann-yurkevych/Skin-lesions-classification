# Projects in Data Science (2025)

## Final Assignment – Skin Lesion Classification

This repository contains our final submission for the course *Projects in Data Science* at IT University of Copenhagen. It includes all scripts, extracted features, and result files for both the **baseline** and **extended** classifier setups.

---


## Installation

To set up the environment:

```bash
pip install -r requirements.txt

### How to Run the Project

Make this super clear. Since they’ll be running on their own image folders, highlight the inference mode.

markdown
## Run in Inference Mode (predict on new images)

1. Make sure the trained model and scaler are in the `Trained/` folder:
   - `trained_model_baseline.pkl`
   - `trained_scaler_baseline.pkl`

2. Place your input images in a folder (e.g., `./test_images/`)

3. Open `main.py` and set:

python
TRAIN_MODE = False
INPUT_FOLDER = "path_to_your_image_folder"

## Authors

Group name: `2025-FYP-groupX-ray-Tetra`  

- Ana-Maria Deak ([@linhtran99](https://github.itu.dk/anmd))
- Angela Gal ([@linhtran99](https://github.itu.dk/angg)) 
- Nina Osifová ([@emilsorensen](https://github.itu.dk/nios)) 
- Malene Kirkebjerg ([@linhtran99](https://github.itu.dk/mcki))
- Hanna Yurkevych ([@hanna-yurkevych](https://github.com/ann-yurkevych))  
## Repository Structure

Below is the required file hierarchy for this project:

```text
2025-FYP/
├── data/                        # unzip the dataset and put it here (remove in your hand-in)
│   ├── img_001.jpg
│   ├── ...
│   └── img_XXX.jpg
│
├── util/                        # Utility scripts
│   ├── __init__.py
│   ├── img_util.py             # Basic image read and write functions
│   ├── inpaint.py              # Image inpainting function
│   ├── feature_A.py            # Code for feature A extraction
│   ├── feature_B.py            # Code for feature B extraction
│   ├── feature_C.py            # Code for feature C extraction
│   └── classifier.py           # Code for training, validating, and testing the classifier
│
├── result/
│   ├── result_baseline.csv     # Results on the baseline setup
│   ├── result_extended.csv     # Results on the extended setup
│   └── report.pdf              # Final written report (PDF)
│
├── main_demo.py                # Demo script (reference only, remove in hand-in)
├── main_baseline.py            # Baseline setup script
├── main_extended.py            # Extended setup script
├── dataset.csv                 # All image file names, labels, and selected features
├── requirements.txt            # Python dependencies used in the project
└── README.md                   # This file
---




