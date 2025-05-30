# Projects in Data Science (2025)

## Final Assignment – Skin Lesion Classification

This repository contains our final submission for the course *Projects in Data Science* at IT University of Copenhagen. It includes all scripts, extracted features, and result files for both the **baseline** and **extended** classifier setups.

---


## Installation

To set up the environment:

```bash
In terminal make the venv 
python -m venv venv
Then in cmd make sure your venv is active
Then you can copy the path to requirements.txt and run below in cmd
pip install -r "path to requirements.txt"
Check that all the libaries are in lib of the venv
run the code through the venv.

```markdown
## How to Run the Project

### Run in Inference Mode (predict on new images)

1. Make sure the trained model and scaler are in the `Trained/` folder:
   - `trained_model_baseline.pkl`
   - `trained_scaler_baseline.pkl`

2. Place your input images in a folder (e.g., `./test_images/`)

3. Open `main.py` and set:

python for testing
TRAIN_MODE = False
INPUT_FOLDER = "path_to_your_image_folder"

python for training
TRAIN_MODE = True
FEATURE_DF_PATH ="path to result_extended_final.csv" or baseline if that's the one you want to test. 

### Authors

Group name: `2025-FYP-groupX-ray-Tetra`  

- Ana-Maria Deak (https://github.itu.dk/anmd)
- Angela Gal (https://github.itu.dk/angg)
- Nina Osifová (https://github.itu.dk/nios)
- Malene Kirkebjerg (https://github.itu.dk/mcki)
- Hanna Yurkevych (https://github.com/ann-yurkevych)

### Repository Structure

Below is the required file hierarchy for this project:

!The trained folder, though not a part of the given strucute template, makes it possible for us to hand in a pre trained model
you can merly test on. If you want to train it as well, that is possible!
```text
2025-FYP-GROUPX-RAY-TETRA/
├── result/
│   ├── result_baseline.csv     # Results on the baseline setup
│   ├── result_extended.csv     # Results on the extended setup
│   └── report.pdf              # Final written report (PDF)
├── Trained/
│   ├── trained_model_baseline.pkl   # make sure that our main_baseline.py can run test, since it's pre trained
│   ├── trained_model_extended.pkl   # make sure that our main_extended.py can run test, since it's pre trained
│   ├── trained_scaler_baseline.pkl   # make sure that our main_baseline.py can run test, since it's pre trained
│   └── trained_scaler_extended.pkl   # make sure that our main_extended.py can run test, since it's pre trained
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
├── .gitignore                  # mainly for our venv to not be uploaded to github repo
├── main_baseline.py            # Baseline setup script
├── main_extended.py            # Extended setup script
├── dataset.csv                 # All image file names, labels, and selected features
├── README.md                   # This file
└── requirements.txt            # Python dependencies used in the project
---




