# =======================================
# 1. Imports
# =======================================
import pandas as pd
import numpy as np
import joblib
import os
from PIL import Image
from util.img_util import ImageDataLoader
from util.classifier import FeatureBasedCancerClassifier, LogisticClassifier
from util.resize_images import ImageResizer
from util.inpaint_util import HAIR
from util.get_compactness import get_compactness
from util.get_multicolor_rate import get_multicolor_rate
from util.mean_assimetry import mean_asymmetry
from util.measure_pigment_network import measure_pigment_network
from util.measure_irregular_pigmentation import measure_irregular_pigmentation


# =======================================
# 2. Here is our configurations, these we will use for our testing and or our training
# =======================================
TRAIN_MODE = True # Set to False for inference(test)
FEATURE_COLS = ['Compactness', 'Mean_Assymetry', 'Multicolor_rate','Measure_pigment_network','Measure_irregular_pigmentation']
MODEL_PATH = "trained_model_extended.pkl"
SCALER_PATH = "trained_scaler_extended.pkl"
INPUT_FOLDER = r"C:\Users\maleneck\OneDrive - ITU\Semester 2\PDS\Test_img_for_slay"
FEATURE_DF_PATH =r"C:\Users\maleneck\OneDrive - ITU\Documents\GitHub\2025-FYP-groupX-ray-Tetra\result\result_extended.csv"

# =======================================
# 3. Feature Extraction from the unknowen data set, this will run our resizing, then hair extracting, then compactness, then mean asymmetry at last multicolor rate.
#This information we will make into a data frame that we use to test the unknowen dataset.
# =======================================
def extract_features_from_folder(folder_path):
    loader = ImageDataLoader(folder_path)
    resizer = ImageResizer(target_size=(224, 224))
    results = []

    for filename, rgb_img, _ in loader:
        try:
            rgb_img_pil = Image.fromarray(rgb_img)
            resized = resizer.resize_png(rgb_img_pil)
            hairless = HAIR.hair_extraction(resized)

            compact = get_compactness(hairless)
            assymetry = mean_asymmetry(hairless)
            multicolor = get_multicolor_rate(hairless)

            pigment_net = measure_pigment_network(np.array(hairless))
            irregular_pig = measure_irregular_pigmentation(np.array(hairless))

            results.append({
                "IMG_ID": filename,
                "Compactness": compact,
                "Mean_Assymetry": assymetry,
                "Multicolor_rate": multicolor,
                "Measure_pigment_network": pigment_net,
                "Measure_irregular_pigmentation": irregular_pig
            })
        except Exception as e:
            print(f"Error processing {filename}: {e}")

    return pd.DataFrame(results)

# =======================================
# 4. Here is our two modes, training and testing. When training we have our baseline csv which is already made, so we can simply train our model to to recognize malignancy.
#Then when we test we take the input_folder aka the unknown data set and we create a csv much like the one for training. Then we will predict the if the lesion is malignant or benign.
#This prediction is of course based on the previous training we have done.
# =======================================
if TRAIN_MODE:
    print("Training mode")

    # Use your precomputed feature dataframe (which includes 'diagnostic')
    train_df = pd.read_csv(FEATURE_DF_PATH)

    clf = FeatureBasedCancerClassifier(
        df=train_df,
        feature_cols=FEATURE_COLS,
        diagnostic_col='diagnostic'
    )

    model = LogisticClassifier()
    model.fit(clf.X_train, clf.y_train)

    # Save model and scaler
    joblib.dump(model, MODEL_PATH)
    joblib.dump(clf.scaler, SCALER_PATH)
    print("Model and scaler saved.")

else:
    print("Inference mode")

    # Load trained model and scaler
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    # Extract features from new input folder
    df = extract_features_from_folder(INPUT_FOLDER)
    test_features = df[FEATURE_COLS]
    test_features_scaled = scaler.transform(test_features)

    # Predict
    y_pred = model.predict(test_features_scaled)
    df['Prediction'] = y_pred
    df.to_csv("inference_output.csv", index=False)
    print("Predictions saved to inference_output.csv")
