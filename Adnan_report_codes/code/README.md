# Opinion Spam Detection Project

This folder contains the implementation code for the opinion spam detection project. The goal is to classify Yelp reviews as either fake/filtered or non-fake/non-filtered using text-based features, engineered behavioral features, ensemble models, boosting methods, and a DistilBERT neural model.

## Recommended Environment

Google Colab is recommended for running this notebook because the project was developed and tested there. Colab already includes many common data science libraries, which reduces setup issues compared to running the notebook locally. Colab also makes it easier to enable GPU acceleration, which can significantly speed up the DistilBERT section of the notebook.

To enable GPU acceleration in Colab:

1. Click `Runtime`.
2. Click `Change runtime type`.
3. Set `T4 GPU`.
4. Click `Save`.


## Files Included

- `Opinion_Spam_Detection.ipynb`  
  Main notebook containing data loading, preprocessing, feature engineering, model training, evaluation, and result visualizations.

- `README.md`  
  Instructions for installing dependencies, running the code, and reproducing the results.

## Dataset

This project uses the Yelp filtered review dataset provided through the course project list. The dataset file used in the notebook is named:

```text
yelp_reviews.tsv
```

If the dataset is not included in the submission folder, download it from the course project list and place it in the same folder as the notebook, or update the file path inside the notebook.

Filtered reviews are treated as fake reviews, and non-filtered reviews are treated as non-fake reviews.

## Required Packages

The code was developed and tested in Google Colab. The following packages/libraries are required:

```text
python==3.10+
numpy==1.26.4
pandas==2.2.2
scikit-learn==1.5.1
scipy==1.13.1
matplotlib==3.8.0
nltk==3.8.1
xgboost==2.1.1
torch==2.3.1
transformers==4.41.2
```

If running in Google Colab, most packages are already installed. If any package is missing, install it using:

```bash
pip install numpy pandas scikit-learn scipy matplotlib nltk xgboost torch transformers
```

## How to Run the Code

### Step 1: Open the Notebook

Open `Opinion_Spam_Detection.ipynb` in Google Colab, Jupyter Notebook, or VS Code.

Google Colab is recommended because the notebook was developed and tested there.

### Step 2: Set Up the Dataset

If running locally, place `yelp_reviews.tsv` in the same folder as the notebook and update the dataset path to:

```python
file_path = 'yelp_reviews.tsv'
```

If running in Google Colab with Google Drive, mount Google Drive first:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Then update the dataset path in the notebook to match the file location. Example:

```python
file_path = '/content/drive/MyDrive/yelp_reviews.tsv'
```

### Step 3: Run the Notebook

Run the notebook cells from top to bottom.

The notebook will:

1. Load and clean the Yelp review dataset.
2. Create the binary target label `is_fake`.
3. Split the data into training and testing sets.
4. Train baseline models using word n-grams and POS n-grams.
5. Engineer behavioral features such as review length, punctuation count, rating deviation, reviewer activity, and burst behavior.
6. Train and evaluate Random Forest, tuned Random Forest, Gradient Boosting, XGBoost, regularized XGBoost, and DistilBERT.
7. Generate classification reports, confusion matrices, and final model comparison results.

## Important Notes for Reproducibility

- The notebook uses `random_state=42` where applicable.
- The dataset is split into 80% training data and 20% testing data.
- The dataset is mildly imbalanced, with approximately 58% non-fake reviews and 42% fake reviews.
- Because of the imbalance, fake-class recall and F1-score should be considered alongside accuracy.
- Small differences in package versions or runtime environment may cause slight variation in results.
- DistilBERT results may vary more than the classical models because neural network training can be affected by hardware, random initialization, and GPU behavior.
- The unregularized XGBoost model showed severe overfitting, reaching 99.5% training accuracy, so a regularized XGBoost model was also evaluated.