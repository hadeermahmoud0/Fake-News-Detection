
# Fake News Detection

## 1. Project Overview

This project aims to detect fake news using machine learning and deep learning techniques based on the Fakeddit dataset.

The project explores three different approaches for fake news detection:

1. **Text-Only Model:** Uses news titles and textual information to classify news as fake or real.
2. **Image-Only Model:** Uses images associated with news posts to classify news as fake or real.
3. **Multimodal Model:** Combines textual and visual information to improve fake news detection.

The dataset was preprocessed and organized into separate files for each approach while preserving the original Train, Validation, and Test splits.

---

## 2. Repository Structure

The repository is organized as follows:

```text
Fake-News-Detection/
│
├── Text_Only_Data/
│   ├── train_text_only.csv
│   ├── validation_text_only.csv
│   └── test_text_only.csv
│
├── Image_Only_Data/
│   ├── train_image.csv
│   ├── validation_image.csv
│   └── test_image.csv
│
├── Mixed_Data/
│   ├── train_mixed.csv
│   ├── validation_mixed.csv
│   └── test_mixed.csv
│
├── image_url_validation_cache.csv
├── Fake_News_Data_Preprocessing_Final.ipynb
└── README.md
```

---

## 3. Dataset Description

The project uses the Fakeddit dataset, which was divided into three original splits:

| Split | Original Number of Rows |
|---|---:|
| Train | 878,218 |
| Validation | 92,444 |
| Test | 92,444 |
| **Total** | **1,063,106** |

The original splits were preserved during preprocessing to avoid data leakage.

Three dataset versions were prepared:

### 3.1 Text-Only Dataset

Contains posts with valid textual information.

**Columns:**
- `id`: Original post ID from the Fakeddit dataset.
- `title`: News post title.
- `2_way_label`: Binary classification label.

| File | Number of Rows |
|---|---:|
| train_text_only.csv | 804,378 |
| validation_text_only.csv | 84,721 |
| test_text_only.csv | 84,654 |

### 3.2 Image-Only Dataset

Contains posts with image URLs that passed the image URL validation process.

**Columns:**
- `id`: Original post ID from the Fakeddit dataset.
- `image_url`: URL of the associated image.
- `2_way_label`: Binary classification label.

| File | Number of Rows |
|---|---:|
| train_image.csv | 604,480 |
| validation_image.csv | 63,624 |
| test_image.csv | 63,606 |

**Note:** The CSV files contain image URLs, not downloaded image files. Images must be downloaded and prepared by the Image-Only Model pipeline.

### 3.3 Mixed Dataset

Contains posts with both valid textual information and valid image URLs.

**Columns:**
- `id`: Original post ID from the Fakeddit dataset.
- `title`: News post title.
- `image_url`: URL of the associated image.
- `2_way_label`: Binary classification label.

| File | Number of Rows |
|---|---:|
| train_mixed.csv | 534,209 |
| validation_mixed.csv | 56,267 |
| test_mixed.csv | 56,190 |

**Note:** The Mixed dataset provides the text and image URL in the same record. The multimodal model is responsible for processing both modalities and combining their representations.

---

## 4. Image URL Validation

An image URL validation process was performed to identify URLs that point to accessible and readable images.

The validation results were stored in:

`image_url_validation_cache.csv`

This cache contains two columns:

- `image_url`: The image URL.
- `is_valid_image`: Indicates whether the URL passed the image validation process.

### Validation Summary

| Description | Count |
|---|---:|
| Total non-empty image URL rows across original splits | 771,698 |
| Unique image URLs checked | 750,467 |
| Unique valid image URLs | 716,060 |
| Unique invalid or unreadable image URLs | 34,407 |

The cache was created to avoid repeating the URL validation process.

**Important Notes:**
- The cache is used during preprocessing and is not a model input.
- A URL that passed validation during preprocessing may become unavailable later.
- Model pipelines should handle download failures and keep track of successfully downloaded images using their original IDs.

---

## 5. Data Preprocessing

The preprocessing process included the following steps:

1. Loading the original Train, Validation, and Test files.
2. Inspecting the dataset structure and columns.
3. Checking missing and empty textual values.
4. Checking image URLs and validating whether they point to readable images.
5. Creating the Text-Only dataset.
6. Creating the Image-Only dataset.
7. Creating the Mixed dataset.
8. Checking the final datasets for missing or empty required values.
9. Saving the prepared datasets as separate CSV files.

The original `id` values were preserved throughout the preprocessing process.

These IDs are important for matching the same posts across the three dataset versions and for comparing model predictions later.

---

## 6. Label Mapping

The target column used for binary classification is:

`2_way_label`

The label mapping is:

| Label | Meaning |
|---|---|
| 0 | Fake News |
| 1 | Real (True) News |

This mapping was verified by comparing `2_way_label` with `3_way_label` across the Train, Validation, and Test splits.

The original label values were preserved during preprocessing.

All three model approaches must use the same label mapping.

---

## 7. Model Dataset Assignment

Each model uses a specific dataset version:

| Model | Dataset Folder | Input |
|---|---|---|
| Text-Only Model | `Text_Only_Data/` | News titles |
| Image-Only Model | `Image_Only_Data/` | Images obtained from image URLs |
| Multimodal Model | `Mixed_Data/` | News titles and images |

Each model is responsible for its own model-specific preprocessing, such as tokenization, image resizing, normalization, and feature extraction.

The prepared CSV files serve as the input data manifests for the model pipelines.

---

## 8. Sampling Strategy and Data Coordination

To ensure fair comparison between the three model approaches, a shared sampling strategy should be followed.

### Step 1: Select Samples from Text-Only Data

The Text-Only Model member selects the required sample size from the Text-Only datasets.

The sampling process should:

- Be performed separately for Train, Validation, and Test.
- Use stratified sampling based on `2_way_label` whenever possible.
- Use a fixed `random_state` to make the sampling reproducible.
- Preserve the selected original `id` values.

### Step 2: Share Selected IDs

After sampling, the Text-Only Model member shares the selected IDs for each split with the Image-Only and Multimodal Model members.

### Step 3: Filter Image-Only and Mixed Data

The other model members use the shared IDs to filter their respective datasets.

- The Image-Only Model filters `Image_Only_Data/` using the selected IDs.
- The Multimodal Model filters `Mixed_Data/` using the same selected IDs.

They should not independently select random samples.

### Step 4: Handle Missing Images

Not every post in the Text-Only dataset has a valid image.

Therefore, the Image-Only and Mixed subsets may contain fewer samples than the original Text-Only sample.

Model members should track the IDs of images that were successfully downloaded and processed.

### Important

- Never combine Train, Validation, and Test data during sampling.
- Do not move samples between splits.
- Do not independently sample different IDs for each model.
- Keep the original IDs throughout the entire workflow.

---

## 9. Model Evaluation and Prediction Handoff

After training and testing, each model member must provide prediction results to the Evaluation member.

The expected prediction files are:

```text
text_model_predictions.csv
image_model_predictions.csv
multimodal_model_predictions.csv
```

Each prediction file should contain at least:

| Column | Description |
|---|---|
| `id` | Original post ID |
| `y_true` | Actual label |
| `y_pred` | Predicted label |

If possible, each model should also provide class probabilities, for example:

- `probability_class_0`
- `probability_class_1`

### Fair Model Comparison

For a fair comparison:

1. Match predictions using the original `id`.
2. Verify that the actual labels (`y_true`) agree across models.
3. Identify the common Test IDs available for all three models.
4. Compare model performance using the same Test IDs whenever possible.

If some models cannot provide predictions for all common IDs because of image download or processing failures, the Evaluation member should report the actual number of evaluated samples and clearly state the limitation.

### Evaluation Metrics

The following metrics can be used to evaluate and compare the models:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC (when class probabilities are available)
- Confusion Matrix

The final comparison should be based on the same evaluation samples whenever possible.

---

## 10. Important Notes

- The original Train, Validation, and Test splits must remain separate.
- The original Fakeddit post IDs must not be changed.
- All models must use the same binary label mapping.
- Image URLs are not equivalent to locally downloaded image files.
- Image download and preprocessing are handled by the corresponding model pipelines.
- The image URL validation cache is provided to support preprocessing and should not be treated as model input.
- Shared sampling IDs should be used to maintain consistency across the three model approaches.

---

## 11. Preprocessing Notebook

The preprocessing notebook is included in this repository:

`Fake_News_Data_Preprocessing_Final.ipynb`

It documents the dataset preparation and preprocessing workflow used to generate the nine CSV files and the image URL validation cache.

---

## 12. Project Goal

The main goal is to compare the performance of three approaches for fake news detection:

- Text-based classification.
- Image-based classification.
- Multimodal classification using both text and images.

By evaluating these approaches on consistent data splits and shared test samples, the project aims to investigate the contribution of textual and visual information to fake news detection.
