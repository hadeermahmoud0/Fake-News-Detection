# Fake News Detection Using Multimodal Deep Learning

## 1. Project Overview

This project aims to detect fake news using deep learning techniques by analyzing the information associated with each news item.

The project explores three approaches:

1. **Text-Only Model**
2. **Image-Only Model**
3. **Multimodal Model (Text + Image)**

The original Fakeddit training, validation, and testing splits were preserved. Separate datasets were prepared according to the input requirements of each approach. The project also investigates whether combining textual and visual information can improve fake news classification.

The project uses the binary target column `2_way_label`:

- `0`: Fake News
- `1`: Real (True) News

## 2. Project Objectives

The main objectives of this project are:

- Develop deep learning models for fake news detection.
- Analyze news text to identify patterns associated with fake and real news.
- Analyze news images as a visual source of information.
- Combine textual and visual features using a multimodal approach.
- Compare the performance of Text-Only, Image-Only, and Multimodal models.
- Evaluate classification performance using Accuracy, Precision, Recall, and F1-Score.

## 3. Dataset Description (Fakeddit)

The project uses the **Fakeddit dataset**, a dataset designed for fake news detection research.

The prepared data is organized into three dataset types: Text-Only, Image-Only, and Mixed (Text + Image). Each type is divided into training, validation, and testing splits.

### 3.1 Text-Only Datasets

| File | Split | Number of Records | Columns |
|---|---|---:|---|
| `train_text.csv` | Training | 804,378 | `id`, `title`, `2_way_label` |
| `validation_text.csv` | Validation | 84,721 | `id`, `title`, `2_way_label` |
| `test_text.csv` | Testing | 84,654 | `id`, `title`, `2_way_label` |

**Purpose:** These files contain the news/post title and its corresponding label. They are used as the input data for the Text-Only model.

- `id`: Unique record identifier.
- `title`: Text input used for classification.
- `2_way_label`: Ground-truth target label.

### 3.2 Image-Only Datasets

| File | Split | Number of Records | Columns |
|---|---|---:|---|
| `train_image.csv` | Training | 604,480 | `id`, `image_url`, `2_way_label` |
| `validation_image.csv` | Validation | 63,624 | `id`, `image_url`, `2_way_label` |
| `test_image.csv` | Testing | 63,606 | `id`, `image_url`, `2_way_label` |

**Purpose:** These files are used by the Image-Only model. They contain image URLs that passed the image URL validation process.

- `id`: Unique record identifier.
- `image_url`: URL of the image associated with the record.
- `2_way_label`: Ground-truth target label.

**Note:** `image_url` is a web URL, not a local image path. The CSV files do not contain downloaded image files or image tensors. Images must be downloaded and prepared by the image-model implementation.

### 3.3 Mixed (Text + Image) Datasets

| File | Split | Number of Records | Columns |
|---|---|---:|---|
| `train_mixed.csv` | Training | 534,209 | `id`, `title`, `image_url`, `2_way_label` |
| `validation_mixed.csv` | Validation | 56,267 | `id`, `title`, `image_url`, `2_way_label` |
| `test_mixed.csv` | Testing | 56,190 | `id`, `title`, `image_url`, `2_way_label` |

**Purpose:** These files contain both the news title and its corresponding image URL. They are intended for the Multimodal model, which combines textual and visual information.

- `id`: Unique record identifier.
- `title`: Text input.
- `image_url`: URL of the corresponding image.
- `2_way_label`: Ground-truth target label.

**Note:** These CSV files are data manifests. They do not contain downloaded images or fused model representations.

### 3.4 Label Mapping

The target column is named `2_way_label`.

| Label | Meaning |
|---:|---|
| `0` | Fake News |
| `1` | Real (True) News |

This mapping was verified by comparing `2_way_label` with `3_way_label` across the Train, Validation, and Test splits. The original label values should remain consistent throughout preprocessing, training, and evaluation.

## 4. Data Preprocessing

### 4.1 Dataset Preparation

The original Fakeddit train, validation, and test splits were preserved. Each dataset was filtered according to the input requirements of its corresponding approach:

- **Text-Only:** Records containing the news `id`, `title`, and `2_way_label`.
- **Image-Only:** Records containing the news `id`, `image_url`, and `2_way_label`, after image URL validation.
- **Mixed:** Records containing the news `id`, `title`, `image_url`, and `2_way_label`, after image URL validation.

The `id` column was retained to preserve the identity of each news record across the prepared datasets.

### 4.2 Image URL Validation

Before preparing the Image-Only and Mixed datasets, image URLs were checked to identify URLs that returned content readable as an image.

The validation results were saved in `image_url_validation_cache.csv`.

The cache contains two columns:

| Column | Description |
|---|---|
| `image_url` | The image URL that was checked. |
| `is_valid_image` | Indicates whether the URL returned content that could be read as an image during validation. |

**Image URL validation summary:**

| Description | Count |
|---|---:|
| Non-empty image URL rows in the source splits | 771,698 |
| Unique URLs checked | 750,467 |
| URLs marked valid | 716,060 |
| URLs marked invalid/unreadable | 34,407 |

The cache avoids repeating the URL validation process and records which URLs passed the preprocessing check. It is not a training dataset and should not be used as model input.

A URL marked valid during preprocessing may still fail during a later download. For example, the remote host may remove the image or block a later request. Therefore, successful downloads should be checked separately.

### 4.3 Text-Only Data Preprocessing

The Text-Only dataset was prepared for the LSTM model. The preprocessing process converts the news titles from text into numerical sequences that can be processed by the neural network.

#### 4.3.1 Loading the Dataset

The training, validation, and testing CSV files were loaded into Pandas DataFrames.

The files used were:

- `train_text_only.csv`
- `validation_text_only.csv`
- `test_text_only.csv`

#### 4.3.2 Selecting the Required Columns

The following columns were used:

| Column | Purpose |
|---|---|
| `id` | Preserves the unique identifier of each news record. |
| `title` | Provides the text input to the model. |
| `2_way_label` | Provides the target class. |

#### 4.3.3 Tokenization

A Keras Tokenizer was used to convert words into numerical tokens.

Tokenizer settings:

| Parameter | Value |
|---|---|
| Maximum vocabulary size | `50,000` |
| Out-of-vocabulary token | `<OOV>` |

Words outside the configured vocabulary are represented using the out-of-vocabulary token.

#### 4.3.4 Sequence Padding

News titles have different lengths. Padding was applied to make all sequences the same length.

| Parameter | Value |
|---|---|
| Maximum sequence length | `19` |
| Padding | `post` |
| Truncating | `post` |

The maximum sequence length of 19 was selected based on the 95th percentile of the text sequence lengths. Post-padding adds zeros at the end of shorter sequences, while post-truncating removes tokens from the end of sequences that exceed the maximum length.

#### 4.3.5 Final Preprocessed Text Data

After tokenization and padding, the resulting input arrays had the following shapes:

| Dataset Split | Number of Records | Padded Input Shape |
|---|---:|---|
| Training | 804,378 | `(804378, 19)` |
| Validation | 84,721 | `(84721, 19)` |
| Testing | 84,654 | `(84654, 19)` |

The record IDs and labels were retained separately to support evaluation and record matching.

### 4.4 Image-Only Data Preprocessing

The Image-Only dataset was prepared for CNN Transfer Learning using ResNet50. Preprocessing converts image URLs into resized, normalized numerical tensors compatible with pretrained vision networks.

#### 4.4.1 Subsampling & Download

Due to dataset scale and storage limitations, a stratified random subsample of verified images was downloaded using concurrent threading:

| Dataset Split | Downloaded / Validated Records | Local Storage Path |
|---|---:|---|
| Training | 9,652 | `images_data/train/` |
| Validation | 1,613 | `images_data/val/` |
| Testing | 1,597 | `images_data/test/` |

#### 4.4.2 Image Data Generators & Augmentation

Images were resized and normalized using Keras `ImageDataGenerator`. To guarantee exact ID alignment for downstream Multimodal Fusion, feature extraction generators were executed with `shuffle=False`:

| Parameter | Training Setting | Validation / Testing Setting | Feature Extraction Setting |
|---|---|---|---|
| Target Size | `(224, 224)` | `(224, 224)` | `(224, 224)` |
| Rescaling | `1./255` | `1./255` | `1./255` |
| Horizontal Flip | `True` | `False` | `False` |
| Zoom Range | `0.1` | `None` | `None` |
| Shuffle | `True` | `False` | `False` |
| Batch Size | `32` | `32` | `32` |

## 5. Model Architectures & Experiments

### 5.1 Text-Only Model: LSTM

The Text-Only approach uses a Long Short-Term Memory (LSTM) neural network to learn patterns and relationships in news titles and classify them as fake or real.

#### 5.1.1 Model Architecture

The model consists of the following layers:

1. **Input Layer:** Receives the padded token sequences of length 19.
2. **Embedding Layer:** Converts token IDs into dense vector representations.
3. **SpatialDropout1D:** Applies dropout to embedding features to help reduce overfitting.
4. **LSTM Layer:** Learns sequential information from the text.
5. **Dropout Layer:** Adds regularization after the LSTM layer.
6. **Dense Feature Layer:** Produces a 128-dimensional text feature representation.
7. **Output Layer:** Uses Softmax to predict the two classes.

#### 5.1.2 Model Configuration

| Parameter | Value |
|---|---:|
| Maximum vocabulary size | 50,000 |
| Maximum sequence length | 19 |
| Embedding dimension | 128 |
| LSTM units | 128 |
| Text feature dimension | 128 |
| Spatial Dropout | 0.2 |
| Dropout | 0.3 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Sparse Categorical Crossentropy |
| Output activation | Softmax |
| Number of classes | 2 |

#### 5.1.3 Model Training

Training history:

| Epoch | Training Accuracy | Training Loss | Validation Accuracy | Validation Loss |
|---:|---:|---:|---:|---:|
| 1 | 86.71% | 0.3112 | 88.26% | 0.27823 |
| 2 | 89.62% | 0.2496 | 88.43% | 0.2817 |
| 3 | 92.03% | 0.1967 | 88.15% | 0.3108 |

The best checkpoint was restored from Epoch 1.

#### 5.1.4 Text-Only Model Evaluation

| Metric | Result |
|---|---:|
| Test Loss | 0.2800 |
| Accuracy | 88.21% |
| Precision | 89.03% |
| Recall | 87.16% |
| F1-Score | 88.09% |

Class-wise performance:

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Fake News | 0.87 | 0.89 | 0.88 | 42,310 |
| Real News | 0.89 | 0.87 | 0.88 | 42,344 |
| **Macro Average** | **0.88** | **0.88** | **0.88** | **84,654** |
| **Weighted Average** | **0.88** | **0.88** | **0.88** | **84,654** |

### 5.2 Image-Only Model: ResNet50

The Image-Only approach uses Transfer Learning via a pretrained ResNet50 backbone to extract visual features and classify news images.

#### 5.2.1 Architecture & Feature Extractor Design

1. **Base Network:** Pretrained ResNet50 on ImageNet (weights frozen).
2. **Pooling Layer:** Global Average Pooling 2D.
3. **Dense Feature Layer:** 128-dimensional Dense layer (`image_features`) with ReLU activation, matching the 128-dimensional output of the Text Model for downstream multimodal fusion.
4. **Dropout Layer:** Regularization rate of 0.3.
5. **Output Layer:** Single unit with Sigmoid activation for binary classification.

#### 5.2.2 Model Configuration

| Parameter | Value |
|---|---:|
| Base Architecture | ResNet50 (ImageNet Pretrained) |
| Input Shape | `(224, 224, 3)` |
| Base Layer Training | Frozen (`trainable = False`) |
| Image Feature Dimension | 128 |
| Dropout Rate | 0.3 |
| Optimizer | Adam |
| Learning Rate | 0.0001 |
| Loss Function | Binary Crossentropy |
| Output Activation | Sigmoid |

#### 5.2.3 Model Training

Training history over 5 epochs:

| Epoch | Training Accuracy | Training Loss | Validation Accuracy | Validation Loss |
|---:|---:|---:|---:|---:|
| 1 | 50.85% | 0.7192 | 54.68% | 0.6843 |
| 2 | 53.98% | 0.6907 | 57.47% | 0.6792 |
| 3 | 55.67% | 0.6840 | 57.41% | 0.6782 |
| 4 | 55.66% | 0.6826 | 58.03% | 0.6770 |
| 5 | 55.82% | 0.6825 | 55.86% | 0.6799 |

#### 5.2.4 Image-Only Model Evaluation

Evaluating performance on the image test split (1,597 records) yields:

| Metric | Result |
|---|---:|
| Accuracy | 56.00% |
| Precision | 0.57 |
| Recall | 0.56 |
| F1-Score | 0.56 |

Class-wise performance:

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Fake News | 0.50 | 0.61 | 0.55 | 706 |
| Real News | 0.62 | 0.51 | 0.56 | 891 |
| **Macro Average** | **0.56** | **0.56** | **0.56** | **1,597** |
| **Weighted Average** | **0.57** | **0.56** | **0.56** | **1,597** |

Trained weights, extracted `.npy` feature files, and matching `.npy` ID arrays for all three splits (train, validation, test) are hosted on Google Drive:
- **Google Drive Model & Features Link:** [https://drive.google.com/drive/folders/1pi5cRQIoxs45F0PwF4_DTCa3picOYeob?usp=sharing]

## 6. Model Performance Comparison

| Approach | Architecture | Subsample Size | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---:|---:|---:|---:|
| Text-Only Model | LSTM | 804,378 | 88.21% | 0.89 | 0.87 | 0.88 |
| Image-Only Model | ResNet50 | 9,652 | 56.00% | 0.57 | 0.56 | 0.56 |
| Multimodal Model | Fusion Network | TBD | TBD | TBD | TBD | TBD |

## 7. Repository Structure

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
├── text_model_outputs/
│   ├── text_lstm_model.keras
│   ├── text_feature_extractor.keras
│   └── train_text_features.npy
│
├── image_model_outputs/
│   ├── best_image_model.keras
│   ├── image_feature_extractor.keras
│   ├── train_image_features.npy
│   ├── validation_image_features.npy
│   ├── test_image_features.npy
│   ├── train_image_ids.npy
│   ├── validation_image_ids.npy
│   └── test_image_ids.npy
│
├── image_url_validation_cache.csv
├── Fake_News_Data_Preprocessing_Final.ipynb
├── Text_Processing_&_LSTM_Model.ipynb
├── Image_Processing_&_CNN_Model.ipynb
└── README.md

```

Keep one central copy of `image_url_validation_cache.csv` in the project root. It is a preprocessing and validation record, not a model input file.

## 8. Record IDs and Dataset Consistency

The `id` column is the unique identifier for each news record. It should be preserved when filtering, sampling, preprocessing, and preparing model outputs.

If a smaller sample is used for experiments, sampling should be performed separately within the training, validation, and testing splits. Stratified sampling based on `2_way_label` is recommended where possible, and the chosen `random_state` should be recorded.

For comparisons involving more than one model, records should be matched using `id`. Image-based datasets may contain fewer records because some text records do not have a validated or successfully downloaded image. Any evaluation comparing multiple approaches should clearly identify which records were included.

## 9. Evaluation Metrics

The project uses standard classification metrics to evaluate model performance:

* **Accuracy:** The proportion of all predictions that are correct.
* **Precision:** The proportion of predicted positive cases that are correctly identified.
* **Recall:** The proportion of actual positive cases that are correctly identified.
* **F1-Score:** The harmonic mean of Precision and Recall.

A **Confusion Matrix** can also be used to show correct and incorrect predictions for each class. ROC-AUC may be reported when class probabilities are available.

For a fair comparison between the three approaches, metrics should be calculated on the same test records where possible. If different records are used, the evaluated sample sizes and this limitation should be clearly reported.

## 10. GitHub and Dataset Hosting Notes

Before uploading project files:

* Check the size of each CSV file.
* Avoid uploading downloaded image collections or other large generated files unless the repository is intended to store them.
* GitHub blocks regular files larger than **100 MB** (and files larger than **25 MB** via web browser uploads). For large models and feature files, use Git LFS or Google Drive storage and provide external download links.
* Do not commit passwords, API keys, access tokens, or private information.
* Follow the Fakeddit dataset license and source terms before sharing or redistributing dataset files.

The README should be kept in the repository root so that it is visible when the project is opened.

```

```
