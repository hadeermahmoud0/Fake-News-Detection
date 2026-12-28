# Fake News Detection Using Multimodal Deep Learning

## Project Links

- **Live Demo:** [Fake News Detection – Streamlit App](https://fake-news-detection-cdxuwq6umk8dzzz876ti6i.streamlit.app/)
- **GitHub Repository:** [hadeermahmoud0/Fake-News-Detection](https://github.com/hadeermahmoud0/Fake-News-Detection)

---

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
- Evaluate classification performance using Accuracy, Precision, Recall, F1-Score, and ROC-AUC.

## 3. Dataset Description (Fakeddit)

The project uses the **Fakeddit dataset**, a dataset designed for fake news detection research.

The prepared data is organized into three dataset types: Text-Only, Image-Only, and Mixed (Text + Image). Each type is divided into training, validation, and testing splits.

### 3.1 Text-Only Datasets

| File                       | Split      | Number of Records | Columns                      |
| -------------------------- | ---------- | ----------------- | ---------------------------- |
| `train_text_only.csv`      | Training   | 804,378           | `id`, `title`, `2_way_label` |
| `validation_text_only.csv` | Validation | 84,721            | `id`, `title`, `2_way_label` |
| `test_text_only.csv`       | Testing    | 84,654            | `id`, `title`, `2_way_label` |

**Purpose:** These files contain the news/post title and its corresponding label. They are used as the input data for the Text-Only model.

- `id`: Unique record identifier.
- `title`: Text input used for classification.
- `2_way_label`: Ground-truth target label.

### 3.2 Image-Only Datasets

| File                   | Split      | Number of Records | Columns                          |
| ---------------------- | ---------- | ----------------- | -------------------------------- |
| `train_image.csv`      | Training   | 604,480           | `id`, `image_url`, `2_way_label` |
| `validation_image.csv` | Validation | 63,624            | `id`, `image_url`, `2_way_label` |
| `test_image.csv`       | Testing    | 63,606            | `id`, `image_url`, `2_way_label` |

**Purpose:** These files are used by the Image-Only model. They contain image URLs that passed the image URL validation process.

- `id`: Unique record identifier.
- `image_url`: URL of the image associated with the record.
- `2_way_label`: Ground-truth target label.

**Note:** `image_url` is a web URL, not a local image path. The CSV files do not contain downloaded image files or image tensors. Images must be downloaded and prepared by the image-model implementation.

### 3.3 Mixed (Text + Image) Datasets

| File                   | Split      | Number of Records | Columns                                   |
| ---------------------- | ---------- | ----------------- | ----------------------------------------- |
| `train_mixed.csv`      | Training   | 534,209           | `id`, `title`, `image_url`, `2_way_label` |
| `validation_mixed.csv` | Validation | 56,267            | `id`, `title`, `image_url`, `2_way_label` |
| `test_mixed.csv`       | Testing    | 56,190            | `id`, `title`, `image_url`, `2_way_label` |

**Purpose:** These files contain both the news title and its corresponding image URL. They are intended for the Multimodal model, which combines textual and visual information.

- `id`: Unique record identifier.
- `title`: Text input.
- `image_url`: URL of the corresponding image.
- `2_way_label`: Ground-truth target label.

**Note:** These CSV files are data manifests. They do not contain downloaded images or fused model representations.

### 3.4 Label Mapping

The target column is named `2_way_label`.

| Label | Meaning          |
| ----- | ---------------- |
| `0`   | Fake News        |
| `1`   | Real (True) News |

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

| Column           | Description                                                                                  |
| ---------------- | -------------------------------------------------------------------------------------------- |
| `image_url`      | The image URL that was checked.                                                              |
| `is_valid_image` | Indicates whether the URL returned content that could be read as an image during validation. |

**Image URL validation summary:**

| Description                                   | Count   |
| --------------------------------------------- | ------- |
| Non-empty image URL rows in the source splits | 771,698 |
| Unique URLs checked                           | 750,467 |
| URLs marked valid                             | 716,060 |
| URLs marked invalid/unreadable                | 34,407  |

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

| Column        | Purpose                                              |
| ------------- | ---------------------------------------------------- |
| `id`          | Preserves the unique identifier of each news record. |
| `title`       | Provides the text input to the model.                |
| `2_way_label` | Provides the target class.                           |

#### 4.3.3 Tokenization

A Keras Tokenizer was used to convert words into numerical tokens.

Tokenizer settings:

| Parameter               | Value    |
| ----------------------- | -------- |
| Maximum vocabulary size | `50,000` |
| Out-of-vocabulary token | `<OOV>`  |

Words outside the configured vocabulary are represented using the out-of-vocabulary token.

#### 4.3.4 Sequence Padding

News titles have different lengths. Padding was applied to make all sequences the same length.

| Parameter               | Value  |
| ----------------------- | ------ |
| Maximum sequence length | `19`   |
| Padding                 | `post` |
| Truncating              | `post` |

The maximum sequence length of 19 was selected based on the 95th percentile of the text sequence lengths. Post-padding adds zeros at the end of shorter sequences, while post-truncating removes tokens from the end of sequences that exceed the maximum length.

#### 4.3.5 Final Preprocessed Text Data

After tokenization and padding, the resulting input arrays had the following shapes:

| Dataset Split | Number of Records | Padded Input Shape |
| ------------- | ----------------- | ------------------ |
| Training      | 804,378           | `(804378, 19)`     |
| Validation    | 84,721            | `(84721, 19)`      |
| Testing       | 84,654            | `(84654, 19)`      |

The record IDs and labels were retained separately to support evaluation and record matching.

### 4.4 Image-Only Data Preprocessing

The Image-Only dataset was prepared for CNN Transfer Learning and Fine-Tuning using ResNet50. Preprocessing converts image URLs into resized, normalized numerical tensors compatible with pretrained vision networks.

#### 4.4.1 Subsampling & Download

Due to dataset scale and storage limitations, a random subsample (`random_state=42`, not stratified) of each split was requested and downloaded using concurrent threading (`max_workers=32`). Images were resized to 224×224 at download time. Some downloads failed (unreachable or removed URLs), so the final number of usable images is lower than the number requested:

| Dataset Split | Requested Sample Size | Downloaded / Validated Records | Local Storage Path   |
| ------------- | --------------------- | ------------------------------ | -------------------- |
| Training      | 75,000                | 48,307                         | `images_data/train/` |
| Validation    | 10,000                | 6,442                          | `images_data/val/`   |
| Testing       | 10,000                | 6,433                          | `images_data/test/`  |

#### 4.4.2 Image Data Generators & Augmentation

Images were resized and normalized using Keras `ImageDataGenerator`. To guarantee exact ID alignment for downstream Multimodal Fusion, feature extraction generators were executed with `shuffle=False`:

| Parameter       | Training Setting | Validation / Testing Setting | Feature Extraction Setting |
| --------------- | ---------------- | ---------------------------- | -------------------------- |
| Target Size     | `(224, 224)`     | `(224, 224)`                 | `(224, 224)`               |
| Rescaling       | `1./255`         | `1./255`                     | `1./255`                   |
| Horizontal Flip | `True`           | `False`                      | `False`                    |
| Zoom Range      | `0.1`            | `None`                       | `None`                     |
| Shuffle         | `True`           | `False`                      | `False`                    |
| Batch Size      | `64`             | `64`                         | `64`                       |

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

| Parameter               | Value                           |
| ----------------------- | ------------------------------- |
| Maximum vocabulary size | 50,000                          |
| Maximum sequence length | 19                              |
| Embedding dimension     | 128                             |
| LSTM units              | 128                             |
| Text feature dimension  | 128                             |
| Spatial Dropout         | 0.2                             |
| Dropout                 | 0.3                             |
| Optimizer               | Adam                            |
| Learning rate           | 0.001                           |
| Loss function           | Sparse Categorical Crossentropy |
| Output activation       | Softmax                         |
| Number of classes       | 2                               |

#### 5.1.3 Model Training

Training history:

| Epoch | Training Accuracy | Training Loss | Validation Accuracy | Validation Loss |
| ----- | ----------------- | ------------- | ------------------- | --------------- |
| 1     | 86.71%            | 0.3112        | 88.26%              | 0.27823         |
| 2     | 89.62%            | 0.2496        | 88.43%              | 0.2817          |
| 3     | 92.03%            | 0.1967        | 88.15%              | 0.3108          |

The best checkpoint was restored from Epoch 1.

#### 5.1.4 Text-Only Model Evaluation

| Metric    | Result |
| --------- | ------ |
| Test Loss | 0.2800 |
| Accuracy  | 88.21% |
| Precision | 89.03% |
| Recall    | 87.16% |
| F1-Score  | 88.09% |

Class-wise performance:

| Class                | Precision | Recall   | F1-Score | Support    |
| -------------------- | --------- | -------- | -------- | ---------- |
| Fake News            | 0.87      | 0.89     | 0.88     | 42,310     |
| Real News            | 0.89      | 0.87     | 0.88     | 42,344     |
| **Macro Average**    | **0.88**  | **0.88** | **0.88** | **84,654** |
| **Weighted Average** | **0.88**  | **0.88** | **0.88** | **84,654** |

### 5.2 Image-Only Model: ResNet50 (Fine-Tuned)

The Image-Only approach uses Transfer Learning and Fine-Tuning via a pretrained ResNet50 backbone to extract visual features and classify news images.

#### 5.2.1 Architecture & Feature Extractor Design

1. **Base Network:** Pretrained ResNet50 on ImageNet with the last **30 layers unfrozen** for domain-specific fine-tuning.
2. **Pooling Layer:** Global Average Pooling 2D.
3. **Dense Feature Layer:** 128-dimensional Dense layer (`image_features`) with ReLU activation, matching the 128-dimensional output of the Text Model for downstream multimodal fusion.
4. **Dropout Layer:** Regularization rate of 0.4.
5. **Output Layer:** Single unit with Sigmoid activation for binary classification.

#### 5.2.2 Model Configuration

| Parameter               | Value                                        |
| ----------------------- | -------------------------------------------- |
| Base Architecture       | ResNet50 (ImageNet Pretrained)               |
| Input Shape             | `(224, 224, 3)`                              |
| Fine-Tuning Strategy    | Last 30 layers unfrozen (`trainable = True`) |
| Image Feature Dimension | 128                                          |
| Dropout Rate            | 0.4                                          |
| Optimizer               | Adam                                         |
| Initial Learning Rate   | `1e-5` (with `ReduceLROnPlateau`)            |
| Loss Function           | Binary Crossentropy                          |
| Output Activation       | Sigmoid                                      |

#### 5.2.3 Model Training

Training history with Early Stopping and Learning Rate Scheduling (755 steps/epoch):

| Epoch | Training Accuracy | Training Loss | Validation Accuracy | Validation Loss | Learning Rate |
| ----- | ----------------- | ------------- | ------------------- | --------------- | ------------- |
| 1     | 58.60%            | 0.6667        | 58.57%              | 0.6619          | `1.00e-05`    |
| 2     | 60.49%            | 0.6532        | 55.51%              | 0.6826          | `1.00e-05`    |
| 3     | 61.46%            | 0.6459        | 60.15%              | 0.6517          | `5.00e-06`    |
| 4     | 62.12%            | 0.6399        | 59.93%              | 0.6558          | `5.00e-06`    |
| 5     | 62.86%            | 0.6337        | 60.99%              | 0.6567          | `2.50e-06`    |

*(Best weights were automatically restored from the lowest validation loss checkpoint at Epoch 3).*

#### 5.2.4 Image-Only Model Evaluation

Evaluating performance on the image test split (6,433 records) yields:

| Metric               | Result     |
| -------------------- | ---------- |
| Accuracy             | **62.00%** |
| Precision (Weighted) | **0.62**   |
| Recall (Weighted)    | **0.62**   |
| F1-Score (Weighted)  | **0.62**   |

Class-wise performance:

| Class                | Precision | Recall   | F1-Score | Support   |
| -------------------- | --------- | -------- | -------- | --------- |
| Fake News            | 0.61      | 0.55     | 0.58     | 3,021     |
| Real News            | 0.63      | 0.69     | 0.66     | 3,412     |
| **Macro Average**    | **0.62**  | **0.62** | **0.62** | **6,433** |
| **Weighted Average** | **0.62**  | **0.62** | **0.62** | **6,433** |

Trained weights, extracted `.npy` feature files, and matching `.npy` ID arrays for all three splits (train, validation, test) are hosted directly in `image_model_outputs/` and on Google Drive:

- **Google Drive Model & Features Link:** [https://drive.google.com/drive/folders/1pi5cRQIoxs45F0PwF4_DTCa3picOYeob?usp=sharing](https://drive.google.com/drive/folders/1pi5cRQIoxs45F0PwF4_DTCa3picOYeob?usp=sharing)

## 6. Model Performance Comparison

| Approach         | Architecture                      | Sample Size (Train / Test) | Accuracy   | Precision | Recall   | F1-Score |
| ---------------- | --------------------------------- | -------------------------- | ---------- | --------- | -------- | -------- |
| Text-Only Model  | LSTM                              | 804,378 / 84,654           | 88.21%     | 0.89      | 0.87     | 0.88     |
| Image-Only Model | ResNet50 (Fine-Tuned)             | 48,307 / 6,433             | **62.00%** | **0.62**  | **0.62** | **0.62** |
| Multimodal Model | Fusion Network (Early Fusion MLP) | 45,894 / 6,098             | 86.65%     | 0.88      | 0.88     | 0.88     |

**Note:** The three approaches were evaluated on different test samples (see Section 10), so these figures are not a direct same-sample comparison.

## 7. Multimodal Feature Extraction & Fusion

The multimodal experiment uses the text and image feature representations produced by the corresponding model pipelines. The extracted features were aligned using the news record IDs before fusion to ensure that each text feature vector was combined with the image feature vector belonging to the same news item.

Only records that have both a valid downloaded image and a `title` are used. Images without a title (2,413 train, 328 validation, 335 test) are excluded from the multimodal experiment.

### 7.1 Feature Representations

Both modalities were represented using 128-dimensional feature vectors:

| Modality       | Feature Dimension |
| -------------- | ----------------- |
| Text Features  | 128               |
| Image Features | 128               |
| Fused Features | 256               |

The text and image features were concatenated to create a 256-dimensional fused representation for each matched news record.

### 7.2 Train, Validation & Test Splits

The aligned multimodal data was divided into training, validation, and testing sets. The saved split arrays contain the fused features, the individual modality features, labels, and record IDs.

| Split      | Number of Records | Text Feature Shape | Image Feature Shape | Fused Feature Shape |
| ---------- | ----------------- | ------------------ | ------------------- | ------------------- |
| Training   | 45,894            | `(45894, 128)`     | `(45894, 128)`      | `(45894, 256)`      |
| Validation | 6,114             | `(6114, 128)`      | `(6114, 128)`       | `(6114, 256)`       |
| Testing    | 6,098             | `(6098, 128)`      | `(6098, 128)`       | `(6098, 256)`       |

Label distribution of the aligned splits (Fake `0` / Real `1`): Train 20,316 / 25,578, Validation 2,740 / 3,374, Test 2,686 / 3,412.

The corresponding label arrays contain the same number of records as their feature arrays. Record IDs were retained to support alignment and consistency checks. Train, validation, and test IDs are completely disjoint, and no validation or test record was used to train the image feature extractor.

### 7.3 Saved Split Files

The `multimodel/splits/` directory contains the arrays used by the multimodal experiments:

| File                | Description                                 |
| ------------------- | ------------------------------------------- |
| `X_train_text.npy`  | Training text feature vectors               |
| `X_val_text.npy`    | Validation text feature vectors             |
| `X_test_text.npy`   | Testing text feature vectors                |
| `X_train_image.npy` | Training image feature vectors              |
| `X_val_image.npy`   | Validation image feature vectors            |
| `X_test_image.npy`  | Testing image feature vectors               |
| `X_train_fused.npy` | Training fused text-image feature vectors   |
| `X_val_fused.npy`   | Validation fused text-image feature vectors |
| `X_test_fused.npy`  | Testing fused text-image feature vectors    |
| `y_train.npy`       | Training labels                             |
| `y_val.npy`         | Validation labels                           |
| `y_test.npy`        | Testing labels                              |
| `train_ids.npy`     | Training record IDs                         |
| `val_ids.npy`       | Validation record IDs                       |
| `test_ids.npy`      | Testing record IDs                          |

The label mapping remains consistent with the project-wide mapping: `0` represents Fake News and `1` represents Real (True) News.

## 8. Multimodal Model Architectures

The multimodal experiments compare models trained using text features, image features, and combined text-image features.

### 8.1 Text-Only MLP

The Text-Only MLP uses the extracted 128-dimensional text feature vectors as input and learns a classification function using fully connected layers.

### 8.2 Image-Only MLP

The Image-Only MLP uses the extracted 128-dimensional image feature vectors as input. It provides a visual-only baseline for comparison with the text-based and multimodal approaches.

### 8.3 Early Fusion MLP

The Early Fusion approach concatenates the 128-dimensional text and image feature vectors into a single 256-dimensional representation. The fused representation is then passed through an MLP classification network.

### 8.4 Multimodal Gated Fusion (GMU)

The Gated Multimodal Unit (GMU) combines the text and image representations using a gating mechanism. The gate learns how to control the contribution of each modality to the joint representation before classification.

## 9. Multimodal Model Training

The multimodal models were trained using the training split, while the validation split was used to monitor model performance during training.

The saved training history records the following number of epochs:

| Model                         | Recorded Epochs |
| ----------------------------- | --------------- |
| Text-Only MLP                 | 30              |
| Image-Only MLP                | 8               |
| Early Fusion MLP              | 15              |
| Multimodal Gated Fusion (GMU) | 10              |

Early stopping on validation loss was used for all models, and the best checkpoint of each model was restored. Training history was saved in `multimodel/training_history.json`. The training curves were saved in `multimodel/training_curves.png`.

## 10. Multimodal Evaluation Results

The following results were recorded for the multimodal experiment on the matched test set (6,098 records):

| Model                         | Accuracy   | F1-Score   | ROC-AUC    |
| ----------------------------- | ---------- | ---------- | ---------- |
| Original Text LSTM            | 85.37%     | 86.85%     | 93.37%     |
| Text-Only MLP                 | 85.86%     | 87.33%     | 93.57%     |
| Image-Only MLP                | 65.02%     | 72.92%     | 68.05%     |
| Early Fusion MLP              | **86.65%** | **88.11%** | **93.98%** |
| Multimodal Gated Fusion (GMU) | 86.39%     | 87.73%     | 93.96%     |

Early Fusion MLP achieved the highest Accuracy, F1-Score, and ROC-AUC among the models listed in this multimodal experiment. The Gated Fusion model achieved a Precision of 88.49% and a Recall of 86.99% for the Real News class, and a Recall of 85.63% for the Fake News class.

The results indicate that text features provide a much stronger signal than image features in this experiment. Both fusion models performed slightly better than the Text-Only MLP (by about 0.5 to 0.8 accuracy points), and the Early Fusion and Gated Fusion models performed very close to each other. With a test set of 6,098 records, differences of this size are small and should be interpreted with caution.

Comparison note: The results in this section belong to the additional multimodal experiment and should be interpreted separately from the earlier Text-Only LSTM and Image-Only ResNet50 results reported in Sections 5 and 6. The multimodal test set contains 6,098 records (only records with both an image and a title), while the Image-Only test set contains 6,433 records and the Text-Only test set contains 84,654 records. The 335 records that are in the Image-Only test set but not in the multimodal test set are images without a title, and all of them are Fake News. For this reason, the same Text LSTM reports 88.21% accuracy in Section 5 and 85.37% in this section. The metrics should not be treated as a direct same-sample comparison.

## 11. Multimodal Evaluation Artifacts

The multimodal experiment generated evaluation and visualization files in the `multimodel/` directory:

| File                            | Description                                   |
| ------------------------------- | --------------------------------------------- |
| `best_multimodal_model.keras`   | Saved best multimodal model                   |
| `early_fusion_mlp.keras`        | Saved Early Fusion MLP model                  |
| `text_only_mlp.keras`           | Saved Text-Only MLP model                     |
| `image_only_mlp.keras`          | Saved Image-Only MLP model                    |
| `training_history.json`         | Recorded training metrics across epochs       |
| `training_curves.png`           | Training and validation curves                |
| `evaluation_metrics.csv`        | Evaluation metrics in CSV format              |
| `evaluation_metrics.json`       | Evaluation metrics in JSON format             |
| `classification_reports.txt`    | Classification reports                        |
| `confusion_matrices.npz`        | Saved confusion matrix arrays                 |
| `confusion_matrices.png`        | Confusion matrix visualization                |
| `roc_curves_and_comparison.png` | ROC curves and model comparison visualization |
| `test_predictions.csv`          | Test-set predictions                          |

The `legacy_pytorch_results/` subdirectory contains results from an earlier PyTorch experiment and is kept separate from the current TensorFlow/Keras multimodal outputs.

## 12. Model Evaluation & Comparison

This section presents the evaluation and comparison of four trained deep learning models using the same matched test dataset.

### 12.1 Test Data Validation

The evaluation was performed on a matched test set containing **6,098 news records**.

The test dataset contains:
- **2,686 Fake News records**
- **3,412 Real News records**

Before evaluation, the test data was validated to ensure:
- No duplicate test IDs.
- Consistent label mapping: `0` for Fake News and `1` for Real News.
- Correct alignment of image features using news record IDs.
- Matching numbers of text features, image features, and labels.

The validation process completed successfully.

### 12.2 Models Evaluated

Four trained models were evaluated:

1. **Original Text LSTM:** Uses tokenized news titles as input.
2. **Image-only MLP:** Uses extracted 128-dimensional image feature vectors.
3. **Early Fusion MLP:** Combines 128-dimensional text and image feature vectors.
4. **Multimodal Gated Fusion:** Combines text and image features using a gating mechanism.

### 12.3 Evaluation Metrics

The models were evaluated using:

- **Accuracy:** Measures the overall proportion of correct predictions.
- **Precision:** Measures the proportion of predicted Real News records that are actually Real News.
- **Recall:** Measures the proportion of actual Real News records correctly identified.
- **F1-Score:** Combines Precision and Recall.
- **ROC-AUC:** Measures the model's ability to distinguish between Fake News and Real News.

The overall Precision, Recall, and F1-Score use Real News (`1`) as the positive class. Class-wise classification reports were also generated to evaluate both classes separately.

### 12.4 Overall Model Comparison

| Model | Accuracy | F1-Score | ROC-AUC |
|---|---:|---:|---:|
| Original Text LSTM | 85.37% | 86.85% | 93.37% |
| Image-only MLP | 65.02% | 72.92% | 68.05% |
| Early Fusion MLP | **86.65%** | **88.11%** | **93.98%** |
| Multimodal Gated Fusion | 86.39% | 87.73% | 93.96% |

### 12.5 Visual Evaluation

Three visualizations were generated to support the model comparison:

- **Overall Metrics Comparison:** Compares the five evaluation metrics across the four models.
- **Confusion Matrices:** Shows correct and incorrect predictions for Fake News and Real News for each model.
- **ROC Curves:** Compares the classification performance of the models at different decision thresholds.

### 12.6 Error Analysis

Error analysis was performed using the confusion matrix of each model.

The following values were calculated:

- **True Negative (TN):** Fake News correctly predicted as Fake News.
- **False Positive (FP):** Fake News incorrectly predicted as Real News.
- **False Negative (FN):** Real News incorrectly predicted as Fake News.
- **True Positive (TP):** Real News correctly predicted as Real News.

The total number of errors and error rate were also calculated for each model.

### 12.7 Key Findings

- **Early Fusion MLP** achieved the best overall performance, with the highest Accuracy (86.65%), F1-Score (88.11%), and ROC-AUC (93.98%).
- **Multimodal Gated Fusion** achieved the second-best overall performance.
- **Original Text LSTM** performed considerably better than the Image-only MLP.
- **Image-only MLP** achieved the lowest overall performance among the four models.
- Combining text and image features improved performance compared with using image features alone.

Overall, Early Fusion MLP achieved the strongest results on the matched test dataset.

### 12.8 Evaluation Files

The evaluation process generated the following files inside the `Models Evaluation & Comparison/Results` directory:

- `evaluation_metrics.csv` – Overall evaluation metrics for the four models.
- `class_wise_classification_report.csv` – Precision, Recall, and F1-Score for each class.
- `error_analysis_summary.csv` – Confusion matrix values, total errors, and error rates.
- `model_comparison.png` – Overall performance comparison.
- `confusion_matrices_comparison.png` – Confusion matrices for all four models.
- `roc_curves_comparison.png` – ROC curves comparison.

All essential evaluation files were also collected into `Evaluation_Comparison_Final.zip`.
## 13. Repository Structure

```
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
│   ├── train_text_features.npy
│   ├── validation_text_features.npy
│   ├── test_text_features.npy
│   └── text_model_predictions.csv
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
├── Multimodel.ipynb
├── multimodel/
│   ├── best_multimodal_model.keras
│   ├── early_fusion_mlp.keras
│   ├── text_only_mlp.keras
│   ├── image_only_mlp.keras
│   ├── training_history.json
│   ├── training_curves.png
│   ├── evaluation_metrics.csv
│   ├── evaluation_metrics.json
│   ├── classification_reports.txt
│   ├── confusion_matrices.npz
│   ├── confusion_matrices.png
│   ├── roc_curves_and_comparison.png
│   ├── test_predictions.csv
│   ├── splits/
│   │   ├── X_train_fused.npy, X_val_fused.npy, X_test_fused.npy
│   │   ├── X_train_text.npy, X_val_text.npy, X_test_text.npy
│   │   ├── X_train_image.npy, X_val_image.npy, X_test_image.npy
│   │   ├── y_train.npy, y_val.npy, y_test.npy
│   │   └── train_ids.npy, val_ids.npy, test_ids.npy
│   └── legacy_pytorch_results/
│       ├── README.txt
│       ├── classification_reports.txt
│       ├── confusion_matrices.npz and confusion_matrices.png
│       ├── evaluation_metrics.csv and evaluation_metrics.json
│       ├── roc_curves_and_comparison.png
│       ├── test_predictions.csv
│       └── training_curves.png and training_history.json
│
├
├── Models Evaluation & Comparison/
│   ├── Model_Evaluation_Comparison_Final.ipynb
│   └── Results/
│       ├── evaluation_metrics.csv
│       ├── class_wise_classification_report.csv
│       ├── error_analysis_summary.csv
│       ├── model_comparison.png
│       ├── confusion_matrices_comparison.png
│       └── roc_curves_comparison.png
│
├── Evaluation_Comparison_Final.zip

├── app/
│   ├── app.py
│   ├── predict.py
│   └── requirements.txt
└── README.md
```

Keep one central copy of `image_url_validation_cache.csv` in the project root. It is a preprocessing and validation record, not a model input file.

## 14. Record IDs and Dataset Consistency

The `id` column is the unique identifier for each news record. It should be preserved when filtering, sampling, preprocessing, and preparing model outputs.

If a smaller sample is used for experiments, sampling should be performed separately within the training, validation, and testing splits. Stratified sampling based on `2_way_label` is recommended where possible, and the chosen `random_state` should be recorded.

For comparisons involving more than one model, records should be matched using `id`. Image-based datasets may contain fewer records because some text records do not have a validated or successfully downloaded image. Any evaluation comparing multiple approaches should clearly identify which records were included.

## 15. Evaluation Metrics

The project uses standard classification metrics to evaluate model performance:

- **Accuracy:** The proportion of all predictions that are correct.
- **Precision:** The proportion of predicted positive cases that are correctly identified.
- **Recall:** The proportion of actual positive cases that are correctly identified.
- **F1-Score:** The harmonic mean of Precision and Recall.

A **Confusion Matrix** can also be used to show correct and incorrect predictions for each class. ROC-AUC may be reported when class probabilities are available.

For a fair comparison between the three approaches, metrics should be calculated on the same test records where possible. If different records are used, the evaluated sample sizes and this limitation should be clearly reported.

## 16. GitHub and Dataset Hosting Notes

Before uploading project files:

- Check the size of each CSV file.
- Avoid uploading downloaded image collections or other large generated files unless the repository is intended to store them.
- GitHub blocks regular files larger than **100 MB** (and files larger than **25 MB** via web browser uploads). For large models and feature files, use Git LFS or Google Drive storage and provide external download links.
- Do not commit passwords, API keys, access tokens, or private information.
- Follow the Fakeddit dataset license and source terms before sharing or redistributing dataset files.

The README should be kept in the repository root so that it is visible when the project is opened.



### 17.1 Live Application

The project is deployed using Streamlit and can be accessed through the following link:

**[Open the Fake News Detection App](https://fake-news-detection-cdxuwq6umk8dzzz876ti6i.streamlit.app/)**

The application provides an interface for submitting news content and viewing the model's prediction and confidence.

### 17.2 How to Use the Application

1. Open the [Streamlit application](https://fake-news-detection-cdxuwq6umk8dzzz876ti6i.streamlit.app/).
2. Use the available input fields to provide the news text and/or upload an image, according to the options displayed in the application.
3. Submit the input for prediction.
4. Review the predicted class and the confidence value displayed by the application.

The available inputs and prediction behavior depend on the options implemented in the deployed interface.

### 17.3 Run the Application Locally

Make sure Python is installed, then open a terminal in the project directory and run:

```bash
cd app
pip install -r requirements.txt
python -m streamlit run app.py
```

After Streamlit starts, open the local URL printed in the terminal.

### 17.4 Application Files

| File | Description |
|---|---|
| `app.py` | Streamlit interface for entering news text, uploading an image, and displaying the prediction and confidence. |
| `predict.py` | Prediction logic called by the application. |
| `requirements.txt` | Python dependencies required to run the application. |

---

## 18. Project Links

- **Live Demo:** [Fake News Detection – Streamlit App](https://fake-news-detection-cdxuwq6umk8dzzz876ti6i.streamlit.app/)
- **Source Code:** [GitHub Repository](https://github.com/hadeermahmoud0/Fake-News-Detection)

