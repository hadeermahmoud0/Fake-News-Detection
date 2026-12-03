# Fake News Detection --- Dataset Documentation

## 1. Project Overview

This repository contains the prepared datasets for three fake-news
detection approaches:

1.  **Text-only model**
2.  **Image-only model**
3.  **Multimodal (text + image) model**

The original Fakeddit train, validation, and test splits were preserved.
Each dataset was filtered according to the input requirements of its
model. The CSV files contain dataset records and image URLs; they do
**not** contain downloaded image files.

## 2. Repository Structure

The recommended structure is:

``` text
deep-learning-project/
│
├── Text_Only/
│   ├── train_text.csv
│   ├── validation_text.csv
│   └── test_text.csv
│
├── Image_Only/
│   ├── train_image.csv
│   ├── validation_image.csv
│   └── test_image.csv
│
├── Mixed/
│   ├── train_mixed.csv
│   ├── validation_mixed.csv
│   └── test_mixed.csv
│
├── image_url_validation_cache.csv
│
├── Fake_News_Data_Preprocessing_Final.ipynb
|
└── README.md
```

Keep one copy of `image_url_validation_cache.csv` in the project root.
It is a preprocessing/validation record, not a model input file. If the
team has already placed a copy inside more than one folder, one central
copy is sufficient.

## 3. The Nine Dataset Files

### A. Text-only datasets

  -------------------------------------------------------------------------------
  File                    Split                             Rows Columns
  ----------------------- ---------------- --------------------- ----------------
  `train_text.csv`        Training                       804,378 `id`, `title`,
                                                                 `2_way_label`

  `validation_text.csv`   Validation                      84,721 `id`, `title`,
                                                                 `2_way_label`

  `test_text.csv`         Testing                         84,654 `id`, `title`,
                                                                 `2_way_label`
  -------------------------------------------------------------------------------

**Purpose:** These files are used by the Text Model to train, validate,
and test a model using the news/post title only.

-   `id`: Unique record identifier.
-   `title`: Text input to the model.
-   `2_way_label`: Ground-truth target label.

### B. Image-only datasets

  --------------------------------------------------------------------------------
  File                     Split                             Rows Columns
  ------------------------ ---------------- --------------------- ----------------
  `train_image.csv`        Training                       604,480 `id`,
                                                                  `image_url`,
                                                                  `2_way_label`

  `validation_image.csv`   Validation                      63,624 `id`,
                                                                  `image_url`,
                                                                  `2_way_label`

  `test_image.csv`         Testing                         63,606 `id`,
                                                                  `image_url`,
                                                                  `2_way_label`
  --------------------------------------------------------------------------------

**Purpose:** These files are used by the Image Model. They contain URLs
that passed the image URL validation process.

-   `id`: Unique record identifier.
-   `image_url`: URL of the image associated with the record.
-   `2_way_label`: Ground-truth target label.

**Important:** `image_url` is a web URL, not a local image path. The
Image Model member is responsible for downloading the images, checking
that the downloaded files can be opened, preprocessing/resizing them,
and preparing the image inputs for the model. The CSV files themselves
do not contain image tensors or downloaded images.

### C. Mixed (text + image) datasets

  --------------------------------------------------------------------------------
  File                     Split                             Rows Columns
  ------------------------ ---------------- --------------------- ----------------
  `train_mixed.csv`        Training                       534,209 `id`, `title`,
                                                                  `image_url`,
                                                                  `2_way_label`

  `validation_mixed.csv`   Validation                      56,267 `id`, `title`,
                                                                  `image_url`,
                                                                  `2_way_label`

  `test_mixed.csv`         Testing                         56,190 `id`, `title`,
                                                                  `image_url`,
                                                                  `2_way_label`
  --------------------------------------------------------------------------------

**Purpose:** These files are used by the Multimodal Model, which
combines the text title and its corresponding image.

-   `id`: Unique record identifier.
-   `title`: Text input.
-   `image_url`: URL of the corresponding image.
-   `2_way_label`: Ground-truth target label.

**Important:** The Multimodal Model member must download and prepare the
images from `image_url`, just as required for the Image Model. The model
then combines the text and image inputs. The CSV is a data manifest; it
does not contain the downloaded images or the fused model
representation.

## 4. Image URL Validation Cache

`image_url_validation_cache.csv` contains the results of checking unique
image URLs before creating the Image-only and Mixed datasets.

It has two columns:

  -----------------------------------------------------------------------
  Column                              Meaning
  ----------------------------------- -----------------------------------
  `image_url`                         The checked image URL

  `is_valid_image`                    Whether the URL returned content
                                      that could be read as an image
                                      during validation
  -----------------------------------------------------------------------

Validation summary:

-   Non-empty image URL rows in the source splits: **771,698**
-   Unique URLs checked: **750,467**
-   URLs marked valid: **716,060**
-   URLs marked invalid/unreadable: **34,407**

The cache avoids repeating the URL validation process and documents
which URLs passed the preprocessing check. It is **not** a training
dataset and should not be passed to a model as input.

A URL marked valid during preprocessing may still fail later when
downloaded (for example, if the remote host removes the image or blocks
a later request). The model member should handle download failures and
record which IDs were successfully downloaded.

## 5. Which Files Does Each Model Use?

  ---------------------------------------------------------------------------------
  Team role         Training data       Validation data          Test data
  ----------------- ------------------- ------------------------ ------------------
  Text Model        `train_text.csv`    `validation_text.csv`    `test_text.csv`

  Image Model       `train_image.csv`   `validation_image.csv`   `test_image.csv`

  Multimodal Model  `train_mixed.csv`   `validation_mixed.csv`   `test_mixed.csv`
  ---------------------------------------------------------------------------------

Each model should use only the relevant dataset type. Do not use the
cache CSV as model input.

## 6. Sampling and Consistent Record IDs

If the team decides to train on a smaller sample rather than the full
datasets, use the following shared procedure:

1.  The Text Model member selects the required sample from the Text-only
    data.
2.  Sampling should be performed separately within the train,
    validation, and test splits. Use stratified sampling based on
    `2_way_label` where possible, and record the chosen `random_state`.
3.  The Text Model member shares the selected IDs for each split with
    the Image Model and Multimodal Model members.
4.  The Image Model member filters the corresponding Image-only split
    using those selected IDs. They must not independently select a
    different sample.
5.  The Multimodal Model member filters the corresponding Mixed split
    using the same selected IDs.
6.  Since some selected text records do not have a validated image, the
    Image-only and Mixed subsets may contain fewer records. Keep track
    of the IDs that remain available after image download and
    verification.

This workflow keeps the selection process coordinated and makes the
model comparison more meaningful.

## 7. What the Evaluation Member Should Receive

The Evaluation Member should receive **prediction outputs from all three
trained models**, not just the original dataset CSV files.

Each model member should export predictions for the same common test
records, where possible. The recommended output format is one CSV per
model:

``` text
evaluation/
├── text_model_predictions.csv
├── image_model_predictions.csv
└── multimodal_model_predictions.csv
```

Each prediction CSV should contain at least:

  Column     Meaning
  ---------- ---------------------------------------------------
  `id`       Record ID used to match predictions across models
  `y_true`   Ground-truth label from `2_way_label`
  `y_pred`   Label predicted by the model

If available, also include class probabilities or confidence scores, for
example `probability_class_0` and `probability_class_1`. These are
useful for ROC-AUC, threshold analysis, and other probability-based
evaluation metrics.

### Required handoff from each model member

-   **Text Model member:** `text_model_predictions.csv`
-   **Image Model member:** `image_model_predictions.csv`
-   **Multimodal Model member:** `multimodal_model_predictions.csv`

The Evaluation Member should:

1.  Match the three prediction files using `id`.
2.  Verify that `y_true` agrees for matching IDs.
3.  Build the common test-ID set available in all three prediction
    files.
4.  Compare the models on that same common set using the same
    ground-truth labels.
5.  Report metrics such as Accuracy, Precision, Recall, F1-score, and
    (when probabilities are provided) ROC-AUC. A confusion matrix can
    also be reported for each model.

**Fair-comparison rule:** Do not compare metrics calculated on different
test records as if they came from the same test set. If the three models
cannot all produce predictions for the same records, report the size of
each evaluated set and make the limitation explicit.

## 8. Label Note

The target column is named `2_way_label`. Keep its original values
unchanged throughout preprocessing, training, and evaluation. Do not
assume which numeric value represents fake or real news unless the
project team verifies the mapping from the dataset's official
documentation.

## 9. GitHub and Dataset Hosting Notes

Before uploading:

-   Check the size of each CSV file.
-   Do not upload downloaded image collections or other large generated
    files unless the repository is intended to store them.
-   GitHub blocks regular files larger than **100 MB**. For large
    datasets, use Git LFS or host the CSV files on an approved shared
    storage service and add download instructions/links to this README.
-   Do not commit passwords, API keys, access tokens, or private
    information.
-   If the dataset license or source terms require attribution or
    restrict redistribution, follow those terms before making the files
    public.

The README should be kept in the repository root so team members see the
instructions when they open the project.

## Label Mapping

The target column is `2_way_label`.

- `0`: Fake News
- `1`: Real (True) News

This mapping was verified by comparing
`2_way_label` with `3_way_label` across
the Train, Validation, and Test splits.
