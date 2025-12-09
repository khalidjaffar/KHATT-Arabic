# Arabic Handwriting Recognition with KHATT Dataset

This notebook implements end to end Arabic handwriting recognition using deep learning on the KHATT dataset. The approach uses English transliteration tokens as an intermediate representation, which are then converted to proper Arabic script for visualization.

- **CNN-RNN-CTC Architecture**: Combines convolutional feature extraction with recurrent sequence modeling and CTC alignment for variable-length text recognition
- **Token-Based Processing**: Handles English transliteration tokens from KHATT dataset and maps them to Arabic characters using official transliteration tables
- **Complete Pipeline**: Includes data preprocessing, model training, evaluation metrics (CER/WER), and visual results display

## Technical Implementation

The model processes 166×2496 grayscale handwriting images through a multi-stage CNN that outputs 512×5×312 feature maps. A bidirectional LSTM with 256 hidden units models temporal dependencies, while CTC loss handles sequence alignment without explicit character segmentation.

- **Dataset**: KHATT database with ~9,327 text lines from 1,000 writers, using English tokens as ground truth
- **Training**: Adam optimizer with learning rate scheduling and best model checkpointing based on validation loss
- **Evaluation**: Character/Word Error Rate calculation with side-by-side Arabic script visualization

## Usage and Setup

The notebook is designed for both Kaggle competition environment and local development. Update data paths in `setup_datadir()` function based on your environment. Model training uses 10% data subset for quick experimentation but can be scaled to full dataset.

- **Prerequisites**: PyTorch, OpenCV, pandas, matplotlib, PIL for image processing and deep learning
- **Structure**: Organized in 5 sections covering data analysis, preprocessing, model architecture, training, and evaluation
- **Output**: Visual comparison of predicted vs ground truth Arabic text with comprehensive error analysis
