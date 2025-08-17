# CurateAI

An AI-powered image quality assessment tool that combines aesthetic, technical, and exposure analysis to automatically rate and organize your photos.

## About

CurateAI is based on Google's NIMA (Neural Image Assessment) approach for image quality evaluation. The models have been trained to predict both aesthetic appeal and technical quality of photographs, helping photographers quickly sort through large collections of images.

## Features

- **Aesthetic Scoring**: Evaluates visual appeal and artistic quality using MobileNet-based model
- **Technical Quality**: Assesses image sharpness, noise, composition, and overall technical quality
- **Exposure Detection**: Identifies normal, overexposed, and underexposed images
- **Batch Processing**: Processes entire folders of images automatically
- **Smart Renaming**: Renames files with quality scores and exposure info for easy sorting

## Training Data

The models were trained on established image quality datasets:

- **Aesthetic Model**: Trained on the AVA (Aesthetic Visual Analysis) dataset containing over 250,000 images with aesthetic ratings from photography enthusiasts
- **Technical Model**: Trained on the KonIQ-10k dataset, a large-scale image quality assessment database with subjective quality scores
- **Exposure Model**: Custom trained on histogram data to classify exposure levels

## Output Format

Images are automatically renamed with the format: `{total_score}_{exposure}_{original_name}`

Examples:
- `5_norm_sunset.jpg` (5/5 rating, normal exposure)
- `3_over_landscape.jpg` (3/5 rating, overexposed)  
- `2_under_portrait.jpg` (2/5 rating, underexposed)

## Installation

```bash
pip install tensorflow opencv-python pillow numpy rawpy
```

## Usage

```bash
python image_scorer.py
```

Enter the folder path containing your images when prompted. CurateAI will:

1. Load pre-trained NIMA-based models
2. Process all images in the folder
3. Generate quality scores (1-5 scale)
4. Rename files with scores and exposure info
5. Save detailed results to `scoring_results.json`

## Supported Formats

- **Standard formats**: JPG, JPEG, PNG
- **RAW formats**: CR2, NEF, ARW, DNG, RAW

## Model Architecture

- **Aesthetic Model**: MobileNet backbone with 10-class distribution output (NIMA approach)
- **Technical Model**: MobileNet backbone with 10-class distribution output (NIMA approach)
- **Exposure Model**: Histogram-based CNN for exposure classification

## Scoring Methodology

- **Aesthetic**: 1-5 scale based on visual appeal and artistic merit
- **Technical**: 1-5 scale based on image quality metrics (sharpness, noise, etc.)
- **Total**: Simple average of aesthetic and technical scores
- **Exposure**: Three-class classification (normal/overexposed/underexposed)

The models output probability distributions over quality scores (1-10 internally), which are then converted to the final 1-5 scale using weighted averages.

## Output

CurateAI generates:
- Renamed image files with quality ratings for easy sorting
- `scoring_results.json` with detailed scores and confidence metrics for each image
- Console output showing processing progress and summary statistics

## Credits

Based on Google's NIMA (Neural Image Assessment) research for predicting image aesthetics and technical quality.