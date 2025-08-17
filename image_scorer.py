# CurateAI - Simple image quality scorer
# This script scores photos on aesthetic and technical quality, plus exposure
# Made by someone who likes photography and wanted to automate photo sorting

import os
import numpy as np
import tensorflow as tf
import cv2
from PIL import Image
import rawpy
import glob
import json

# Turn off tensorflow warnings (they're annoying)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.keras.config.enable_unsafe_deserialization()


# Build the aesthetic model - using MobileNet because it's fast
def build_aesthetic_model():
    base_model = tf.keras.applications.MobileNet(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet',
        pooling='avg'
    )
    
    x = base_model.output
    x = tf.keras.layers.Dropout(0.75)(x)
    x = tf.keras.layers.Dense(10, activation='softmax')(x)  # outputs 10 classes
    
    model = tf.keras.Model(inputs=base_model.input, outputs=x)
    return model

# Same thing for technical quality
def build_technical_model():
    base_model = tf.keras.applications.MobileNet(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet',
        pooling='avg'
    )
    
    x = base_model.output
    x = tf.keras.layers.Dropout(0.75)(x)
    x = tf.keras.layers.Dense(10, activation='softmax')(x)  # same structure
    
    model = tf.keras.Model(inputs=base_model.input, outputs=x)
    return model

# Convert the model output to a score
def get_score_from_distribution(dist):
    # The model gives probabilities for scores 1-10, so we calculate weighted average
    return np.sum(dist * np.arange(1, 11))

class ImageScorer:
    def __init__(self, aesthetic_weights, technical_weights, exposure_model_path):
        print("Loading models...")
        
        
        # Load aesthetic model
        try:
            if aesthetic_weights.endswith('.hdf5'):
                self.aesthetic_model = build_aesthetic_model()
                self.aesthetic_model.load_weights(aesthetic_weights)
                print("✓ Aesthetic model loaded")
            else:
                self.aesthetic_model = tf.keras.models.load_model(aesthetic_weights, safe_mode=False)
                print("✓ Aesthetic model loaded")
        except Exception as e:
            print(f"✗ Couldn't load aesthetic model: {e}")
            self.aesthetic_model = None
        
        # Load technical model  
        try:
            if technical_weights.endswith('.hdf5'):
                self.technical_model = build_technical_model()
                self.technical_model.load_weights(technical_weights)
                print("✓ Technical model loaded")
            else:
                self.technical_model = tf.keras.models.load_model(technical_weights, safe_mode=False)
                print("✓ Technical model loaded")
        except Exception as e:
            print(f"✗ Couldn't load technical model: {e}")
            self.technical_model = None
        
        # Load exposure detection model
        try:
            self.exposure_model = tf.keras.models.load_model(exposure_model_path, safe_mode=False)
            print("✓ Exposure model loaded")
        except Exception as e:
            print(f"✗ Couldn't load exposure model: {e}")
            self.exposure_model = None
        
        print("Done loading models!")
        
        # Settings
        self.img_size = (224, 224)  # resize all images to this
        self.exposure_types = {0: 'normal', 1: 'overexposed', 2: 'underexposed'}
        self.supported_formats = ['.jpg', '.jpeg', '.png', '.raw', '.cr2', '.nef', '.arw', '.dng']
    
    def load_image(self, image_path):
        # Load different types of image files
        try:
            if image_path.lower().endswith(('.raw', '.cr2', '.nef', '.arw', '.dng')):
                # RAW files need rawpy
                with rawpy.imread(image_path) as raw:
                    image = raw.postprocess()
                return image
            else:
                # Normal image files
                image = Image.open(image_path)
                if image.mode != 'RGB':
                    image = image.convert('RGB')
                return np.array(image)
        except Exception as e:
            print(f"Error loading {image_path}: {e}")
            return None
    
    def prep_image(self, image):
        # Resize and normalize for the models
        resized = cv2.resize(image, self.img_size)
        normalized = resized.astype(np.float32) / 255.0
        return np.expand_dims(normalized, axis=0)  # add batch dimension
    
    def prep_for_exposure(self, image):
        # Convert image to histogram for exposure detection
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
            
        # Convert to grayscale and make histogram
        img_tensor = tf.constant(image, dtype=tf.uint8)
        img_gray = tf.image.rgb_to_grayscale(img_tensor)
        img_flat = tf.reshape(img_gray, [-1])
        img_flat_float = tf.cast(img_flat, tf.float32)
        
        # Create histogram with 256 bins
        hist = tf.histogram_fixed_width(img_flat_float, [0.0, 255.0], nbins=256)
        hist = tf.cast(hist, tf.float32)
        hist_normalized = hist / tf.reduce_sum(hist)
        return hist_normalized.numpy().reshape(1, -1)
    
    def scale_to_5(self, score, min_val, max_val):
        # Convert score to 1-5 range
        normalized = (score - min_val) / (max_val - min_val)
        scaled = normalized * 4 + 1
        return max(1, min(5, round(scaled)))
    
    def score_image(self, image_path):
        # Load and score a single image
        image = self.load_image(image_path)
        if image is None:
            return None
        
        scores = {}
        
        # Get aesthetic score
        if self.aesthetic_model is not None:
            try:
                img_input = self.prep_image(image)
                aesthetic_output = self.aesthetic_model.predict(img_input, verbose=0)[0]
                
                if len(aesthetic_output) == 10:
                    # Model outputs distribution, convert to score
                    aesthetic_raw = get_score_from_distribution(aesthetic_output)
                else:
                    # Single value output
                    aesthetic_raw = aesthetic_output[0] if len(aesthetic_output) > 1 else aesthetic_output
                
                aesthetic_final = self.scale_to_5(aesthetic_raw, 1.0, 10.0)
                scores['aesthetic'] = aesthetic_final
                scores['aesthetic_raw'] = float(aesthetic_raw)
            except Exception as e:
                print(f"Error scoring aesthetics for {image_path}: {e}")
                scores['aesthetic'] = 0
                scores['aesthetic_raw'] = 0.0
        else:
            scores['aesthetic'] = 0
            scores['aesthetic_raw'] = 0.0
        
        # Get technical score
        if self.technical_model is not None:
            try:
                img_input = self.prep_image(image)
                technical_output = self.technical_model.predict(img_input, verbose=0)[0]
                
                if len(technical_output) == 10:
                    # Model outputs distribution, convert to score
                    technical_raw = get_score_from_distribution(technical_output)
                    technical_final = self.scale_to_5(technical_raw, 1.0, 10.0)
                else:
                    # Single value output
                    technical_raw = technical_output[0] if len(technical_output) > 1 else float(technical_output)
                    technical_final = self.scale_to_5(technical_raw, 1.0, 5.0)
                
                scores['technical'] = technical_final
                scores['technical_raw'] = float(technical_raw)
            except Exception as e:
                print(f"Error scoring technical quality for {image_path}: {e}")
                scores['technical'] = 0
                scores['technical_raw'] = 0.0
        else:
            scores['technical'] = 0
            scores['technical_raw'] = 0.0
        
        # Calculate total score (just average of the two)
        if scores['aesthetic'] > 0 and scores['technical'] > 0:
            total = round((scores['aesthetic'] + scores['technical']) / 2)
            scores['total_score'] = total
        else:
            scores['total_score'] = 0
        
        # Check exposure
        if self.exposure_model is not None:
            try:
                exposure_input = self.prep_for_exposure(image)
                exposure_output = self.exposure_model.predict(exposure_input, verbose=0)[0]
                exposure_idx = np.argmax(exposure_output)
                exposure_conf = float(np.max(exposure_output))
                exposure_type = self.exposure_types[exposure_idx]
                
                scores['exposure'] = exposure_type
                scores['exposure_confidence'] = exposure_conf
            except Exception as e:
                print(f"Error checking exposure for {image_path}: {e}")
                scores['exposure'] = 'unknown'
                scores['exposure_confidence'] = 0.0
        else:
            scores['exposure'] = 'unknown'
            scores['exposure_confidence'] = 0.0
        
        return scores
    
    def make_new_name(self, image_path, scores):
        # Make new filename with score and exposure info
        filename = os.path.basename(image_path)
        name, ext = os.path.splitext(filename)
        
        total = scores.get('total_score', 0)
        exposure = scores.get('exposure', 'unknown')
        
        # Make exposure names shorter
        exposure_short = {
            'normal': 'norm', 
            'overexposed': 'over', 
            'underexposed': 'under'
        }.get(exposure, 'unkn')
        
        new_filename = f"{total}_{exposure_short}_{name}{ext}"
        return new_filename
    
    def process_folder(self, folder_path):
        # Find all image files in the folder
        image_files = []
        for ext in self.supported_formats:
            image_files.extend(glob.glob(os.path.join(folder_path, f"*{ext}")))
            image_files.extend(glob.glob(os.path.join(folder_path, f"*{ext.upper()}")))
        
        if not image_files:
            print(f"No images found in {folder_path}")
            return
        
        print(f"Found {len(image_files)} images to process")
        results = []
        
        for i, img_path in enumerate(image_files):
            print(f"\nProcessing {i+1}/{len(image_files)}: {os.path.basename(img_path)}")
            
            scores = self.score_image(img_path)
            if scores is None:
                continue
            
            # Show results
            print(f"  Total: {scores['total_score']}/5")
            print(f"  Aesthetic: {scores['aesthetic']}/5 (raw: {scores['aesthetic_raw']:.2f})")
            print(f"  Technical: {scores['technical']}/5 (raw: {scores['technical_raw']:.2f})")
            print(f"  Exposure: {scores['exposure']} (confidence: {scores['exposure_confidence']:.2f})")
            
            # Rename the file
            new_name = self.make_new_name(img_path, scores)
            new_path = os.path.join(folder_path, new_name)
            
            try:
                os.rename(img_path, new_path)
                print(f"  → Renamed to: {new_name}")
                scores['new_filename'] = new_name
            except Exception as e:
                print(f"  → Couldn't rename: {e}")
            
            results.append(scores)
        
        # Save all results to JSON file
        results_file = os.path.join(folder_path, "scoring_results.json")
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Print summary
        total_processed = len(results)
        if total_processed > 0:
            avg_score = sum(r['total_score'] for r in results) / total_processed
            print(f"\n=== SUMMARY ===")
            print(f"Processed: {total_processed} images")
            print(f"Average score: {avg_score:.1f}/5")
            
            # Count exposures
            exposure_counts = {}
            for result in results:
                exp_type = result['exposure']
                exposure_counts[exp_type] = exposure_counts.get(exp_type, 0) + 1
            
            print("Exposure types:")
            for exp_type, count in exposure_counts.items():
                print(f"  {exp_type}: {count} images")


# Main function to run the scorer
def main():
    print("CurateAI - Image Quality Scorer")
    print("Rates photos on aesthetics, technical quality, and exposure")
    print("-" * 50)
    
    # Get model file paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    aesthetic_weights = os.path.join(script_dir, "models", "aesthetic_weights.hdf5")
    technical_weights = os.path.join(script_dir, "models", "technical_weights.hdf5")
    exposure_model_path = os.path.join(script_dir, "models", "exposure_model.keras")
    
    # Check if model files exist
    print("Checking for model files...")
    model_files = [aesthetic_weights, technical_weights, exposure_model_path]
    for model_path in model_files:
        if not os.path.exists(model_path):
            print(f"ERROR: Model file not found: {os.path.basename(model_path)}")
            return
        else:
            print(f"✓ Found: {os.path.basename(model_path)}")
    
    # Load the models
    print("\nLoading AI models...")
    try:
        scorer = ImageScorer(aesthetic_weights, technical_weights, exposure_model_path)
        print("Models loaded successfully!")
    except Exception as e:
        print(f"ERROR: Failed to load models: {e}")
        return
    
    # Get folder path from user
    print("\n" + "="*40)
    folder_path = input("Enter path to folder with images: ").strip()
    
    if not os.path.exists(folder_path):
        print("ERROR: Folder doesn't exist!")
        return
    
    # Process all images in the folder
    print(f"\nProcessing images in: {folder_path}")
    scorer.process_folder(folder_path)
    print("\nDone! Results saved to scoring_results.json")


if __name__ == "__main__":
    main()

