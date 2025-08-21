from flask import Flask, request, jsonify
import numpy as np
import cv2
from paddleocr import PaddleOCR
import traceback
import threading
import gc
import time

app = Flask(__name__)

# Create a lock for OCR operations to prevent concurrent model usage
ocr_lock = threading.Lock()

# Initialize PaddleOCR as a global variable but within a function
# This ensures proper initialization
ocr = None

def get_ocr_engine(force_new=False):
    """Get or initialize the OCR engine"""
    global ocr
    if ocr is None or force_new:
        if ocr is not None:
            print("Reinitializing OCR engine...")
            # Try to explicitly release resources
            ocr = None
            gc.collect()
            time.sleep(0.5)  # Brief pause to allow resources to be released
        else:
            print("Initializing new PaddleOCR engine...")
            
        try:
            ocr = PaddleOCR(use_textline_orientation=True, lang='en')
        except Exception as e:
            print(f"Error initializing OCR engine: {str(e)}")
            traceback.print_exc()
    return ocr

def preprocess_image(image):
    """
    Preprocess the image to improve OCR accuracy for handwritten prescriptions
    """
    try:
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply binary thresholding
        _, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
        
        # Enhance contrast using CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Denoise the image
        denoised = cv2.GaussianBlur(enhanced, (3, 3), 0)
        
        return denoised
    except Exception as e:
        print(f"Error in preprocessing: {str(e)}")
        traceback.print_exc()
        # Return original image if preprocessing fails
        return image

def extract_text(image):
    """
    Extract text from an image using PaddleOCR with list detection
    """
    try:
        # Get OCR engine with lock to prevent concurrent usage
        with ocr_lock:
            engine = get_ocr_engine()
            # Perform OCR
            result = engine.ocr(image)
            
        # Debug output to understand structure
        print("OCR Result Type:", type(result))
        
        # Process OCR results to extract text
        full_text = ""
        
        # Handle different possible result structures
        if result is None:
            return "No text detected"
            
        # Latest PaddleOCR versions return a list with different structure
        if isinstance(result, list) and len(result) > 0:
            # Check if rec_texts exists directly in the result (new format)
            if 'rec_texts' in result[0] and 'rec_scores' in result[0]:
                texts = result[0]['rec_texts']
                scores = result[0]['rec_scores']
                boxes = result[0]['rec_boxes']
                
                # Group text by lines based on y-coordinate
                text_with_position = []
                for i, (text, score, box) in enumerate(zip(texts, scores, boxes)):
                    if score > 0.3:  # Confidence threshold
                        # Get the y-coordinate (middle point of the box's height)
                        y_center = (box[1] + box[3]) / 2
                        text_with_position.append((text, y_center))
                
                # Sort by y-coordinate (top to bottom)
                text_with_position.sort(key=lambda x: x[1])
                
                # Group text by lines (using a threshold for same line)
                line_threshold = 20  # Adjust this value based on your images
                current_line = []
                lines = []
                last_y = -100
                
                for text, y in text_with_position:
                    # If this text is on a new line
                    if abs(y - last_y) > line_threshold:
                        if current_line:
                            lines.append(" ".join(current_line))
                        current_line = [text]
                    else:
                        current_line.append(text)
                    last_y = y
                
                # Add the last line
                if current_line:
                    lines.append(" ".join(current_line))
                
                # Join lines with commas
                full_text = ", ".join(lines)
                
                return full_text
        
        # Fallback for unexpected result structure
        return str(result)
            
    except Exception as e:
        print(f"Exception in extract_text: {str(e)}")
        traceback.print_exc()
        return f"Error extracting text: {str(e)}"

@app.route('/recognize', methods=['POST'])
def recognize_text():
    """
    API endpoint to recognize text from a prescription image
    """
    # Check if image file is present in request
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400
    
    try:
        start_time = time.time()
        print(f"Starting new recognition request at {start_time}")
        
        file = request.files['image']
        
        # Read and convert image from bytes to OpenCV format
        image_bytes = file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({'error': 'Invalid image format or empty image'}), 400
        
        # Preprocess image to improve OCR accuracy
        preprocessed_image = preprocess_image(image)
        
        # Convert back to 3-channel image before OCR
        if len(preprocessed_image.shape) == 2:
            preprocessed_image = cv2.cvtColor(preprocessed_image, cv2.COLOR_GRAY2BGR)
        
        # Perform OCR to extract text
        text = extract_text(preprocessed_image)
        
        # Clean up
        del image, preprocessed_image, nparr, image_bytes
        gc.collect()
        
        end_time = time.time()
        print(f"Recognition completed in {end_time - start_time:.2f} seconds")
        
        # Return the extracted text as JSON
        return jsonify({'text': text})
    
    except Exception as e:
        print(f"Error processing image: {str(e)}")
        traceback.print_exc()
        return jsonify({'error': f'Failed to process image: {str(e)}'}), 500

@app.route('/', methods=['GET'])
def index():
    """
    Root endpoint to verify the API is working
    """
    return jsonify({
        'status': 'ok',
        'message': 'Prescription OCR API is running. Send POST requests to /recognize'
    })

if __name__ == '__main__':
    print("Starting Prescription OCR API server...")
    print("Server is running on http://0.0.0.0:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)