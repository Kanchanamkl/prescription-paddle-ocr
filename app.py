from flask import Flask, request, jsonify
import numpy as np
import cv2
from paddleocr import PaddleOCR
import traceback

app = Flask(__name__)

# Initialize PaddleOCR with English language and angle classification
# This is done once when the app starts to avoid reloading the model for each request
ocr = PaddleOCR(use_textline_orientation=True, lang='en')

def preprocess_image(image):
    """
    Preprocess the image to improve OCR accuracy for handwritten prescriptions
    """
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

def extract_text(image):
    """
    Extract text from an image using PaddleOCR
    """
    try:
        # Perform OCR
        result = ocr.ocr(image)
        
        # Debug output to understand structure
        print("OCR Result Type:", type(result))
        print("OCR Result Structure:", result)
        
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
                
                # Combine texts with confidence above threshold
                for i, (text, score) in enumerate(zip(texts, scores)):
                    if score > 0.3:  # Confidence threshold
                        full_text += text + " "
                
                return full_text.strip()
            
            # Try the old format structure (for backward compatibility)
            for page_result in result:
                if not page_result:
                    continue
                    
                # If it's a dict with results
                if isinstance(page_result, dict) and 'rec_texts' in page_result:
                    for text in page_result['rec_texts']:
                        full_text += text + " "
                # Process each line/text box (old format)
                elif isinstance(page_result, list):
                    for line in page_result:
                        if isinstance(line, (list, tuple)) and len(line) > 1:
                            if isinstance(line[1], (list, tuple)) and len(line[1]) > 0:
                                text = str(line[1][0])
                                full_text += text + " "
            
            return full_text.strip()
        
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
        file = request.files['image']
        
        # Read and convert image from bytes to OpenCV format
        image_bytes = file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({'error': 'Invalid image format or empty image'}), 400
        
        # Preprocess image to improve OCR accuracy
        preprocessed_image = preprocess_image(image)
        
        # Convert back to 3-channel image before OCR (important fix)
        preprocessed_image = cv2.cvtColor(preprocessed_image, cv2.COLOR_GRAY2BGR)
        
        # Perform OCR to extract text
        text = extract_text(preprocessed_image)
        
        # Return the extracted text as JSON
        return jsonify({'text': text})
    
    except Exception as e:
        # Handle any exceptions that occur during processing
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