from fastapi import FastAPI, File, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import logging
import traceback
from PIL import Image
import io
import base64
import easyocr
from transformers import pipeline
import cv2
import numpy as np
import os
import json
import asyncio

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files for frontend (serve files from the `static/` folder)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/index.html")
async def serve_index():
    """Serve the frontend index file for direct requests to /index.html."""
    return FileResponse("static/index.html")

# Initialize models once at startup
reader = None
ner_pipeline = None

@app.on_event("startup")
async def startup_event():
    global reader, ner_pipeline
    logger.info("Loading models...")
    try:
        reader = easyocr.Reader(['en'], gpu=False)
        ner_pipeline = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
        logger.info("Models loaded successfully")
    except Exception as e:
        logger.error(f"Error loading models: {e}")
        raise e

# Import the processing function
from vision_guard import process_image

@app.post("/detect-pii/")
async def detect_pii(file: UploadFile = File(...)):
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            return JSONResponse({
                "error": "Invalid file type. Please upload an image."
            }, status_code=400)

        # Read uploaded image
        input_bytes = await file.read()
        img = Image.open(io.BytesIO(input_bytes))
        
        # Convert to RGB if necessary
        if img.mode != 'RGB':
            img = img.convert('RGB')
            
        # Save to temporary file
        temp_input_path = "temp_input.png"
        img.save(temp_input_path)
        
        temp_output_path = "temp_output.png"

        # Process image (detect sensitive info & blur regions)
        summary = process_image(temp_input_path, temp_output_path, reader, ner_pipeline, debug=False)

        boxes = summary["sensitive_boxes"]
        box_colors = []

        # Determine box colors based on type of sensitive data
        for d in summary.get("debug_flags", []):
            reasons = d.get("reasons", [])
            if any(r in ["EMAIL", "AADHAAR", "PAN", "CREDIT_CARD", "BANK_ACCOUNT", "ACCOUNT_ID", "PHONE"] for r in reasons):
                box_colors.append("red")
            else:
                box_colors.append("yellow")  # uncertain

        # Encode original image as base64
        buf = io.BytesIO()
        # Use the original image from summary
        if 'img_original' in summary:
            # Convert BGR to RGB for PIL
            img_rgb = cv2.cvtColor(summary["img_original"], cv2.COLOR_BGR2RGB)
            Image.fromarray(img_rgb).save(buf, format="PNG")
        else:
            # Fallback to saved image
            img.save(buf, format="PNG")
        original_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        # Encode blurred regions as base64 PNGs
        blurred_regions_b64 = []
        for region in summary.get("blurred_regions", []):
            if region is not None and region.size > 0:
                buf_region = io.BytesIO()
                # Convert BGR to RGB for PIL
                if len(region.shape) == 3 and region.shape[2] == 3:
                    region_rgb = cv2.cvtColor(region, cv2.COLOR_BGR2RGB)
                    Image.fromarray(region_rgb).save(buf_region, format="PNG")
                else:
                    Image.fromarray(region).save(buf_region, format="PNG")
                blurred_regions_b64.append(base64.b64encode(buf_region.getvalue()).decode("utf-8"))

        # Clean up temporary files
        try:
            if os.path.exists(temp_input_path):
                os.remove(temp_input_path)
            if os.path.exists(temp_output_path):
                os.remove(temp_output_path)
        except:
            pass

        return JSONResponse({
            "original_image": original_b64,
            "sensitive_boxes": boxes,
            "blurred_regions": blurred_regions_b64,
            "box_colors": box_colors,
            "debug_flags": summary.get("debug_flags", []),
            "image_width": summary["img_original"].shape[1],
            "image_height": summary["img_original"].shape[0]
        })
        
    except Exception as exc:
        # Log full traceback to server logs for debugging
        logger.error("Error in /detect-pii/: %s", exc)
        logger.error(traceback.format_exc())
        # Return structured error so front-end can display a helpful message
        return JSONResponse({
            "error": "Failed to process image. Check backend logs.",
            "detail": str(exc)
        }, status_code=500)

# WebSocket for real-time processing (optional)
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            # Receive frame data from frontend
            data = await websocket.receive_text()
            json_data = json.loads(data)
            
            if json_data.get('type') == 'frame':
                # Decode base64 image
                img_data = base64.b64decode(json_data['frame'].split(',')[1])
                nparr = np.frombuffer(img_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                # Process frame quickly (simplified version)
                processed_data = await process_frame_fast(frame)
                await websocket.send_text(json.dumps(processed_data))
                
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
    finally:
        await websocket.close()

async def process_frame_fast(frame):
    """Fast processing for real-time frames"""
    try:
        # Save frame temporarily
        temp_path = "temp_frame.png"
        cv2.imwrite(temp_path, frame)
        
        # Use your existing process_image function
        summary = process_image(temp_path, "temp_output_frame.png", reader, ner_pipeline, debug=False)
        
        # Clean up
        try:
            os.remove(temp_path)
            os.remove("temp_output_frame.png")
        except:
            pass
            
        return {
            "sensitive_boxes": summary["sensitive_boxes"],
            "box_colors": ["red"] * len(summary["sensitive_boxes"]),
            "timestamp": asyncio.get_event_loop().time()
        }
    except Exception as e:
        logger.error(f"Frame processing error: {e}")
        return {"sensitive_boxes": [], "error": str(e)}

@app.get("/")
async def root():
    return {"message": "VisionGuard API is running"}

@app.get("/health")
async def health():
    return {"status": "healthy", "models_loaded": reader is not None and ner_pipeline is not None}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)