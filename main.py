from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from deepface import DeepFace
import shutil
import os
import uuid

app = FastAPI(title="Face Recognition Embedding API", version="1.0")

# Create uploads directory
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Supported models (you can change this)
BACKEND_MODEL = "ArcFace"  # Options: Facenet512, ArcFace, SFace, etc.

@app.post("/get-embedding")
async def get_face_embedding(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File is not an image")

    # Save uploaded file temporarily
    file_extension = file.filename.split(".")[-1]
    temp_file_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4()}.{file_extension}")
    
    with open(temp_file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        # Extract embedding using DeepFace
        embedding = DeepFace.represent(
            img_path=temp_file_path,
            model_name=BACKEND_MODEL,
            enforce_detection=True,
            detector_backend="opencv",  # fast & reliable
            align=True,
            normalization="base"
        )

        # Clean up
        os.remove(temp_file_path)

        return JSONResponse({
            "success": True,
            "embedding": embedding[0]["embedding"],  # 4096-dim list
            "model": BACKEND_MODEL,
            "dimension": len(embedding[0]["embedding"]),
            "face_detected": True
        })

    except Exception as e:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
        
        error_msg = str(e)
        if "Face could not be detected" in error_msg:
            raise HTTPException(status_code=400, detail="No face detected in the image")
        else:
            raise HTTPException(status_code=500, detail=f"Error processing image: {error_msg}")

@app.get("/")
def home():
    return {"message": "Face Recognition Embedding API is running!"}