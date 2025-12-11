# Face Recognition Embedding API

A high-performance FastAPI backend that extracts facial embeddings from images using **DeepFace**.

Perfect for building face recognition, verification, or clustering systems with MERN stack.

## Features
- Upload image → Get 4096-dim facial embedding
- Powered by state-of-the-art models (ArcFace, Facenet512)
- Fast & production-ready
- Easy integration with MERN (React + Node.js + MongoDB)

## Tech Stack
- FastAPI (Python)
- DeepFace
- OpenCV
- ArcFace / Facenet512


# Run the Server
## uvicorn main:app --reload  --port=8000
API will be available at: http://localhost:8000
Test endpoint: POST http://localhost:8000/get-embedding
Docs (Swagger UI): http://localhost:8000/docs



#  How to Call from MERN (React Example)

JavaScriptconst getEmbedding = async (imageFile) => {
  const formData = new FormData();
  formData.append("file", imageFile);

  const response = await fetch("http://localhost:8000/get-embedding", {
    method: "POST",
    body: formData,
  });

  const data = await response.json();
  
  if (!response.ok) {
    throw new Error(data.detail || "Failed to get embedding");
  }

  return data.embedding; // This is your 4096-dim vector
};
You can now store this vector in MongoDB (as array) and later compare using cosine similarity.

