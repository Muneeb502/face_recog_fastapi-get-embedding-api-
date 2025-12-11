# test_embedding.py
import requests

# Change this to your image path
image_path = "uploads/muneeb.jpg"   # ← PUT YOUR IMAGE NAME HERE

url = "http://127.0.0.1:8000/get-embedding"

with open(image_path, "rb") as image_file:
    files = {"file": (image_path, image_file, "image/jpeg")}
    response = requests.post(url, files=files)

if response.status_code == 200:
    result = response.json()
    embedding = result["embedding"]
    print("SUCCESS! Face detected")
    print(f"Model: {result['model']}")
    print(f"Vector length: {len(embedding)}")
    print("\nFirst 10 values:", embedding[:10])
    print("Last 10 values: ", embedding[-10:])
    print("\nFull embedding vector:")
    print(embedding)  # prints all 4096 numbers
else:
    print("Error:", response.status_code)
    print(response.json())