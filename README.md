# 🧠 Image Search AI (Visual Product Search)

This project implements an **AI-powered image search system** for e-commerce.
Users can upload an image, and the system retrieves visually similar products using embeddings and vector search.

---

## 🚀 Features

* 🔍 Image similarity search
* 🧠 Embeddings using CLIP
* ⚡ Fast retrieval using Qdrant
* 🏗️ Scalable architecture

---

## 📦 Project Setup

### 1️⃣ Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/image-search-ai.git
cd image-search-ai
```

---

## 🐍 Create Virtual Environment

### ▶️ On Windows

```bash
python -m venv search_env
search_env\Scripts\activate
```

### ▶️ On Linux / Mac

```bash
python3 -m venv search_env
source search_env/bin/activate
```

---

## 📥 Install Requirements

```bash
pip install -r requirements.txt
```

---

## 🧠 Install and Run Qdrant

This project uses **Qdrant** as a vector database for similarity search.

### 🔹 Using Docker (Recommended)

Make sure Docker is installed and running.

```bash
docker run -d ^
  -p 6333:6333 ^
  -p 6334:6334 ^
  -v %cd%/qdrant_storage:/qdrant/storage ^
  qdrant/qdrant
```

### ▶️ Alternative (Fixed Path)

```bash
docker run -d ^
  -p 6333:6333 ^
  -p 6334:6334 ^
  -v E:/path/to/your/project/qdrant_storage:/qdrant/storage ^
  qdrant/qdrant
```

---

## 🌐 Verify Qdrant is Running

Open your browser:

```
http://localhost:6333
```

You should see a response like:

```json
{
  "title": "qdrant - vector search engine"
}
```

---

## 🧪 Test Connection (Python)

```python
from qdrant_client import QdrantClient

client = QdrantClient("localhost", port=6333)

print(client.get_collections())
```

---

## 📁 Project Structure

```
image_search/
│
├── app/
│   ├── main.py
│   ├── routers/
│   ├── models/
│   └── utils/
│
├── data/
├── notebooks/
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 🔥 Next Steps

* Extract embeddings using CLIP
* Store vectors in Qdrant
* Build FastAPI endpoint `/search-by-image`
* Integrate with frontend

---

## 💡 Tech Stack

* Python
* FastAPI
* Qdrant (Vector DB)
* CLIP (Embeddings)

---

## 👨‍💻 Author

Omar Adli
