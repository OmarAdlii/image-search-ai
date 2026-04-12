# 🧠 Search System (Visual Product Search)

This repository contains an **AI-powered search system** for e-commerce. The app converts uploaded images and text queries into vector embeddings and uses Qdrant to return visually and semantically similar products.

---

## 🚀 System Overview

The application is built with:

* `FastAPI` for the REST API
* `CLIP` for image embeddings
* `sentence-transformers` for text embeddings
* `Qdrant` as the vector search engine
* `uvicorn` as the ASGI server

The system flow is:

1. A user adds a product with an image and name.
2. The image and text are converted to dense vectors.
3. Vectors are stored in Qdrant with product metadata.
4. A search query can be sent by image or text.
5. Qdrant returns the nearest product vectors.

---

## 📦 Architecture

* `app/main.py` - starts the FastAPI server and initializes the embedder and Qdrant client.
* `app/models/embedder.py` - loads the image and text models and produces normalized embeddings.
* `app/models/database.py` - manages Qdrant collection creation, insertion, and search.
* `app/routers/products.py` - `/products` endpoint for inserting new products.
* `app/routers/search.py` - `/search/image` and `/search/text` endpoints.
* `app/utils/config.py` - loads configuration from environment variables or `.env`.

---

## 🔧 How It Works

### Add a product

`POST /products`

Form fields:

* `id` - product identifier
* `name` - product name
* `image` - product image file

The backend:

* loads the uploaded image
* preprocesses the product name
* computes image and text embeddings
* stores the vector pair in Qdrant

### Search by image

`POST /search/image`

Request body:

* `image` - image file

The backend:

* computes an image embedding
* queries Qdrant for the closest image vectors
* returns matching product IDs and scores

### Search by text

`POST /search/text`

Query parameter:

* `text` - search text

The backend:

* preprocesses the text
* computes a text embedding
* queries Qdrant on the text vector space
* returns matching product IDs and scores

### Health check

`GET /health`

Responds with:

```json
{ "status": "ok" }
```

---

## 🐍 Local Development

### 1. Create and activate a virtual environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Linux / macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the app locally

From the repository root:

```bash
cd app
uvicorn main:app --host 0.0.0.0 --port 8005
```

---

## 🐳 Docker Setup

This project includes a `Dockerfile`, `docker-compose.yml`, and `.dockerignore` file.

### Build and run with Docker Compose

From the repository root:

```bash
docker-compose up --build
```

The Compose service explicitly runs the server from the `app` folder before starting Uvicorn:

```bash
cd app && uvicorn main:app --host 0.0.0.0 --port 8005
```

### Endpoints

* API: `http://localhost:8005`
* Qdrant: `http://localhost:6333`

### Search options

* `POST /search/image` — file upload for visual search
* `POST /search/text?text=...` — text search query
* `POST /search/speech` — speech search by audio upload

### Speech search usage

Upload an audio file with the `file` field and optionally choose:

* `language=ar`
* `language=en`
* `language=both`

Example with `curl`:

```bash
curl -X POST "http://localhost:8005/search/speech?language=ar" \
  -H "x-api-key: YOUR_API_KEY" \
  -F "file=@speech.wav"
```

### Notes

* The API listens on port `8005`.
* Qdrant storage is persisted into `./qdrant_storage`.
* Environment values are loaded from `app/.env`.

---

## 📁 Project Structure

```
image_search/
├── app/
│   ├── main.py
│   ├── models/
│   ├── routers/
│   └── utils/
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── README.md
├── requirements.txt
```

---

## 💡 Tech Stack

* Python
* FastAPI
* Qdrant
* CLIP + Sentence Transformers
* Docker

---

## 👨‍💻 Author

Omar Adly
