# AgriTech AI Service

Dịch vụ AI (FastAPI) phục vụ nền tảng mua bán nông sản **AgriTech**, gồm các tính năng:
- Chatbot tư vấn nông sản & sản phẩm theo RAG (ChromaDB + Ollama).
- Gợi ý giá bán nông sản (kết hợp mô hình ML + tra cứu giá thị trường qua Tavily & Gemini).
- Nhận diện / phân loại ảnh nông sản (CLIP zero-shot).
- Sinh mô tả sản phẩm tiếng Việt tự động (Ollama model `agritech-desc`) và tóm tắt đánh giá người mua.

Các repo liên quan:
- Backend API: https://github.com/hoang0205/AgriTech
- Mobile App (Android) & Admin Web: https://github.com/hoang0205/AgriTech_Mobile

## Công nghệ sử dụng

- **API Server:** Python 3.10+, FastAPI, Uvicorn
- **RAG & Vector DB:** ChromaDB, Sentence-Transformers, SQLite (lưu lịch sử chat local)
- **LLM & Vision:** Ollama (`qwen2.5:3b`, `qwen2.5:7b`, custom `agritech-desc`), HuggingFace Transformers (`openai/clip-vit-base-patch32`)
- **Gợi ý giá:** scikit-learn, pandas, Gemini API, Tavily Search API

## Cấu trúc thư mục

```text
AgriTech_AI/
├── main.py                  # FastAPI endpoints (chạy ở cổng 8000)
├── rag_pipeline.py          # Pipeline RAG, phân luồng hội thoại & quản lý ChromaDB
├── Modelfile                # Cấu hình Ollama cho model sinh mô tả agritech-desc
├── PricePrediction/         # Crawl dữ liệu, train & dự đoán / gợi ý giá nông sản
├── RAG/                     # Tài liệu kiến thức (Data/*.md) và script đánh giá RAGAS
├── Data/                    # Dữ liệu crawl & tiền xử lý cho fine-tune
├── training/                # Notebook fine-tune LoRA cho sinh mô tả sản phẩm
├── tests/                   # Unit test & smoke test cho routing, mô tả, gợi ý giá, tóm tắt
├── .env.example             # Mẫu biến môi trường
└── requirements.txt
```

## Yêu cầu môi trường

- Python 3.10+ (khuyến nghị 3.11 / 3.12)
- [Ollama](https://ollama.com/) đã cài đặt và đang chạy ở `http://localhost:11434`
- API key cho **Gemini** và **Tavily** (dùng cho tính năng gợi ý giá thị trường)

## Hướng dẫn cài đặt và sử dụng

### 1. Tạo môi trường ảo và cài thư viện

```bash
python -m venv venv

# Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Cấu hình biến môi trường

Tạo file `.env` từ file mẫu:

```bash
cp .env.example .env
```

Mở `.env` và điền các key tương ứng:
- `GEMINI_API_KEY`, `GEMINI_PRICE_MODEL` (mặc định `gemini-2.5-flash`)
- `TAVILY_API_KEY`
- *(Tùy chọn)* `OLLAMA_HOST`, `SUMMARY_MODEL`, `DESCRIPTION_MODEL` nếu dùng host/model khác mặc định.

### 3. Chuẩn bị các model Ollama

Kéo các model nền dùng cho chatbot RAG và tóm tắt đánh giá:

```bash
ollama pull qwen2.5:3b
ollama pull qwen2.5:7b
```

Để dùng model sinh mô tả sản phẩm `agritech-desc`, đặt file trọng số `Qwen2.5-7B-Instruct.Q4_K_M.gguf` vào thư mục `models/` (file `.gguf` không đẩy lên Git do dung lượng lớn) rồi tạo model từ `Modelfile`:

```bash
ollama create agritech-desc -f Modelfile
```

### 4. Khởi chạy server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Hoặc chạy trực tiếp:

```bash
python main.py
```

Sau khi server chạy, mở `http://localhost:8000/docs` để xem tài liệu Swagger và test trực tiếp các endpoint:
- `POST /api/chat`, `POST /api/chat/stream`: chat với trợ lý AI (kèm lịch sử tại `/api/chat/history/{session_id}`)
- `POST /api/predict-price`: gợi ý giá nông sản
- `POST /api/predict-image`: phân loại ảnh nông sản
- `POST /api/generate-description`, `POST /api/generate-description/stream`: sinh mô tả sản phẩm
- `POST /api/summarize-reviews`: tóm tắt đánh giá sản phẩm
- `POST /api/upload-knowledge`, `GET /api/knowledge-files`: nạp và quản lý tài liệu RAG

### 5. Chạy kiểm thử

```bash
python -m unittest discover -s tests -p "test_*.py"
```
