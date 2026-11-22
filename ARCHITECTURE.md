# Kiến trúc hệ thống — Trợ lý hỏi đáp tài liệu học tập (Hybrid RAG)

Project 1 của học phần Chuyên đề CNTT: tìm kiếm Hybrid (BM25 + FAISS + RRF) trên PDF, so sánh các chiến lược chunking, trả lời có trích dẫn nguồn/chương/trang.

## 1. Nguyên tắc thiết kế

- **Modular monolith**: một service FastAPI duy nhất + một SPA React. Đủ đơn giản để chạy trên một máy/VPS, nhưng ranh giới module rõ ràng để tách sau.
- **SQLite là nguồn sự thật** (documents, chunks, query logs). FAISS/BM25 chỉ là *index dẫn xuất* và luôn dựng lại được từ bảng `chunks`.
- **chunk_id duy nhất** (khóa chính bảng `chunks`) dùng chung cho FAISS (`IndexIDMap`), BM25 và RRF.
- **Mỗi chiến lược chunking có index riêng** (`fixed`, `recursive`) để so sánh công bằng trên cùng tập câu hỏi.
- **Không có API key trong code**; mọi cấu hình qua biến môi trường.

## 2. Sơ đồ

```
                ┌───────────────────────── Frontend (React + Vite) ─────────────────────────┐
                │  Chat │ Tài liệu (upload/xoá) │ So sánh & Thống kê                          │
                └───────────────────────────────┬────────────────────────────────────────────┘
                                                │ HTTPS /api/*  (nginx proxy)
┌───────────────────────────────────────────────▼────────────────────────────────────────────┐
│ FastAPI                                                                                       │
│  api/  documents · search · chat · stats · health                                              │
│  services/                                                                                     │
│    ingest ──► pdf_loader (từng trang) ─► cleaning ─► chunking(fixed|recursive) ─► embedding   │
│    index_store: FAISS(IndexIDMap, cosine) + BM25 (in-memory) theo từng strategy                │
│    retrieval:  BM25 top-N ┐                                                                    │
│                           ├─► RRF ─► top-K chunk ─► context builder ─► LLM (Anthropic)         │
│                FAISS top-N┘                                                                    │
└───────────────┬──────────────────────────────┬─────────────────────────────────────────────┘
                │ SQLAlchemy                   │ file system
        ┌───────▼────────┐            ┌────────▼─────────────────────────┐
        │ SQLite (data/  │            │ data/uploads/*.pdf               │
        │ app.db)        │            │ data/indexes/<strategy>/faiss.idx│
        └────────────────┘            └──────────────────────────────────┘
```

### Luồng ingest (bất đồng bộ qua BackgroundTasks)
1. `POST /api/documents` lưu file, tính SHA-256 (chống trùng), tạo `documents(status=processing)`.
2. Đọc PDF **theo từng trang** → làm sạch (khoảng trắng, dòng trống, từ bị ngắt dòng bằng dấu gạch nối).
3. Ghép trang thành một luồng văn bản có bảng offset→trang; chunk theo từng chiến lược; gán `page`, `start_page/end_page`, `section` (heuristic heading: "Chương", "Chapter", "1.2 …", "Điều N").
4. Ghi `chunks`, embedding (SentenceTransformer đa ngôn ngữ), thêm vào FAISS, dựng lại BM25. `status=ready` (hoặc `failed` + `error`).

### Luồng hỏi đáp
`POST /api/chat` → retrieval (mode `hybrid|semantic|bm25`, strategy) → context có đánh số `[1]..[K]` → prompt "chỉ trả lời từ context, thiếu thì nói thiếu, trích dẫn source/section/trang" → LLM → trả về `answer`, `citations`, `chunks`, `timings`, `context_tokens`. Không có API key → trả về chế độ *extractive* (chỉ hiển thị đoạn liên quan) để hệ thống vẫn dùng được.

## 3. Cấu trúc thư mục

```
rag-study-assistant/
├── ARCHITECTURE.md
├── README.md
├── docker-compose.yml
├── .env.example
├── .gitignore
├── .vscode/            launch.json, tasks.json, settings.json, extensions.json
├── backend/
│   ├── requirements.txt / requirements-dev.txt
│   ├── Dockerfile
│   ├── pytest.ini
│   ├── app/
│   │   ├── main.py            # factory, CORS, lifespan, auth, error handler
│   │   ├── config.py          # Settings từ env
│   │   ├── db.py              # engine, session
│   │   ├── models.py          # ORM
│   │   ├── schemas.py         # Pydantic request/response
│   │   ├── api/               # documents.py search.py chat.py stats.py health.py
│   │   └── services/
│   │       ├── cleaning.py  pdf_loader.py  chunking.py  sections.py
│   │       ├── embedding.py  bm25.py  index_store.py  retrieval.py
│   │       ├── llm.py  ingest.py
│   ├── eval/
│   │   ├── questions.csv      # tập câu hỏi + ground truth
│   │   └── run_eval.py        # P@3, R@3, Hit@3, MRR, nDCG, latency
│   └── tests/                 # cleaning, chunking, bm25, rrf
├── frontend/
│   ├── package.json  vite.config.ts  tsconfig.json  index.html
│   ├── Dockerfile  nginx.conf
│   └── src/
│       ├── main.tsx  App.tsx  api.ts  types.ts  styles.css
│       └── components/ ChatPanel  CitationList  ChunkCard  DocumentsPanel  StatsPanel
└── data/                      # (git-ignored) uploads, indexes, app.db
```

## 4. Lược đồ cơ sở dữ liệu (SQLite)

**documents**

| cột | kiểu | ghi chú |
|---|---|---|
| id | INTEGER PK | |
| title | TEXT | `document_title` |
| course | TEXT NULL | tên học phần |
| author | TEXT NULL | |
| year | INTEGER NULL | |
| filename | TEXT | tên file gốc (`source`) |
| stored_path | TEXT | đường dẫn trên đĩa |
| sha256 | TEXT UNIQUE | chống upload trùng |
| num_pages | INTEGER | |
| status | TEXT | `processing` / `ready` / `failed` |
| error | TEXT NULL | |
| created_at | DATETIME | |

**chunks** (index: `(strategy)`, `(document_id)`, `(document_id, strategy, ordinal)` unique)

| cột | kiểu | ghi chú |
|---|---|---|
| id | INTEGER PK | **chunk_id** dùng chung cho BM25/FAISS/RRF |
| document_id | FK → documents (ON DELETE CASCADE) | |
| strategy | TEXT | `fixed` / `recursive` |
| ordinal | INTEGER | thứ tự trong tài liệu |
| text | TEXT | |
| page | INTEGER | trang bắt đầu |
| start_page / end_page | INTEGER | |
| section | TEXT NULL | chương/mục |
| char_len | INTEGER | thống kê độ dài |

**query_logs**: id, query, mode, strategy, top_k, latency_ms, context_tokens, chunk_ids (JSON), answered (bool), created_at.

## 5. API

Tiền tố `/api`. Nếu đặt `APP_API_KEY`, mọi endpoint (trừ `/health`) yêu cầu header `X-API-Key`.

| Method | Path | Mô tả |
|---|---|---|
| GET | `/health` | liveness + trạng thái index |
| POST | `/documents` | multipart: `file`, `title?`, `course?`, `author?`, `year?` → 202 + document |
| GET | `/documents` | danh sách + trạng thái |
| GET | `/documents/{id}` | chi tiết |
| DELETE | `/documents/{id}` | xoá file, chunks, vector |
| POST | `/documents/{id}/reindex` | chunk/embed lại |
| POST | `/search` | `{query, strategy, mode, top_k, document_ids?}` → top-K chunk (không gọi LLM) |
| POST | `/chat` | như `/search` + sinh câu trả lời có trích dẫn |
| GET | `/stats` | theo strategy: số chunk, độ dài TB, min/max; số tài liệu |
| GET | `/stats/queries` | thời gian truy vấn gần đây |

## 6. Kiến trúc giao diện

- **Vite + React + TypeScript**, không thư viện UI/state ngoài (state cục bộ + `fetch`), CSS thuần → bundle nhỏ, ít phụ thuộc.
- `App` có 3 tab: **Hỏi đáp**, **Tài liệu**, **So sánh/Thống kê**.
- `ChatPanel`: ô câu hỏi, chọn strategy/mode/Top-K; hiển thị câu trả lời, `CitationList` (tên tài liệu · mục · trang), `ChunkCard` (đoạn liên quan, rank BM25/FAISS/RRF). Nút "Chỉ xem đoạn liên quan" gọi `/search` (xem Top-K trước khi sinh câu trả lời).
- Chế độ so sánh: chạy cùng câu hỏi trên `fixed` và `recursive`, hiển thị song song.
- `DocumentsPanel`: upload + metadata, polling trạng thái `processing`.
- `StatsPanel`: số chunk, độ dài TB, thời gian truy vấn.

## 7. Quyết định & hướng mở rộng

| Hiện tại (MVP) | Khi cần mở rộng |
|---|---|
| SQLite | PostgreSQL (đổi `DATABASE_URL`, ORM giữ nguyên) |
| FAISS flat in-process | HNSW/IVF, hoặc pgvector/Qdrant sau interface `index_store` |
| BM25 in-memory dựng lại khi ingest | OpenSearch/Elasticsearch |
| BackgroundTasks | Celery/RQ + Redis |
| Một API key tuỳ chọn | OAuth/JWT, phân quyền theo corpus |
| Một worker uvicorn (index nằm trong process) | tách service retrieval khi cần nhiều worker |

Giới hạn đã biết: chỉ PDF có text layer (PDF scan cần OCR); chạy **1 worker** vì index nằm trong bộ nhớ; heading phát hiện bằng heuristic.
