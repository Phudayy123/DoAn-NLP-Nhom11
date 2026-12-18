# Trợ lý hỏi đáp tài liệu học tập — Hybrid RAG

FastAPI + FAISS + BM25 + RRF + React. Hỏi đáp trên PDF giáo trình, trả lời kèm **tài liệu · chương/mục · trang**, so sánh được 2 chiến lược chunking (`fixed`, `recursive`).
Thiết kế chi tiết: [ARCHITECTURE.md](ARCHITECTURE.md).

## Chạy trong VS Code

Yêu cầu: Python 3.11+, Node 20+. Mở thư mục `rag-study-assistant` trong VS Code (cài các extension được gợi ý).

```bash
# 1. Cấu hình
cp .env.example .env          # điền GEMINI_API_KEY (miễn phí, lấy ở aistudio.google.com) hoặc ANTHROPIC_API_KEY

# 2. Backend  (Terminal 1)
cd backend
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8000

# 3. Frontend (Terminal 2)
cd frontend
npm install
npm run dev                   # http://localhost:5173
```

Hoặc dùng `Terminal → Run Task → dev: chạy cả hai`; `F5` để debug backend.
Lần đầu chạy, model embedding `BAAI/bge-m3` (~2.2 GB) được tải về từ Hugging Face; cần Internet.
Lưu ý: chỉ cấu hình `F5` (launch.json) mới đọc `.env`; chạy `uvicorn`/task trực tiếp thì dùng giá trị mặc định trong code (không có khóa LLM).

> LLM mặc định: Gemini `gemini-3.1-flash-lite` nếu có `GEMINI_API_KEY` (đổi bằng `GEMINI_MODEL`), nếu không thì Anthropic. Gói miễn phí có giới hạn tốc độ; khi bị 429 hệ thống tự thử lại 2 lần rồi chuyển sang chế độ trích đoạn. Không có khóa nào, ứng dụng vẫn chạy: phần "Hỏi" chỉ hiển thị đoạn liên quan nhất kèm nguồn. Không commit file `.env`.

## Docker (triển khai)

```bash
cp .env.example .env   # đặt APP_API_KEY, CORS_ORIGINS, GEMINI_API_KEY
docker compose up -d --build   # UI: http://localhost:8080
```
Dữ liệu (SQLite, PDF, FAISS, cache model) nằm ở `./data` — hãy backup thư mục này.

## Quy trình sử dụng

1. Tab **Tài liệu** → tải ≥ 2 PDF (tổng ≥ ~30 trang). Trạng thái `processing → ready`.
2. Tab **Hỏi đáp** → chọn chunking / retrieval / Top-K → **Hỏi** hoặc **Chỉ xem đoạn liên quan**.
3. Tick **So sánh các chiến lược chunking** để chạy song song `fixed` và `recursive`.
4. Tab **Thống kê**: số chunk, độ dài trung bình, thời gian truy vấn.

## API nhanh

```bash
curl -F file=@giaotrinh.pdf -F title="COS 324 Notes" -F course="ML" http://localhost:8000/api/documents
curl -X POST http://localhost:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"query":"Gradient Descent cập nhật tham số thế nào?","strategy":"recursive","mode":"hybrid","top_k":3}'
```
Swagger: http://localhost:8000/docs. Nếu đặt `APP_API_KEY`, thêm header `X-API-Key`
(Trên UI bấm nút **API key** ở góc trên để nhập khoá; khoá chỉ lưu trong `localStorage` của trình duyệt).

## Đánh giá (Precision@3, Recall@3, Hit@3, MRR, nDCG, thời gian, token)

1. Điền `backend/eval/questions.csv` (≥ 15 câu: 5 từ khoá, 5 diễn đạt lại, 5 tổng hợp; bỏ các dòng ví dụ bắt đầu bằng `#`).
2. `cd backend && python -m eval.run_eval --top-k 3`
   → `eval/results.csv` (từng câu) và `eval/summary.csv` (theo strategy × mode × loại câu hỏi).

Tham số mặc định: chunk 800 ký tự, overlap 120, BM25 top-8 + FAISS top-8 → RRF (k=60) → top-3. Đổi qua `.env`.

## Bộ dữ liệu mẫu: 5 slide Multimodal AI (Buổi 6–10)

`backend/eval/questions.csv` đã có **22 câu** (7 từ khoá, 7 diễn đạt lại, 8 tổng hợp nhiều chunk/tài liệu) với đáp án theo trang.

1. Upload đủ 5 file `Slide_Buoi_6 … Slide_Buoi_10` ở tab **Tài liệu**. Giữ nguyên tên file: cột `gt_source` khớp theo chuỗi con như `Buoi_7` (có ranh giới số: `Buoi_1` không khớp `Buoi_10`).
2. Bộ slide được tự nhận diện (trung vị < 900 ký tự/trang) và `section` lấy từ tiêu đề từng slide, vd `PHA B – Biến trong search_images`.
3. Chạy `python -m eval.run_eval --top-k 3` để có số liệu BM25 / Semantic / Hybrid × fixed / recursive.
4. Câu tổng hợp nhiều tài liệu dùng cú pháp `gt_pages = Buoi_7:41;Buoi_9:44`.

Ghi chú: một bản chạy thử **chỉ BM25** (chưa có FAISS) với chunk 800/120 cho P@3 ≈ 0.44 (fixed) và 0.38 (recursive); câu keyword Hit@3 = 1.0, câu diễn đạt lại thấp hơn rõ rệt — đúng kỳ vọng cần semantic/hybrid. Đây chưa phải kết quả cuối của báo cáo.

## Nâng cấp v1.1 — kết quả trước / sau

Cùng 22 câu hỏi, chunk 800/120, top-3, BM25 baseline (`python -m eval.run_eval --top-k 3`):

| Cấu hình | P@3 | R@3 | Hit@3 | MRR | nDCG@3 | ms/truy vấn |
|---|---|---|---|---|---|---|
| fixed · semantic · e5-small (cũ) | 0.35 | 0.50 | 0.59 | 0.45 | 0.44 | 3436* |
| fixed · semantic · **bge-m3** | 0.36 | 0.56 | 0.77 | 0.60 | 0.49 | 158 |
| fixed · hybrid · e5-small (cũ) | 0.47 | 0.74 | 0.91 | 0.73 | 0.65 | 27 |
| fixed · hybrid · **bge-m3** | **0.52** | **0.81** | 0.91 | **0.80** | **0.73** | 145 |
| recursive · hybrid · e5-small (cũ) | 0.41 | 0.70 | 0.86 | 0.77 | 0.65 | 30 |
| recursive · hybrid · **bge-m3** | 0.44 | 0.74 | 0.91 | 0.81 | 0.72 | 136 |

\* số cũ bị đội do lần truy vấn đầu phải tải model; eval nay warm-up trước khi đo (e5-small thực tế ≈ 32 ms).
Thử nghiệm rerank bằng `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (mode `rerank`, bật qua `RERANKER_MODEL`)
không cải thiện so với hybrid bge-m3 (fixed: nDCG 0.70, ~1650 ms) nên mặc định tắt.

## Test

```bash
cd backend && pytest -q     # cleaning, chunking, BM25, RRF
```

## Giới hạn đã biết

- Chỉ PDF có text layer (PDF scan cần OCR trước).
- Chạy **một worker** (index nằm trong bộ nhớ). Muốn nhiều worker/nhiều máy → chuyển index sang dịch vụ ngoài (xem ARCHITECTURE §7).
- Nhận diện chương/mục là heuristic (regex); tài liệu có định dạng heading lạ có thể cần bổ sung mẫu trong `services/sections.py`.
- BM25 mặc định tokenize theo khoảng trắng/dấu câu (tách từ ghép: cờ `segment`, xem bên dưới).
- bge-m3 cần ~2.2 GB tải về lần đầu và ~3 GB RAM; máy yếu đặt `EMBEDDING_MODEL=intfloat/multilingual-e5-small`.
- Đổi `CHUNK_SIZE`/`CHUNK_OVERLAP`/`CHUNK_STRATEGIES` không tự chunk lại tài liệu cũ: bấm **Index lại** từng tài liệu.
- Chưa có đăng nhập người dùng; chỉ có một API key dùng chung.


## Tiền xử lý tiếng Việt cho BM25 (đồ án Xử lý ngôn ngữ tự nhiên)

Module `backend/app/services/nlp.py` có 5 cờ bật/tắt: `norm` (chuẩn hóa dấu thanh), `fold` (bỏ dấu),
`stop` (loại stopword), `bigram` (thêm cặp âm tiết), `segment` (pyvi/underthesea nếu đã cài).

```bash
# trong .env
BM25_TOKENIZER=fold+bigram
# hoặc khi đánh giá
python -m eval.run_eval --tokenizer fold+bigram --modes bm25
```

Kết quả đo BM25 trên 22 câu hỏi cho thấy `stop` làm giảm Hit@3, `bigram` cải thiện nhẹ MRR; mặc định để trống (baseline).
