# local-llm RAG (llama.cpp + Milvus + KURE-v1)

Qwen2.5-3B(`llama.cpp`) + Milvus + `nlpai-lab/KURE-v1` 임베딩으로 PDF 기반 RAG를 실행합니다.

## 디렉토리 구조

```text
local-llm/
├── app/
│   ├── config.py
│   ├── main.py
│   ├── schemas.py
│   └── services/
│       ├── embedding.py
│       ├── llm.py
│       ├── milvus_store.py
│       └── pdf_parser.py
├── data/
│   ├── models/          # GGUF 모델 파일
│   └── pdfs/            # 적재 대상 PDF
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── .env.example
└── README.md
```

## 아키텍처

- `rag-api(FastAPI)`
  - `/ingest`, `/ingest/upload`, `/ask`, `/health` 제공
- `embedding-service`
  - `KURE-v1`로 문서/질의 임베딩 생성
- `pdf-parser`
  - PDF TOC(목차) 기반 `section/page` 메타데이터 + chunk 생성
- `milvus-store`
  - chunk + 메타데이터 + 임베딩 저장/검색
- `llama.cpp server`
  - 검색된 문맥 기반 최종 답변 생성

### 요청 흐름

1. `POST /ingest` 또는 `POST /ingest/upload`
2. PDF 시그니처 검증(`%PDF-`)
3. PDF 파싱 및 chunk 생성
4. 배치 임베딩(`INGEST_BATCH_SIZE`)
5. 배치 단위 Milvus insert

### 질의 흐름

1. `POST /ask`
2. 질의 임베딩 생성
3. Milvus Top-K 검색
4. 검색 문맥을 `llama.cpp`에 전달해 답변 생성
5. `answer/keyword/page/similarity` JSON 반환

## 1) 준비

1. 환경파일 생성
```bash
cp .env.example .env
```

2. GGUF 모델 배치
- 경로: `data/models/${LLAMA_MODEL_FILE}`
- 기본값 예시: `data/models/qwen2.5-3b/qwen2.5-3b-instruct-q4_k_m.gguf`

## 2) 실행

```bash
docker compose up -d --build
```

- API: `http://localhost:8000`
- llama.cpp server: `http://localhost:8080`
- Milvus: `localhost:19530`
- Attu(UI): `http://localhost:3000`

## 3) PDF 임베딩 적재

### (A) 파일 경로 기반
```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "pdf_path": "/data/pdfs/manual_1.pdf",
    "doc_id": "manual-v1"
  }'
```

### (B) 업로드 기반
```bash
curl -X POST "http://localhost:8000/ingest/upload?doc_id=manual-v1" \
  -F "file=@./data/pdfs/manual_1.pdf"
```

진행 상태 확인:
```bash
docker compose logs -f rag-api
```
- 배치 진행 로그 예시: `ingest_progress doc_id=manual-v1 embedded=64/1024 inserted=64`

## 4) 질의

### Request JSON
```json
{
  "ask": "PSD가 고장났는데 어떻게 조치해야하죠?"
}
```

### Response JSON (예시)
```json
{
  "status": "success",
  "data": {
    "answer": "PSD 고장 조치 절차:\n\n1. 해당 출입문 사용 금지\n2. 안전요원 배치\n3. 기술팀 긴급 출동\n\n추후 사후 관리 절차:\n1. 사고 기록 작성\n2. 내부 감사 실시\n3. 설비 업그레이드 검토",
    "keyword": ["열차", "고장", "장애"],
    "page": 6,
    "similarity": 0.5523033142089844
  }
}
```

## 환경 변수

- `EMBEDDING_MODEL` (기본: `nlpai-lab/KURE-v1`)
- `EMBEDDING_DEVICE` (기본: `cpu`)
- `INGEST_BATCH_SIZE` (기본: `32`)
- `MILVUS_COLLECTION` (기본: `pdf_rag_chunks`)
- `LLAMA_MODEL_FILE` (기본: `qwen2.5-3b/qwen2.5-3b-instruct-q4_k_m.gguf`)

