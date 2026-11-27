# 시스템 아키텍처 설계서 (Architecture Design)

## 1. 전체 파이프라인 흐름 (End-to-End Pipeline)

```mermaid
flowchart LR
    A[1. 시장·뉴스 수집\nTSX·S&P500·NASDAQ·매크로 뉴스] --> B[2. Wealthsimple TFSA 유니버스\nCAD/USD 주식·ETF·펀드]
    B --> C[3. 다요인 스코어링 0~100%\n추천 근거·호재·악재 정리]
    C --> D[4. TFSA 컴플라이언스 가드레일\n기여한도·환전수수료·원천징수·집중도]
    D --> E{5. Human-in-the-Loop\n주문 승인 큐}
    E -->|최종 승인 + 지문 검증| F[6. Wealthsimple 브로커 어댑터\nDry-Run / Live 주문 실행]
    F --> G[7. 불변 감사 원장\n승인 이력·주문 체결 로그]
```

> **핵심 설계 원칙 (Approval-Gated Execution)**: 어떤 백그라운드 워커나 AI 추천 엔진도 사용자의 명시적 최종 승인 없이 매수/매도 주문을 실행할 수 없습니다. 모든 주문 제안(`OrderProposal`)은 생성 시점의 핵심 파라미터로 정준 SHA-256 지문(`fingerprint`)을 생성하며, 승인(`ApprovalEvent`)과 실행(`execute_proposal`) 단계에서 동일한 지문이 검증되어야만 브로커 어댑터로 전달됩니다.

---

## 2. 모듈별 상세 설계

### 2.1 시장 데이터 & 뉴스 브리핑 (`services/market_data`)
- **`provider.py` (`MarketDataProvider`)**:
  - Wealthsimple TFSA에서 거래 가능한 캐나다(TSX `.TO`) 및 미국 상장 주식·ETF·펀드 유니버스를 관리합니다.
  - 주요 지수(`S&P/TSX`, `S&P 500`, `NASDAQ`, `VIX`, `USD/CAD`)와 종목별 가격, 52주 범위, PER/MER, 배당수익률, 모멘텀, 변동성 및 촉매(호재/악재)를 제공합니다.
  - `MARKET_DATA_API_KEY`가 설정되면 실시간 외부 시세 API와 연동할 수 있는 확장 지점을 제공합니다.
- **`news.py` (`NewsDigestService`)**:
  - 시장 국면(`RISK_ON` / `NEUTRAL` / `RISK_OFF`), 섹터별 강약, 주요 금융 뉴스의 감성(`BULLISH` / `NEUTRAL` / `BEARISH`) 및 영향 종목을 구조화된 `MarketOverview`로 제공합니다.

### 2.2 추천 & AI 애널리스트 엔진 (`services/recommender`)
- **`scorer.py` (`RecommendationEngine`)**:
  - 각 종목에 대해 **0~100% 추천도(`score`)**를 5가지 가중치 요인으로 산출합니다:
    1. 기술적 추세 (`technical`, 25%)
    2. 펀더멘털/비용 (`fundamental`, 25%)
    3. 뉴스/시장 센티멘트 (`sentiment`, 20%)
    4. TFSA 세제·환전 효율 (`tfsa_efficiency`, 15%)
    5. 리스크·변동성 품질 (`risk_quality`, 15%)
  - 추천 등급(`STRONG_BUY`, `BUY`, `HOLD`, `WATCH`, `AVOID`), 한국어 추천 사유(`rationale`), **호재(`bullish_factors`)**, **악재(`bearish_factors`)**, Wealthsimple 환전 수수료 및 미국 배당 원천징수(15%) 여부를 함께 반환합니다.
- **`llm_analyst.py` (`LLMAnalyst`)**:
  - `OPENAI_API_KEY`, `GEMINI_API_KEY`, 또는 호스트 로컬 Ollama 연동 시 종목·뉴스 요약을 AI로 보강하고, 키가 없을 때는 결정론적 한국어 템플릿으로 안전하게 폴백합니다.

### 2.3 TFSA 가드레일 엔진 (`services/guardrails`)
- **`tfsa.py` (`TFSAGuardrailEvaluator`)**:
  - 매수/매도 주문 제안 생성 시 캐나다 TFSA 규정과 Wealthsimple 계좌 제약 조건을 사전 점검해 `PASS` / `WARN` / `BLOCK` 상태를 부여합니다.
  - `BLOCK` 항목이 하나라도 존재하면 대시보드 및 API에서 **최종 승인 자체가 차단**됩니다.

### 2.4 브로커 어댑터 & 자격증명 관리 (`services/broker`)
- **`base.py` (`BaseBrokerAdapter`)**: 계좌 스냅샷 조회, 거래 가능 여부 확인, 주문 실행 인터페이스 정의.
- **`wealthsimple.py` (`WealthsimpleBrokerAdapter`)**:
  - 기본 모드(`MAPLE_DRY_RUN=true`)에서는 로컬 TFSA 페이퍼 포트폴리오 시뮬레이터로 동작하며 실제 주문을 전송하지 않습니다.
  - 실거래 모드는 `MAPLE_DRY_RUN=false` AND `MAPLE_LIVE_TRADING_ENABLED=true` AND 유효한 SnapTrade/Wealthsimple 자격증명이 모두 충족될 때만 활성화됩니다.
- **`connections.py` (`BrokerConnectionManager`)**: `CredentialCipher`(Fernet)를 이용해 자격증명을 암호화 저장합니다.

### 2.5 오케스트레이터 & API (`services/api`)
- **`orchestrator.py` (`InvestmentOrchestrator`)**: 시장 스캔, 추천 갱신, 주문 제안 생성, 승인/반려 처리, 지문 검증 기반 주문 실행 및 감사 로그 기록을 총괄합니다.
- **`main.py`**: FastAPI 엔드포인트와 정적 대시보드(`dashboard/index.html`)를 서빙합니다.

### 2.6 비동기 워커 (`services/worker`)
- **`tasks.py`**: Celery 기반 주기적 시장·뉴스 및 추천 목록 갱신 태스크를 제공합니다. 워커는 **절대 주문 실행 권한을 가지지 않습니다.**

### 2.7 공통 계층 (`shared/`)
- `config.py`: `pydantic-settings` 기반 환경설정 (`MAPLE_HOME` 및 `/tmp/maple-data` 읽기 전용 루트 폴백 지원).
- `security.py`: Fernet 자격증명 암호화 및 주문 제안 정준 SHA-256 지문 생성.
- `schemas.py`: 전체 도메인 Pydantic v2 스키마.
- `storage.py`: SQLite(WAL + `busy_timeout=5000`) 기반 영구 저장소 (`InvestmentRepository`).

---

## 3. 핵심 데이터 모델 (Core Entities)

1. `recommendations`: 종목별 최신 0~100% 점수, 세부 분해 점수, 추천 이유, 호재/악재, TFSA 효율 정보
2. `market_snapshots`: 전체 시장 국면, 주요 지수, 섹터 동향, 주요 뉴스 요약 스냅샷
3. `order_proposals`: 매수/매도 제안, 가드레일 결과, 정준 `fingerprint`, 상태(`PENDING_APPROVAL` → `APPROVED`/`REJECTED` → `EXECUTED`/`FAILED`)
4. `approval_events`: 승인·반려 시점의 지문과 사유를 기록하는 불변 감사 이벤트
5. `audit_logs`: 모든 상태 전이 및 주문 실행 결과 로그
6. `watchlist`: 사용자가 추적 중인 관심 종목 목록
7. `broker_connections`: 암호화된 Wealthsimple / SnapTrade 연결 메타데이터
8. `runtime_settings`: TFSA 한도, 1회 주문 상한, USD 계좌 여부 등 런타임 설정

---

## 4. 컨테이너 및 보안 아키텍처 (Docker Setup)

`ddongle-shopping` 및 `SFC-Studio`의 로컬 퍼스트 보안 강화 컨테이너 구성을 따릅니다.

- **단일 베이스 이미지 (`Dockerfile`)**: `python:3.12-slim-bookworm` 기반, 비루트 사용자 `maple` (UID `10001`) 실행.
- **포트 충돌 방지**: `SFC-Studio`(`8765-8766`), `ddongle-shopping`(`8800`, `5432`, `6379`)과 겹치지 않도록 호스트 루프백(`127.0.0.1`) 전용 포트 할당:
  - `maple-app`: `127.0.0.1:8810:8000`
  - `postgres` (`pgvector/pgvector:pg16`): `127.0.0.1:5433:5432`
  - `redis` (`redis:7-alpine`): `127.0.0.1:6380:6379`
- **컨테이너 하드닝 (`compose.yaml`)**:
  - `read_only: true` 루트 파일시스템 + `/tmp` `tmpfs` 마운트
  - `cap_drop: [ALL]`, `security_opt: [no-new-privileges:true]`
  - 영구 데이터는 `maple-data:/data`, 시크릿은 `./secrets:/run/secrets:ro` 분리
  - 호스트 Ollama 연동을 위해 `host.docker.internal:host-gateway` 매핑 포함

---

## 5. 단계별 구현 로드맵 (Phased Roadmap)

- **Phase 1 (현재 스켈레톤: 아키텍처 + 시뮬레이션 + 승인 게이트 검증)**
  - FastAPI + SQLite + Docker Compose 구성, 큐레이션된 TFSA 유니버스 기반 0~100% 추천, 시장/뉴스 브리핑, TFSA 가드레일, 지문 기반 Human-in-the-Loop 승인/실행 게이트(`DRY_RUN`), 웹 대시보드 구현.
- **Phase 2 (실시간 시세·뉴스 & AI 심층 분석 연동)**
  - Yahoo Finance / Polygon / AlphaVantage / RSS 뉴스 피드 연동, OpenAI·Gemini·Ollama 기반 종목별 실적·뉴스 감성 분석 자동화, 관심종목 목표가 알림 추가.
- **Phase 3 (Wealthsimple / SnapTrade 실계좌 연동 & 자동 리밸런싱)**
  - SnapTrade OAuth 연동으로 실제 TFSA 잔고·보유 비중 동기화, 목표 자산배분 이탈 시 리밸런싱 제안 생성, 승인 후 실거래 주문 전송.
