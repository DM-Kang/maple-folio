# 시스템 아키텍처 설계서 (Architecture Design)

## 1. 전체 파이프라인 흐름 (End-to-End Pipeline)

```mermaid
flowchart LR
    A[1. 시장·뉴스 수집\nYahoo Finance·LKG 캐시·RSS·5단계 국면] --> B[2. Wealthsimple TFSA 유니버스\nCAD/USD 주식·ETF·CDR·커스텀 티커]
    B --> C[3. 다요인 스코어링 0~100%\n추천 근거·호재·악재·CAD 대안]
    C --> D[4. 6단계 AI 데스크 & 모의투자 검증실\nAnalyst·Debate·PM·CIO·Risk/Compliance·Paper Lab]
    D --> E[5. TFSA/CRA 가드레일\n기여한도·환전/USD플랜·원천징수·비데이트레이딩]
    E --> F{6. Human-in-the-Loop\n승인 대기열 & 지문 검증}
    F -->|최종 승인 + 지문 일치| G[7. Wealthsimple 브로커 어댑터\nDry-Run / SnapTrade Live 실행]
    G --> H[8. 불변 감사 원장\n승인 이력·주문 체결·비상 정지 로그]
```

> **핵심 설계 원칙 (Approval-Gated Execution)**: 어떤 백그라운드 워커나 AI 펀드매니저도 사용자의 명시적 최종 승인 없이 실거래 주문을 실행할 수 없습니다. 모든 주문 제안(`OrderProposal`)은 생성 시점의 핵심 파라미터로 정준 SHA-256 지문(`fingerprint`)을 생성하며, 승인(`ApprovalEvent`)과 실행(`execute_proposal`) 단계에서 동일한 지문이 검증되어야만 브로커 어댑터로 전달됩니다.

---

## 2. 모듈별 상세 설계

### 2.1 시장 데이터 · 5단계 사이클 · 3중 시세 안전장치 (`services/market_data`)
- **`provider.py` (`MarketDataProvider`)**:
  - Wealthsimple TFSA에서 거래 가능한 캐나다(TSX `.TO`, Cboe Canada CDR `.NE`) 및 미국(NYSE/NASDAQ) 주식·ETF·펀드 유니버스를 관리하며, Yahoo Finance v8 호가/차트와 실시간 마켓 스크리너를 통해 종목을 동적 확장합니다.
  - 주요 지수(`^GSPTSE`, `^GSPC`, `^IXIC`, `^VIX`, `CAD=X`)와 52주 범위, PER/MER, 배당수익률, 3개월 모멘텀, 연간 변동성, 호재/악재를 제공합니다.
  - **Last-Known-Good (LKG) 실시간 시세 영속 캐시**: Yahoo 조회가 일시 실패하거나 컨테이너가 재시작돼도 `_BASELINE_UNIVERSE`의 과거 가격으로 역행하지 않도록 DB(`runtime_settings`의 `market_last_live_quotes_v1`)에 저장된 직전 정상 라이브 시세를 우선 유지하며, 폴백이 발생한 심볼은 `last_fallback_symbols`로 별도 추적합니다.
- **`news.py` (`NewsDigestService`)**:
  - RSS 피드 기반으로 시장 국면(`RISK_ON` / `NEUTRAL` / `RISK_OFF`), 섹터별 강약, 주요 금융 뉴스 감성(`BULLISH` / `NEUTRAL` / `BEARISH`) 및 영향 종목을 구조화된 `MarketOverview`로 제공합니다.
- **`cycle.py` (`evaluate_market_cycle`)**:
  - VIX, 일간·3개월 수익률, 52주 고점 대비 낙폭, 섹터·뉴스 비율을 종합해 5단계 시장 국면(`CRASH`, `DEFENSIVE`, `NEUTRAL`, `BREAKOUT`, `OVERHEAT`)과 권장 현금 비중을 산출합니다.
  - 중기 추세가 약한 상태에서 단기 반등만 나올 때는 `Dead Cat Bounce` 가드로 `surge_score` 상한(55점)을 제한합니다.

### 2.2 추천 & 동적 AI 모델 엔진 (`services/recommender`)
- **`scorer.py` (`RecommendationEngine`)**:
  - 각 종목에 대해 **0~100% 추천도(`score`)**를 5가지 요인으로 산출합니다: 기술적 추세(25%), 펀더멘털/비용(25%), 뉴스·시장 센티멘트(20%), TFSA 세제·환전 효율(15%), 리스크·변동성 품질(15%).
  - `CBIL.TO`/`CASH.TO` 같은 초단기 국채·현금성 ETF는 안전자산으로 분류하고, 적자/고PER 리스크 페널티, Wealthsimple 1.5% 환전수수료(`ws_has_usd_account` 연동), CAD 상장 미국 ETF(`VFV.TO`, `XUU.TO`, `XEQT.TO` 등)의 내부 15% 미국 배당 원천징수 손실까지 점수에 반영합니다.
- **`llm_analyst.py` (`LLMAnalyst`)**:
  - OpenAI, Gemini, 로컬 Ollama 연동 시 거시·종목 요약을 AI로 보강하며, 미설정 시 결정론적 한국어 템플릿으로 폴백합니다.
- **`model_sync.py` (`AIModelRegistry`)**:
  - 대시보드에서 암호화 저장한 API 키로 제공자별 최신 모델 목록을 실시간 동기화합니다.
  - 기본 모델로 Gemini 4 시리즈(`gemini-4-neon:medium`, `gemini-4-hydrogen:high`)를 사용하며, `thinkingConfig`(`thinkingLevel`) 활성화 시 출력 상한(`maxOutputTokens >= 1024`)을 자동 확보하고 내부 사고 파트(`thought: True`)를 제외한 최종 답변 텍스트만 정확히 추출합니다.

### 2.3 TFSA 가드레일 엔진 (`services/guardrails`)
- **`tfsa.py` (`TFSAGuardrailEvaluator`)**:
  - 매수/매도 주문 제안 생성 시 캐나다 TFSA 규정, Wealthsimple 계좌 제약, CRA 비데이트레이딩 원칙을 점검해 `PASS` / `WARN` / `BLOCK` 상태를 부여합니다.
  - `BLOCK` 항목이 하나라도 존재하면 대시보드 및 API에서 **최종 승인 자체가 원천 차단**됩니다.

### 2.4 브로커 어댑터 & 자격증명 관리 (`services/broker`)
- **`base.py` / `wealthsimple.py`**:
  - 기본 모드(`MAPLE_DRY_RUN=true`)에서는 로컬 TFSA 페이퍼 포트폴리오 시뮬레이터로 동작하며 실제 주문을 전송하지 않습니다.
  - 실거래 모드는 `MAPLE_DRY_RUN=false` AND `MAPLE_LIVE_TRADING_ENABLED=true` AND 비상 종료 비활성 AND 유효한 SnapTrade/Wealthsimple 자격증명이 모두 충족될 때만 활성화됩니다.
- **`connections.py` (`BrokerConnectionManager`)**: `CredentialCipher`(Fernet)를 이용해 자격증명을 암호화 저장합니다.

### 2.5 오케스트레이터 & API (`services/api`)
- **`orchestrator.py` (`InvestmentOrchestrator`)**: 시장 스캔, 추천 갱신, 주문 제안 생성, 승인/반려 처리, 불변 승인 지문 검증 실행 및 감사 로그 기록을 총괄합니다.
- **`main.py`**: FastAPI 엔드포인트, SSE 실시간 스트림(`/api/events`), 백그라운드 자동 갱신·감독·인사평가·모의투자 루프 및 웹 대시보드(`dashboard/index.html`)를 서빙합니다.

### 2.6 비동기 워커 (`services/worker`)
- **`tasks.py`**: Celery 기반 주기적 시장·뉴스 및 추천 목록 갱신 태스크를 제공합니다. 워커는 **절대 주문 실행 권한을 가지지 않습니다.**

### 2.7 공통 계층 (`shared/`)
- `config.py`: `pydantic-settings` 기반 환경설정 (`MAPLE_HOME` 및 `/tmp/maple-data` 읽기 전용 루트 폴백 지원).
- `security.py`: Fernet 자격증명 암호화 및 주문 제안 정준 SHA-256 지문 생성.
- `schemas.py`: 전체 도메인 Pydantic v2 스키마 (시장/추천/주문/펀드매니저/모의투자/TWR/`last_dividend_at`·`last_usd_fee_at` 포함).
- `storage.py`: SQLite(WAL + `busy_timeout=5000`) 기반 영구 저장소 (`InvestmentRepository`).

### 2.8 계층형 AI 펀드매니저 & 모의투자 검증실 (`services/fund_managers`)
- **`engine.py` (`FundManagerEngine`) — 6단계 기관형 의사결정 & 다중 팀 운용**:
  - **6단계 워크플로우**: `Research Analyst 피치` → `Bull/Bear 토론` → `PM 매매 제안` → `Chief CIO 승인 + AI 확신도 게이트` → `독립 Risk / Compliance VETO` → `Execution Trader 집행 계획`.
  - **다중 팀 동시 운용**: 기본 5개 팀 프리셋 + CIO 자동 발굴 팀(최대 12종, `_MAX_DISCOVERED_TEAM_PRESETS`) 및 개별 매니저(기본 8종 + CIO 발굴 최대 16종, `_MAX_DISCOVERED_PRESETS`)를 지원하며, 각 팀은 독립 예산·MDD·트레일링 스탑·거래 한도를 가집니다.
  - **동적 AI 발굴 & 자동 편입**: 내장 아키타입 소진 후에도 Gemini 4 Thinking 모델로 장세 맞춤형 새 팀·매니저를 JSON으로 발굴하며, 실행 중인 모의투자 세션이 있으면 새로 발굴된 팀을 즉시 실시간 모의투자에 자동 편입(`_auto_launch_discovered_team_in_paper`)합니다.
  - **조건부 현물 인계 (Smart Handover) & 호환 후임 선발 (`select_compatible_replacement_preset`)**: 부진 매니저 교체 시 수익 중·유효 포지션은 강제 매도 없이 후임에게 현물 이관하고, 후임 선발 시에도 해고된 매니저의 **현재 보유 통화(`USD` 등)·자산군(`STOCK` 등)과 충돌이 적은 프리셋을 우선 선택**합니다.
  - **3중 시세 안전장치 (실전·모의 공통)**: `mark_to_market()` 및 `_sanitize_live_price_map()`에서 폴백 심볼(`last_fallback_symbols`)과 단일 틱 이상 급변(ETF `-20%~+25%`, 개별주 `-40%~+50%`)을 차단하고, `collect_hybrid_urgent_reasons()`에서도 폴백 심볼을 제외합니다. 백그라운드 인사평가는 `BASELINE_FALLBACK` 상태와 장외 시간(`respect_market_hours=True`)을 자동 건너뜁니다.
- **`paper_lab.py` (`PaperTradingLab`)**:
  - 실투자 엔진(`engine.py`)과 동일한 판단·CIO·Risk/Compliance 심사·자동 정지 로직을 샌드박스에서 병행 검증합니다.
  - **북미 정규장 하이브리드 스케줄러**: 평일 `09:30~16:00 ET` 정규장에만 AI 호출을 허용하며, 60초마다 무료 MTM/급변을 감시하고 개장 직후 첫 스텝·정기 주기(`3/4/6/12h`)·변동성 급변(일일 상한 제한) 시 스텝을 실행합니다.
  - **현실 비용·수익 정산**: 슬리피지, 단일 계좌 월 `$10 CAD` Wealthsimple USD 플랜 구독료(동시 가동 팀 수 `N`으로 균등 분할해 `last_usd_fee_at` 기준 일할 차감), 세후 순배당(`last_dividend_at` 기준 중복 없는 일할 적립), TWR 수익률, 30년 연도별 스트레스 테스트 및 시간 감쇠 적응형 학습 메모리를 제공합니다.

### 2.9 분석 · TFSA 도구 · 알림 · 운영/보안 & 다국어 대시보드
- **`services/analytics/engine.py`**: 과거 백테스트, 몬테카를로 시뮬레이션, ETF/팩터 중복 노출 X-Ray.
- **`services/tfsa_tools/planner.py`**: TFSA 입출금 원장(익년 1월 1일 복원 한도 계산), 배당 캘린더·15% 원천징수 손실 추정, 목표 비중 리밸런싱 제안.
- **`services/notifications/notifier.py` & `services/ops/backup_and_auth.py`**: Telegram/Discord/Slack 웹훅 및 인라인 승인/비상정지 콜백, PIN 잠금, 암호화 ZIP 백업/복원, 원격 Kill Switch 토큰.
- **`dashboard/index.html`**: 상단 언어 선택(`🇰🇷 한국어` / `🇺🇸 English`, `localStorage['maple_lang_v1']`)으로 정적 HTML, 동적 UI 컴포넌트, 백엔드 API 응답 문자열까지 무손실 실시간 전환되는 i18n 엔진 탑재.

---

## 3. 핵심 데이터 모델 (Core Entities)

1. `recommendations`: 종목별 최신 0~100% 점수, 세부 분해 점수, 추천 이유, 호재/악재, CAD/CDR 대안, TFSA 효율 정보
2. `market_snapshots`: 전체 시장 국면, 5단계 사이클 신호(`MarketSignalAssessment`), 주요 지수, 섹터 동향, 뉴스 요약
3. `order_proposals`: 매수/매도 제안, 가드레일 결과, 정준 `fingerprint`, 상태(`PENDING_APPROVAL` → `APPROVED`/`REJECTED` → `EXECUTED`/`FAILED`)
4. `approval_events`: 승인·반려 시점의 지문과 사유를 기록하는 불변 감사 이벤트
5. `audit_logs`: 모든 상태 전이, 매니저 해고·인계, 발굴 및 주문 실행 로그
6. `fund_manager_agents`: 실전 AI 펀드매니저 에이전트, 보유 포지션, TWR 기준값, 감독 상태(`ACTIVE`/`PAUSED`/`SUSPENDED_BY_CHIEF`)
7. `runtime_settings`: TFSA 가드레일·USD 플랜 설정, 활성/이력 모의투자 세션(`fm_paper_active_sessions`, `fm_paper_history`), LKG 실시간 시세 캐시(`market_last_live_quotes_v1`), CIO 발굴 프리셋(`fm_discovered_presets`, `fm_discovered_team_presets`), 적응형 학습 메모리(`fm_paper_learning_memory`)
8. `watchlist` & `broker_connections`: 관심종목 목표가 알림 및 암호화된 Wealthsimple/SnapTrade 연결 메타데이터

---

## 4. 컨테이너 및 보안 아키텍처 (Docker Setup)

로컬 퍼스트(Local-First) 보안 강화 컨테이너 구성을 따릅니다.

- **단일 베이스 이미지 (`Dockerfile`)**: `python:3.12-slim-bookworm` 기반, 비루트 사용자 `maple` (UID `10001`) 실행.
- **호스트 루프백 전용 포트 할당**: 외부 노출을 차단하고 기본 개발 포트와 겹치지 않도록 호스트 루프백(`127.0.0.1`) 전용 포트 매핑:
  - `maple-app`: `127.0.0.1:8810:8000`
  - `postgres` (`pgvector/pgvector:pg16`): `127.0.0.1:5433:5432`
  - `redis` (`redis:7-alpine`): `127.0.0.1:6380:6379`
- **컨테이너 하드닝 (`compose.yaml`)**:
  - `read_only: true` 루트 파일시스템 + `/tmp` `tmpfs` 마운트
  - `cap_drop: [ALL]`, `security_opt: [no-new-privileges:true]`
  - 영구 데이터는 `maple-data:/data`, 시크릿은 `./secrets:/run/secrets:ro` 분리
  - 호스트 Ollama 연동을 위해 `host.docker.internal:host-gateway` 매핑 포함

---

## 5. 단계별 구현 현황 (Implementation Status)

- **Phase 1 (완료 — 핵심 파이프라인 · 가드레일 · 승인 잠금)**:
  - FastAPI + SQLite(WAL) + Docker Compose 하드닝, TFSA 유니버스 0~100% 다요인 추천, 가드레일, SHA-256 지문 기반 Human-in-the-Loop 승인/실행 게이트(`DRY_RUN`), 비상 종료 구현.
- **Phase 2 (완료 — 실시간 시세·뉴스 · Gemini 4 · 계층형 AI 펀드매니저)**:
  - Yahoo Finance 실시간 호가/스크리너 + LKG 영속 캐시 + RSS 뉴스 + 5단계 사이클(`CRASH`~`OVERHEAT`), Gemini 4 Thinking 모델(`gemini-4-neon:medium`, `gemini-4-hydrogen:high`) 연동, 6단계 기관형 데스크·다중 팀 운용·Smart Handover·호환 후임 선발 구현.
- **Phase 3 (완료 — 모의투자 검증실 · 실계좌 온보딩 · 다국어 대시보드)**:
  - 다중 팀 동시 포워드 모의투자, 정규장 하이브리드 2-Tier 스케줄러, 30년 연도별 스트레스 테스트 & 시간 감쇠 학습, Wealthsimple/SnapTrade 온보딩·TFSA 입출금/배당/리밸런싱 플래너, 한/영 실시간 전환 대시보드 및 9개 테스트 스위트(총 **58개 테스트**) 통과 검증 완료.
