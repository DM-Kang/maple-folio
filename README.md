# MapleFolio — Wealthsimple TFSA & AI 펀드매니저 투자 플랫폼

캐나다 **Wealthsimple TFSA** 계좌를 기반으로 주식·ETF·CDR·펀드를 실시간 스캔해 **0~100% 다요인 추천도**와 **5단계 시장 국면**을 분석하고, **6단계 계층형 AI 펀드매니저 데스크**·**다중 팀 실시간 모의투자 검증실(Paper Lab)**·**캐나다 TFSA/CRA 규정 가드레일**·**사용자 최종 승인 잠금장치(Human-in-the-Loop)**를 거쳐 안전하게 자산을 운용하는 로컬 퍼스트(Docker 지원) 투자 매니저 시스템입니다.

> 기본 실행 모드: **안전 시뮬레이션 우선 (`MAPLE_DRY_RUN=true`, `MAPLE_LIVE_TRADING_ENABLED=false`)** — 전체 9개 테스트 스위트 **58개 단위/통합 테스트 통과** 검증 완료.

---

## 주요 기능

### 1. 실시간 시장 판세 · 뉴스 · 5단계 시장 국면 & 3중 시세 안전장치 (`services/market_data`)
- **실시간 시세 & 뉴스 감성 분석**: Yahoo Finance v8 실시간 호가/차트(`S&P/TSX`, `S&P 500`, `NASDAQ`, `VIX`, `USD/CAD`), 실시간 마켓 스크리너 및 RSS 뉴스 브리핑(`호재`/`중립`/`악재`) 자동 수집
- **5단계 시장 국면 감지 (`cycle.py`)**: `CRASH`(폭락 경보) / `DEFENSIVE`(방어) / `NEUTRAL`(중립) / `BREAKOUT`(상승 돌파) / `OVERHEAT`(과열) 국면 산출 + 중기 약세장 속 반등 함정을 거르는 **Dead Cat Bounce 가드**
- **3중 시세 안전장치 (`provider.py`, `paper_lab.py`, `engine.py`)**:
  - DB 영속 **Last-Known-Good (LKG)** 실시간 시세 캐시(`market_last_live_quotes_v1`)로 Yahoo 일시 장애 시 옛날 기준가 폴백 원천 차단
  - 폴백 심볼(`last_fallback_symbols`) 및 단일 틱 비정상 급변(ETF `-20%~+25%`, 개별주 `-40%~+50%`) 차단 + 긴급 스텝 제외
  - `BASELINE_FALLBACK` 상태 및 장외 시간 백그라운드 인사평가(자동 해고) 방지

### 2. 0~100% 다요인 종목 추천 & 동적 AI 모델 동기화 (`services/recommender`)
- **가중 스코어링**: 기술적 추세(25%) + 펀더멘털(25%) + 뉴스 센티멘트(20%) + TFSA 효율(15%) + 리스크 품질(15%)
- **TFSA 실비용 반영**: Wealthsimple 1.5% 환전 수수료(USD 계좌 구독 시 0% 면제), 미국 직접 투자 및 CAD 상장 미국 ETF(`VFV.TO`, `XEQT.TO` 등) 내부 15% 배당 원천징수, `CBIL.TO`/`CASH.TO` 안전자산 분류, 적자/고PER 페널티 반영
- **동적 AI 모델 동기화 (`model_sync.py`)**: 기본 Gemini 4 시리즈(`gemini-4-neon:medium`, `gemini-4-hydrogen:high`, `thinkingLevel` 지원 및 `thought` 파트 분리 추출) 및 대시보드 내 암호화 API 키 등록 시 재시작 없이 즉시 모델 동기화

### 3. 계층형 AI 펀드매니저 데스크 (`services/fund_managers/engine.py`)
- **6단계 기관형 의사결정 워크플로우**:
  `Research Analyst 피치` → `Bull/Bear 토론` → `PM 매매 제안` → `Chief CIO 승인 + AI 확신도 게이트` → `독립 Risk / Compliance VETO` → `Execution Trader 집행 계획`
- **다중 팀 병행 운용 & 동적 AI 전략 발굴**:
  - 기본 5개 팀 프리셋(**원금보장 안정형**, **밸런스형**, **고수익 추구형**, **TFSA 비과세 배당·절세**, **사계절 바벨·전천후**) + 8개 개별 매니저 프리셋
  - CIO 정기 인사평가 시 아키타입 + Gemini 4 Thinking 모델로 새 매니저(최대 16종)와 새 팀(최대 12종)을 동적 발굴하고, 가동 중인 모의투자가 있으면 **신규 팀을 즉시 모의투자에 자동 편입**
- **조건부 현물 인계(Smart Handover) & 호환 후임 선발**:
  - 부진 PM 교체 시 건강한 보유 종목을 전량 투매하지 않고 후임에게 현물 인계하며, 후임 프리셋도 해고 매니저의 허용 통화(`USD` 등)·자산군(`STOCK` 등)과 호환되는 성향을 우선 선발해 불필요한 강제 청산을 방지

### 4. 실전 동일 로직 모의투자 검증실 & 적응형 학습 (`services/fund_managers/paper_lab.py`)
- **실투자 ↔ 모의투자 100% 동일 로직 동기화**: 동일한 6단계 심사, 감독 정지, TWR 수익률 계산 및 공용 정규장 스케줄러 적용
- **북미 정규장 2단계 하이브리드 자동스텝**: `America/Toronto` 기준 **평일 09:30~16:00 ET**에 한해 60초 무료 MTM/급변 감시 + 개장 직후 첫 스텝·정기 주기(`3/4/6/12h`)·긴급 변동성 트리거(일일 상한 제한) 실행
- **현실 비용·배당 정산**:
  - `ws_has_usd_account=true` 설정 시 USD 거래 FX `0%` 적용 + 단일 계좌 월 `$10 CAD` 구독료를 동시 가동 팀 수 `N`으로 균등 분할(`$10 / N`)하여 일할 차감(`last_usd_fee_at`)
  - 세후 순배당을 `last_dividend_at` 기준으로 중복 없이 일할 적립
- **대규모 스트레스 검증 · 시간 감쇠 학습**: 다중 팀 동시 실시간 세션(`start-all-teams`), 최대 365일 고속 리플레이, **30년 연도별 스트레스 테스트**, Time-Decay 학습 메모리

### 5. 캐나다 TFSA / CRA 가드레일 · 불변 승인 게이트 · 다국어 UI
- **TFSA & CRA 규정 가드레일 (`services/guardrails`)**: 당일 반대매매/고빈도 매매/14일 최소 보유기간 통제 + 5종 CRA 안전 조기 청산 예외(급등 +25% 분할 익절, -7% 서킷브레이커, 고점 대비 -10% 수익보호, 40% 과집중 감량, `DEFENSIVE` 손실 축소)
- **Human-in-the-Loop 불변 승인 잠금장치 (`services/api/orchestrator.py`)**: SHA-256 지문 검증 및 사용자 `APPROVE` 이후에만 SnapTrade/Wealthsimple(`services/broker`)로 전달
- **한/영 실시간 전환 대시보드 (`dashboard/index.html`)**: 헤더 언어 선택(`🇰🇷 한국어` / `🇺🇸 English`)으로 정적 UI, 동적 차트·모달, 백엔드 API 응답 문구까지 실시간 무손실 번역
- **비상 종료(Emergency Kill Switch) & 보안 (`services/ops`, `services/notifications`)**: 대시보드·원격 토큰 API·Telegram 인라인 버튼 즉시 정지, PIN 잠금, 암호화 ZIP 백업/복원

---

## 디렉토리 구조

```text
maple-folio/
├── Dockerfile                  # Python 3.12-slim 비루트(UID 10001) 컨테이너 이미지
├── compose.yaml                # maple-app(8810) + postgres(5433) + redis(6380) (+ worker 프로파일)
├── pyproject.toml              # 패키지 및 unittest 메타데이터
├── requirements.txt            # Python 런타임 의존성
├── setup.sh / run.sh           # 로컬 개발환경(.venv, .env, secrets/) 초기화 및 실행 스크립트
├── .env.example                # 환경변수 템플릿 (Dry-Run, TFSA 한도, API 키)
├── dashboard/
│   └── index.html              # 한/영 i18n 지원 시장·추천·AI 펀드매니저·모의투자·승인큐 웹 대시보드
├── services/
│   ├── api/                    # FastAPI 서버(main.py), SSE 스트림, 오케스트레이터(orchestrator.py)
│   ├── fund_managers/          # 계층형 AI 펀드매니저 엔진(engine.py) & 모의투자 검증실(paper_lab.py)
│   ├── market_data/            # LKG 캐시 포함 시세·유니버스(provider.py), RSS 뉴스(news.py), 5단계 사이클(cycle.py)
│   ├── recommender/            # 0~100% 스코어러(scorer.py), LLM 애널리스트(llm_analyst.py), 모델 동기화(model_sync.py)
│   ├── guardrails/             # 캐나다 TFSA, CRA 데이트레이딩 및 Wealthsimple 가드레일(tfsa.py)
│   ├── broker/                 # 브로커 추상화(base.py), Wealthsimple/SnapTrade 어댑터, 연결 관리
│   ├── analytics/              # 백테스트, 몬테카를로, Overlap X-Ray(engine.py)
│   ├── tfsa_tools/             # TFSA 기여 한도·리밸런싱·배당 플래너(planner.py)
│   ├── notifications/          # Telegram/Discord/Slack 알림 및 콜백 처리(notifier.py)
│   ├── ops/                    # PIN 인증 및 암호화 백업/복원(backup_and_auth.py)
│   └── worker/                 # Celery 비동기 시장/추천 스캔 워커(tasks.py - 주문 실행 권한 없음)
├── shared/                     # 설정(config.py), 암호화/지문(security.py), 스키마(schemas.py), 저장소(storage.py)
├── tests/                      # 9개 단위/통합 테스트 스위트 (총 58개 테스트)
│   ├── test_advanced_features.py
│   ├── test_approval_latch_and_api.py
│   ├── test_emergency_stop.py
│   ├── test_fund_managers.py
│   ├── test_guardrails_and_scoring.py
│   ├── test_live_and_snaptrade.py
│   ├── test_market_cycle_engine.py
│   ├── test_paper_lab.py
│   └── test_stale_price_guard.py
├── docs/
│   ├── ARCHITECTURE.md         # 시스템 아키텍처, 데이터 모델, 컨테이너 구조, 구현 현황
│   └── TFSA_GUARDRAILS.md      # 캐나다 TFSA/CRA 규정, USD 플랜, 시세 안전장치 가이드
├── secrets/                    # 브로커/API 시크릿 파일 마운트 디렉토리 (읽기 전용)
└── infra/                      # 추가 배포 설정 디렉토리
```

---

## 실행 방법

### 1. Docker 컨테이너 실행 (권장)
1. 환경 변수 및 시크릿 디렉토리 준비:
   ```sh
   cp .env.example .env
   mkdir -p secrets
   ```
2. 컨테이너 빌드 및 실행:
   ```sh
   docker compose up -d --build maple-app
   # 백그라운드 Celery 워커까지 함께 실행할 경우:
   docker compose --profile worker up -d --build
   ```
3. 접속 주소:
   - 웹 대시보드: `http://127.0.0.1:8810`
   - Swagger API 문서: `http://127.0.0.1:8810/docs`
   - 헬스체크: `http://127.0.0.1:8810/healthz`

### 2. 전체 단위 테스트 실행 (Docker / 로컬)
```sh
# 실행 중인 Docker 이미지 기준 전체 58개 테스트 검증
docker compose run --rm --no-deps --entrypoint python -v "$PWD/tests:/app/tests:ro" -e HOME=/tmp maple-app -m unittest discover -s /app/tests -v

# 또는 로컬 가상환경 사용 시
./setup.sh
.venv/bin/python -m unittest discover -s tests -v
./run.sh   # 로컬 루프백 실행: http://127.0.0.1:8810
```

---

## 주요 API 엔드포인트

| 구분 | 메서드 & 경로 | 설명 |
| :--- | :--- | :--- |
| 상태 / UI / 실시간 | `GET /healthz`, `GET /`, `GET /api/events` | 헬스체크, 한/영 대시보드 UI, SSE 실시간 이벤트 스트림 |
| 시장 판세 / 사이클 | `GET /api/market/overview`, `POST /api/market/refresh` | 실시간 지수·5단계 국면(`CRASH`~`OVERHEAT`)·뉴스 브리핑 |
| 종목 추천 / 커스텀 | `GET /api/recommendations`, `GET /api/market/search`, `POST /api/market/universe` | 0~100% 추천 종목 리스트 및 사용자 티커 검색·추가 |
| 포트폴리오 / 분석 | `GET /api/portfolio`, `POST /api/analytics/backtest`, `GET /api/analytics/portfolio` | TFSA 잔고·백테스트/몬테카를로·ETF 겹침 X-Ray |
| 주문 제안 / 승인 | `POST /api/orders/proposals`, `POST /api/orders/proposals/{id}/decision`, `POST /api/orders/proposals/{id}/execute` | 가드레일 검사, 지문 기반 최종 승인/반려, 승인된 주문 실행 |
| AI 펀드매니저 데스크 | `GET /api/fund-managers`, `POST /api/fund-managers/run-cycle`, `POST /api/fund-managers/teams/apply-preset`, `POST /api/fund-managers/chief/talent-review` | 6역할 AI 운용, 다중 팀 프리셋, 정기 인사평가·동적 발굴 |
| 모의투자 검증실 | `GET /api/fund-managers/paper-test`, `POST /api/fund-managers/paper-test/start-all-teams`, `POST /api/fund-managers/paper-test/replay`, `POST /api/fund-managers/paper-test/yearly-stress-test` | 전체 팀 동시 실시간 모의투자, 과거 리플레이, 30년 연도별 스트레스 테스트 |
| 하이브리드 자동스텝 & 학습 | `PUT /api/fund-managers/paper-test/auto-step`, `PUT /api/fund-managers/paper-test/learning`, `POST /api/fund-managers/paper-test/learning/run-now` | 정규장 게이팅(3/4/6/12h + 급변 즉시) 설정 및 주기적 최신 장세 추가 학습 |
| 비상 종료 / 백업 / 보안 | `POST /api/ops/emergency-stop/activate`, `POST /api/ops/emergency-stop/resume`, `GET /api/ops/backup`, `POST /api/auth/pin` | 로컬/원격 Kill Switch, 암호화 백업/복원, 대시보드 PIN 잠금 |
| 감사 / 설정 / 연결 | `GET /api/audit`, `GET/PUT /api/settings`, `GET/POST /api/connections`, `PUT /api/ai/credentials` | 불변 감사 원장, 가드레일/USD 플랜 설정, Wealthsimple/SnapTrade 및 암호화 AI 키 관리 |

---

## 문서 바로가기
- [시스템 아키텍처 설계서](docs/ARCHITECTURE.md)
- [TFSA 가드레일 및 승인 게이트 가이드](docs/TFSA_GUARDRAILS.md)
