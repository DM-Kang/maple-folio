# MapleFolio — Wealthsimple TFSA & AI 펀드매니저 투자 플랫폼

캐나다 **Wealthsimple TFSA** 계좌를 기반으로 주식·ETF·펀드를 실시간 스캔해 **0~100% 다요인 추천도**와 **5단계 시장 국면**을 분석하고, **계층형 AI 펀드매니저 데스크**·**실전 동일 로직 모의투자 검증실(Paper Lab)**·**캐나다 TFSA/CRA 규정 가드레일**·**사용자 최종 승인 잠금장치(Human-in-the-Loop)**를 거쳐 안전하게 자산을 운용하는 로컬 퍼스트(Docker 지원) 투자 매니저 시스템입니다.

> 기본 실행 모드: **안전 시뮬레이션 우선 (`MAPLE_DRY_RUN=true`, `MAPLE_LIVE_TRADING_ENABLED=false`)** — 전체 단위/통합 테스트 **40개 통과** 검증 완료.

---

## 주요 기능

### 1. 실시간 시장 판세 · 뉴스 · 5단계 시장 국면 엔진 (`services/market_data`)
- **실시간 시세 & 뉴스 감성 분석**: Yahoo Finance 실시간 호가·차트(`S&P/TSX`, `S&P 500`, `NASDAQ`, `VIX`, `USD/CAD`)와 RSS 뉴스 브리핑(`호재`/`중립`/`악재`) 자동 수집
- **5단계 시장 국면 감지 (`cycle.py`)**: `CRASH`(폭락 경보) / `DEFENSIVE`(방어) / `NEUTRAL`(중립) / `BREAKOUT`(상승 돌파) / `OVERHEAT`(과열) 국면과 위험 점수(`crash_risk_score`, `surge_score`, `overheat_score`) 산출
- **FOMO 브레이크 & 하락장 방어**: `CRASH` 국면에서 위험 매수 차단·포지션 축소, `BREAKOUT` 국면 트레일링 스탑 적용

### 2. 0~100% 다요인 종목 추천 & 동적 AI 모델 동기화 (`services/recommender`)
- **가중 스코어링**: 기술적 추세(25%) + 펀더멘털(25%) + 뉴스 센티멘트(20%) + TFSA 효율(15%) + 리스크 품질(15%)
- **동적 AI 모델 동기화 (`model_sync.py`)**: 기본 Gemini 4 시리즈(`gemini-4-neon:medium`, `gemini-4-hydrogen:high`, `thinkingLevel` 지원) 및 대시보드 내 암호화 API 키 등록 시 재시작 없이 즉시 라이브 동기화
- **커스텀 티커 & CAD/CDR 대안 안내**: 사용자 티커 실시간 검색·추가, Wealthsimple 1.5% USD 환전 수수료 및 미국 배당 원천징수(15%) 회피용 CAD 대안(ETF/CDR) 제시

### 3. 계층형 AI 펀드매니저 데스크 (`services/fund_managers/engine.py`)
- **6단계 기관형 의사결정 워크플로우**:
  `Research Analyst 피치` → `Bull/Bear 토론` → `PM 매매 제안` → `Chief CIO 승인 + AI 확신도 게이트` → `독립 Risk / Compliance VETO` → `Execution Trader 집행 계획`
- **큐레이션 팀/매니저 프리셋 & 다중 팀 병행 운용**:
  - 5개 팀 프리셋(**원금보장 안정형**, **밸런스형**, **고수익 추구형**, **TFSA 비과세 배당·절세**, **사계절 바벨·전천후**) + 8개 개별 매니저 프리셋 + CIO 자동 신규 프리셋 발굴
  - 독립 예산·손실 한도(MDD)·트레일링 스탑이 격리된 다중 팀 동시 가동 및 팀별 일괄 일시정지/재개
- **대장 CIO 상시 감독 & 정기 인사평가**:
  - `supervise_agent`: 최대 낙폭(MDD) 초과·일일 과매매·연속 반려·예산 초과 시 즉시 `SUSPENDED_BY_CHIEF` 자동 정지
  - 정기 인사평가(`run_talent_review`): 부진 PM 해고 및 장세 맞춤 신규 전략 프리셋 자동 발굴

### 4. 실전 동일 로직 모의투자 검증실 & 적응형 학습 (`services/fund_managers/paper_lab.py`)
- **실투자 ↔ 모의투자 100% 동일 로직 동기화**:
  - 모의투자(`step_forward_session`)가 실투자(`run_cycle`)와 동일한 `decide_for_agent`, `chief_consult`, `risk_manager_review`, `compliance_officer_review`, `supervise_agent(..., persist=False)` 자동 정지 감독을 그대로 호출
  - 실투자와 모의투자 모두 공용 **정규장 하이브리드 2단계 스케줄러**(`evaluate_hybrid_trigger`) 적용
- **북미 정규장 게이팅 2단계 하이브리드 자동스텝**:
  - `America/Toronto` 기준 **북미 정규장(평일 09:30~16:00 ET)** 에만 AI 호출 허용 (야간·주말은 `market_closed` 로 비용 0원 대기)
  - 1차(무료): 60초마다 실시간 평가액(MTM) 및 급변 감지 / 2차(AI): 개장 직후 첫 스텝 자동 동기화 + 정기 주기(`3/4/6/12시간`) + 급변(`CRASH`/`BREAKOUT` 진입, 보유종목 일간 ±2~5% 급변, 손절선 근접) 시 쿨다운(`15분`) 이후 즉시 대응
- **대규모 스트레스 검증 · 시간 감쇠 학습 · 리포트**:
  - 단일 팀 및 5개 프리셋 동시 병행 실시간 포워드 세션(`start-all-teams`)
  - 과거 일별 리플레이(최대 365일) + **30년 연도별 스트레스 테스트** + 최신 장세 가중치를 높이는 **Time-Decay(시간 감쇠) 학습 메모리** + 주/월 단위 최신 장세 주기적 자동 추가 학습(`run_scheduled_learning`)
  - 엄격한 실전 투입 적합성 판정(`strict_readiness`) 및 종목별 매매 상세 포함 Markdown 리포트 내보내기

### 5. 캐나다 TFSA / CRA 가드레일 · 불변 승인 게이트 · 비상 종료
- **TFSA & CRA 규정 가드레일 (`services/guardrails`)**:
  - 비적격 자산·1회 주문 한도·잔고 초과 차단(`BLOCK`), 환전 수수료(1.5%)·배당 원천징수(15%)·종목 집중도·CRA 데이트레이딩(당일 반대매매/최소 보유기간/고빈도 매매) 차단 및 경고
- **Human-in-the-Loop 불변 승인 잠금장치 (`services/api/orchestrator.py`)**:
  - 실제 브로커 주문은 `PENDING_APPROVAL` → 정준 SHA-256 지문 검증 → 사용자 `APPROVE` 이후에만 SnapTrade/Wealthsimple(`services/broker`)로 전달 가능
- **비상 종료(Emergency Kill Switch) & 보안 (`services/ops`)**:
  - 대시보드·원격 토큰 API·Telegram 인라인 버튼으로 즉시 모든 주문 및 에이전트 동결
  - 대시보드 PIN 잠금 및 암호화 백업 ZIP 생성/복원

### 6. 포트폴리오 분석 · 리밸런싱 · 알림 (`services/analytics`, `services/tfsa_tools`, `services/notifications`)
- 백테스트·몬테카를로 시뮬레이션, ETF 겹침(Overlap) X-Ray, TFSA 기여 한도/배당/리밸런싱 플래너
- Telegram / Discord / Slack 실시간 승인·정지·관심종목 가격 알림 및 일간 브리핑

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
│   └── index.html              # 시장·추천·AI 펀드매니저·모의투자 검증실·승인큐 통합 웹 대시보드
├── services/
│   ├── api/                    # FastAPI 서버(main.py), SSE 스트림, 오케스트레이터(orchestrator.py)
│   ├── fund_managers/          # 계층형 AI 펀드매니저 엔진(engine.py) & 모의투자 검증실(paper_lab.py)
│   ├── market_data/            # 실시간 시세·유니버스(provider.py), RSS 뉴스(news.py), 5단계 사이클(cycle.py)
│   ├── recommender/            # 0~100% 스코어러(scorer.py), LLM 애널리스트(llm_analyst.py), 모델 동기화(model_sync.py)
│   ├── guardrails/             # 캐나다 TFSA, CRA 데이트레이딩 및 Wealthsimple 가드레일(tfsa.py)
│   ├── broker/                 # 브로커 추상화(base.py), Wealthsimple/SnapTrade 어댑터, 연결 관리
│   ├── analytics/              # 백테스트, 몬테카를로, Overlap X-Ray(engine.py)
│   ├── tfsa_tools/             # TFSA 기여 한도·리밸런싱·배당 플래너(planner.py)
│   ├── notifications/          # Telegram/Discord/Slack 알림 및 콜백 처리(notifier.py)
│   ├── ops/                    # PIN 인증 및 암호화 백업/복원(backup_and_auth.py)
│   └── worker/                 # Celery 비동기 시장/추천 스캔 워커(tasks.py - 주문 실행 권한 없음)
├── shared/                     # 설정(config.py), 암호화/지문(security.py), 스키마(schemas.py), 저장소(storage.py)
├── tests/                      # 8개 단위/통합 테스트 스위트 (총 40개 테스트)
│   ├── test_advanced_features.py
│   ├── test_approval_latch_and_api.py
│   ├── test_emergency_stop.py
│   ├── test_fund_managers.py
│   ├── test_guardrails_and_scoring.py
│   ├── test_live_and_snaptrade.py
│   ├── test_market_cycle_engine.py
│   └── test_paper_lab.py
├── docs/
│   ├── ARCHITECTURE.md         # 시스템 아키텍처, 데이터 모델, 컨테이너 구조, 로드맵
│   └── TFSA_GUARDRAILS.md      # 캐나다 TFSA 규정 및 Wealthsimple 수수료 가드레일 가이드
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

### 2. 로컬 개발환경 실행 및 전체 테스트
```sh
./setup.sh
.venv/bin/python -m unittest discover -s tests -v
./run.sh   # 로컬 루프백 실행: http://127.0.0.1:8810
```

---

## 주요 API 엔드포인트

| 구분 | 메서드 & 경로 | 설명 |
| :--- | :--- | :--- |
| 상태 / UI / 실시간 | `GET /healthz`, `GET /`, `GET /api/events` | 헬스체크, 대시보드 UI, SSE 실시간 이벤트 스트림 |
| 시장 판세 / 사이클 | `GET /api/market/overview`, `POST /api/market/refresh` | 실시간 지수·5단계 국면(`CRASH`~`OVERHEAT`)·뉴스 브리핑 |
| 종목 추천 / 커스텀 | `GET /api/recommendations`, `POST /api/tickers/custom` | 0~100% 추천 종목 리스트 및 사용자 티커 검색·추가 |
| 포트폴리오 / 분석 | `GET /api/portfolio`, `POST /api/analytics/backtest`, `GET /api/analytics/overlap` | TFSA 잔고·백테스트/몬테카를로·ETF 겹침 X-Ray |
| 주문 제안 / 승인 | `POST /api/orders/proposals`, `POST /api/orders/proposals/{id}/decision`, `POST /api/orders/proposals/{id}/execute` | 가드레일 검사, 지문 기반 최종 승인/반려, 승인된 주문 실행 |
| AI 펀드매니저 데스크 | `GET /api/fund-managers`, `POST /api/fund-managers/run-cycle`, `POST /api/fund-managers/teams/apply-preset`, `POST /api/fund-managers/talent-review` | 6역할 AI 운용, 다중 팀 프리셋, 정기 인사평가·감독 |
| 모의투자 검증실 | `GET /api/fund-managers/paper-test`, `POST /api/fund-managers/paper-test/start-all-teams`, `POST /api/fund-managers/paper-test/replay`, `POST /api/fund-managers/paper-test/yearly-stress-test` | 5개 프리셋 동시 실시간 모의투자, 과거 리플레이, 30년 연도별 스트레스 테스트 |
| 하이브리드 자동스텝 & 학습 | `PUT /api/fund-managers/paper-test/auto-step`, `PUT /api/fund-managers/paper-test/learning`, `POST /api/fund-managers/paper-test/learning/run-now` | 정규장 게이팅(3/4/6/12h + 급변 즉시) 설정 및 주기적 최신 장세 추가 학습 |
| 비상 종료 / 백업 / 보안 | `POST /api/emergency-stop`, `POST /api/emergency-resume`, `GET /api/backup/export`, `POST /api/auth/pin` | 로컬/원격 Kill Switch, 암호화 백업/복원, 대시보드 PIN 잠금 |
| 감사 / 설정 / 연결 | `GET /api/audit`, `GET/PUT /api/settings`, `GET/POST /api/connections`, `PUT /api/ai/credentials` | 불변 감사 원장, 가드레일 설정, Wealthsimple/SnapTrade 및 암호화 AI 키 관리 |

---

## 문서 바로가기
- [시스템 아키텍처 설계서](docs/ARCHITECTURE.md)
- [TFSA 가드레일 및 승인 게이트 가이드](docs/TFSA_GUARDRAILS.md)
