# MapleFolio — Wealthsimple TFSA 투자 매니저

캐나다 **Wealthsimple TFSA** 계좌를 기반으로 거래 가능한 주식·펀드·ETF를 지속적으로 스캔해 **0~100% 추천도**, **추천 이유(호재/악재)**, **전체 시장 판세 및 주요 뉴스**를 정리하고, **TFSA 규정 가드레일 검증 후 사용자의 최종 승인을 거쳐서만 매수/매도가 실행**되는 로컬 퍼스트(Docker 지원) 투자 매니저 시스템입니다.

> 현재 상태: **아키텍처 설계 및 Docker 컨테이너 기반 프로젝트 스켈레톤 구현 완료** (기본값 `MAPLE_DRY_RUN=true`, `MAPLE_LIVE_TRADING_ENABLED=false` 안전 시뮬레이션 모드)

---

## 주요 기능

1. **전체 시장 판세 & 주요 뉴스 브리핑 (`services/market_data`)**
   - `S&P/TSX`, `S&P 500`, `NASDAQ`, `VIX`, `USD/CAD` 지수 및 시장 국면(`RISK_ON` / `NEUTRAL` / `RISK_OFF`) 요약
   - 섹터별 강약 및 주요 뉴스 감성(`호재`/`중립`/`악재`)과 연관 종목 태깅
2. **0~100% 다요인 종목 추천 엔진 (`services/recommender`)**
   - 기술적 추세(25%) + 펀더멘털(25%) + 뉴스 센티멘트(20%) + TFSA 효율(15%) + 리스크 품질(15%) 가중 합산
   - 종목별 한국어 추천 근거, 호재 리스트, 악재 리스트, Wealthsimple 환전 수수료 및 미국 배당 원천징수(15%) 여부 표시
3. **캐나다 TFSA 전용 컴플라이언스 가드레일 (`services/guardrails`)**
   - TFSA 적격 자산 및 Wealthsimple 거래 가능 여부 검증 (`BLOCK`)
   - 1회 최대 주문 한도(`MAX_SINGLE_ORDER_CAD`), 계좌 현금/보유수량 검증 (`BLOCK`)
   - 1.5% Wealthsimple USD 환전 수수료 경고, 미국 배당 15% 원천징수 경고, 단일 종목 집중도(`25%`) 경고, CRA 고빈도 매매(30일 10회+) 경고 (`WARN`)
4. **Human-in-the-Loop 불변 승인 잠금장치 (`services/api/orchestrator.py`)**
   - 모든 주문 제안은 `PENDING_APPROVAL` 상태로 생성되며 정준 SHA-256 지문(`fingerprint`)을 가집니다.
   - 사용자의 명시적 `최종 승인(APPROVE)` 없이는 어떤 워커나 API도 매수/매도를 실행할 수 없습니다.
5. **추가 유용 기능**
   - **관심종목(Watchlist) 관리**: 추천 리스트에서 추적할 종목 고정
   - **불변 감사 원장(Audit Log)**: 승인·반려·실행 내역 및 지문 기록 영구 보존
   - **Wealthsimple TFSA 포트폴리오 현황**: 보유 종목 비중, 평가손익, TFSA 잔여 기여 한도 게이지 시각화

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
│   └── index.html              # 시장판세·추천리스트(0~100%)·승인큐·포트폴리오 통합 대시보드
├── services/
│   ├── api/                    # FastAPI 서버(main.py) 및 투자 오케스트레이터(orchestrator.py)
│   ├── market_data/            # TFSA 유니버스·지수(provider.py) 및 시장뉴스 브리핑(news.py)
│   ├── recommender/            # 0~100% 스코어링(scorer.py) 및 LLM/템플릿 애널리스트(llm_analyst.py)
│   ├── guardrails/             # 캐나다 TFSA 및 Wealthsimple 가드레일(tfsa.py)
│   ├── broker/                 # 브로커 추상화(base.py), Wealthsimple 어댑터(wealthsimple.py), 연결관리(connections.py)
│   └── worker/                 # Celery 비동기 시장/추천 스캔 워커(tasks.py - 주문 실행 권한 없음)
├── shared/                     # 설정(config.py), 암호화/지문(security.py), 스키마(schemas.py), SQLite 저장소(storage.py)
├── tests/                      # 단위 및 승인 게이트/API 통합 테스트
├── docs/
│   ├── ARCHITECTURE.md         # 시스템 아키텍처, 데이터 모델, 컨테이너 구조, 로드맵
│   └── TFSA_GUARDRAILS.md      # 캐나다 TFSA 규정 및 Wealthsimple 수수료 가드레일 가이드
├── secrets/                    # 브로커/API 시크릿 파일 마운트 디렉토리 (읽기 전용)
└── infra/                      # 추가 배포 설정 예약 디렉토리
```

---

## 실행 방법

### 1. Docker 컨테이너 실행 (권장)
1. 환경 변수 및 시크릿 디렉토리 준비:
   ```sh
   cp .env.example .env
   mkdir -p secrets
   ```
2. 컨테이너 빌드 및 실행 (`SFC-Studio` 8765-8766 및 `ddongle-shopping` 8800/5432/6379와 포트 충돌 없음):
   ```sh
   docker compose up -d --build
   # 백그라운드 시장 스캔 Celery 워커까지 실행할 경우:
   docker compose --profile worker up -d --build
   ```
3. 접속 주소:
   - 웹 대시보드: `http://127.0.0.1:8810`
   - Swagger API 문서: `http://127.0.0.1:8810/docs`

### 2. 로컬 개발환경 실행 및 테스트
```sh
./setup.sh
.venv/bin/python -m unittest discover -s tests -v
./run.sh   # 로컬 루프백 실행: http://127.0.0.1:8810
```

---

## 주요 API 엔드포인트

| 구분 | 메서드 & 경로 | 설명 |
| :--- | :--- | :--- |
| 상태 / UI | `GET /healthz`, `GET /` | 헬스체크(DB 연결 포함) 및 투자 매니저 대시보드 |
| 시장 판세 / 뉴스 | `GET /api/market/overview`, `POST /api/market/refresh` | 지수·시장 국면·섹터 동향·주요 뉴스 조회/갱신 |
| 종목 추천 | `GET /api/recommendations`, `POST /api/recommendations/refresh` | 0~100% 추천 종목 리스트 및 호재/악재 조회/갱신 |
| 포트폴리오 / 관심 | `GET /api/portfolio`, `GET /api/watchlist`, `POST /api/watchlist/{symbol}` | TFSA 잔고·보유종목·한도 조회 및 관심종목 관리 |
| 주문 제안 / 승인 / 실행 | `POST /api/orders/proposals`, `POST /api/orders/proposals/{id}/decision`, `POST /api/orders/proposals/{id}/execute` | 주문 제안 생성(가드레일 검사), 최종 승인/반려, 승인된 주문 실행 |
| 감사 / 설정 / 연결 | `GET /api/audit`, `GET/PUT /api/settings`, `GET/POST /api/connections` | 불변 감사 로그, TFSA 가드레일 설정, Wealthsimple/SnapTrade 연결 |

---

## 문서 바로가기
- [시스템 아키텍처 설계서](docs/ARCHITECTURE.md)
- [TFSA 가드레일 및 승인 게이트 가이드](docs/TFSA_GUARDRAILS.md)
