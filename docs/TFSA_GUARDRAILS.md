# 캐나다 TFSA 투자 가드레일 & 컴플라이언스 가이드

## 1. 목적 및 기본 원칙

`MapleFolio`는 **Wealthsimple TFSA** 계좌의 비과세 혜택을 극대화하고, 캐나다 국세청(CRA) 페널티 및 숨은 거래 비용을 사전에 방지하기 위해 모든 매수/매도 제안과 자율 펀드매니저 판단에 자동 컴플라이언스 검증을 수행합니다.

| 상태 | 의미 | 시스템 동작 |
| :--- | :--- | :--- |
| `PASS` | 모든 TFSA 및 계좌 안전 기준 통과 | 승인 및 실행 가능 |
| `WARN` | 주의 필요 (환전 수수료, 미국 배당 원천징수, 비중 확대 등) | 경고 확인 후 사용자 판단으로 승인 가능 |
| `BLOCK` | 규정 위반 또는 안전 한도 초과 | **승인 및 실행 원천 차단** |

---

## 2. 핵심 검증 규칙

### 2.1 TFSA 적격 자산 및 Wealthsimple 거래 가능 여부 (`BLOCK`)
- 캐나다 국세청(CRA)이 인정하는 지정 거래소(Designated Stock Exchange: TSX, TSXV, Cboe Canada/NEO, NYSE, NASDAQ 등) 상장 적격 자산(`tfsa_eligible=true`) 및 Wealthsimple 지원 종목(`wealthsimple_tradable=true`)만 주문을 허용합니다.
- 적격하지 않은 OTC/비상장/미지원 종목(전통 FundSERV 뮤추얼펀드 포함)은 `BLOCK` 처리되며 CAD ETF 대안을 안내합니다.

### 2.2 기여 한도(Contribution Room) 초과 방지 (`BLOCK` / `WARN`)
- CRA는 TFSA 기여 한도를 초과 입금할 경우 **초과 금액에 대해 매월 1%의 페널티 세금**을 부과합니다.
- `tfsa_available_room_cad`가 0 이하인 상태에서 추가 신규 입금을 전제로 하거나, 잔여 한도 경고를 설정한 경우 사전에 알림/차단합니다.
- 기존 TFSA 계좌 내 현금(`cash_cad` / `cash_usd`)을 이용한 종목 교체 매매는 기여 한도를 소진하지 않으므로 현금 잔고 범위 내에서 허용됩니다.

### 2.3 1회 주문 한도 및 현금 잔고 초과 방지 (`BLOCK`)
- `MAX_SINGLE_ORDER_CAD`(기본 `2,500 CAD`)를 초과하는 단일 매수 제안은 `BLOCK` 처리됩니다.
- 매수 금액(예상 환전 수수료 포함)이 계좌의 가용 현금을 초과할 경우 `BLOCK` 처리됩니다.
- 매도 주문 시 보유 수량(`Position.quantity`)을 초과하는 매도는 `BLOCK` 처리됩니다.

### 2.4 Wealthsimple USD 계좌 및 환전 수수료(1.5% FX Fee) (`WARN`)
- Wealthsimple USD 계좌 구독이 비활성화(`ws_has_usd_account=false`)된 상태에서 미국 상장(`USD`) 주식·ETF를 매수/매도할 경우, 거래당 **1.5% 환전 수수료**가 부과되며 CAD 대안 ETF/CDR(`VFV.TO`, `XQQ.TO`, `AAPL.NE` 등) 고려를 안내합니다.
- 사용자가 Wealthsimple USD 계좌 플랜(`ws_has_usd_account=true`, 기본 구독료 `ws_usd_account_monthly_fee_cad = 10.0 CAD/월`)을 활성화하면:
  1. USD 종목 매수·매도 시 **1.5% 환전수수료가 0%로 면제**됩니다.
  2. 다중 팀 병행 모의투자 시 팀마다 \$10씩 중복 부과하지 않고, 실제 계좌는 1개라는 원칙에 따라 **동시 가동 중인 `N`개 팀이 월 \$10 CAD를 균등 분할(`$10 / N`)**해 경과 시간만큼만 일할 정산합니다.

### 2.5 미국 배당 원천징수세 15% 주의 (`WARN`)
- 캐나다-미국 조세조약상 **RRSP**는 미국 상장 주식/ETF 배당에 대한 15% 원천징수세(Withholding Tax)가 면제되지만, **TFSA는 면제 대상이 아닙니다.**
- **미국 직접 상장 주식/ETF**뿐 아니라 **`VFV.TO`, `XUU.TO`, `XEQT.TO`처럼 미국 기초자산을 보유한 캐나다(CAD) 상장 ETF도 펀드 내부에서 15% 원천징수세가 차감**됩니다(환급 불가).
- 시스템은 추천 스코어링, TFSA 배당 플래너, 모의투자 배당 정산 모두에 `us_dividend_withholding_ratio`를 반영해 세후 순배당을 계산합니다.

### 2.6 단일 종목 과집중 방지 (`WARN` / `TRIM`)
- 매수 후 해당 종목의 평가 비중이 `MAX_SINGLE_POSITION_PCT`(기본 `25%`)를 초과할 경우 집중 리스크 경고를 표시하며, 펀드매니저 데스크에서는 `40%` 초과 시 비중 축소를 허용합니다.

### 2.7 CRA 데이트레이딩(Day Trading) 방지 및 예외 청산 규칙 (`BLOCK` / `WARN` / `VETO`)
- CRA는 TFSA를 단타·고빈도 매매(Day Trading) 수단으로 활용할 경우 투자 수익을 비과세가 아닌 **사업 소득(Business Income)**으로 재분류해 전액 과세할 수 있습니다.
- `MapleFolio`는 수동 주문과 자율 펀드매니저 팀 모두에 아래 CRA 안전 가드레일을 적용합니다:
  1. **당일 왕복 매매(Same-Day Round-Trip) 금지 (`CRA_SAME_DAY_ROUNDTRIP`)**: 동일 종목에 대해 같은 날 매수 후 매도(또는 매도 후 매수)가 발생하지 않도록 `BLOCK`/`VETO` 처리합니다.
  2. **최소 보유 기간(Min Holding Period, 기본 `14일`) 준수 (`CRA_MIN_HOLDING_PERIOD`)**: 보유 기간이 `min_holding_days` 미만인 포지션의 일상적 익절/리밸런싱 매도를 차단합니다.
  3. **CRA 안전 조기 청산·리스크 관리 예외 5종** (`min_holding_days` 미만이라도 일 1회 쿨다운 + 재익절 `+5%` 스텝 게이트 하에 제한적 허용):
     - **급등 부분 익절**: 평가수익 **`+25%`** 이상 도달 시 보유 수량의 35% 분할 익절 (고점 추적·재익절은 직전 매도 이후 추가 `+5%` 상승 시에만 허용)
     - **일간 급하락 서킷브레이커**: 단일 일간 **`-7%`** 이하 급락 발생 시 리스크 방어 매도
     - **고점 대비 수익보호**: `+15%` 이상 수익 구간에서 고점 대비 **`-10%`** 이상 하락 시 추세 꺾임 방어 매도
     - **단일 종목 과집중 감량**: 팀/포트폴리오 내 단일 종목 비중 **`40%`** 초과 시 초과분 축소
     - **`DEFENSIVE` 국면 손실 종목 부분 축소**: 시장이 방어 국면 진입 시 손실 포지션 선제 감량
  4. **일일·30일 거래 빈도 상한 (`CRA_FREQUENT_TRADING` / `CRA_30D_FREQUENCY`)**: 최근 30일 누적 거래가 `max_30d_trades`(기본 `12회`)의 75% 도달 시 `WARN`, 상한 도달 시 `BLOCK`/`VETO` 처리하며, 팀 일일 상한은 기본 `3회/일`로 제한합니다.
  5. **AI 프롬프트 내재화**: 부하 펀드매니저, 대장 CIO, 리서치·준법감시 에이전트 프롬프트에 "TFSA 장기·스윙 투자 원칙 준수"를 기본 맥락으로 전달합니다.

---

## 3. 불변 승인 잠금장치 (Approval Latch & Fingerprint)

1. 주문 제안 생성 시 `(symbol, side, order_type, quantity, estimated_price, currency, guardrail_status)`를 정규화하여 SHA-256 지문(`fingerprint`)을 생성합니다.
2. 사용자가 `최종 승인(APPROVE)`을 누르면 당시의 지문이 `ApprovalEvent`와 `OrderProposal.approved_fingerprint`에 함께 기록됩니다.
3. 주문 실행(`execute`) 시 다음 4가지를 모두 검증합니다:
   - 상태가 `APPROVED`인가?
   - `approved_fingerprint == proposal.fingerprint`인가? (승인 후 변조 여부 차단)
   - 제안 만료 시각(`expires_at`) 이전인가?
   - 이미 실행된 주문이 아닌가? (중복 체결 차단)

---

## 4. 5단계 시장 국면 및 시세 이상치 방어 (`Market Cycle` & `Stale-Price Guard`)

- **5단계 시장 국면 감지기**: `CRASH` (신규 위험 매수 전면 동결·`CASH.TO`/`CBIL.TO`만 허용) / `DEFENSIVE` (위험 매수 자제·현금 비중 확대) / `OVERHEAT` (FOMO 브레이크로 추격 매수 축소) / `BREAKOUT` (트레일링 스탑 기반 추세 대응) / `NEUTRAL` (균형 적립).
- **3중 시세 안전장치**:
  1. Yahoo 시세 일시 장애 시 과거 하드코딩 가격 대신 **DB 영속 LKG(Last-Known-Good) 실시간 시세** 우선 유지
  2. `last_fallback_symbols` 및 단일 틱 비정상 급변(ETF `-20%~+25%`, 개별주 `-40%~+50%` 초과) 시세 차단 및 긴급 트리거 제외
  3. 전체 피드가 `BASELINE_FALLBACK`이거나 정규장 외 시간(`market_hours_only`)일 때 백그라운드 인사평가(자동 해고·선별 정리) 전면 건너뜀
