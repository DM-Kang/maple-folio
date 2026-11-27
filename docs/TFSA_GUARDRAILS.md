# 캐나다 TFSA 및 Wealthsimple 컴플라이언스 가드레일 가이드

`MapleFolio`는 단순 수익률 추천을 넘어, 캐나다 **TFSA(Tax-Free Savings Account)** 계좌 특유의 세법·규정과 **Wealthsimple** 수수료 구조를 사전에 점검합니다.

---

## 1. 가드레일 판정 등급

| 등급 | 의미 | 승인 및 실행 가능 여부 |
| :--- | :--- | :--- |
| `PASS` | 모든 TFSA 및 계좌 안전 기준 통과 | 승인 및 실행 가능 |
| `WARN` | 주의 필요 (환전 수수료, 미국 배당 원천징수, 비중 확대 등) | 경고 확인 후 사용자 판단으로 승인 가능 |
| `BLOCK` | 규정 위반 또는 안전 한도 초과 | **승인 및 실행 원천 차단** |

---

## 2. 핵심 검증 규칙

### 2.1 TFSA 적격 자산 및 Wealthsimple 거래 가능 여부 (`BLOCK`)
- 캐나다 국세청(CRA)이 인정하는 지정 거래소(Designated Stock Exchange: TSX, TSXV, NYSE, NASDAQ 등) 상장 적격 자산(`tfsa_eligible=true`) 및 Wealthsimple 지원 종목(`wealthsimple_tradable=true`)만 주문을 허용합니다.
- 적격하지 않은 OTC/비상장/미지원 종목은 `BLOCK` 처리됩니다.

### 2.2 기여 한도(Contribution Room) 초과 방지 (`BLOCK` / `WARN`)
- CRA는 TFSA 기여 한도를 초과 입금할 경우 **초과 금액에 대해 매월 1%의 페널티 세금**을 부과합니다.
- `tfsa_available_room_cad`가 0 이하인 상태에서 추가 신규 입금을 전제로 하거나, 잔여 한도 경고를 설정한 경우 사전에 알림/차단합니다.
- 기존 TFSA 계좌 내 현금(`cash_cad` / `cash_usd`)을 이용한 종목 교체 매매는 기여 한도를 소진하지 않으므로 현금 잔고 범위 내에서 허용됩니다.

### 2.3 1회 주문 한도 및 현금 잔고 초과 방지 (`BLOCK`)
- `MAX_SINGLE_ORDER_CAD`(기본 `2,500 CAD`)를 초과하는 단일 매수 제안은 `BLOCK` 처리됩니다.
- 매수 금액(예상 환전 수수료 포함)이 계좌의 가용 현금을 초과할 경우 `BLOCK` 처리됩니다.
- 매도 주문 시 보유 수량(`Position.quantity`)을 초과하는 매도는 `BLOCK` 처리됩니다.

### 2.4 Wealthsimple 환전 수수료(1.5% FX Fee) 안내 (`WARN`)
- Wealthsimple에서 USD 계좌 구독/활성화(`WS_HAS_USD_ACCOUNT=true`)가 되어 있지 않은 상태에서 미국 상장(`USD`) 주식·ETF를 매수/매도할 경우, 거래당 약 **1.5% 환전 수수료**가 발생합니다.
- 동일 지수를 추종하는 CAD 상장 ETF(예: `VOO` 대신 `VFV.TO`, `QQQM` 대신 `XQQ.TO`/`ZQQ.TO`) 대안 고려를 안내합니다.

### 2.5 미국 배당 원천징수세 15% 주의 (`WARN`)
- 캐나다-미국 조세조약상 **RRSP**는 미국 상장 주식/ETF 배당에 대한 15% 원천징수세(Withholding Tax)가 면제되지만, **TFSA는 면제 대상이 아닙니다.**
- 따라서 TFSA에서 미국 배당주나 미국 상장 배당 ETF를 매수하면 배당금의 15%가 원천징수되어 환급받을 수 없음을 경고로 표시합니다.

### 2.6 단일 종목 과집중 방지 (`WARN`)
- 매수 후 해당 종목의 평가 비중이 `MAX_SINGLE_POSITION_PCT`(기본 `25%`)를 초과할 경우 집중 리스크 경고를 표시합니다.

### 2.7 CRA 데이트레이딩(Day Trading) / 사업소득 오인 방지 (`BLOCK` / `WARN` / `VETO`)
- CRA(캐나다 국세청)는 TFSA를 단타·고빈도 매매(Day Trading) 수단으로 활용할 경우, 투자 수익을 면세가 아닌 **사업 소득(Business Income)**으로 재분류하여 전액 과세할 수 있습니다.
- `MapleFolio`는 수동 주문과 자율 펀드매니저 팀 모두에 아래 CRA 안전 가드레일을 기본 적용합니다:
  1. **당일 왕복 매매(Same-Day Round-Trip) 금지 (`CRA_SAME_DAY_ROUNDTRIP`)**: 동일 종목에 대해 같은 날 매수 후 매도(또는 매도 후 매수)가 발생하지 않도록 `BLOCK`/`VETO` 처리합니다.
  2. **최소 보유 기간(Min Holding Period, 기본 `14일`) 준수 (`CRA_MIN_HOLDING_PERIOD`)**: 보유 기간이 `min_holding_days` 미만인 포지션의 일상적 익절/리밸런싱 매도를 자제·차단합니다 (손실 한도를 넘긴 긴급 손절만 예외 허용).
  3. **일일·30일 거래 빈도 상한 (`CRA_FREQUENT_TRADING` / `CRA_30D_FREQUENCY`)**: 최근 30일 누적 거래 횟수가 `max_30d_trades`(기본 `12회`)의 75% 도달 시 `WARN`, 상한 도달 시 `BLOCK`/`VETO` 처리하며, 팀 일일 상한은 기본 `3회/일`로 보수적 제한합니다.
  4. **AI 프롬프트 내재화**: 부하 펀드매니저, 대장 CIO, 리서치·준법감시 에이전트 프롬프트에 "TFSA 장기·스윙 투자 원칙 준수"를 기본 맥락으로 전달합니다.

---

## 3. 불변 승인 잠금장치 (Approval Latch & Fingerprint)

1. 주문 제안 생성 시 `(symbol, side, order_type, quantity, estimated_price, currency, guardrail_status)`를 정규화하여 SHA-256 지문(`fingerprint`)을 생성합니다.
2. 사용자가 `최종 승인(APPROVE)`을 누르면 당시의 지문이 `ApprovalEvent`와 `OrderProposal.approved_fingerprint`에 함께 기록됩니다.
3. 주문 실행(`execute`) 시 다음 4가지를 모두 검증합니다:
   - 상태가 `APPROVED`인가?
   - `approved_fingerprint == proposal.fingerprint`인가? (승인 후 변조 여부 차단)
   - 제안 만료 시각(`expires_at`) 이전인가?
   - 이미 실행된 주문이 아닌가? (중복 체결 차단)
