# Aventra Shield — Financial Representation & Chronological Splitting Report

**Dataset:** `AAPL.csv`  
**Generated:** `2026-09-06`  

---

## 1. Chosen Structured Representation

### Why this representation was chosen:
1. **Scale-Invariance Across 40 Years:** Raw AAPL prices grew from $0.20 in 1980 to $327.20 in 2020 (>1600x scale shift). By representing price moves as normalized stationary returns relative to an **Anchor State**, the LLM learns scale-invariant financial dynamics rather than memorizing decade-specific absolute numbers.
2. **Explicit Handling of Historical Splits:** By anchoring to prior close and modeling overnight return ($o\_ret$) and intraday relative excursions ($h\_ret, l\_ret, c\_ret$), large structural price shifts become natural bounded continuous returns.
3. **Deterministic Mathematical Reconstruction:** Reconstructing absolute OHLCV bars from $(o\_ret, h\_ret, l\_ret, c\_ret, v\_ratio)$ is exact and guarantees domain invariants:
   - $Low \le \min(Open, Close)$
   - $High \ge \max(Open, Close)$
   - $Low \le High$
   - $Volume \ge 0$
4. **Instruction-Tuning Ready:** Formatted in standard conversational messages (`system`, `user`, `assistant`) for seamless fine-tuning of Qwen LLMs using Hugging Face / PEFT / TRL.

---

## 2. Sliding Window Parameters

- **Context Window:** `20` trading days (~1 trading month of market history)
- **Target Window:** `5` trading days (~1 trading week synthetic continuation block)
- **Total Window Span:** `25` trading days
- **Stride:** `1` for Training (maximizing sample density) | `5` for Validation & Test (non-overlapping blocks)

---

## 3. Chronological Train / Validation / Test Splits (Strict Zero-Leakage)

| Split | Percentage | Row Count | Start Date | End Date | Number of Sequences |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Train** | `70.0%` | `6,936` | `1980-12-12` | `2008-06-10` | **`6,912`** |
| **Validation** | `15.0%` | `1,486` | `2008-06-11` | `2014-05-06` | **`293`** |
| **Test (Held-Out)**| `15.0%` | `1,487` | `2014-05-07` | `2020-04-01` | **`293`** |
| **Total** | `100.0%` | `9,909` | `1980-12-12` | `2020-04-01` | **`7,498`** |

### Zero Future-Data Leakage Verification:
- `Train Max Date (2008-06-10) < Validation Min Date (2008-06-11)`: **`✓ PASS`**
- `Validation Max Date (2014-05-06) < Test Min Date (2014-05-07)`: **`✓ PASS`**
- All sequence windows are strictly partitioned inside split boundaries; no sequence crosses split dates.

---

## 4. Reconstruction Fidelity & Quality Check

- **Mean Relative Reconstruction Error:** `0.000049` (0.0049%)
- **Max Relative Reconstruction Error:** `0.000112` (0.0112%)
- **Mathematical Invariant Compliance:** `100.0%`

---

## 5. Sample Formatted Instruction Example

**System Prompt:**
```
You are Aventra Shield's high-fidelity financial synthetic data engine. Given historical scale-invariant market dynamics and an anchor state, generate the realistic next-step sequence of valid financial records in JSON format.
```

**User Context (Input):**
```json
{"task":"generate_synthetic_continuation","ticker":"AAPL","anchor":{"date":"1981-01-12","last_close":0.5647,"vol_baseline":12079200.0},"context_window_length":20,"target_window_length":5,"recent_context":[{"t":-20,"o_ret":0.0,"h_ret":0.00435,"l_ret":0.0,"c_ret":0.0,"v_ratio":1.0},{"t":-19,"o_ret":-0.04783,"h_ret":0.0,"l_ret":-0.00457,"c_ret":-0.00457,"v_ratio":0.5454},{"t":-18,"o_ret":-0.06881,"h_ret":0.0,"l_ret":-0.00493,"c_ret":-0.00493,"v_ratio":0.6011},{"t":-17,"o_ret":0.02475,"h_ret":0.00483,"l_ret":0.0,"c_ret":0.0,"v_ratio":0.6139},{"t":-16,"o_ret":0.02899,"h_ret":0.00469,"l_ret":0.0,"c_ret":0.0,"v_ratio":0.6947},{"t":-15,"o_ret":0.06103,"h_ret":0.00442,"l_ret":0.0,"c_ret":0.0,"v_ratio":0.5061},{"t":-14,"o_ret":0.04867,"h_ret":0.00422,"l_ret":0.0,"c_ret":0.0,"v_ratio":0.4322},{"t":-13,"o_ret":0.04219,"h_ret":0.00405,"l_ret":0.0,"c_ret":0.0,"v_ratio":0.5873},{"t":-12,"o_ret":0.05263,"h_ret":0.00385,"l_ret":0.0,"c_ret":0.0,"v_ratio":0.6536},{"t":-11,"o_ret":0.09231,"h_ret":0.00352,"l_ret":0.0,"c_ret":0.0,"v_ratio":0.8615},{"t":-10,"o_ret":0.01408,"h_ret":0.00347,"l_ret":0.0,"c_ret":0.0,"v_ratio":1.2684},{"t":-9,"o_ret":-0.02083,"h_ret":0.0,"l_ret":-0.00355,"c_ret":-0.00355,"v_ratio":0.9679},{"t":-8,"o_ret":-0.02491,"h_ret":0.0,"l_ret":-0.00365,"c_ret":-0.00365,"v_ratio":0.519},{"t":-7,"o_ret":0.01099,"h_ret":0.00725,"l_ret":0.0,"c_ret":0.0,"v_ratio":0.3481},{"t":-6,"o_ret":-0.01812,"h_ret":0.0,"l_ret":-0.00369,"c_ret":-0.00369,"v_ratio":0.6429},{"t":-5,"o_ret":-0.04074,"h_ret":0.0,"l_ret":-0.00386,"c_ret":-0.00386,"v_ratio":0.8667},{"t":-4,"o_ret":-0.03876,"h_ret":0.0,"l_ret":-0.00403,"c_ret":-0.00403,"v_ratio":1.002},{"t":-3,"o_ret":-0.01619,"h_ret":0.0,"l_ret":-0.00412,"c_ret":-0.00412,"v_ratio":0.7644},{"t":-2,"o_ret":0.05372,"h_ret":0.00392,"l_ret":0.0,"c_ret":0.0,"v_ratio":0.4422},{"t":-1,"o_ret":0.0,"h_ret":0.0,"l_ret":-0.00784,"c_ret":-0.00784,"v_ratio":0.4905}]}
```

**Assistant Ground Truth (Target Continuation):**
```json
{"ticker":"AAPL","target_continuation":[{"day":1,"o_ret":-0.03162,"h_ret":0.0,"l_ret":-0.00408,"c_ret":-0.00408,"v_ratio":0.4855},{"day":2,"o_ret":0.0041,"h_ret":0.00408,"l_ret":0.0,"c_ret":0.0,"v_ratio":0.3103},{"day":3,"o_ret":0.02041,"h_ret":0.008,"l_ret":0.0,"c_ret":0.0,"v_ratio":0.331},{"day":4,"o_ret":-0.004,"h_ret":0.0,"l_ret":-0.00402,"c_ret":-0.00402,"v_ratio":0.3471},{"day":5,"o_ret":0.06048,"h_ret":0.0038,"l_ret":0.0,"c_ret":0.0,"v_ratio":1.0772}]}
```
