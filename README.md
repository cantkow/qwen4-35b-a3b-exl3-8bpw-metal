# Qwen4-35B-A3B EXL3 8bpw (`mul1`) + DFlash2 / MTP + Vision on Apple Silicon (Metal 4 NAX)

Native Apple Silicon Metal 4 NAX serving recipe for official **[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** quantized to **EXL3 8.00 bpw (`mul1` codebook, 65,536-token Hessian calibrated)** ([BobClawblaw/Qwen4-35B-A3B-EXL3-8bpw](https://huggingface.co/BobClawblaw/Qwen4-35B-A3B-EXL3-8bpw) @ `7ca0179530fc`) running in **TensorFold** (`BobClawblaw/TensorFold` branch `feat/qwen4-metal4-unified` @ `52df8ca5e2`) on macOS arm64 (96 GB+ unified memory recommended).

- **Verified `recipe-harness` gate on Apple M5 Ultra:** **10/10** logic (thinking on, **106.9 tok/s**, peak **167.5**), **9/10** logic (thinking off, **94.1 tok/s**, peak **156.2**, matching full BF16's 9/10), **6/6** vision (**64.5 tok/s**), **18/18** structured (`12/12` drafted == plain, bad regex -> HTTP 400), **5/5** tools, and **4/4 exact** speculative parity (**177.8** vs **108.2 tok/s**, **1.64x**, peak **235.2 tok/s**).
- **Up to 7.64x faster Metal 4 NAX prefill with zero decode regression:** 2048-row zero-VRAM-state prefill chunking + Metal 4 NAX BF16 GEMM + fused HC `down+inject` + 64-row grouped EXL3 MoE NAX (`p64`, `BK=32` + 4-SG rotations) + GDN-v3 chunkwise WY parallel Gated DeltaNet (`C=64`) + dense and GQA-8 sparse NAX FlashAttention QSA (`52df8ca5e2`) lift uncontended M5 Ultra 8bpw prefill from **780.0 -> 5,303.7 tok/s** at 8,192 tokens (**6.80x**, `1.54 s`), **5,610.7 tok/s** at 16,384 tokens (`2.92 s`), and **5,955.3 tok/s steady-state** (**7.64x**) with **32/32 bit-identical greedy tokens** vs 16-row prefill and only **+0.20 GiB** scratch VRAM (`34.67 GiB` total).
- **Half the KL divergence of 4bpw at nearly identical decode speed:** On a 4-domain 2,048-token held-out eval against full BF16, `8.00 bpw` halves mean KL (**`0.0243`** vs `0.0482`), halves p95 tail KL (**`0.0904`** vs `0.1936`), holds overall PPL within **`-0.0008`** of BF16 (`5.5049` vs `5.5057`), and reaches **`98.43%`** code top-1 greedy agreement (**`100.00%`** top-5) while running at `108.2 tok/s` plain via direct-L1 byte-aligned Metal 4 NAX kernels.
- **Verbatim lossless BF16 backbone + vision + MTP:** All 30,720 routed expert matrices are EXL3 8.00 bpw (`30.16 GiB`); attention, Gated DeltaNet, shared experts, hyper-connections, embeddings, `lm_head`, 27-layer vision tower, and embedded MTP head stay verbatim BF16/F32 (`7.69 GiB`), paired with 128-shard FP8 E4M3 PLE (`19.07 GiB`).
- **Full `262,144` BF16 KV context + `--vision` + OTF Q8 DFlash2 + `--instruct-sampling card`** out of the box (`--parallel 2` default), with one-line switches for `DRAFTER=blackfrost` (cyber DFlash2), `DRAFTER=mtp` (built-in lossless BF16 MTP, zero extra download), or `DRAFTER=none`.
- **Automatic native libraries:** `python3 -m mac build` builds `tensorfold-native` (`ReleaseFast`) plus pinned `libtfgrammar.dylib` (`xgrammar v0.2.8` for JSON Schema / regex / tool calling), `libturbojpeg.0.dylib` (`libjpeg-turbo 3.1.4.1`), and `libwebpdecoder.3.dylib` (`libwebp v1.6.0`) directly into `../lib`.

**Live `recipe-harness` receipts:** [Run `20261207-151124-logic`](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-a3b-exl3-8bpw-m5/20261207-151124-logic/) | [10-Question Logic Gate](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-8bpw-m5/) | [Ledger Markdown](https://github.com/BobClawblaw/recipe-harness/blob/main/stats/qwen4-35b-a3b-exl3-8bpw-m5.md) | [Ledger JSON](https://github.com/BobClawblaw/recipe-harness/blob/main/stats/qwen4-35b-a3b-exl3-8bpw-m5.json)

---

## Quality vs Original BF16 Weights

### 1. 4-Domain Held-Out Eval (`2,048` Tokens, Exact Full-Vocab Logits)

Evaluated directly against full BF16 `Qwen/Qwen4-35B-A3B` across 4 domains (`512` tokens each: Wikipedia prose, Python/Zig code, technical systems writing, and multilingual text):

| Checkpoint | Overall PPL | Delta PPL | Mean KL (`P_bf16 \|\| P_q`) | Median KL | p95 KL | Top-1 Match | Top-5 Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original BF16 (`105.87 GiB`)** | `5.5057` | `0.0000` | `0.000000` | `0.000000` | `0.000000` | `100.00%` | `100.00%` |
| **EXL3 8.00 bpw + FP8 PLE (`56.95 GiB`, this recipe)** | **`5.5049`** | **`-0.0008`** | **`0.024309`** | **`0.005036`** | **`0.090383`** | **`94.28%`** | **`99.80%`** |
| EXL3 4.00 bpw + FP8 PLE (`41.91 GiB`) | `5.4242` | `-0.0815` | `0.048248` | `0.010496` | `0.193619` | `91.98%` | `99.56%` |

#### Per-Domain Breakdown (`8.00 bpw` vs BF16, `511` Scored Tokens Each)

| Domain | BF16 PPL | 8bpw PPL | Mean KL | Median KL | p95 KL | Top-1 Match | Top-5 Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Code** | `2.4520` | `2.4255` | **`0.005604`** | **`0.000476`** | `0.025998` | **`98.43%`** | **`100.00%`** |
| **Technical** | `9.2478` | `9.3376` | `0.018367` | `0.012477` | `0.053323` | `92.37%` | `100.00%` |
| **Wikipedia** | `6.2090` | `6.2104` | `0.027915` | `0.006123` | `0.106063` | `93.74%` | `99.41%` |
| **Multilingual** | `6.5263` | `6.5291` | `0.045352` | `0.006990` | `0.212985` | `92.56%` | `99.80%` |

### 2. Layer-by-Layer Calibration Fidelity (`65,536`-Token Live BF16 Hessians)

All 40 transformer layers (`30,720` routed expert matrices) quantized with TensorFold's native Metal EXL3 quantizer (`8.00 bpw`, `mul1` codebook, Hadamard rotation + LDLQ + trellis Viterbi) using 128 x 512 live BF16 MoE activation Hessians:

- **`gate_up_proj` SQNR (40 layers):** mean **41.89 dB** (range `41.14-42.87 dB`)
- **`down_proj` SQNR (40 layers):** mean **37.11 dB** (range `36.38-37.38 dB`)

---

## Verified `recipe-harness` Gate (`20261207-151124-logic`, Metal 4 NAX + `--vision` + NAX Q6/Q8 RadixArk DFlash2)

Served on 1x Apple M5 Ultra (macOS arm64, unified memory), `engine_commit = cf51e8072c`, `drafter = radixark` (`RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b218715`), `context = 65536`, `--vision`:

### 10-Question Logic Gate (`9/10` Off + `10/10` On)

- **Thinking Off** (`max_tokens=4096`): **9/10 (90.0%)** | **94.1 tok/s** (peak **156.2**) | 5,421 tokens | 57.6 s total | 0 cut
- **Thinking On** (`max_tokens=50176`): **10/10 (100.0%) - PASS** | **106.9 tok/s** (peak **167.5**) | 6,018 tokens | 7,029 reasoning chars | 56.3 s total | 0 cut | 0 `<think>` leaks

| # | Question | Dimension | Want | Thinking Off | Thinking On | Trace |
|---:|---|---|---:|---|---|---|
| 1 | `river-capacity` | Premise faithfulness | `3` | **FAIL** (`1`, 80.8 tok/s, 4.59s) | **PASS** (`3`, 87.1 tok/s, 7.88s, 1,607c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-8bpw-m5/river-capacity/) |
| 2 | `syllogism` | Formal syllogistic logic | `C` | **PASS** (`C`, 88.3 tok/s, 5.37s) | **PASS** (`C`, 93.6 tok/s, 5.50s, 550c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-8bpw-m5/syllogism/) |
| 3 | `knights-knaves` | Self-referential deduction | `Bob` | **PASS** (`Bob`, 125.7 tok/s, 4.88s) | **PASS** (`Bob`, 110.9 tok/s, 6.46s, 1,218c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-8bpw-m5/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction | `Delta` | **PASS** (`Delta`, 78.4 tok/s, 5.34s) | **PASS** (`Delta`, 99.6 tok/s, 5.85s, 599c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-8bpw-m5/scheduling-csp/) |
| 5 | `bayes-base-rate` | Base-rate Bayes | `25` | **PASS** (`25`, 77.6 tok/s, 7.24s) | **PASS** (`25`, 96.1 tok/s, 3.64s, 115c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-8bpw-m5/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential mutation | `23` | **PASS** (`23`, 123.4 tok/s, 3.21s) | **PASS** (`23`, 134.4 tok/s, 3.80s, 478c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-8bpw-m5/state-tracking/) |
| 7 | `code-trace` | Control-flow simulation | `68` | **PASS** (`68`, 97.0 tok/s, 3.97s) | **PASS** (`68`, 131.2 tok/s, 5.47s, 469c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-8bpw-m5/code-trace/) |
| 8 | `adversarial-pigeonhole` | Worst-case combinatorics | `21` | **PASS** (`21`, 60.5 tok/s, 13.36s) | **PASS** (`21`, 82.8 tok/s, 10.62s, 1,474c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-8bpw-m5/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (CRT) | `58` | **PASS** (`58`, 156.2 tok/s, 6.92s) | **PASS** (`58`, 167.5 tok/s, 4.44s, 400c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-8bpw-m5/modular-crt/) |
| 10 | `dedup-invariant` | Ratio invariant | `100` | **PASS** (`100`, 114.7 tok/s, 2.72s) | **PASS** (`100`, 118.7 tok/s, 2.64s, 119c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-8bpw-m5/dedup-invariant/) |

### Speculative Decoding (`RadixArk DFlash2 NAX Q6/Q8` vs Undrafted)

**177.8 tok/s** drafted vs **108.2 tok/s** undrafted (**1.64x** speedup) | **4/4 EXACT** greedy parity | **3.13 tok/round**, 42% accepted (`17.61 ms/round`):

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
| --- | ---: | ---: | ---: | ---: | --- |
| `prose` | 130.7 | 108.3 | **1.21x** | 0.48 s | **EXACT** (`fa6182f121ed`) |
| `code` | 192.7 | 108.4 | **1.78x** | 0.45 s | **EXACT** (`f224a2d961de`) |
| `structured` | 235.2 | 108.2 | **2.17x** | 0.48 s | **EXACT** (`aa9fc438879c`) |
| `list` | 152.5 | 108.1 | **1.41x** | 0.49 s | **EXACT** (`608bf0fe06a8`) |

### Built-in Vision (`6/6`, `64.5 tok/s`, `4.8 s` total) & Structured / Tools

- **Vision:** **6/6 (100.0%)**: `color-shape` (`red circle`, 36.9 tok/s), `ocr-code` (`CODE-4829`, 18.4 tok/s), `object-count` (`5`, 67.1 tok/s), `spatial-layout` (`triangle`, 84.1 tok/s), `multi-image-compare` (`164`, 78.6 tok/s), `chart-bar-max` (`B`, 66.0 tok/s).
- **Structured Output:** **18/18 obey**, **12/12** drafted == plain, bad regex -> HTTP 400.
- **Tool Calling:** **5/5** tool cases right.
### Verified Native 1M Context (`1,048,576` Tokens) + Vision on Apple M5 Ultra

`Qwen4-35B-A3B` natively supports `max_position_embeddings = 1,048,576` (`rope_theta = 10000000`, no YaRN required) with only 10 `indexed_attention` KV layers (`~24.3 GiB` per 1M stream). Verified live with `CONTEXT=1048576 --vision --drafter radixark`:

| Depth (Prompt Tokens) | Test | Recall / Accuracy | Prefill (tok/s) | Decode (tok/s) | Notes |
| --- | --- | --- | ---: | ---: | --- |
| `20,578` | 3-needle NIAH (5% / 50% / 95%) | **3/3 PASS** | `478` | **`164.7`** drafted | Exact (`sha=4ec35dbe2a0b`) |
| `81,901` | 3-needle NIAH (5% / 50% / 95%) | **3/3 PASS** | `504` | **`149.6`** drafted | Exact (`sha=4ec35dbe2a0b`) |
| `163,653` | 3-needle NIAH (5% / 50% / 95%) | **3/3 PASS** | `502` | **`147.9`** drafted | Exact (`sha=4ec35dbe2a0b`) |
| `519,628` | 3-needle NIAH (5% / 50% / 95%) | **3/3 PASS** | `498` | **`134.5`** drafted | Exact (`sha=4ec35dbe2a0b`) |
| **`999,189` (~1M)** | **5-needle NIAH (26K to 975K)** | **5/5 PASS** | `430` (uncached tail) | **`137.0`** drafted / **`82.2`** plain | **1.67x** DFlash2, bit-exact (`sha=058a2c90b359`), `0.51 s` cache restore on 999K |
| `131,163` + 2 PNGs | Multimodal Vision + Text NIAH | **4/4 PASS** | `516` | **`237.4`** drafted | 2 images at pos 0 + 50% & 95% needles (`sha=5f69321e389b`) |
| **`262,049` + 2 PNGs** | **Multimodal Vision + Text NIAH** | **4/4 PASS** | `510` | **`186.5`** drafted | 2 images at pos 0 + 50% & 95% needles (`sha=5f69321e389b`) |
| 1M ctx (`--parallel 2`) | Built-in 6-case Vision Suite | **6/6 PASS** | - | `50.5` e2e (`145-199` dec) | Cold boot `26.3 s`, vision tower `1.76 GiB` |

To serve at full 1M context on a 128 GB+ Mac (1 stream) or 192 GB+ Mac (2 streams):
```bash
CONTEXT=1048576 PARALLEL=1 PROMPT_CACHE_GIB=32 python3 -m mac up
```

### Comparison Across Qwen4-35B-A3B EXL3 Runs on Apple M5 Ultra (`recipe-harness`)

| Target (1x Apple M5 Ultra, Metal 4 NAX + `--vision` + DFlash2) | Logic Off | Logic On | Vision | Speculative (Drafted vs Plain) | Dashboard |
| --- | ---: | ---: | ---: | --- | --- |
| `Qwen4-35B-A3B EXL3 4bpw v2` | **10/10** (`125.2 t/s`) | **10/10** (`135.7 t/s`) | **6/6** (`76.0 t/s`) | 216.7 vs 116.2 (`1.86x`, 4/4 exact) | [Report](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-a3b-exl3-m5/20261208-083844-logic/) |
| **This recipe: `Qwen4-35B-A3B EXL3 8bpw`** | 9/10 (`94.1 t/s`) | **10/10** (`106.9 t/s`) | **6/6** (`64.5 t/s`) | **177.8** vs 108.2 (**1.64x**, 4/4 exact) | [Report](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-a3b-exl3-8bpw-m5/20261207-151124-logic/) |
| `Qwen4-35B-OBLITERATED EXL3 8bpw` | 9/10 (`108.4 t/s`) | **10/10** (`118.5 t/s`) | **6/6** (`80.5 t/s`) | 217.7 vs 107.3 (`2.03x`, 4/4 exact) | [Report](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-obliterated-exl3-8bpw-m5/20261207-151337-logic/) |
| Sibling CUDA recipe: [1x RTX 5090 32 GB](https://github.com/BobClawblaw/qwen4-35b-a3b-exl3-5090) | **10/10** (`367.7 t/s`) | **10/10** (`395.5 t/s`) | **6/6** (`244.4 t/s`) | 292.8 vs 153.2 (`1.91x`, 4/4 exact) | [Report](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-a3b-exl3-5090/20261207-072937-logic/) |
#### Note for Science: Why 8bpw Scores 9/10 on Logic-Off While 4bpw Scores 10/10

This is **not** a regression or kernel bug in 8bpw: **8bpw is faithful enough to reproduce full unquantized BF16's own 9/10 greedy miss on `river-capacity`, whereas 4bpw's extra quantization perturbation happened to flip an early greedy token onto the passing branch.**

- **Single-question delta with thinking disabled:** Every checkpoint in the table passes **10/10** with thinking on, **6/6** vision, **18/18** structured output, **5/5** tool calling, and **4/4 exact** speculative parity. The only miss across all 10 questions is `#1 river-capacity` (`enable_thinking=false`, greedy `temperature=0`), where the boat carries the farmer plus **2 items** (`want: 3`). Full BF16 `Qwen/Qwen4-35B-A3B` itself scores **9/10** on `logic-off` by missing `river-capacity`, and both [8bpw](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-8bpw-m5/river-capacity/) and [OBLITERATED 8bpw](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-8bpw-m5/river-capacity/) reproduce the exact same `Answer: 1` slip.
- **Exact divergence point in the greedy transcripts:** Without a `<think>` scratchpad, `8bpw` (M5) and `4bpw` (RTX 5090) generate the exact same first **126 characters** (`To find the minimum number of crossings, we can analyze the constraints and the boat's capacity.\n\n**1. Analyze the Constraints`). In section 2, `8bpw` commits prematurely to *"However, in this specific scenario, the boat can carry **two** items. This allows us to transport the items in a single trip."* Even after loading only Fox + Grain and noting *"Left on Start Bank: The Goose remains alone"*, it stays anchored to that earlier claim and concludes *"End State: The Farmer, Fox, Goose, and Grain are all on the far bank... Answer: 1"*. By contrast, [4bpw on RTX 5090](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-5090/river-capacity/) diverges right at that sentence (`This changes the strategy significantly:`) and still nearly trips at the end (*"2 one-way trips (one forward, one return, one forward). Answer: 3"*), while [4bpw on M5](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/river-capacity/) diverges on token 1 (`Looking at this problem...`) and enumerates Crossings 1, 2, and 3 cleanly to `Answer: 3`.
- **Why higher fidelity can score lower on a 10-item greedy check:** As shown in the 4-domain eval above, `8.00 bpw` halves mean KL (`0.0243` vs `0.0482`) and p95 tail KL (`0.0904` vs `0.1936`) relative to `4.00 bpw` and lifts top-1 greedy agreement with BF16 from `91.98%` to `94.28%` (`98.43%` on code). On a small `N=10` deterministic (`temperature=0`) suite, ~8% per-token top-1 drift at 4bpw can occasionally steer a knife-edge non-thinking rollout away from BF16's own mistake without meaning 4bpw is higher quality overall. Enabling thinking (`enable_thinking=true`) fixes `river-capacity` cleanly across all checkpoints (**10/10**).

---

## Quickstart

### Prerequisites
- Apple Silicon Mac (macOS arm64) with 96 GB+ unified memory recommended (128 GB+ for comfortable multi-stream 256K context + prompt cache; set `MIN_RAM_GIB=0 CONTEXT=65536` to override)
- Xcode Command Line Tools (`clang`, `git`), `cmake`, Zig `0.17.0` (matches `.zig-version` in TensorFold), and Python 3.11+ with `huggingface_hub` (`pip install -U huggingface_hub`)

### Run
```bash
git clone https://github.com/BobClawblaw/qwen4-35b-a3b-exl3-8bpw-metal.git
cd qwen4-35b-a3b-exl3-8bpw-metal

# Validate resolved settings and serve command (no downloads or GPU access)
python3 -m mac validate

# Download pinned HF checkpoint + DFlash2 drafter, build TensorFold Metal + xgrammar + vision codecs, and start
python3 -m mac up

# Check health and host memory
python3 -m mac status

# Send a test prompt
python3 -m mac chat "Explain how speculative decoding guarantees identical output distributions."

# Tail server logs or stop
python3 -m mac logs -n 50
python3 -m mac down
```

---

## Selecting a Speculative Drafter

The recipe defaults to **`DRAFTER=radixark`** (`RadixArk/Qwen4-35B-A3B-Dflash2`), and supports switching per invocation via environment variable or persistently in `local.toml`:

| `DRAFTER` value | Drafter used | Extra download | Notes |
| --- | --- | ---: | --- |
| `radixark` (default, alias `dflash2`) | `RadixArk/Qwen4-35B-A3B-Dflash2` | ~754 MiB | General-purpose block-8 DFlash2 drafter (OTF Q8 on Metal) |
| `blackfrost` (alias `cyber`) | `Blackfrost-AI/Cyber-Frost-35B-DFlash2` | ~754 MiB | Cyber / security specialized DFlash2 drafter |
| `mtp` | Built-in lossless BF16 MTP head | 0 B | Zero extra download; uses checkpoint's embedded `mtp.*` |
| `none` (or `PROFILE=reference`) | Undrafted (`--no-drafts`) | 0 B | Plain target decode reference |

Examples:
```bash
# Cyber-specialized DFlash2 drafter
DRAFTER=blackfrost python3 -m mac up

# Built-in lossless BF16 MTP head (zero extra download)
DRAFTER=mtp python3 -m mac up

# Text-only, 1 stream, lower prompt cache for 96 GB Macs
VISION=false PARALLEL=1 PROMPT_CACHE_GIB=2 python3 -m mac up
```

---

## Configuration & Background Service

Copy `local.example.toml` to `local.toml` (gitignored) to override defaults for your Mac, or pass any setting as an upper-case environment variable (`PORT`, `HOST`, `CONTEXT`, `PARALLEL`, `DRAFTER`, `VISION`, `THINKING`, `INSTRUCT_SAMPLING`, `PROMPT_CACHE_GIB`, `MODEL_DIR`, `DRAFTER_DIR`, `BINARY`, `LIB_DIR`, `MIN_RAM_GIB`).

To generate a macOS `launchd` LaunchAgent plist under `tf_cache` (without auto-loading it):
```bash
python3 -m mac launchd --host 127.0.0.1 --port 30000
```

## License

Recipe scripts, tests, and documentation are licensed under the MIT License (`LICENSE`). TensorFold is licensed under Apache License 2.0 (`LICENSES/Apache-2.0.txt`). See `NOTICE` for full upstream model and drafter attributions.
