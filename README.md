<div align="center">

# ios-infer

**Native Apple Metal LLM & Multimodal Inference Engine and SwiftUI App for iPhone**

Run 35B-class sparse Mixture-of-Experts models fully offline on iPhone within a 6 GiB memory budget — with zero third-party runtime dependencies.

[![Platform](https://img.shields.io/badge/platform-iOS%2018%2B%20%7C%20macOS-000000?logo=apple&logoColor=white)](#prerequisites)
[![GPU](https://img.shields.io/badge/GPU-Apple%20Metal-555555?logo=apple&logoColor=white)](#key-features)
[![Language](https://img.shields.io/badge/C%2B%2B20%20%7C%20Obj--C%2B%2B%20%7C%20Swift-F05138?logo=swift&logoColor=white)](#repository-structure)
[![Context](https://img.shields.io/badge/context-up%20to%20128K-4F46E5)](#key-features)
[![License](https://img.shields.io/badge/license-MIT-10B981)](LICENSE)

[Key Features](#key-features) · [iPhone Benchmarks](#iphone-benchmarks) · [Weight Conversion](#weight-conversion-from-official-qwen-bf16) · [Quick Start](#quick-start) · [iOS App](#ios-app) · [CLI & API Server](#cli--local-openai-api-server) · [Repository Structure](#repository-structure)

</div>

---

## Highlights

- **Two complementary iPhone packs inside the 6.00 GiB Jetsam ceiling** on a physical **iPhone 18 Pro** (`iPhone19,2`, iOS 27.0):
  - **High-Throughput `v2` Pack (`24.90 GB`, `Q4 + Q2_5`)**: **36.44 tok/s median (37.27 tok/s peak)** decode (`B=3`) and **47.82 tok/s median (48.66 tok/s peak)** prefill at **5.46 GB** peak memory (**>1.05 GB** OS headroom), reaching **90.0%** HumanEval pass@1 (`18/20`) and **66.1%** MMLU-Pro.
  - **High-Precision `v3` Dynamic Pack (`33.28 GB`, `Q8/Q6 core + Q4-GPTAQ experts`)**: near-BF16 accuracy — **12.19 WikiText-2 PPL** (vs. **12.12** official 113.65 GB BF16), **100.0%** HumanEval (`20/20`), **94.0%** GSM8K (`94/100`), **91.7%** GPQA Diamond (`11/12`), and **86.7% AIME 2024 (`26/30`) / 90.0% AIME 2025 (`27/30`)** on full 0-shot EvalScope — with **50.94 tok/s median (60.21 tok/s on 445-token chat prefill)** prefill and **10.22 tok/s Roofline / 9.90 tok/s 4-turn Realistic Chat** decode (**113.0%** of analytical roofline plan, **5.00 GB/s** effective NVMe throughput) at **5.40 GB** peak memory (**>1.04 GB** OS headroom).
- **Direct conversion from official Qwen BF16 weights** — no pre-packed weights are redistributed; convert directly from the official `Qwen/Qwen4-35B-A3B` BF16 checkpoint (locally or via resumable streaming) using [`tools/pack_q4moe.py`](tools/pack_q4moe.py).
- **Zero external runtime dependencies** — built purely on Apple system frameworks (`Metal`, `Foundation`, `SwiftUI`, `UIKit`, `ImageIO`, `CoreGraphics`), plus a built-in zero-dependency **OpenAI-compatible local API server** (`make server`).
- **Flagship offline iOS app** featuring streaming Markdown chat, multimodal image input, configurable reasoning effort, live hardware telemetry with dual **Realistic Chat** & **Synthetic Roofline** benchmarks, and full conversation management.

---

## Key Features

| Area | Capabilities |
| :--- | :--- |
| **Native Metal Engine** | Pure C++20 / Objective-C++ runtime with `T=128/256` Layer-Major prefill, Chunkwise WY GatedDeltaNet, GQA-shared Flash-QSA, split-CB event pipelining, and runtime Metal 4 support on compatible Apple GPUs. |
| **Adaptive Speculative Decoding** | Built-in multi-token prediction (`MTP`, `B=2/B=3`) with GPU two-pass `topkLogits` sampled fast path, 24,576-row multilingual shortlist, hybrid suffix drafting, and exact verification. |
| **Memory-Aware Streaming** | Runs strictly inside iOS Jetsam limits with anti-Belady CLOCK + pinned hot-expert caching, cross-layer prefetching, live `os_proc_available_memory()` guards, thermal throttling decoupling, and on-demand KV growth. |
| **Long Context & Prefix Cache** | Dynamic context window scaling (**8K / 32K / 64K / 128K**) with persistent multi-turn prefix reuse (`PrefixCache`) cutting follow-up TTFT by **31%–57%**. |
| **Multimodal Vision** | Attach photos from Camera or Photo Library directly in chat; on-demand 27-layer ViT visual encoding releases memory immediately after processing. |
| **Configurable Reasoning** | Built-in thinking effort controls (`Off`, `Low`, `High`, `XHigh`) with automatic official Qwen4 sampling presets, live collapsible thought traces, and thinking-loop safeguards. |
| **SwiftUI iOS App** | Three-tab interface (**Chat**, **Telemetry**, **Models**) with search, pinning, branching, edit & resend, regeneration, code-block copy, Markdown export, and built-in **Realistic Chat** & **Synthetic Roofline** benchmarks. |
| **OpenAI Local API Server** | Resident Metal worker (`build/q4ios-server`) + stdlib Python HTTP/SSE bridge (`tools/q4ios_openai_server.py`) serving `/v1/chat/completions` and `/v1/completions` on macOS. |
| **Official BF16 Converter** | Included [`tools/pack_q4moe.py`](tools/pack_q4moe.py) converts official `Qwen/Qwen4-35B-A3B` BF16 safetensors directly into `v2` (`24.90 GB`) or `v3` (`33.28 GB`) `.q4moe` packs with SHA-256 verification. |

---

## iPhone Benchmarks

All on-device timings below were measured on a physical **iPhone 18 Pro** (`iPhone19,2`, iOS 27.0, 256 GB) signed with the `com.apple.developer.kernel.increased-memory-limit` entitlement (**6.00 GiB** observed per-process Jetsam ceiling, 512 MiB guard).

### 1. On-Device Throughput — `standard-warm-v1` (Synthetic Roofline, 3 Consecutive Runs)

#### High-Throughput `v2` Pack (`24.90 GB`, `Q4 + Q2_5`) — *36.44 tok/s Median Decode*

| Metric | Run 1 | Run 2 | Run 3 | Median |
| :--- | :---: | :---: | :---: | :---: |
| **Prefill Speed** | 47.82 tok/s | 47.75 tok/s | **48.66 tok/s** | **47.82 tok/s** |
| **Decode Speed (`B=3`)** | 36.44 tok/s | **37.27 tok/s** | 36.38 tok/s | **36.44 tok/s** |
| **Mean Accepted Drafts** | 1.40 | 1.40 | 1.40 | **1.40** |
| **Pinned Hot Slots (Pre / Dec)** | 3,357 / 3,432 | 3,357 / 3,432 | 3,357 / 3,432 | **3,357 / 3,432** |
| **Decode Hot-Expert Hit Rate** | 76.64% | 76.26% | 75.96% | **76.26%** |
| **Prefetch Hit Rate** | 64.41% | 64.57% | 64.00% | **64.41%** |
| **Peak Memory Footprint** | 5,462 MB | 5,462 MB | 5,462 MB | **5,462 MB** |
| **Min / End OS Headroom** | 1,062 / 1,130 MB | 1,055 / 1,124 MB | 1,055 / 1,124 MB | **1,055 / 1,124 MB** |
| **Thermal State** | Nominal | Nominal | Nominal | **Nominal** |

#### High-Precision `v3` Dynamic Pack (`33.28 GB`, `Q8/Q6 + Q4-GPTAQ`) — *50.94 tok/s Median Prefill, 113.0% Roofline Plan*

| Metric | Run 1 | Run 2 | Run 3 | Median |
| :--- | :---: | :---: | :---: | :---: |
| **Prefill Speed** | **51.15 tok/s** | 50.94 tok/s | 50.75 tok/s | **50.94 tok/s** |
| **Decode Speed (`B=3`)** | 10.22 tok/s | 10.03 tok/s | **10.35 tok/s** | **10.22 tok/s** |
| **vs. Analytical Roofline Plan** | 112.3% | 113.0% | **115.1%** | **113.0%** |
| **Effective NVMe Throughput** | 4.89 GB/s | **5.02 GB/s** | 5.00 GB/s | **5.00 GB/s** |
| **Pinned Hot Slots (Pre / Dec)** | 1,437 / 1,481 | 1,437 / 1,481 | 1,437 / 1,481 | **1,437 / 1,481** |
| **Decode Hot-Expert Hit Rate** | 53.98% | 52.95% | 53.79% | **53.79%** |
| **Prefetch Hit Rate** | 70.97% | 70.45% | 69.59% | **70.45%** |
| **Peak Memory Footprint** | 5,399 MB | 5,399 MB | 5,399 MB | **5,399 MB** |
| **Min / End OS Headroom** | 1,059 / 1,136 MB | 1,059 / 1,137 MB | 1,059 / 1,136 MB | **1,059 / 1,136 MB** |
| **Thermal State** | Fair | Fair | Fair | **Fair** |

> **Why `v2` vs. `v3` decode differs inside 6.00 GiB:** Upgrading core layers to `Q8/Q6` (+0.79 GB RAM) and routed experts from `Q2_5` (`0.98 MB/expert`) to `Q4_25` (`1.67 MB/expert`) reduces DRAM-pinned slots from `3,432` to `1,481`, raising cold flash reads to `~293 MB/tok` (`~10.2 tok/s` at `5.00 GB/s` effective NVMe bandwidth). Choose **`v2`** for maximum decode speed (`36.4 tok/s`) or **`v3`** for near-BF16 reasoning & coding accuracy.

### 2. Multi-Turn Realistic Chat Benchmark — `chat-realistic-v1` (`v3` Pack, Physical iPhone 18 Pro)

Measured across 3 consecutive runs (`32K` context, prefix reuse enabled, `B=3`, official Qwen4 sampling presets, fixed seeds `202601–202604`). All 3 runs produced **bit-identical `output_sha256`** across all 4 turns:
- **Aggregate 3-run median:** **45.10 s** total wall time · **49.84 tok/s** prefill · **9.90 tok/s** decode · **1.16** mean accepted drafts (`2.16 tok/step`) · **77.72%** prefetch hit rate · **5,399 MB** peak footprint (**1,044 MB** min OS headroom).

| Turn | Effort | New / Reused Tokens | Median TTFT | Median Prefill | Median Decode | Mean Accepted |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Turn 1** · EN Tech & C++20 Architecture | `Off` | `144` / `0` | 3,267 ms | 44.30 tok/s | 9.48 tok/s | 1.21 |
| **Turn 2** · ZH Follow-up *(Prefix Reuse)* | `Off` | `64` / **`208`** | **2,237 ms** *(-31.5%)* | 28.79 tok/s | **10.64 tok/s** | **1.33** |
| **Turn 3** · Bilingual Math/Reasoning | `Low` | `445` / `0` | 7,408 ms | **60.21 tok/s** | 9.69 tok/s | 1.04 |
| **Turn 4** · Reasoning Follow-up *(Prefix Reuse)* | `Low` | `146` / **`445`** | **3,161 ms** *(-57.3%)* | 46.38 tok/s | 10.09 tok/s | 1.13 |

### 3. Quality & Footprint — Official `Qwen/Qwen4-35B-A3B` (BF16) vs. `ios-infer`

Compared under identical local zero-shot evaluation prompts and 4,096-token WikiText-2 test windows (`--iphone18pro-profile --ram-cap-mb 6000`):

| Model | Storage Size | Memory Budget | MMLU-Pro (MCQ) | GPQA Diamond (MCQ) | WikiText-2 PPL ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen4-35B-A3B (Official BF16)** | 113.65 GB | Server / GPU | 67.1% (47 / 70) | 46.7% (28 / 60) | 12.12 |
| **`ios-infer` `v3` (High-Precision)** | **33.28 GB** (-70.7%) | **≤ 6.00 GiB (iPhone)** | **66.1%** (37 / 56) | **43.3%** (26 / 60) | **12.19** |
| **`ios-infer` `v2` (High-Throughput)** | **24.90 GB** (-78.1%) | **≤ 6.00 GiB (iPhone)** | **66.1%** (37 / 56) | **40.0%** (24 / 60) | **16.12** |

### 4. End-to-End Generation & Competition Math Benchmarks

| Benchmark | Protocol / Effort | Context | `ios-infer` `v3` (`Q8/Q6 + Q4-GPTAQ`) | `ios-infer` `v2` (`Q4 + Q2_5`) |
| :--- | :---: | :---: | :---: | :---: |
| **AIME 2025** *(full 30 problems)* | EvalScope 0-shot, `High` | 32K | **90.0%** (27 / 30) | — |
| **AIME 2024** *(full 30 problems)* | EvalScope 0-shot, `High` | 32K | **86.7%** (26 / 30) | — |
| **AIME 24 + 25 Combined** *(60 problems)* | EvalScope 0-shot, `High` | 32K | **88.3%** (53 / 60) | — |
| **HumanEval** *(pass@1, gate subset)* | Local gate, `Off` | 8K | **100.0%** (20 / 20) | **90.0%** (18 / 20) |
| **GSM8K** *(n = 100)* | Pillar B, `Off` | 8K | **94.0%** (94 / 100) | 82.0% (82 / 100) |
| **GPQA Diamond** *(generation, gate subset)* | Local gate, `Low` | 16K | **91.7%** (11 / 12) | **50.0%** (6 / 12) |

---

## Weight Conversion (from Official Qwen BF16)

> **Note:** Model weights are **not** distributed in this repository. All on-device model files are converted directly from the official **`Qwen/Qwen4-35B-A3B` BF16** safetensors checkpoint using [`tools/pack_q4moe.py`](tools/pack_q4moe.py).

### Conversion Requirements

- Python 3.9+ with `numpy` (`pip install numpy`) and Apple Clang (`clang++` with C++20)
- `curl` 7.84+ (for streaming downloads from Hugging Face / ModelScope)
- Disk space: **~25 GB** free for the `v2` pack (**~33.5 GB** for `v3`, or ~39.26 GB for streaming)

### Option 1: Convert from a Local Official Qwen BF16 Checkpoint (Recommended)

Point the converter to a complete local download of the official `Qwen/Qwen4-35B-A3B` BF16 checkpoint (`config.json`, `model.safetensors.index.json`, all 33 safetensors shards, and `tokenizer.json`). Source access is strictly read-only and supports resuming if interrupted:

```bash
# High-Throughput v2 iPhone pack (~24.90 GB — 36.4 tok/s decode on iPhone 18 Pro)
python3 tools/pack_q4moe.py \
  --from-local /path/to/Qwen4-35B-A3B-BF16 \
  --core-codec q4_down_bf16_up --ple-codec ple_q4 --quant-mode ls \
  --out weights/qwen4-35b-a3b-ios

# High-Precision v3 Dynamic pack (~33.28 GB — Q8/Q6 core + Q4_25 experts + PLE_Q4)
python3 tools/pack_q4moe.py \
  --from-local /path/to/Qwen4-35B-A3B-BF16 \
  --core-codec q8_sens_q6_bulk \
  --out weights/qwen4-35b-a3b-ios-v3
```

### Option 2: Stream & Convert Directly from Official Hugging Face / ModelScope

Streams the official 33 BF16 shards with resumable HTTP Range requests and SHA-256 verification against [`tools/qwen4_shards.sha256`](tools/qwen4_shards.sha256) without needing to store the full 113.65 GB checkpoint on disk:

```bash
# Bootstrap pinned metadata headers (first run only)
python3 tools/fetch_refs.py

# Stream and convert official Qwen/Qwen4-35B-A3B BF16 weights (compact v2 pack)
python3 tools/pack_q4moe.py \
  --from-hf Qwen/Qwen4-35B-A3B \
  --streaming-shards --jobs 8 \
  --core-codec q4_down_bf16_up --ple-codec ple_q4 --quant-mode ls \
  --out weights/qwen4-35b-a3b-ios
```

### Optional: Convert the Visual Encoder Sidecar (for Multimodal Image Input)

```bash
python3 tools/pack_q4moe.py \
  --from-local /path/to/Qwen4-35B-A3B-BF16 \
  --visual-only \
  --match-core weights/qwen4-35b-a3b-ios/resident_core.q4moe \
  --out weights/qwen4-35b-a3b-ios
```

### Generated Output Files

| File under `weights/qwen4-35b-a3b-ios/` | `v2` High-Throughput | `v3` High-Precision | Description |
| :--- | ---: | ---: | :--- |
| `resident_core.q4moe` | ~1.78 GB | ~2.94 GB | Core layers & attention weights (`Q4/BF16` vs. `Q8/Q6/BF16`) |
| `routed_experts.q4moe` | ~10.32 GB | ~17.54 GB | Routed MoE expert weights (`Q2_5` vs. `Q4_25`) |
| `ple_layer2.q4moe` | ~12.80 GB | ~12.80 GB | Positional lookup embedding table (`PLE_Q4`) |
| `tokenizer.json` | ~13 MB | ~13 MB | Official tokenizer |
| `visual_encoder.q4moe` *(optional)* | ~0.25 GB | ~0.25 GB | Vision encoder for image attachments |
| **Total (text-only)** | **~24.90 GB** | **~33.28 GB** | |

---

## Quick Start

### Prerequisites

- **Apple Silicon Mac** with Xcode 16+ (including the iOS SDK and Metal toolchain)
- **iPhone** running **iOS 18.0 or later** with Developer Mode enabled and **>26 GB** free storage (for `v2`, or **>35 GB** for `v3`)
- Apple Developer account (both Personal Team and paid Apple Developer Program teams are supported)

### 1. Clone & Build

```bash
git clone https://github.com/zhachar14h-cell/ios-infer.git
cd ios-infer

# Build the native macOS CLI (build/q4ios-cli) and local OpenAI worker (build/q4ios-server)
make cli server

# Verify Metal shader compilation and iOS / Swift builds
make metal-check ios-check
```

### 2. One-Command Convert, Build, Install & Deploy to iPhone

Connect an unlocked iPhone over USB, trust the Mac, and run:

```bash
export TEAM_ID=YOUR_APPLE_TEAM_ID
export BUNDLE_ID=com.yourname.ios-infer

# From a local official Qwen BF16 checkpoint:
ios/deploy_to_iphone.sh \
  --from-local /path/to/Qwen4-35B-A3B-BF16 \
  --calibrate --build --install --push-weights

# Or push an already-converted v2 or v3 pack directory:
WEIGHTS_DIR=weights/qwen4-35b-a3b-ios \
ios/deploy_to_iphone.sh --calibrate --build --install --push-weights
```

> On first install with a Personal Team certificate, open **Settings → General → VPN & Device Management** on your iPhone and trust your developer profile.

You can also open `ios/Qwen4iOS.xcodeproj` directly in Xcode, choose your **Development Team** and unique **Bundle Identifier**, press **Run (`⌘R`)**, and push already-converted weights via `ios/deploy_to_iphone.sh --push-weights`. Then open the app on iPhone, go to **Models → Refresh**, verify the generation UUIDs match, and tap **Load model**.

---

## iOS App

The SwiftUI app is organized into three tabs:

- **Chat**
  - Streaming Markdown rendering with fenced code blocks and one-tap **Copy code**
  - Multimodal attachments via **Camera** or **Photo Library**
  - Reasoning effort selector (`Off`, `Low`, `High`, `XHigh`) with expandable **Thinking** blocks
  - Full conversation history with search, **Pin**, **Rename**, **Duplicate**, **Branch from here**, **Edit & Resend**, **Regenerate**, and `.md` export
  - Per-chat system prompts, automatic official Qwen4 sampling presets, and context window selector (`8K` / `32K` / `64K` / `128K`)
- **Telemetry**
  - Live prefill/decode throughput, speculative acceptance rate, hot-expert & prefetch hit rates
  - Real-time physical memory footprint, OS available headroom, and thermal state
  - Built-in **Realistic Chat Benchmark** (`chat-realistic-v1`, 4-turn bilingual & thinking-switch suite) and **Synthetic Roofline Benchmark** (`standard-warm-v1`) with timestamped JSON export (`Documents/benchmarks/`)
- **Models**
  - Inspects model pack integrity, file sizes, generation UUID consistency, and vision readiness
  - One-tap **Load** / **Unload** with safe lifecycle handling across backgrounding and memory warnings

---

## CLI & Local OpenAI API Server

### CLI Usage

```bash
# Text generation
./build/q4ios-cli \
  --model weights/qwen4-35b-a3b-ios \
  --prompt "Explain Apple Metal unified memory in three sentences." \
  --iphone18pro-profile \
  --effort low \
  --max-tokens 256

# Multimodal image prompt
./build/q4ios-cli \
  --model weights/qwen4-35b-a3b-ios \
  --image /path/to/photo.jpg \
  --prompt "Describe what you see in this image." \
  --effort off

# Calibrate hot-expert ranking from a prompt corpus (one prompt per line)
./build/q4ios-cli \
  --model weights/qwen4-35b-a3b-ios \
  --iphone18pro-profile \
  --calibrate-hot ios/calibration_prompts.txt \
  --hot-out build/hot.tsv
```

Run `./build/q4ios-cli --help` for all sampling, context, speculative decoding, and memory flags.

### Local OpenAI-Compatible API Server (macOS)

Serve a persistent resident Metal worker over `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and `/health` (streaming SSE supported, zero third-party Python packages required):

```bash
make server
python3 tools/q4ios_openai_server.py \
  --worker build/q4ios-server \
  --model weights/qwen4-35b-a3b-ios-v3 \
  --host 127.0.0.1 --port 8000 \
  --context 40960 --mtp 2 --default-effort high
```

---

## Repository Structure

```text
ios-infer/
├── Makefile                        # macOS CLI, OpenAI worker, Metal shader, and iOS SDK targets
├── include/q4ios/                  # Public C++20 engine headers
│   ├── format.h                    # Model container & codec definitions (Q2/Q3/Q4/Q6/Q8/PLE_Q4)
│   ├── io_streamer.h               # Streaming I/O, CLOCK pool, and memory pool interfaces
│   ├── kernels.h                   # GPU compute pipeline interfaces
│   ├── metal_context.h             # Metal device, buffer, and synchronization wrapper
│   ├── model.h                     # High-level generation & telemetry API
│   ├── mtp_speculative.h           # Speculative decoding & sampling interfaces
│   ├── prefix_cache.h              # Persistent multi-turn prefix cache interface
│   ├── tokenizer.h                 # Native tokenizer interface
│   └── vision.h                    # Multimodal vision encoder interface
├── src/                            # Inference engine implementation & Metal shaders
│   ├── cli_main.mm                 # Standalone macOS CLI entry point
│   ├── format.cpp                  # Model pack loader & validator
│   ├── io_streamer.cpp             # Positional I/O streamer, CLOCK cache, & parallel PLE streamer
│   ├── kernels.mm                  # Metal kernel dispatch (Layer-Major prefill, WY GDN, Flash-QSA)
│   ├── metal_context.mm            # Metal device, command queue, and shared-event management
│   ├── model.mm                    # End-to-end transformer runtime
│   ├── mtp_speculative.mm          # Speculative verification, shortlist & FP64 seen-merge sampler
│   ├── prefix_cache.cpp            # Persistent KV / SSM / M-RoPE prefix snapshot cache
│   ├── tokenizer.mm                # Native byte-level tokenizer & chat templates
│   ├── vision.mm                   # On-demand vision encoder runtime
│   ├── qwen4_schema.inc            # Bundled model tensor schema table
│   └── shaders/
│       ├── qwen4_kernels.metal     # Core LLM Metal compute kernels
│       ├── qwen4_kernels_mpp.metal # Metal 4 tensor-op kernels (runtime-compiled)
│       └── qwen4_vision.metal      # Vision encoder Metal compute kernels
├── ios/                            # Native SwiftUI iOS application
│   ├── Qwen4iOS.xcodeproj/         # Ready-to-open Xcode project & shared scheme
│   ├── Qwen4iOSApp/
│   │   ├── Qwen4iOSApp.swift       # SwiftUI Chat, Telemetry (dual benchmarks), and Models UI
│   │   ├── ConversationStore.swift # Atomic on-device chat & attachment persistence
│   │   ├── EngineBridge.h/.mm      # Objective-C++ bridge with lifecycle & Jetsam guards
│   │   ├── Info.plist              # App metadata & file-sharing configuration
│   │   └── Qwen4iOS.entitlements   # Increased Memory Limit entitlement
│   ├── generate_xcodeproj.py       # Stdlib-only Xcode project generator
│   ├── deploy_to_iphone.sh         # USB convert, calibrate, build, sign, install & push helper
│   └── calibration_prompts.txt     # Sample multilingual calibration prompts
└── tools/                          # Weight conversion toolchain & local OpenAI server
    ├── pack_q4moe.py               # Main BF16 converter (v2/v3, local & streaming)
    ├── audit_layout.py             # Tensor layout & alignment planner
    ├── qwen4_schema.py             # Model tensor schema specification
    ├── fetch_refs.py               # Official HF safetensors header bootstrapper
    ├── fit_q2.cpp                  # Native C++ Q2 quantizer helper
    ├── fit_affine.py               # Python wrapper for Q4/Q6/Q8/PLE_Q4 native fitter
    ├── fit_affine.cpp              # Native C++ Accelerate affine quantizer
    ├── qwen4_shards.sha256         # Official BF16 shard SHA-256 verification list
    ├── q4ios_openai_server.py      # Zero-dependency OpenAI-compatible HTTP/SSE server
    └── q4ios_server_worker.mm      # Persistent Metal inference worker for OpenAI server
```

---

## License

This project is licensed under the [MIT License](LICENSE).
