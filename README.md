<div align="center">

# ios-infer

**Native Apple Metal LLM & Multimodal Inference Engine and SwiftUI App for iPhone**

Run 35B-class sparse Mixture-of-Experts models fully offline on iPhone within a 6 GiB memory budget — with zero third-party runtime dependencies.

[![Platform](https://img.shields.io/badge/platform-iOS%2018%2B%20%7C%20macOS-000000?logo=apple&logoColor=white)](#prerequisites)
[![GPU](https://img.shields.io/badge/GPU-Apple%20Metal-555555?logo=apple&logoColor=white)](#key-features)
[![Language](https://img.shields.io/badge/C%2B%2B20%20%7C%20Obj--C%2B%2B%20%7C%20Swift-F05138?logo=swift&logoColor=white)](#repository-structure)
[![Context](https://img.shields.io/badge/context-up%20to%20128K-4F46E5)](#key-features)
[![License](https://img.shields.io/badge/license-MITNC--1.0-10B981)](LICENSE)

[Key Features](#key-features) · [iPhone Benchmarks](#iphone-benchmarks) · [Weight Conversion](#weight-conversion-from-official-qwen-bf16) · [Quick Start](#quick-start) · [iOS App](#ios-app) · [CLI Usage](#cli-usage) · [Repository Structure](#repository-structure)

</div>

---

## Highlights

- **35.85 tok/s median (36.37 tok/s peak)** measured decode throughput and **46.34 tok/s median (46.82 tok/s peak)** prefill on a physical **iPhone 18 Pro** at just **5.10 GB** peak memory (**>1.34 GB** OS headroom remaining within the 6.00 GiB iOS ceiling).
- **4.56× smaller than official BF16 (113.65 GB → 24.90 GB)** while retaining strong accuracy under the iPhone 6,000 MB memory cap: **66.1%** MMLU-Pro (vs. 67.1% official BF16), **40.0%** GPQA Diamond (vs. 46.7% official BF16), and **85.0%** HumanEval pass@1.
- **Direct conversion from official Qwen BF16 weights** — no pre-packed weights are redistributed; convert directly from the official `Qwen/Qwen4-35B-A3B` BF16 checkpoint (locally or via resumable streaming) using the included [`tools/pack_q4moe.py`](tools/pack_q4moe.py) script.
- **Zero external runtime dependencies** — built purely on Apple system frameworks (`Metal`, `Foundation`, `SwiftUI`, `UIKit`, `ImageIO`, `CoreGraphics`).
- **Flagship offline iOS app** featuring streaming Markdown chat, multimodal image input, configurable reasoning effort, live hardware telemetry, and full conversation management.

---

## Key Features

| Area | Capabilities |
| :--- | :--- |
| **Native Metal Engine** | Pure C++20 / Objective-C++ runtime with custom Metal compute shaders for iOS and macOS, plus runtime Metal 4 support on compatible Apple GPUs. |
| **Adaptive Speculative Decoding** | Built-in multi-token speculative decoding with adaptive draft depth, hybrid suffix drafting, and lossless greedy verification. |
| **Memory-Aware Execution** | Runs strictly inside iOS Jetsam limits with automatic memory headroom monitoring, thermal throttling response, and on-demand KV/cache growth. |
| **Long Context & Reuse** | Dynamic context window scaling (**8K / 32K / 64K / 128K**) with multi-turn prefix reuse for low-latency follow-up turns and regeneration. |
| **Multimodal Vision** | Attach photos from Camera or Photo Library directly in chat; on-demand visual encoding releases memory immediately after processing. |
| **Configurable Reasoning** | Built-in thinking effort controls (`Off`, `Low`, `High`, `XHigh`) with live collapsible thought traces and optional thinking-loop safeguards. |
| **SwiftUI iOS App** | Three-tab interface (**Chat**, **Telemetry**, **Models**) with search, pinning, branching, edit & resend, regeneration, code-block copy, and Markdown export. |
| **Official BF16 Converter** | Included [`tools/pack_q4moe.py`](tools/pack_q4moe.py) converts official `Qwen/Qwen4-35B-A3B` BF16 safetensors directly into iPhone-ready `.q4moe` packs with SHA-256 verification. |

---

## iPhone Benchmarks

### On-Device Throughput — Physical iPhone 18 Pro

Measured on a physical **iPhone 18 Pro** (`iPhone19,2`, iOS 27.0, 256 GB) signed with the `com.apple.developer.kernel.increased-memory-limit` entitlement (**6.00 GiB** observed per-process Jetsam ceiling), running three consecutive `standard-warm-v1` benchmark runs on the **24.90 GB** v2 pack converted from official `Qwen/Qwen4-35B-A3B` BF16:

| Metric | Run 1 | Run 2 | Run 3 | Median |
| :--- | :---: | :---: | :---: | :---: |
| **Prefill Speed** | 46.34 tok/s | 45.35 tok/s | **46.82 tok/s** | **46.34 tok/s** |
| **Decode Speed (`B=3`)** | 34.54 tok/s | 35.85 tok/s | **36.37 tok/s** | **35.85 tok/s** |
| **Mean Accepted Drafts** | 1.40 | 1.40 | 1.40 | **1.40** |
| **Hot-Expert Hit Rate** | 73.19% | 74.48% | 74.29% | **74.29%** |
| **Prefetch Hit Rate** | 65.11% | 65.25% | 64.98% | **65.11%** |
| **Peak Memory Footprint** | 5,101 MB | 5,102 MB | 5,102 MB | **5,102 MB** |
| **Min / End OS Headroom** | 1,342 / 1,411 MB | 1,342 / 1,410 MB | 1,342 / 1,409 MB | **1,342 / 1,410 MB** |
| **Thermal State** | Nominal | Nominal | Nominal | **Nominal** |

### Quality & Footprint — Official Qwen4-35B-A3B (BF16) vs. `ios-infer`

Compared directly against the official **`Qwen/Qwen4-35B-A3B` BF16** checkpoint under the same local zero-shot evaluation prompts and 4,096-token WikiText-2 test windows (`--iphone18pro-profile --ram-cap-mb 6000`):

| Model | Storage Size | Memory Budget | MMLU-Pro (MCQ) | GPQA Diamond (MCQ) | WikiText-2 PPL ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen4-35B-A3B (Official BF16)** | 113.65 GB | Server / GPU | 67.1% (47 / 70) | 46.7% (28 / 60) | 12.12 |
| **`ios-infer` (Best, iPhone)** | **24.90 GB** (-78.1%) | **≤ 6.00 GiB (iPhone)** | **66.1%** (37 / 56) | **40.0%** (24 / 60) | **16.12** |

### End-to-End Generation Benchmarks (`ios-infer` on iPhone Profile)

| Benchmark | Thinking Effort | Context | Score |
| :--- | :---: | :---: | :---: |
| **HumanEval** (pass@1, gate subset) | Off | 8K | **85.0%** (17 / 20) |
| **GSM8K** | Off | 8K | **82.0%** (82 / 100) |
| **MATH-500** | Low | 16K | **50.0%** (25 / 50) |
| **GPQA Diamond** (generation, gate subset) | Low | 16K | **33.3%** (4 / 12) |

---

## Weight Conversion (from Official Qwen BF16)

> **Note:** Model weights are **not** distributed in this repository. All on-device model files are converted directly from the official **`Qwen/Qwen4-35B-A3B` BF16** safetensors checkpoint using [`tools/pack_q4moe.py`](tools/pack_q4moe.py).

### Conversion Requirements

- Python 3.9+ with `numpy` (`pip install numpy`) and Apple Clang (`clang++` with C++20)
- `curl` 7.84+ (for streaming downloads from Hugging Face / ModelScope)
- Disk space: **~25 GB** free for the compact v2 pack (~35.25 GB for the v1 pack, or ~39.26 GB for streaming)

### Option 1: Convert from a Local Official Qwen BF16 Checkpoint (Recommended)

Point the converter to a complete local download of the official `Qwen/Qwen4-35B-A3B` BF16 checkpoint (`config.json`, `model.safetensors.index.json`, all 33 safetensors shards, and `tokenizer.json`). Source access is strictly read-only and supports resuming if interrupted:

```bash
# Compact v2 iPhone pack (~24.90 GB, recommended)
python3 tools/pack_q4moe.py \
  --from-local /path/to/Qwen4-35B-A3B-BF16 \
  --core-codec q4_down_bf16_up --ple-codec ple_q4 --quant-mode ls \
  --out weights/qwen4-35b-a3b-ios

# Default v1 pack (~35.22 GB)
python3 tools/pack_q4moe.py \
  --from-local /path/to/Qwen4-35B-A3B-BF16 \
  --out weights/qwen4-35b-a3b-ios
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

| File under `weights/qwen4-35b-a3b-ios/` | Compact v2 Size | Default v1 Size | Description |
| :--- | ---: | ---: | :--- |
| `resident_core.q4moe` | ~1.78 GB | ~1.86 GB | Core layers & attention weights |
| `routed_experts.q4moe` | ~10.32 GB | ~10.32 GB | Routed MoE expert weights |
| `ple_layer2.q4moe` | ~12.80 GB | ~23.04 GB | Positional lookup embedding table |
| `tokenizer.json` | ~13 MB | ~13 MB | Official tokenizer |
| `visual_encoder.q4moe` *(optional)* | ~0.25 GB | ~0.25 GB | Vision encoder for image attachments |
| **Total (text-only)** | **~24.90 GB** | **~35.22 GB** | |

---

## Quick Start

### Prerequisites

- **Apple Silicon Mac** with Xcode 16+ (including the iOS SDK and Metal toolchain)
- **iPhone** running **iOS 18.0 or later** with Developer Mode enabled and **>26 GB** free storage (for the v2 pack)
- Apple Developer account (both Personal Team and paid Apple Developer Program teams are supported)

### 1. Clone & Build

```bash
git clone https://github.com/zhachar14h-cell/ios-infer.git
cd ios-infer

# Build the native macOS CLI (build/q4ios-cli)
make cli

# Verify Metal shader compilation and iOS / Swift builds
make metal-check ios-check
```

### 2. One-Command Convert, Build, Install & Deploy to iPhone

Connect an unlocked iPhone over USB 3.2, trust the Mac, and run:

```bash
export TEAM_ID=YOUR_APPLE_TEAM_ID
export BUNDLE_ID=com.yourname.ios-infer

# From a local official Qwen BF16 checkpoint:
ios/deploy_to_iphone.sh \
  --from-local /path/to/Qwen4-35B-A3B-BF16 \
  --calibrate --build --install --push-weights

# Or push an already-converted compact v2 pack directory:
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
  - Built-in **Run Standard Roofline Benchmark** with timestamped JSON export (`Documents/benchmarks/`)
- **Models**
  - Inspects model pack integrity, file sizes, generation UUID consistency, and vision readiness
  - One-tap **Load** / **Unload** with safe lifecycle handling across backgrounding and memory warnings

---

## CLI Usage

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

---

## Repository Structure

```text
ios-infer/
├── Makefile                        # macOS CLI, Metal shader, and iOS SDK build targets
├── include/q4ios/                  # Public C++20 engine headers
│   ├── format.h                    # Model container & codec definitions
│   ├── io_streamer.h               # Streaming I/O and memory pool interfaces
│   ├── kernels.h                   # GPU compute pipeline interfaces
│   ├── metal_context.h             # Metal device, buffer, and synchronization wrapper
│   ├── model.h                     # High-level generation & telemetry API
│   ├── mtp_speculative.h           # Speculative decoding & sampling interfaces
│   ├── tokenizer.h                 # Native tokenizer interface
│   └── vision.h                    # Multimodal vision encoder interface
├── src/                            # Inference engine implementation & Metal shaders
│   ├── cli_main.mm                 # Standalone macOS CLI entry point
│   ├── format.cpp                  # Model pack loader & validator
│   ├── io_streamer.cpp             # Positional I/O streamer & cache manager
│   ├── kernels.mm                  # Metal kernel dispatch
│   ├── metal_context.mm            # Metal device, command queue, and event management
│   ├── model.mm                    # End-to-end transformer runtime
│   ├── mtp_speculative.mm          # Speculative verification & sampler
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
│   │   ├── Qwen4iOSApp.swift       # SwiftUI Chat, Telemetry, and Models UI
│   │   ├── ConversationStore.swift # Atomic on-device chat & attachment persistence
│   │   ├── EngineBridge.h/.mm      # Objective-C++ bridge with lifecycle & Jetsam guards
│   │   ├── Info.plist              # App metadata & file-sharing configuration
│   │   └── Qwen4iOS.entitlements   # Increased Memory Limit entitlement
│   ├── generate_xcodeproj.py       # Stdlib-only Xcode project generator
│   ├── deploy_to_iphone.sh         # USB convert, calibrate, build, sign, install & push helper
│   └── calibration_prompts.txt     # Sample multilingual calibration prompts
└── tools/                          # Official Qwen BF16 → Q4MOE weight conversion toolchain
    ├── pack_q4moe.py               # Main BF16 converter (local & streaming)
    ├── audit_layout.py             # Tensor layout & alignment planner
    ├── qwen4_schema.py             # Model tensor schema specification
    ├── fetch_refs.py               # Official HF safetensors header bootstrapper
    ├── fit_q2.cpp                  # Native C++ quantizer helper
    └── qwen4_shards.sha256         # Official BF16 shard SHA-256 verification list
```

---

## License

This project is licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`LicenseRef-MITNC-1.0`).
