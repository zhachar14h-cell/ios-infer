<div align="center">

# ios-infer

**Native Apple Metal LLM & Multimodal Inference Engine and SwiftUI App for iPhone**

Run 35B-class sparse Mixture-of-Experts models fully offline on iOS within a 6 GiB memory budget — with zero third-party runtime dependencies.

[![Platform](https://img.shields.io/badge/platform-iOS%2018%2B%20%7C%20macOS-000000?logo=apple&logoColor=white)](#prerequisites)
[![GPU](https://img.shields.io/badge/GPU-Apple%20Metal-555555?logo=apple&logoColor=white)](#key-features)
[![Language](https://img.shields.io/badge/C%2B%2B20%20%7C%20Obj--C%2B%2B%20%7C%20Swift-F05138?logo=swift&logoColor=white)](#repository-structure)
[![Context](https://img.shields.io/badge/context-up%20to%20128K-4F46E5)](#key-features)
[![License](https://img.shields.io/badge/license-MIT-10B981)](LICENSE)

[Key Features](#key-features) · [Benchmarks](#benchmarks) · [Quick Start](#quick-start) · [iOS App](#ios-app) · [CLI Usage](#cli-usage) · [Repository Structure](#repository-structure)

</div>

---

## Highlights

- **24.87 tok/s median (27.68 tok/s peak)** measured decode throughput on physical **iPhone 18 Pro** within a **6.00 GiB** iOS per-process memory ceiling.
- **60.52 tok/s median** decode throughput on **Apple M4 Pro** under the strict 6,000 MB iPhone memory-cap profile.
- **Zero external dependencies** — built purely on Apple system frameworks (`Metal`, `Foundation`, `SwiftUI`, `UIKit`, `ImageIO`, `CoreGraphics`).
- **Flagship offline iOS app** featuring streaming Markdown chat, multimodal image input, configurable reasoning effort, live hardware telemetry, and full conversation management.

> **Note:** Model weights are **not** included in this repository. Bring your own compatible packed model files (`*.q4moe` + `tokenizer.json`) to run inference.

---

## Key Features

| Area | Capabilities |
| :--- | :--- |
| **Native Metal Engine** | Pure C++20 / Objective-C++ runtime with custom Metal compute shaders for iOS and macOS, plus runtime Metal 4 support on compatible Apple GPUs. |
| **Memory-Aware Execution** | Runs strictly inside iOS Jetsam limits with automatic memory headroom monitoring, thermal throttling response, and on-demand resource management. |
| **Long Context & Reuse** | Dynamic context window scaling (**8K / 32K / 64K / 128K**) with multi-turn prefix reuse for low-latency follow-up turns and regeneration. |
| **Multimodal Vision** | Attach photos from Camera or Photo Library directly in chat; on-demand visual encoding releases memory immediately after processing. |
| **Configurable Reasoning** | Built-in thinking effort controls (`Off`, `Low`, `High`, `XHigh`) with live collapsible thought traces and optional thinking-loop safeguards. |
| **SwiftUI iOS App** | Three-tab interface (**Chat**, **Telemetry**, **Models**) with search, pinning, branching, edit & resend, regeneration, code-block copy, and Markdown export. |
| **macOS CLI** | Standalone `q4ios-cli` executable for local prompting, image queries, hot-expert calibration, and reproducible JSON telemetry benchmarks. |

---

## Benchmarks

### On-Device Throughput — iPhone 18 Pro

Measured on a physical **iPhone 18 Pro** (`iPhone19,2`, iOS 27.0, 256 GB) with the `com.apple.developer.kernel.increased-memory-limit` entitlement (**6.00 GiB** observed per-process ceiling), running a 35B-A3B quantized pack across three consecutive `standard-warm-v1` runs:

| Metric | Run 1 | Run 2 | Run 3 | Median |
| :--- | :---: | :---: | :---: | :---: |
| **Prefill Speed** | 39.79 tok/s | 39.65 tok/s | 40.89 tok/s | **39.79 tok/s** |
| **Decode Speed (`B=3`)** | 24.87 tok/s | 24.17 tok/s | **27.68 tok/s** | **24.87 tok/s** |
| **Hot-Expert Hit Rate** | 56.91% | 56.88% | 56.88% | **56.88%** |
| **Prefetch Hit Rate** | 73.70% | 73.70% | 73.70% | **73.70%** |
| **Peak Memory Footprint** | 6,103 MB | 6,103 MB | 6,103 MB | **6,103 MB** |
| **Min / End OS Headroom** | 342 / 380 MB | 377 / 380 MB | 378 / 380 MB | **377 / 380 MB** |
| **Thermal State** | Nominal | Nominal | Nominal | **Nominal** |

### Apple Silicon Host Throughput (iPhone Memory-Cap Profile)

Measured on **Apple M4 Pro** (macOS) enforcing the iPhone memory-cap profile (**6,000 MB** process cap, 512 MB guard, 5-pair median across reasoning, code, and structured JSON prompts):

| Decode Mode | Median Decode | Peak Decode | Hot-Expert Hit Rate | Peak Footprint |
| :--- | :---: | :---: | :---: | :---: |
| **Standard (`MTP=0`)** | **44.76 tok/s** | 45.00 tok/s | 80.83% | 5,151 MB |
| **Speculative (`MTP=1`)** | **60.52 tok/s** | 60.63 tok/s | 73.44% | 5,152 MB |

### End-to-End Capability Benchmarks

Evaluated with greedy decoding using the on-device quantized pack under the iPhone profile (`--iphone18pro-profile --mtp 2 --greedy`):

| Benchmark | Thinking Effort | Context | Score |
| :--- | :---: | :---: | :---: |
| **GSM8K** | Off | 8K | **82.0%** (82 / 100) |
| **HumanEval** (pass@1) | Off | 8K | **62.8%** (103 / 164) |
| **MATH-500** | Low | 16K | **50.0%** (25 / 50) |
| **MMLU-Pro** | Off | 8K | **41.4%** (29 / 70) |

---

## Quick Start

### Prerequisites

- **Apple Silicon Mac** with Xcode 16+ (including the iOS SDK and Metal toolchain)
- **iPhone** running **iOS 18.0 or later** (for on-device deployment; Developer Mode enabled)
- Apple Developer account (both Personal Team and paid Apple Developer Program teams are supported)

### 1. Clone & Build the macOS CLI

```bash
git clone https://github.com/zhachar14h-cell/ios-infer.git
cd ios-infer

# Build the native macOS CLI (build/q4ios-cli)
make cli

# Verify Metal shader compilation and iOS / Swift builds
make metal-check ios-check
```

### 2. Build & Install the iOS App

#### Option A: One-command deployment script

Connect an unlocked iPhone via USB, trust the Mac, and run:

```bash
export TEAM_ID=YOUR_APPLE_TEAM_ID
export BUNDLE_ID=com.yourname.ios-infer

# Build, sign, and install the Release app
ios/deploy_to_iphone.sh --build --install
```

> On first install with a Personal Team certificate, open **Settings → General → VPN & Device Management** on your iPhone and trust your developer profile.

#### Option B: Open directly in Xcode

```bash
# Regenerate the Xcode project (optional — already included)
make xcodeproj

open ios/Qwen4iOS.xcodeproj
```

Select your **Development Team** under *Signing & Capabilities*, choose a unique **Bundle Identifier**, select your connected iPhone, and press **Run (`⌘R`)**.

### 3. Transfer Model Files to iPhone

Place your compatible model pack in a local directory containing:

```text
<model-dir>/
├── resident_core.q4moe
├── routed_experts.q4moe
├── ple_layer2.q4moe
├── tokenizer.json
├── visual_encoder.q4moe        # Optional: enables image understanding
└── hot-<GENERATION-UUID>.tsv   # Optional: calibrated hot-expert ranking
```

Push the model directory into the app container over USB:

```bash
WEIGHTS_DIR=/path/to/your-model-dir \
BUNDLE_ID=com.yourname.ios-infer \
ios/deploy_to_iphone.sh --push-weights
```

You can also transfer files manually via Finder / Files app into `On My iPhone → Qwen4 → qwen4-35b-a3b-ios/`. Then open the app, go to **Models → Refresh**, verify the generation UUIDs match, and tap **Load model**.

---

## iOS App

The SwiftUI app is organized into three tabs:

- **Chat**
  - Streaming Markdown rendering with fenced code blocks and one-tap **Copy code**
  - Multimodal attachments via **Camera** or **Photo Library**
  - Reasoning effort selector (`Off`, `Low`, `High`, `XHigh`) with expandable **Thinking** blocks
  - Full conversation history with search, **Pin**, **Rename**, **Duplicate**, **Branch from here**, **Edit & Resend**, **Regenerate**, and `.md` export
  - Per-chat system prompts, sampling presets, and context window selector (`8K` / `32K` / `64K` / `128K`)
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
  --model /path/to/model \
  --prompt "Explain Apple Metal unified memory in three sentences." \
  --iphone18pro-profile \
  --effort low \
  --max-tokens 256

# Multimodal image prompt
./build/q4ios-cli \
  --model /path/to/model \
  --image /path/to/photo.jpg \
  --prompt "Describe what you see in this image." \
  --effort off

# Run built-in benchmark and save JSON telemetry
./build/q4ios-cli \
  --model /path/to/model \
  --benchmark \
  --iphone18pro-profile \
  --mtp 1 \
  --max-tokens 128 \
  --json-telemetry build/bench.json

# Calibrate hot-expert ranking from a prompt corpus (one prompt per line)
./build/q4ios-cli \
  --model /path/to/model \
  --iphone18pro-profile \
  --calibrate-hot ios/calibration_prompts.txt \
  --hot-out build/hot.tsv
```

Run `./build/q4ios-cli --help` for the full list of sampling, context, speculative decoding, and memory flags.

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
└── ios/                            # Native SwiftUI iOS application
    ├── Qwen4iOS.xcodeproj/         # Ready-to-open Xcode project & shared scheme
    ├── Qwen4iOSApp/
    │   ├── Qwen4iOSApp.swift       # SwiftUI Chat, Telemetry, and Models UI
    │   ├── ConversationStore.swift # Atomic on-device chat & attachment persistence
    │   ├── EngineBridge.h/.mm      # Objective-C++ bridge with lifecycle & Jetsam guards
    │   ├── Info.plist              # App metadata & file-sharing configuration
    │   └── Qwen4iOS.entitlements   # Increased Memory Limit entitlement
    ├── generate_xcodeproj.py       # Stdlib-only Xcode project generator
    ├── deploy_to_iphone.sh         # USB build, sign, install, and weight-transfer helper
    └── calibration_prompts.txt     # Sample multilingual calibration prompts
```

---

## License

This project is licensed under the [MIT License](LICENSE).
