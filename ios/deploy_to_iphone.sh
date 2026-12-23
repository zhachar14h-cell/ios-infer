#!/bin/bash
# Compatible with the system Bash on macOS.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
model=qwen4-35b-a3b-ios
weights=${WEIGHTS_DIR:-"weights/$model"}
if [[ -z $weights ]]; then weights="weights/$model"; fi
if [[ $weights != / ]]; then weights=${weights%/}; fi
vision=${VISION_FILE:-"$weights/visual_encoder.q4moe"}
if [[ $vision != /* ]]; then vision="$PWD/$vision"; fi
derived="$PWD/build/ios-derived"
app="$derived/Build/Products/Release-iphoneos/Qwen4iOS.app"
prompts=${CALIBRATION_PROMPTS:-ios/calibration_prompts.txt}
bundle=${BUNDLE_ID:-org.qwen4ios.Qwen4iOS}
local_dir=${LOCAL_MODEL_DIR:-}
pack=0 calibrate=0 build=0 install=0 push=0 push_vision=0
usage() {
    cat <<'HELP'
Usage: TEAM_ID=ABCDE12345 ios/deploy_to_iphone.sh --all
Combine flags in any order. Stages always run in the order below.
  --pack            Stream and convert 33 shards with eight workers by default
  --from-local DIR  Pack a complete local BF16 checkpoint read-only (also --from-local=DIR)
  --calibrate       Rank hot experts using CALIBRATION_PROMPTS or the sample corpus
  --build           Generate and sign the Release app (requires TEAM_ID)
  --install         Install the Release app on a paired USB iPhone
  --push-weights    Copy the four model files, optional visual encoder and matching hot ranking
  --push-vision     Copy just visual_encoder.q4moe into the model's Documents directory
  --all             Run every stage, including calibration
Set LOCAL_MODEL_DIR to use a local checkpoint for --pack or --all. An explicit
--from-local takes precedence and enables packing.
Set WEIGHTS_DIR to pack, calibrate or push an alternate local pack directory
(for example weights/qwen4-35b-a3b-ios-v2) into Documents/qwen4-35b-a3b-ios.
Set VISION_FILE to override weights/qwen4-35b-a3b-ios/visual_encoder.q4moe for either push.
Set BUNDLE_ID for a unique app ID, DEVICE_ID to select one wired phone by UDID
or CoreDevice identifier, and DEVELOPER_DIR to select a different Xcode.
HELP
}
fail() { printf 'Qwen4iOS: %s\n' "$*" >&2; exit 1; }
if (( !$# )); then usage; exit 2; fi
requested="$*"
while (( $# )); do
    option=$1
    shift
    case "$option" in
        --all) pack=1 calibrate=1 build=1 install=1 push=1 ;;
        --pack) pack=1 ;;
        --from-local)
            [[ -n ${1:-} && $1 != --* ]] || fail "--from-local requires a checkpoint directory"
            local_dir=$1
            shift
            pack=1 ;;
        --from-local=*)
            local_dir=${option#*=}
            [[ -n $local_dir ]] || fail "--from-local requires a checkpoint directory"
            pack=1 ;;
        --calibrate) calibrate=1 ;;
        --build) build=1 ;;
        --install) install=1 ;;
        --push-weights) push=1 ;;
        --push-vision) push_vision=1 ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; fail "Unknown option $option" ;;
    esac
done

inside_checkpoint() {
    local dir=$1
    while [[ -d $dir ]]; do
        if [[ $dir -ef $local_dir ]]; then return 0; fi
        if [[ $dir -ef / ]]; then break; fi
        dir=$dir/..
    done
    return 1
}

# Fail before starting a download or conversion.
if (( pack )) && [[ -n $local_dir ]]; then
    [[ -d $local_dir ]] || fail "Local checkpoint directory does not exist or is not a directory: $local_dir"
    if inside_checkpoint "$PWD" || inside_checkpoint "$weights" || inside_checkpoint "$(dirname "$weights")"; then
        fail "Keep the checkout and weights directory outside the local checkpoint."
    fi
    # Keep mktemp and child processes off the checkpoint even with a custom TMPDIR.
    if inside_checkpoint "${TMPDIR:-/tmp}"; then export TMPDIR="$PWD"; fi
fi
if (( build )) && [[ -z ${TEAM_ID:-} ]]; then
    fail "Set your Apple Developer Team ID. Example: TEAM_ID=ABCDE12345 ios/deploy_to_iphone.sh $requested"
fi
if (( calibrate )) && [[ ! -s "$prompts" ]]; then fail "Missing calibration corpus $prompts"; fi
if (( build || install || push || push_vision )); then
    if [[ -z ${DEVELOPER_DIR:-} ]]; then
        DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
        if [[ ! -d "$DEVELOPER_DIR" ]]; then DEVELOPER_DIR=$(xcode-select -p); fi
    fi
    export DEVELOPER_DIR
    [[ -x "$DEVELOPER_DIR/usr/bin/xcodebuild" ]] ||
        fail "Install full Xcode at /Applications/Xcode.app or set DEVELOPER_DIR to its Contents/Developer."
    xcrun --sdk iphoneos --show-sdk-path >/dev/null || fail "Install the iOS SDK in Xcode."
fi

work=$(mktemp -d "${TMPDIR:-/tmp}/qwen4ios.XXXXXXXX")
staging=
cleanup() {
    rm -rf -- "$work"
    if [[ -n $staging ]]; then rm -rf -- "$staging"; fi
}
trap cleanup EXIT

device=
if (( install || push || push_vision )) || { (( build )) && [[ -n ${DEVICE_ID:-} ]]; }; then
    xcrun devicectl list devices --json-output "$work/devices.json" >/dev/null
    device=$(python3 - "$work/devices.json" "${DEVICE_ID:-}" <<'PY'
import json, sys
wanted = sys.argv[2]
phones = []
with open(sys.argv[1]) as src:
    devices = json.load(src)['result']['devices']
for d in devices:
    props = d.get('properties', {})
    hw = d.get('hardwareProperties') or props.get('hardware', {})
    conn = d.get('connectionProperties') or props.get('connection', {})
    if hw.get('deviceType') != 'iPhone' or conn.get('transportType') != 'wired':
        continue
    if conn.get('pairingState', 'paired') != 'paired':
        continue
    udid = hw.get('udid') or d.get('identifier')
    if udid and (not wanted or wanted in (udid, d.get('identifier'))):
        phones.append(udid)
if not phones:
    sys.exit('No matching wired iPhone. Connect USB, unlock, trust this Mac and enable Developer Mode.')
if len(phones) != 1:
    sys.exit('Multiple wired iPhones. Set DEVICE_ID to one of ' + ', '.join(phones))
print(phones[0])
PY
)
    printf 'Selected wired iPhone %s\n' "$device"
fi

if (( pack )); then
    mkdir -p "$(dirname "$weights")"
    python3 - "$weights" "$local_dir" <<'PY'
from pathlib import Path
import os, shutil, sys
root = Path(sys.argv[1])
local_dir = sys.argv[2]
free = shutil.disk_usage(root.parent).free
# Only the streaming path needs space for a shard and an assembly chunk.
# On resume the packer accounts for blocks already allocated.
partial = root.parent / ('.' + root.name + '.partial') / 'progress.json'
if not partial.is_file():
    if local_dir and free < 35_250_000_000:
        sys.exit(f'Need 35.25 GB free on the weights volume. Available {free / 1e9:.2f} GB.')
    if not local_dir and free < 39_260_000_000:
        sys.exit(f'Need 39.26 GB free on the weights volume. Available {free / 1e9:.2f} GB.')
print(f'Weights volume has {free / 1e9:.2f} GB free.')
sys.path.insert(0, 'tools')
try:
    import numpy
except ImportError:
    sys.exit('Install NumPy in the active Python 3 environment before --pack.')
if local_dir:
    sys.exit(0)
import fetch_refs
ref = fetch_refs.BASE / fetch_refs.HF
if (not all((ref / n).is_file() for n in ('config.json', 'model.safetensors.index.json'))
        or len(list((ref / 'headers').glob('*.header'))) != 33
        or len(list((ref / 'headers').glob('*.bin'))) < 3):
    # Bootstrap just the pinned Qwen metadata on a fresh checkout.
    fetch_refs.PROXY = os.environ.get('HTTPS_PROXY', os.environ.get('https_proxy', ''))
    fetch_refs.ENV = os.environ.copy()
    fetch_refs.hf()
PY
    if [[ -n $local_dir ]]; then
        python3 tools/pack_q4moe.py --from-local "$local_dir" --out "$weights"
    else
        python3 tools/pack_q4moe.py --from-hf Qwen/Qwen4-35B-A3B --streaming-shards --jobs 8 --out "$weights"
    fi
fi

if (( push )) && [[ -e $vision || -L $vision ]]; then push_vision=1; fi
if (( calibrate || push || push_vision )); then
    generation=$(python3 - "$weights" "$((calibrate || push))" "$push_vision" "$vision" <<'PY'
from pathlib import Path
import struct, sys, uuid
root, full, visual, vision = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])

def read_generation(path, role):
    if path.is_symlink() or not path.is_file():
        sys.exit(f'Missing regular non-symlink file {path}.')
    with path.open('rb') as src:
        h = src.read(256)
    if (len(h) != 256 or struct.unpack_from('<8sHH', h) != (b'Q4MOE\0\0\0', 1, role)
            or struct.unpack_from('<Q', h, 32)[0] != path.stat().st_size
            or struct.unpack_from('<I', h, 80)[0] != 2048):
        sys.exit(f'Invalid or incomplete full-size Q4MOE v1 file {path}')
    current = uuid.UUID(bytes=h[112:128])
    if not current.int:
        sys.exit(f'Invalid zero generation UUID in {path}.')
    return current

generation = None
core = root / 'resident_core.q4moe'
if full:
    for role, path in enumerate((core, root / 'routed_experts.q4moe', root / 'ple_layer2.q4moe'), 1):
        current = read_generation(path, role)
        if generation and generation != current:
            sys.exit('Invalid or mixed generation UUIDs. Copy all three packs together.')
        generation = current
    tokenizer = root / 'tokenizer.json'
    if tokenizer.is_symlink() or not tokenizer.is_file() or not 0 < tokenizer.stat().st_size <= 32000000:
        sys.exit('Missing or invalid tokenizer.json. Run --pack first.')
elif core.exists() or core.is_symlink():
    generation = read_generation(core, 1)
if visual:
    current = read_generation(vision, 4)
    if generation and generation != current:
        sys.exit(f'Visual encoder generation UUID mismatch. {vision} has {current}, {core} has {generation}.')
    generation = current
print(str(generation).upper())
PY
)
    ranking="build/hot-$generation.tsv"
    if (( !calibrate )) && [[ -s "$weights/hot-$generation.tsv" && ! -L "$weights/hot-$generation.tsv" ]]; then
        ranking="$weights/hot-$generation.tsv"
    fi
fi

if (( calibrate )); then
    make build/q4ios-cli
    build/q4ios-cli --model "$weights" --iphone18pro-profile --calibrate-hot "$prompts" --hot-out "$work/hot.tsv"
    mv "$work/hot.tsv" "$ranking"
fi

if (( build )); then
    python3 ios/generate_xcodeproj.py
    plutil -lint ios/Qwen4iOS.xcodeproj/project.pbxproj ios/Qwen4iOSApp/{Info.plist,Qwen4iOS.entitlements}
    xmllint --noout ios/Qwen4iOS.xcodeproj/xcshareddata/xcschemes/Qwen4iOS.xcscheme
    destination=generic/platform=iOS
    if [[ -n $device ]]; then destination="platform=iOS,id=$device"; fi
    xcodebuild -project ios/Qwen4iOS.xcodeproj -scheme Qwen4iOS -sdk iphoneos -configuration Release \
        -destination "$destination" -derivedDataPath "$derived" -allowProvisioningUpdates \
        -allowProvisioningDeviceRegistration "DEVELOPMENT_TEAM=$TEAM_ID" "PRODUCT_BUNDLE_IDENTIFIER=$bundle" build
    for file in default.metallib qwen4_kernels.metal qwen4_vision.metal qwen4_kernels_mpp.metal; do
        [[ -s "$app/$file" ]] || fail "Missing or empty $file in $app"
    done
fi

if (( install || push || push_vision )); then
    if [[ -f "$app/Info.plist" ]]; then
        built_id=$(plutil -extract CFBundleIdentifier raw "$app/Info.plist")
        if (( install )) && [[ -n ${BUNDLE_ID:-} && $built_id != "$bundle" ]]; then
            fail "Built app has ID $built_id. Rebuild with BUNDLE_ID=$bundle."
        fi
        bundle=${BUNDLE_ID:-$built_id}
    fi
fi
if (( install )); then
    [[ -f "$app/Info.plist" ]] || fail "No Release app. Run --build with TEAM_ID first."
    xcrun devicectl device install app --device "$device" "$app"
fi

stage_vision() {
    # A custom VISION_FILE may be on another volume.
    ln "$vision" "$1" 2>/dev/null || cp "$vision" "$1"
}

if (( push )); then
    # Same-volume hard links avoid a second copy of the packed weights.
    staging_parent=$(dirname "$weights")
    mkdir -p "$staging_parent"
    staging=$(mktemp -d "$staging_parent/.ios-push.XXXXXXXX")
    mkdir "$staging/$model"
    for file in resident_core.q4moe routed_experts.q4moe ple_layer2.q4moe tokenizer.json; do
        ln "$weights/$file" "$staging/$model/$file"
    done
    if (( push_vision )); then stage_vision "$staging/$model/visual_encoder.q4moe"; fi
    if [[ -s $ranking && ! -L $ranking ]]; then cp "$ranking" "$staging/$model/"; fi
    staging_src="$staging/$model"
    if [[ $staging_src != /* ]]; then staging_src="$PWD/$staging_src"; fi
    printf 'Copying generation %s to %s/Documents/%s\n' "$generation" "$bundle" "$model"
    xcrun devicectl device copy to --device "$device" --domain-type appDataContainer \
        --domain-identifier "$bundle" --remove-existing-content true \
        --source "$staging_src" --destination "Documents/$model"
    printf 'Open Qwen4 → Models → Refresh, check the generation UUIDs, then tap Load model.\n'
elif (( push_vision )); then
    if [[ ${vision##*/} != visual_encoder.q4moe ]]; then
        stage_vision "$work/visual_encoder.q4moe"
        vision="$work/visual_encoder.q4moe"
    fi
    printf 'Copying visual encoder for generation %s to %s/Documents/%s\n' "$generation" "$bundle" "$model"
    xcrun devicectl device copy to --device "$device" --domain-type appDataContainer \
        --domain-identifier "$bundle" --source "$vision" --destination "Documents/$model/visual_encoder.q4moe"
fi
