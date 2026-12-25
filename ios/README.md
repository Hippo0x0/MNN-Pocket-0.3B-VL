# Run `MNN-Pocket-0.3B-VL` (`v1.0`) in MNN Chat on iPhone

This directory includes a ready-to-build, pre-patched [`ios/MNNLLMChat/`](MNNLLMChat/) Xcode project adapted from [Alibaba MNN Chat 3.6.2](https://github.com/alibaba/MNN/tree/3.6.2/apps/iOS/MNNLLMChat) — **no manual `git apply` patch step required**.

Key enhancements over upstream `MNNLLMChat 3.6.2`:
- **Zero-patch embedded project**: Opens the bundled `MNN-Pocket-0.3B-VL` model directly, prepends visual tokens before `<|im_start|>user`, resets visual KV context cleanly when switching images, and raises `max_new_tokens` to `256` so Markdown tables never truncate.
- **Native SwiftUI Multimodal Input Bar**: High-contrast native input field with simultaneous `PhotosPicker` thumbnail preview + question sending, plus universal `PNG` / `HEIC` / `WebP` / `JPG` photo decoding.
- **Deterministic Greedy On-Device Decoding**: Configured for `"sampler_type": "greedy"`, `"temperature": 0.0`, and `mllm.precision = "normal"`.

See the recorded 9-turn offline iPhone 17 Pro session: [`Pocket-VL-v1.0-iPhone17Pro-9Turns.mp4`](Pocket-VL-v1.0-iPhone17Pro-9Turns.mp4).

## 1. Download `MNN.framework` (`3.6.2`) & Quantized Model Package

Run from the root of this repository on a Mac with Xcode and `huggingface_hub` (`hf`) installed. Copy `ios/MNNLLMChat` to a temporary build folder so large binary frameworks and weights stay outside your git working tree:

```bash
set -eu
pocket_repo="$PWD"
work="$(mktemp -d)"
cp -R "$pocket_repo/ios/MNNLLMChat" "$work/MNNLLMChat"
cd "$work"

# 1. Fetch official MNN 3.6.2 iOS static framework
curl -fL https://github.com/alibaba/MNN/releases/download/3.6.2/mnn_3.6.2_ios_armv82_cpu_metal.zip -o runtime.zip
echo 'e095b387a85339d3926ba090e2d48fa2303a43f11e1cb3115f91b77174c9b9dd  runtime.zip' | shasum -a 256 -c -
unzip -q runtime.zip
cp -R MNN-iOS-CPU-GPU/Static/MNN.framework "$work/MNNLLMChat/MNN.framework"

# 2. Fetch recommended INT8 + 512x512 W8 MNN package (~401 MB; or use mnn/int4_384/* for ~258 MB ultra-compact)
hf download Hippo0x0/MNN-Pocket-0.3B-VL --include 'mnn/int8_512/*' 'demo_cases/demo_*.jpg' --local-dir "$work/download"
mkdir -p "$work/MNNLLMChat/MNNLLMiOS/LocalModel/MNN-Pocket-0.3B-VL"
cp -f "$work/download/mnn/int8_512/"* "$work/MNNLLMChat/MNNLLMiOS/LocalModel/MNN-Pocket-0.3B-VL/"
cp -f "$work/download/demo_cases/"demo_*.jpg "$work/MNNLLMChat/MNNLLMiOS/LocalModel/MNN-Pocket-0.3B-VL/"
(cd "$work/MNNLLMChat/MNNLLMiOS/LocalModel/MNN-Pocket-0.3B-VL" && shasum -a 256 -c SHA256SUMS)
```

## 2. Build & Run on Physical iPhone

Connect a paired iPhone with Developer Mode enabled. Set `TEAM_ID`, `DEVICE_ID`, and `BUNDLE_ID` to your Apple Developer Team ID, iPhone UDID, and bundle identifier:

```bash
cd "$work/MNNLLMChat"
xcodebuild -project MNNLLMiOS.xcodeproj -scheme MNNLLMiOS -configuration Release \
  -destination 'generic/platform=iOS' -derivedDataPath "$work/build" \
  DEVELOPMENT_TEAM="${TEAM_ID:?}" PRODUCT_BUNDLE_IDENTIFIER="${BUNDLE_ID:?}" \
  CODE_SIGN_STYLE=Automatic CODE_SIGN_ENTITLEMENTS= -allowProvisioningUpdates build

xcrun devicectl device install app --device "${DEVICE_ID:?}" \
  "$work/build/Build/Products/Release-iphoneos/MNNLLMiOS.app"

# Launch interactive chat (or append --pocket-tour --record-chat for automated 9-turn showcase)
xcrun devicectl device process launch --device "$DEVICE_ID" "$BUNDLE_ID"
```

## 3. Choosing `mnn/int8_512` vs `mnn/int4_384`

- **`mnn/int8_512/` (Recommended default, `~401 MB`)**: Preserves dense bilingual OCR, dark terminal stack traces, 15-character tilted waybill numbers, receipts, and 4-row Markdown tables accurately on 6 GB+ / 8 GB+ phones.
- **`mnn/int4_384/` (Ultra-compact, `~258 MB`)**: `0.29s` end-to-end camera QA (`139ms` vision + `101ms` prefill + `46ms` decode @ `218 tok/s`) and `~579 MB` physical RAM footprint on iPhone 17 Pro (`A19 Pro`, 4-thread CPU + SME2), plus 4 aspect-ratio visual buckets (`384`, `512`, `288x512`, `512x288`).
