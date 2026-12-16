# Run Pocket-VL in MNN Chat on iPhone

The [bilingual demo](../demo_cases/Pocket-VL-iPhone17Pro-ZH-EN.mp4) uses a customized build of [Alibaba MNN Chat 3.6.2](https://github.com/alibaba/MNN/tree/3.6.2/apps/iOS/MNNLLMChat). The patch opens the bundled model directly, prepends visual tokens before the chat template, and resets visual context when you send another image. The prebuilt framework omits diffusion, so this build focuses on image understanding and text chat.

## Prepare the model and client

Start at the root of this repository on a Mac with Xcode, Git and the Hugging Face CLI. Use a new working directory so existing projects stay untouched.

```bash
set -eu
pocket_repo="$PWD"
work="$(mktemp -d)"
cd "$work"
git clone --branch 3.6.2 --depth 1 --filter=blob:none --sparse https://github.com/alibaba/MNN.git
cd MNN
git sparse-checkout set apps/iOS/MNNLLMChat
test "$(git rev-parse HEAD)" = 7e3c6fb5225d3ccf22807ee641332669df34650d
git apply --check "$pocket_repo/ios/pocket.patch"
git apply "$pocket_repo/ios/pocket.patch"
cd apps/iOS/MNNLLMChat
curl -fL https://github.com/alibaba/MNN/releases/download/3.6.2/mnn_3.6.2_ios_armv82_cpu_metal.zip -o runtime.zip
echo 'e095b387a85339d3926ba090e2d48fa2303a43f11e1cb3115f91b77174c9b9dd  runtime.zip' | shasum -a 256 -c -
unzip -q runtime.zip
cp -R MNN-iOS-CPU-GPU/Static/MNN.framework .
hf download Hippo0x0/MNN-Pocket-0.3B-VL --include 'mnn/MNN-Pocket-0.3B-VL/*' --local-dir "$work/download"
cp -R "$work/download/mnn/MNN-Pocket-0.3B-VL" MNNLLMiOS/LocalModel/
(cd MNNLLMiOS/LocalModel/MNN-Pocket-0.3B-VL && shasum -a 256 -c SHA256SUMS)
```

## Build and run

Connect a paired iPhone with Developer Mode enabled. Set TEAM_ID, DEVICE_ID and BUNDLE_ID to your development team, device UDID and a unique app identifier. The tested build uses a standard development profile without the upstream optional extended-memory entitlements.

```bash
xcodebuild -project MNNLLMiOS.xcodeproj -scheme MNNLLMiOS -configuration Release \
  -destination 'generic/platform=iOS' -derivedDataPath "$work/build" \
  DEVELOPMENT_TEAM="${TEAM_ID:?}" PRODUCT_BUNDLE_IDENTIFIER="${BUNDLE_ID:?}" \
  CODE_SIGN_STYLE=Automatic CODE_SIGN_ENTITLEMENTS= -allowProvisioningUpdates build
xcrun devicectl device install app --device "${DEVICE_ID:?}" "$work/build/Build/Products/Release-iphoneos/MNNLLMiOS.app"
xcrun devicectl device process launch --device "$DEVICE_ID" "$BUNDLE_ID" --pocket-tour
```

Omit `--pocket-tour` for manual chat. The tour sends bundled image attachments, an English follow-up, and a new image. Adding `--record-chat` captures the app window for 24 seconds in Documents/Tour-*.mp4. Keep the app foregrounded and avoid entering private content during recording.

## What the recording measures

The iPhone 17 Pro ran MNN 3.6.2 on CPU with four threads. The camera question used 174 input tokens and generated 10 tokens. The chat reported 0.14 s prefill and 0.06 s decode. The baseball question used 170 input tokens and generated 8 tokens, with 0.13 s prefill and 0.05 s decode. These short runs exclude some image processing and UI time. Recording also adds overhead.

The mobile export uses merged INT4 language weights, a separate BF16 input vocabulary and INT8 vision weights. Keep all files together. The 384×384 encoder can miss fine print. In earlier tests the model read jersey 22 as 28. LoRA switching is available in the PyTorch demo only. The App Store version has not been tested for importing this package.
