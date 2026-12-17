# SandRunes for iPhone and iPad

The iOS 16+ app uses the same SandruneKit package and SwiftUI views as an embedded client. On a Mac with Xcode, CMake 3.19 or later and XcodeGen installed, run these commands from the repository root.

```sh
mobile/ios/build_xcframework.sh
cd mobile/ios/App
xcodegen generate
open SandRunes.xcodeproj
```

Choose your signing team and a unique bundle identifier. Configure the Increased Memory Limit capability for that app ID. Use **Models** to import a local GGUF and load it. The app remembers the loaded model for its next launch. The standalone app requests an 8,192-token context and up to 512 reply tokens with greedy selection. Library defaults are unchanged.

## Integration

- Present `SandruneDeviceView()` for the device host. Set both `NSMicrophoneUsageDescription` and `NSSpeechRecognitionUsageDescription` in the app. The microphone requests permission on demand. Speech must be available locally for the current locale. Tap again to stop, edit the draft, then send it manually.
- Embedders can supply their own `sandruneDictation` and `sandruneVoiceListening` values to `SandruneMobileAppView`. No microphone permission is requested during startup.
- Read `lastReplyTiming` for the first-token delay, token count, reused prompt positions and decode duration. A one-token reply has no measurable decode interval.
- The native bridge checks the memory budget before loading. A zero reading from a real Jetsam query blocks the load. The simulator may use the Metal or physical-memory fallback. Serious or critical thermal pressure stops generation at a safe boundary. The draft is preserved. Retry manually after ten seconds at Fair or cooler.
- The tested LFM3 Q4 artifacts use the conversation template only after their content digest matches. The LiraNuna 1.7B Q4_K_M profile uses one output row, bounded sliding attention and exact committed-prefix reuse at context 8192 and batch 512. Changing a prefix forces replay. The iPhone 15 Pro Max starts the first decode submission at 32 nodes for this profile. Other devices retain 256. The iOS CMake hook checks the shared Metal loop and generates the local variant in the build directory.
- Build artifacts, weights, signing identities and device benchmark traces are excluded. Changing a development app's bundle ID creates a new app container. Existing models will need to be imported if the container changes.

## Verification

```sh
python3 mobile/tests/test_mobile_v41_ui.py
python3 tools/sandrune/test_ios_portability.py
c++ -std=c++17 mobile/ios/Tests/Native/thermal.cpp -o thermal-check
./thermal-check
```

The iOS workflow builds both framework slices and runs SandruneKitTests on a simulator. Check dictation permission, audio interruption, thermal recovery and device timing on actual hardware before distributing a signed app.
