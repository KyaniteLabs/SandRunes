#if os(iOS)
import SwiftUI
import AVFAudio
import Speech
import UIKit
import Sandrune

@MainActor final class VoiceInput: ObservableObject {
    enum State: Equatable { case idle, authorizing, listening, finishing }
    @Published private(set) var state: State = .idle
    @Published private(set) var message: String?
    var busy: Bool { state != .idle }
    private var generation = UUID()
    private var draft = DictationDraft("")
    private var commit: ((String) -> Void)?
    private var engine: AVAudioEngine?
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var recognizer: SFSpeechRecognizer?
    private var recognition: SFSpeechRecognitionTask?
    private var timer: Task<Void, Never>?
    private var installed = false
    private var activated = false
    private var observers = [NSObjectProtocol]()
    private var oldSession:
        (AVAudioSession.Category, AVAudioSession.Mode, AVAudioSession.CategoryOptions)?

    deinit {
        timer?.cancel()
        for observer in observers { NotificationCenter.default.removeObserver(observer) }
        engine?.stop()
        if installed { engine?.inputNode.removeTap(onBus: 0) }
        request?.endAudio()
        recognition?.cancel()
        if activated {
            let saved = oldSession
            DispatchQueue.main.async {
                let session = AVAudioSession.sharedInstance()
                try? session.setActive(false, options: .notifyOthersOnDeactivation)
                if let (category, mode, options) = saved {
                    do {
                        try session.setCategory(category, mode: mode, options: options)
                    } catch {
                        NSLog("[SandRunes] audio session category restore failed (code=%ld)", (error as NSError).code)
                    }
                }
            }
        }
    }

    func start(_ existing: String, update: @escaping (String) -> Void) {
        guard !busy else { return }
        guard
            ["NSMicrophoneUsageDescription", "NSSpeechRecognitionUsageDescription"].allSatisfy({
                !(Bundle.main.object(forInfoDictionaryKey: $0) as? String ?? "").isEmpty
            })
        else {
            message = "This app needs microphone and speech recognition usage descriptions."
            return
        }
        guard sandrune_ios_heat_wait() == 0 else {
            message = "Dictation is paused until the device cools."
            return
        }
        message = nil
        state = .authorizing
        let ticket = UUID()
        generation = ticket
        draft = DictationDraft(existing)
        commit = update
        Task { [weak self] in
            guard let self else { return }
            let speech = await withCheckedContinuation { continuation in
                SFSpeechRecognizer.requestAuthorization { continuation.resume(returning: $0) }
            }
            guard ticket == generation else { return }
            guard speech == .authorized else {
                finish("Allow Speech Recognition in Settings to dictate.")
                return
            }
            guard let local = SFSpeechRecognizer(locale: Locale.current),
                local.supportsOnDeviceRecognition, local.isAvailable
            else {
                finish("On-device dictation is unavailable for this language. You can still type.")
                return
            }
            let mic = await withCheckedContinuation { continuation in
                if #available(iOS 17.0, *) {
                    AVAudioApplication.requestRecordPermission {
                        continuation.resume(returning: $0)
                    }
                } else {
                    AVAudioSession.sharedInstance().requestRecordPermission {
                        continuation.resume(returning: $0)
                    }
                }
            }
            guard ticket == generation else { return }
            guard mic else {
                finish("Allow microphone access in Settings to dictate.")
                return
            }
            for _ in 0..<20 where UIApplication.shared.applicationState != .active {
                try? await Task.sleep(for: .milliseconds(100))
                guard ticket == generation else { return }
            }
            guard UIApplication.shared.applicationState == .active else {
                finish()
                return
            }
            guard sandrune_ios_heat_wait() == 0 else {
                finish("Dictation is paused until the device cools.")
                return
            }
            do { try begin(local, ticket: ticket) } catch {
                finish("Couldn't start the microphone. Check your audio input and try again.")
            }
        }
    }

    private func begin(_ local: SFSpeechRecognizer, ticket: UUID) throws {
        let session = AVAudioSession.sharedInstance()
        oldSession = (session.category, session.mode, session.categoryOptions)
        try session.setCategory(.record, mode: .measurement, options: [])
        try session.setActive(true)
        activated = true
        let audio = AVAudioEngine()
        engine = audio
        let node = audio.inputNode
        let format = node.outputFormat(forBus: 0)
        guard session.isInputAvailable, format.sampleRate > 0, format.channelCount > 0 else {
            throw CocoaError(.featureUnsupported)
        }
        let req = SFSpeechAudioBufferRecognitionRequest()
        req.requiresOnDeviceRecognition = true
        req.shouldReportPartialResults = true
        req.addsPunctuation = true
        req.taskHint = .dictation
        request = req
        recognizer = local
        recognition = local.recognitionTask(with: req) { [weak self] result, error in
            let text = result?.bestTranscription.formattedString
            let done = result?.isFinal ?? false
            let failed = error != nil
            DispatchQueue.main.async { [weak self] in
                guard let self, self.generation == ticket, self.busy else { return }
                if let text {
                    self.draft.replace(text)
                    self.commit?(self.draft.text)
                }
                if done || failed {
                    self.finish(
                        failed
                            ? "Dictation interrupted. Your draft is still here."
                            : (self.draft.words.isEmpty ? "No speech recognized. Try again." : nil))
                }
            }
        }
        node.installTap(onBus: 0, bufferSize: 1024, format: format) { [weak req] buffer, _ in
            req?.append(buffer)
        }
        installed = true
        audio.prepare()
        try audio.start()
        state = .listening
        observeChanges(ticket)
        timer = Task { [weak self] in
            try? await Task.sleep(for: .seconds(55))
            guard !Task.isCancelled, self?.generation == ticket else { return }
            self?.stop()
        }
    }

    private func observeChanges(_ ticket: UUID) {
        for event in [
            AVAudioSession.interruptionNotification, AVAudioSession.routeChangeNotification,
            AVAudioSession.mediaServicesWereResetNotification,
            UIApplication.didReceiveMemoryWarningNotification,
            ProcessInfo.thermalStateDidChangeNotification,
        ] {
            let observer = NotificationCenter.default.addObserver(
                forName: event, object: nil, queue: .main
            ) { [weak self] notification in
                if event == ProcessInfo.thermalStateDidChangeNotification
                    && sandrune_ios_heat_wait() == 0
                {
                    return
                }
                if event == AVAudioSession.routeChangeNotification,
                    let raw = notification.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt,
                    raw == AVAudioSession.RouteChangeReason.categoryChange.rawValue
                {
                    return
                }
                DispatchQueue.main.async { [weak self] in
                    guard let self, self.generation == ticket, self.state == .listening else {
                        return
                    }
                    self.finish("Dictation interrupted. Your draft is still here.")
                }
            }
            observers.append(observer)
        }
    }

    private func releaseMicrophone() {
        for observer in observers { NotificationCenter.default.removeObserver(observer) }
        observers.removeAll()
        if let audio = engine {
            audio.stop()
            if installed { audio.inputNode.removeTap(onBus: 0) }
        }
        installed = false
        engine = nil
        request?.endAudio()
        request = nil
        let session = AVAudioSession.sharedInstance()
        if activated { try? session.setActive(false, options: .notifyOthersOnDeactivation) }
        activated = false
        if let (category, mode, options) = oldSession {
            do {
                try session.setCategory(category, mode: mode, options: options)
            } catch {
                NSLog("[SandRunes] audio session category restore failed (code=%ld)", (error as NSError).code)
            }
        }
        oldSession = nil
    }

    func stop() {
        guard state == .listening else { return }
        state = .finishing
        timer?.cancel()
        releaseMicrophone()
        recognition?.finish()
        let ticket = generation
        timer = Task { [weak self] in
            try? await Task.sleep(for: .seconds(2))
            guard !Task.isCancelled, let self, self.generation == ticket else { return }
            self.finish(self.draft.words.isEmpty ? "No speech recognized. Try again." : nil)
        }
    }

    func cancel() {
        guard busy else { return }
        let original = draft.original
        let restore = commit
        finish()
        restore?(original)
    }

    private func finish(_ reason: String? = nil) {
        generation = UUID()
        timer?.cancel()
        timer = nil
        releaseMicrophone()
        recognition?.cancel()
        recognition = nil
        recognizer = nil
        draft = DictationDraft("")
        commit = nil
        message = reason
        state = .idle
    }
}

#endif
