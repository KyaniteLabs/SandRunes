package tech.kyanitelabs.sandrune.ui

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.input.TextFieldValue

internal class LocalSpeechDictation(
    private val context: Context,
    private val update: (TextFieldValue) -> Unit
) {
    private val handler = Handler(Looper.getMainLooper())
    private var finalizeTimeout: Runnable? = null
    private val denied = "Allow microphone access in Settings to dictate locally."
    private var generation = 0L
    private var activeSessionId by mutableStateOf<Long?>(null)
    private var permissionSession: Long? = null
    private var pendingStart: Long? = null
    private var resumed = false
    private var originalDraft = TextFieldValue()
    private var recognizer: SpeechRecognizer? = null
    private var focus: AudioFocusRequest? = null
    private val audio = context.getSystemService(AudioManager::class.java)
    private val unavailable = "Install an offline speech language pack on Android 12 or newer."
    val active get() = activeSessionId != null
    var status by mutableStateOf("")
        private set

    fun start(draft: TextFieldValue, requestPermission: () -> Unit) {
        if (!resumed || active || permissionSession != null) return
        if (Build.VERSION.SDK_INT < 31 ||
            !runCatching { SpeechRecognizer.isOnDeviceRecognitionAvailable(context) }.getOrDefault(false)
        ) {
            status = unavailable
            return
        }
        val sessionId = ++generation
        activeSessionId = sessionId
        originalDraft = draft
        if (context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            permissionSession = sessionId
            runCatching { requestPermission() }.onFailure { permissionResult(false) }
        } else {
            listen(sessionId)
        }
    }

    fun permissionResult(granted: Boolean) {
        val sessionId = permissionSession ?: return
        permissionSession = null
        if (sessionId != activeSessionId) return
        if (!granted) {
            interrupt(denied)
        } else if (resumed) {
            listen(sessionId)
        } else {
            pendingStart = sessionId
        }
    }

    fun resume() {
        resumed = true
        val sessionId = pendingStart ?: return
        pendingStart = null
        if (sessionId == activeSessionId) listen(sessionId)
    }

    fun pause() {
        resumed = false
        // The system permission dialog itself pauses the host before capture begins.
        if (permissionSession == null) interrupt()
    }

    fun stop() {
        val sessionId = activeSessionId ?: return
        val local = recognizer ?: return interrupt()
        if (finalizeTimeout != null) return
        status = "Finishing dictation..."
        val timeout = Runnable {
            if (sessionId == activeSessionId) interrupt("Timed out waiting for final speech.")
        }
        finalizeTimeout = timeout
        handler.postDelayed(timeout, 3000L)
        runCatching { local.stopListening() }.onFailure {
            if (sessionId == activeSessionId) interrupt("Could not finish dictation.")
        }
    }

    fun interrupt(message: String = "") {
        activeSessionId = null
        finalizeTimeout?.let { handler.removeCallbacks(it) }
        finalizeTimeout = null
        pendingStart = null
        status = message
        val old = recognizer
        recognizer = null
        runCatching { old?.cancel() }
        runCatching { old?.destroy() }
        val previousFocus = focus
        focus = null
        previousFocus?.let { runCatching { audio?.abandonAudioFocusRequest(it) } }
    }

    fun cancel() {
        if (!active) return
        interrupt()
        update(originalDraft)
    }

    private fun listen(sessionId: Long) {
        if (Build.VERSION.SDK_INT < 31 || sessionId != activeSessionId) return
        try {
            val request = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT)
                .setOnAudioFocusChangeListener { change ->
                    if (sessionId == activeSessionId && change < 0) interrupt()
                }.build()
            focus = request
            if (audio?.requestAudioFocus(request) != AudioManager.AUDIOFOCUS_REQUEST_GRANTED) {
                interrupt("Microphone busy. Try again when audio is available.")
                return
            }
            val local = SpeechRecognizer.createOnDeviceSpeechRecognizer(context)
            recognizer = local
            local.setRecognitionListener(object : RecognitionListener {
                private val finalizedSegments = mutableListOf<String>()

                private fun receive(results: Bundle?, final: Boolean) {
                    if (!acceptSpeechResult(sessionId, activeSessionId, finalizeTimeout != null, final)) return
                    val text = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()
                    if (!text.isNullOrBlank()) {
                        if (final) finalizedSegments.add(text)
                        val merged = mergeDraftAndTranscript(
                            originalDraft.text, finalizedSegments, if (final) "" else text
                        )
                        update(TextFieldValue(merged, TextRange(merged.length)))
                    }
                    if (final) interrupt()
                }

                override fun onPartialResults(partialResults: Bundle?) = receive(partialResults, false)
                override fun onResults(results: Bundle?) = receive(results, true)
                override fun onError(error: Int) {
                    if (sessionId != activeSessionId) return
                    interrupt(when (error) {
                        SpeechRecognizer.ERROR_NO_MATCH, SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "No speech detected."
                        SpeechRecognizer.ERROR_AUDIO -> "Check microphone access."
                        SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> denied
                        SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> "Speech recognizer busy. Try again."
                        SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED,
                        SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE -> unavailable
                        else -> "Local recognition interrupted. Try again."
                    })
                }
                override fun onReadyForSpeech(params: Bundle?) = Unit
                override fun onBeginningOfSpeech() = Unit
                override fun onRmsChanged(rmsdB: Float) = Unit
                override fun onBufferReceived(buffer: ByteArray?) = Unit
                override fun onEndOfSpeech() = Unit
                override fun onEvent(eventType: Int, params: Bundle?) = Unit
            })
            status = "Listening locally"
            local.startListening(Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
                putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            })
        } catch (_: SecurityException) {
            interrupt(denied)
        } catch (_: RuntimeException) {
            interrupt(unavailable)
        }
    }
}
