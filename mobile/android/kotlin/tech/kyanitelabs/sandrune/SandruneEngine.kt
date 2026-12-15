package tech.kyanitelabs.sandrune

import java.io.Closeable
import java.util.concurrent.atomic.AtomicLong

/**
 * Kotlin wrapper around Sandrune's native Android arm64-v8a Vulkan JNI bridge.
 */
class SandruneEngine private constructor(handle: Long) : Closeable {
    private val handleRef = AtomicLong(handle)

    val isOpen: Boolean
        get() = handleRef.get() > 0L

    fun generate(prompt: String, maxTokens: Int = 128): String {
        require(maxTokens in 1..16384) { "maxTokens must be in [1, 16384], got $maxTokens" }
        val h = handleRef.get()
        check(h > 0L) { "SandruneEngine handle is closed" }
        return nativeGenerate(h, prompt, maxTokens)
    }

    fun getMemoryInfo(): String = nativeGetMemoryInfo()

    override fun close() {
        val h = handleRef.getAndSet(0L)
        if (h > 0L) {
            nativeFree(h)
        }
    }

    private external fun nativeInit(
        modelPath: String,
        nCtx: Int,
        nGpuLayers: Int,
        engramPath: String?
    ): Long

    private external fun nativeGenerate(
        handle: Long,
        prompt: String,
        maxTokens: Int
    ): String

    private external fun nativeGetMemoryInfo(): String

    private external fun nativeFree(handle: Long)

    companion object {
        init {
            System.loadLibrary("sandrune_jni")
        }

        fun open(
            modelPath: String,
            nCtx: Int = 2048,
            nGpuLayers: Int = 99,
            engramPath: String? = null
        ): SandruneEngine {
            require(modelPath.isNotBlank()) { "modelPath must not be blank" }
            require(nCtx in 64..131072) { "nCtx must be in [64, 131072], got $nCtx" }
            require(nGpuLayers in 0..1024) { "nGpuLayers must be in [0, 1024], got $nGpuLayers" }
            val probe = SandruneEngine(0L)
            val handle = probe.nativeInit(modelPath, nCtx, nGpuLayers, engramPath)
            check(handle > 0L) { "nativeInit failed to open Sandrune model" }
            return SandruneEngine(handle)
        }

        fun queryMemoryInfo(): String = SandruneEngine(0L).nativeGetMemoryInfo()
    }
}
