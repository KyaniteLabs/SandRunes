package tech.kyanitelabs.sandrune.ui

import androidx.compose.runtime.Immutable
import java.io.Closeable
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.json.JSONObject
import tech.kyanitelabs.sandrune.SandruneEngine

/**
 * Primary navigation tabs for SandRunes Android.
 */
enum class SandruneMobileTab(val title: String) {
    CHAT("Chat"),
    SILICON("Silicon"),
    MODELS("Models")
}

/**
 * Parsed snapshot of the JSON payload returned by `SandruneEngine.queryMemoryInfo()`.
 */
@Immutable
data class AndroidMemorySnapshot(
    val ok: Boolean = false,
    val memTotalMiB: Long = 0L,
    val memAvailableMiB: Long = 0L,
    val minHeadroomMiB: Long = 512L,
    val lowMemory: Boolean = false
) {
    val usedFraction: Float
        get() {
            if (memTotalMiB <= 0L) return 0f
            val used = (memTotalMiB - memAvailableMiB).coerceAtLeast(0L)
            return (used.toFloat() / memTotalMiB.toFloat()).coerceIn(0f, 1f)
        }

    companion object {
        fun parse(rawJson: String): AndroidMemorySnapshot {
            return runCatching {
                val obj = JSONObject(rawJson)
                AndroidMemorySnapshot(
                    ok = obj.optBoolean("ok", false),
                    memTotalMiB = obj.optLong("mem_total_mib", 0L),
                    memAvailableMiB = obj.optLong("mem_available_mib", 0L),
                    minHeadroomMiB = obj.optLong("min_headroom_mib", 512L),
                    lowMemory = obj.optBoolean("low_memory", false)
                )
            }.getOrDefault(AndroidMemorySnapshot())
        }
    }
}

@Immutable
data class ModelCatalogEntry(
    val id: String,
    val name: String,
    val parameterScale: String,
    val quantFormat: String,
    val sizeGiB: Float,
    val filePath: String? = null
) {
    companion object {
        val sampleCatalog: List<ModelCatalogEntry> = listOf(
            ModelCatalogEntry("qwen3-4b-q4_k", "Qwen3", "4B", "Q4_K", 2.3f),
            ModelCatalogEntry("bonsai-27b-q1_0", "Bonsai", "27B", "Q1_0", 3.5f),
            ModelCatalogEntry("qwen4-35b-a3b-q3_k", "Qwen4", "35B-A3B", "Q3_K", 15.0f)
        )
    }
}

enum class ChatRole {
    USER,
    ASSISTANT,
    SYSTEM
}

@Immutable
data class ChatMessage(
    val id: Long,
    val role: ChatRole,
    val content: String,
    val tokensPerSecond: Float? = null
)

@Immutable
data class SiliconKernelRecord(
    val id: String,
    val kernelName: String,
    val bandwidthGBs: Float?,
    val roofPercent: Float?,
    val dramReferenceGBs: Float? = null,
    val isSLCCacheAssisted: Boolean = false
) {
    companion object {
        val defaultAndroidRecords: List<SiliconKernelRecord> = listOf(
            SiliconKernelRecord(
                id = "vk-f16",
                kernelName = "f16",
                bandwidthGBs = 84.6f,
                roofPercent = 99.7f,
                dramReferenceGBs = 84.9f,
                isSLCCacheAssisted = false
            ),
            SiliconKernelRecord(
                id = "vk-q4_0-slc",
                kernelName = "q4_0",
                bandwidthGBs = 110.3f,
                roofPercent = null,
                dramReferenceGBs = 106.5f,
                isSLCCacheAssisted = true
            ),
            SiliconKernelRecord(
                id = "cpu-q8_0",
                kernelName = "q8_0",
                bandwidthGBs = 84.4f,
                roofPercent = 99.4f,
                dramReferenceGBs = 84.9f,
                isSLCCacheAssisted = false
            )
        )
    }
}

@Immutable
data class SandruneUiState(
    val activeTab: SandruneMobileTab = SandruneMobileTab.SILICON,
    val themeMode: SilicaThemeMode = SilicaThemeMode.SYSTEM,
    val waveModeIndex: Int = 1,
    val deviceName: String = "Android Vulkan 1.4",
    val backend: AndroidBackendType = AndroidBackendType.VULKAN_1_4,
    val kernelRecords: List<SiliconKernelRecord> = SiliconKernelRecord.defaultAndroidRecords,
    val selectedKernelIndex: Int = 0,
    val models: List<ModelCatalogEntry> = ModelCatalogEntry.sampleCatalog,
    val selectedModelId: String = ModelCatalogEntry.sampleCatalog.first().id,
    val loadedModelId: String? = null,
    val isLoadingModel: Boolean = false,
    val isGenerating: Boolean = false,
    val contextSize: Int = 2048,
    val gpuLayers: Int = 99,
    val maxTokens: Int = 256,
    val lastTokensPerSecond: Float? = null,
    val memorySnapshot: AndroidMemorySnapshot = AndroidMemorySnapshot(),
    val statusError: String? = null,
    val promptDraft: String = "",
    val messages: List<ChatMessage> = emptyList()
) {
    val activeKernel: SiliconKernelRecord
        get() = kernelRecords.getOrElse(selectedKernelIndex) {
            kernelRecords.firstOrNull() ?: SiliconKernelRecord(
                id = "fallback",
                kernelName = "q4_K",
                roofPercent = null,
                bandwidthGBs = null,
                dramReferenceGBs = null,
                isSLCCacheAssisted = false
            )
        }

    val loadedModel: ModelCatalogEntry?
        get() = models.firstOrNull { it.id == loadedModelId }

    val roofMetrics: SiliconRoofMetrics
        get() {
            val rec = activeKernel
            return SiliconRoofMetrics(
                deviceName = deviceName,
                kernelName = rec.kernelName,
                backend = backend,
                roofPercent = rec.roofPercent,
                bandwidthGBs = rec.bandwidthGBs,
                dramReferenceGBs = rec.dramReferenceGBs,
                tokensPerSecond = lastTokensPerSecond,
                isSLCCacheAssisted = rec.isSLCCacheAssisted
            )
        }
}

/**
 * Thread-safe bridge controller wrapping the existing `SandruneEngine` JNI API.
 * Preserves 100% of `SandruneEngine` contracts without modifying JNI signatures.
 */
class SandruneEngineController : Closeable {
    private var activeEngine: SandruneEngine? = null
    private var disposed: Boolean = false
    private val lock = Any()
    private val lifecycleMutex = Mutex()

    val isLoaded: Boolean
        get() = synchronized(lock) { activeEngine?.isOpen == true }

    suspend fun queryMemory(): AndroidMemorySnapshot = withContext(Dispatchers.IO) {
        val raw = runCatching {
            val existing = synchronized(lock) { activeEngine }
            if (existing != null && existing.isOpen) {
                existing.getMemoryInfo()
            } else {
                SandruneEngine.queryMemoryInfo()
            }
        }.getOrNull()
        if (raw != null) AndroidMemorySnapshot.parse(raw) else AndroidMemorySnapshot()
    }

    suspend fun loadModel(
        modelPath: String,
        nCtx: Int = 2048,
        nGpuLayers: Int = 99,
        engramPath: String? = null
    ): Result<AndroidMemorySnapshot> = lifecycleMutex.withLock {
        withContext(Dispatchers.IO) {
            runCatching {
                if (synchronized(lock) { disposed }) {
                    throw IllegalStateException("SandruneEngineController has been closed")
                }
                closeModelSync()
                val opened = SandruneEngine.open(
                    modelPath = modelPath,
                    nCtx = nCtx,
                    nGpuLayers = nGpuLayers,
                    engramPath = engramPath
                )
                val toClose = synchronized(lock) {
                    if (disposed) {
                        opened
                    } else {
                        val prev = activeEngine
                        activeEngine = opened
                        prev
                    }
                }
                toClose?.close()
                if (toClose === opened) {
                    throw IllegalStateException("SandruneEngineController has been closed")
                }
                AndroidMemorySnapshot.parse(opened.getMemoryInfo())
            }
        }
    }

    suspend fun generate(prompt: String, maxTokens: Int = 256): Result<String> = withContext(Dispatchers.IO) {
        runCatching {
            val engine = synchronized(lock) { activeEngine }
                ?: throw IllegalStateException("No GGUF model is currently loaded")
            engine.generate(prompt = prompt, maxTokens = maxTokens)
        }
    }

    suspend fun unloadModel() = lifecycleMutex.withLock {
        withContext(Dispatchers.IO) {
            closeModelSync()
        }
    }

    override fun close() {
        val previous = synchronized(lock) {
            disposed = true
            val cur = activeEngine
            activeEngine = null
            cur
        }
        previous?.close()
    }

    private fun closeModelSync() {
        val previous = synchronized(lock) {
            val cur = activeEngine
            activeEngine = null
            cur
        }
        previous?.close()
    }
}
