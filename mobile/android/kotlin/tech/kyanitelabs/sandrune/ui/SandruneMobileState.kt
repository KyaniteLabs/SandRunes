package tech.kyanitelabs.sandrune.ui

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import androidx.compose.runtime.Immutable
import java.io.Closeable
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStream
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.Locale
import kotlin.coroutines.coroutineContext
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.isActive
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

    fun withImportedModel(entry: ModelCatalogEntry): SandruneUiState {
        val updatedModels = if (models.any { it.id == entry.id }) {
            models.map { if (it.id == entry.id) entry else it }
        } else {
            listOf(entry) + models
        }
        return copy(
            models = updatedModels,
            selectedModelId = entry.id,
            statusError = null
        )
    }

    fun withPersistedModels(persisted: List<ModelCatalogEntry>): SandruneUiState {
        if (persisted.isEmpty()) return this
        val existingIds = models.mapTo(HashSet()) { it.id }
        val missing = persisted.filter { existingIds.add(it.id) }
        if (missing.isEmpty()) return this
        return copy(models = missing + models)
    }
}

private const val IMPORTED_MODELS_DIR_NAME = "sandrune_models"
private const val IMPORT_COPY_BUFFER_BYTES = 65536

/**
 * Validates that [header] begins with the canonical 4-byte ASCII `GGUF` magic (`0x47 0x47 0x55 0x46`).
 */
fun validateGgufMagic(header: ByteArray): Boolean {
    return header.size >= 4 &&
        header[0] == 0x47.toByte() &&
        header[1] == 0x47.toByte() &&
        header[2] == 0x55.toByte() &&
        header[3] == 0x46.toByte()
}

/**
 * Validates and sanitizes an imported GGUF display name, failing closed on traversal,
 * path separators, control characters, hidden names, or non-`.gguf` extensions.
 */
fun sanitizeImportedFilename(raw: String): String {
    if (raw.any { it.code < 0x20 || it.code == 0x7F }) {
        throw IllegalArgumentException("Invalid filename: control characters are not allowed.")
    }
    val trimmed = raw.trim()
    if (trimmed.isEmpty() || trimmed == "." || trimmed == ".." || trimmed.startsWith(".")) {
        throw IllegalArgumentException("Invalid filename: must not be empty or hidden.")
    }
    if (trimmed.contains("..") || trimmed.contains('/') || trimmed.contains('\\')) {
        throw IllegalArgumentException("Invalid filename: path separators and traversal are not allowed.")
    }
    if (!trimmed.lowercase(Locale.US).endsWith(".gguf")) {
        throw IllegalArgumentException("Unsupported model file '$trimmed'. Select a .gguf file.")
    }
    val rawStem = trimmed.substring(0, trimmed.length - 5)
    if (rawStem.isEmpty()) {
        throw IllegalArgumentException("Invalid filename: stem before .gguf is empty.")
    }
    val sb = StringBuilder(rawStem.length)
    for (ch in rawStem) {
        val isSafe =
            (ch in '0'..'9') ||
            (ch in 'A'..'Z') ||
            (ch in 'a'..'z') ||
            ch == '.' || ch == '_' || ch == '-'
        sb.append(if (isSafe) ch else '_')
    }
    val cleanStem = sb.toString().trim('.', '_')
    if (cleanStem.isEmpty() || cleanStem.contains("..")) {
        throw IllegalArgumentException("Invalid filename: sanitized stem is invalid.")
    }
    return "$cleanStem.gguf"
}

/**
 * Copies a GGUF stream atomically into [modelsDir], verifying the 4-byte `GGUF` magic header
 * before moving into place, rejecting replacement of an actively loaded model, checking
 * [isActiveCheck] for cancellation during streaming, and cleaning any temporary file on error.
 */
fun importModelStreamToDirectory(
    inputStream: InputStream,
    rawDisplayName: String,
    modelsDir: File,
    loadedModelId: String? = null,
    isActiveCheck: () -> Boolean = { true }
): ModelCatalogEntry {
    val sanitizedName = sanitizeImportedFilename(rawDisplayName)
    val targetId = "local-${sanitizedName.lowercase(Locale.US)}"
    if (loadedModelId != null && loadedModelId == targetId) {
        throw IllegalStateException("Unload the currently loaded model before replacing $sanitizedName.")
    }
    if (!isActiveCheck()) {
        throw CancellationException("Model import cancelled.")
    }
    if (!modelsDir.exists() && !modelsDir.mkdirs()) {
        throw IllegalStateException("Unable to create models directory: ${modelsDir.absolutePath}")
    }
    val canonicalDir = modelsDir.canonicalFile
    val destFile = File(canonicalDir, sanitizedName)
    val expectedPrefix = canonicalDir.path.let { if (it.endsWith(File.separator)) it else it + File.separator }
    if (!destFile.canonicalPath.startsWith(expectedPrefix)) {
        throw IllegalArgumentException("Invalid filename: resolved path escapes models directory.")
    }

    val header = ByteArray(4)
    var headerRead = 0
    while (headerRead < 4) {
        if (!isActiveCheck()) {
            throw CancellationException("Model import cancelled.")
        }
        val n = inputStream.read(header, headerRead, 4 - headerRead)
        if (n < 0) break
        headerRead += n
    }
    if (headerRead < 4 || !validateGgufMagic(header)) {
        throw IllegalArgumentException("Invalid GGUF file: missing GGUF magic header.")
    }

    val tmpFile = File.createTempFile(".import_", ".gguf.tmp", canonicalDir)
    try {
        FileOutputStream(tmpFile).use { fos ->
            fos.write(header, 0, 4)
            val buffer = ByteArray(IMPORT_COPY_BUFFER_BYTES)
            while (true) {
                if (!isActiveCheck()) {
                    throw CancellationException("Model import cancelled.")
                }
                val read = inputStream.read(buffer)
                if (read < 0) break
                if (read > 0) {
                    fos.write(buffer, 0, read)
                }
            }
            fos.flush()
            fos.fd.sync()
        }

        if (!isActiveCheck()) {
            throw CancellationException("Model import cancelled.")
        }

        try {
            Files.move(
                tmpFile.toPath(),
                destFile.toPath(),
                StandardCopyOption.REPLACE_EXISTING,
                StandardCopyOption.ATOMIC_MOVE
            )
        } catch (_: AtomicMoveNotSupportedException) {
            // Preserve any existing model file across a non-atomic move via backup + rollback.
            val backupFile = File(canonicalDir, ".${destFile.name}.bak")
            val hadExisting = destFile.exists()
            if (backupFile.exists() && !backupFile.delete()) {
                throw IllegalStateException("Unable to clear stale backup file: ${backupFile.name}")
            }
            if (hadExisting) {
                Files.move(destFile.toPath(), backupFile.toPath(), StandardCopyOption.REPLACE_EXISTING)
            }
            try {
                Files.move(tmpFile.toPath(), destFile.toPath(), StandardCopyOption.REPLACE_EXISTING)
                if (hadExisting && backupFile.exists() && !backupFile.delete()) {
                    throw IllegalStateException("Imported ${destFile.name} but failed to remove backup ${backupFile.name}")
                }
            } catch (moveErr: Throwable) {
                if (hadExisting && backupFile.exists()) {
                    // Restore backup even if a partial/0-byte destFile was created before failure.
                    val restoreResult = runCatching {
                        Files.move(backupFile.toPath(), destFile.toPath(), StandardCopyOption.REPLACE_EXISTING)
                    }
                    restoreResult.exceptionOrNull()?.let { restoreErr ->
                        moveErr.addSuppressed(
                            IllegalStateException(
                                "Rollback failed restoring ${backupFile.name} -> ${destFile.name}: ${restoreErr.message}",
                                restoreErr
                            )
                        )
                    }
                }
                throw moveErr
            }
        }
    } catch (t: Throwable) {
        tmpFile.delete()
        throw t
    }

    val stem = sanitizedName.substring(0, sanitizedName.length - 5)
    val sizeGiB = (destFile.length().toDouble() / (1024.0 * 1024.0 * 1024.0)).toFloat()
    return ModelCatalogEntry(
        id = targetId,
        name = stem,
        parameterScale = "Local",
        quantFormat = "GGUF",
        sizeGiB = sizeGiB,
        filePath = destFile.absolutePath
    )
}

/**
 * Discovers previously imported regular `.gguf` files inside [modelsDir] with valid `GGUF` magic.
 * Ignores symbolic links, hidden/temporary files, and corrupt files.
 */
fun discoverImportedModels(modelsDir: File): List<ModelCatalogEntry> {
    if (!modelsDir.exists() || !modelsDir.isDirectory) return emptyList()
    val canonicalDir = modelsDir.canonicalFile
    val expectedPrefix = canonicalDir.path.let { if (it.endsWith(File.separator)) it else it + File.separator }
    // Startup recovery: restore orphaned .<name>.gguf.bak backups left by an interrupted non-atomic replace.
    val initialEntries = canonicalDir.listFiles().orEmpty()
    for (bak in initialEntries) {
        val bname = bak.name
        if (!bname.startsWith(".") || !bname.endsWith(".bak") || bname.length <= 5) continue
        if (Files.isSymbolicLink(bak.toPath()) || !bak.isFile) continue
        val targetName = bname.substring(1, bname.length - 4)
        if (!targetName.lowercase(Locale.US).endsWith(".gguf")) continue
        val targetFile = File(canonicalDir, targetName)
        if (!targetFile.canonicalPath.startsWith(expectedPrefix)) continue
        if (!targetFile.exists() || targetFile.length() == 0L) {
            runCatching {
                Files.move(bak.toPath(), targetFile.toPath(), StandardCopyOption.REPLACE_EXISTING)
            }
        }
    }
    val candidates = canonicalDir.listFiles()?.sortedBy { it.name.lowercase(Locale.US) }.orEmpty()
    val discovered = ArrayList<ModelCatalogEntry>()
    val seenIds = HashSet<String>()
    for (file in candidates) {
        val name = file.name
        if (name.startsWith(".") || !name.lowercase(Locale.US).endsWith(".gguf")) continue
        if (Files.isSymbolicLink(file.toPath()) || !file.isFile) continue
        if (!file.canonicalPath.startsWith(expectedPrefix)) continue
        val header = ByteArray(4)
        val headerRead = runCatching {
            FileInputStream(file).use { fis ->
                var total = 0
                while (total < 4) {
                    val n = fis.read(header, total, 4 - total)
                    if (n < 0) break
                    total += n
                }
                total
            }
        }.getOrDefault(0)
        if (headerRead < 4 || !validateGgufMagic(header)) continue
        val stem = name.substring(0, name.length - 5)
        val entryId = "local-${name.lowercase(Locale.US)}"
        if (!seenIds.add(entryId)) continue
        val sizeGiB = (file.length().toDouble() / (1024.0 * 1024.0 * 1024.0)).toFloat()
        discovered.add(
            ModelCatalogEntry(
                id = entryId,
                name = stem,
                parameterScale = "Local",
                quantFormat = "GGUF",
                sizeGiB = sizeGiB,
                filePath = file.absolutePath
            )
        )
    }
    return discovered
}

/**
 * Scans app-private `filesDir/sandrune_models` on `Dispatchers.IO` to restore persisted local GGUFs.
 */
suspend fun loadPersistedModels(context: Context): List<ModelCatalogEntry> = withContext(Dispatchers.IO) {
    runCatching {
        discoverImportedModels(File(context.filesDir, IMPORTED_MODELS_DIR_NAME))
    }.getOrDefault(emptyList())
}

private fun resolveDocumentDisplayName(context: Context, uri: Uri): String {
    context.contentResolver.query(
        uri,
        arrayOf(OpenableColumns.DISPLAY_NAME),
        null,
        null,
        null
    )?.use { cursor ->
        val nameIdx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
        if (nameIdx >= 0 && cursor.moveToFirst()) {
            val displayName = cursor.getString(nameIdx)
            if (!displayName.isNullOrBlank()) {
                return displayName
            }
        }
    }
    val segment = uri.lastPathSegment
    if (!segment.isNullOrBlank()) {
        if (segment.contains("..")) {
            throw IllegalArgumentException("Invalid filename: path traversal is not allowed.")
        }
        return segment.substringAfterLast('/').substringAfterLast(':')
    }
    throw IllegalArgumentException("Could not resolve filename for selected GGUF document.")
}

/**
 * Copies a document picked via SAF `OpenDocument` into app-private `filesDir/sandrune_models`
 * atomically after verifying `.gguf` filename safety, non-collision with [loadedModelId],
 * and 4-byte `GGUF` magic bytes. Rethrows [CancellationException] cooperatively.
 */
suspend fun importLocalModel(
    context: Context,
    uri: Uri,
    loadedModelId: String? = null
): Result<ModelCatalogEntry> = withContext(Dispatchers.IO) {
    try {
        val displayName = resolveDocumentDisplayName(context, uri)
        val sanitizedName = sanitizeImportedFilename(displayName)
        val targetId = "local-${sanitizedName.lowercase(Locale.US)}"
        if (loadedModelId != null && loadedModelId == targetId) {
            throw IllegalStateException("Unload the currently loaded model before replacing $sanitizedName.")
        }
        val modelsDir = File(context.filesDir, IMPORTED_MODELS_DIR_NAME)
        val stream = context.contentResolver.openInputStream(uri)
            ?: throw IllegalStateException("Unable to open selected GGUF document stream.")
        val entry = stream.use { input ->
            importModelStreamToDirectory(
                inputStream = input,
                rawDisplayName = displayName,
                modelsDir = modelsDir,
                loadedModelId = loadedModelId,
                isActiveCheck = { coroutineContext.isActive }
            )
        }
        Result.success(entry)
    } catch (ce: CancellationException) {
        throw ce
    } catch (t: Throwable) {
        Result.failure(t)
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

internal fun mergeDraftAndTranscript(
    originalDraft: String,
    finalizedSegments: List<String>,
    activeInterim: String
): String {
    val tail = (finalizedSegments + activeInterim).map { it.trim() }.filter { it.isNotEmpty() }.joinToString(" ")
    val separator = if (tail.isNotEmpty() && originalDraft.lastOrNull()?.isWhitespace() == false) " " else ""
    return originalDraft + separator + tail
}

internal fun acceptSpeechResult(sessionId: Long, activeSessionId: Long?, finishing: Boolean, final: Boolean) =
    sessionId == activeSessionId && (!finishing || final)
