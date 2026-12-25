package tech.kyanitelabs.sandrune.ui

import android.content.Context
import android.net.Uri
import android.os.Environment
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
            }.onFailure {
                System.err.println("[SandRunes] memory snapshot parse failed: ${it.javaClass.simpleName}")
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
    val filePath: String? = null,
    val engramPath: String? = null
) {
    companion object {
        val sampleCatalog: List<ModelCatalogEntry> = listOf(
            ModelCatalogEntry("qwen3-4b-q4_k", "Qwen3", "4B", "Q4_K", 2.3f),
            ModelCatalogEntry("bonsai-27b-q1_0", "Bonsai", "27B", "Q1_0", 3.5f),
            ModelCatalogEntry("qwen4-35b-a3b-q3_k", "Qwen4", "35B-A3B", "Q3_K", 15.0f)
        )
    }
}

enum class ZeroSwapVerdict(val code: String, val shortLabel: String) {
    FITS_IN_VRAM_ZERO_SWAP("FITS_IN_VRAM_ZERO_SWAP", "VRAM ZERO-SWAP"),
    FITS_HYBRID_OFFLOAD_ZERO_SWAP("FITS_HYBRID_OFFLOAD_ZERO_SWAP", "HYBRID ZERO-SWAP"),
    REJECTED_SWAP_THRASH_RISK("REJECTED_SWAP_THRASH_RISK", "SWAP RISK"),
    REJECTED_OOM_UNSAFE("REJECTED_OOM_UNSAFE", "OOM UNSAFE")
}

@Immutable
data class ZeroSwapEnvelope(
    val modelName: String,
    val quantFormat: String,
    val weightsGiB: Float,
    val kvGiB: Float,
    val scratchGiB: Float,
    val totalGiB: Float,
    val safeBudgetGiB: Float,
    val verdict: ZeroSwapVerdict
) {
    val fitsZeroSwap: Boolean
        get() = verdict == ZeroSwapVerdict.FITS_IN_VRAM_ZERO_SWAP || verdict == ZeroSwapVerdict.FITS_HYBRID_OFFLOAD_ZERO_SWAP
}

@Immutable
data class FleetPlanSummary(
    val executionMode: String,
    val tensorParallelAllowed: Boolean,
    val peerCount: Int,
    val weightsGiB: Float,
    val placementSummary: String,
    val isDemoCluster: Boolean
)

@Immutable
data class FailoverDrillSummary(
    val outcome: String,
    val droppedPeerName: String,
    val modeBefore: String,
    val modeAfter: String,
    val recoveryMs: Float,
    val duplicateReplies: Int,
    val fsmTrail: String
)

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
    val tokensPerSecond: Float? = null,
    val reasoningContent: String? = null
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
                id = "vk-local",
                kernelName = "Vulkan 1.4",
                bandwidthGBs = null,
                roofPercent = null,
                dramReferenceGBs = null,
                isSLCCacheAssisted = false
            )
        )
    }
}

@Immutable
data class SandruneUiState(
    val activeTab: SandruneMobileTab = SandruneMobileTab.CHAT,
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
    val contextSize: Int = 4096,
    val gpuLayers: Int = 99,
    val maxTokens: Int = 2048,
    val temperature: Float = 0.7f,
    val topP: Float = 0.9f,
    val kvQuant: String = "q4_0",
    val lastTokensPerSecond: Float? = null,
    val memorySnapshot: AndroidMemorySnapshot = AndroidMemorySnapshot(),
    val statusError: String? = null,
    val promptDraft: String = "",
    val messages: List<ChatMessage> = emptyList(),
    val selectedMeshPeer: tech.kyanitelabs.sandrune.MeshPeer? = null,
    val fleetPlan: FleetPlanSummary? = null,
    val failoverDrill: FailoverDrillSummary? = null,
    val meshPeers: List<tech.kyanitelabs.sandrune.MeshPeer> = emptyList(),
    val meshPeerTokens: Map<String, String> = emptyMap(),
    val streamingPreview: String = ""
) {
    val chatEligibleMeshPeers: List<tech.kyanitelabs.sandrune.MeshPeer>
        get() = meshPeers.filter { it.role != tech.kyanitelabs.sandrune.NodeRole.CLIENT_ONLY }

    val hasActiveInferenceTarget: Boolean
        get() = selectedMeshPeer != null || loadedModel != null
    val zeroSwapEnvelope: ZeroSwapEnvelope
        get() {
            val model = models.firstOrNull { it.id == selectedModelId } ?: models.firstOrNull()
            val weights = (model?.sizeGiB ?: 0f).coerceAtLeast(0f)
            val kvGiB = (contextSize / 8192f) * 0.44f
            val scratchGiB = 0.40f
            val totalGiB = weights + kvGiB + scratchGiB
            val safeBudgetGiB = if (memorySnapshot.ok && memorySnapshot.memAvailableMiB > 0L) {
                ((memorySnapshot.memAvailableMiB - memorySnapshot.minHeadroomMiB).coerceAtLeast(512L)) / 1024f
            } else {
                4.0f
            }
            val verdict = when {
                totalGiB <= safeBudgetGiB -> ZeroSwapVerdict.FITS_IN_VRAM_ZERO_SWAP
                totalGiB <= safeBudgetGiB * 1.15f -> ZeroSwapVerdict.REJECTED_SWAP_THRASH_RISK
                else -> ZeroSwapVerdict.REJECTED_OOM_UNSAFE
            }
            return ZeroSwapEnvelope(
                modelName = model?.name ?: "None",
                quantFormat = model?.quantFormat ?: "GGUF",
                weightsGiB = weights,
                kvGiB = kvGiB,
                scratchGiB = scratchGiB,
                totalGiB = totalGiB,
                safeBudgetGiB = safeBudgetGiB,
                verdict = verdict
            )
        }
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
        val persistedById = persisted.associateBy { it.id }
        val kept = models.mapNotNull { cur ->
            val updated = persistedById[cur.id]
            when {
                updated != null -> updated
                cur.id.startsWith("local-") && cur.id != loadedModelId -> null
                else -> cur
            }
        }
        val keptIds = kept.mapTo(HashSet()) { it.id }
        val added = persisted.filter { keptIds.add(it.id) }
        return copy(models = added + kept)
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
    val siblingEngram = resolveSiblingEngram(destFile)?.absolutePath
    return ModelCatalogEntry(
        id = targetId,
        name = stem,
        parameterScale = "Local",
        quantFormat = "GGUF",
        sizeGiB = sizeGiB,
        filePath = destFile.absolutePath,
        engramPath = siblingEngram
    )
}

fun sanitizeImportedEngramFilename(raw: String): String {
    if (raw.any { it.code < 0x20 || it.code == 0x7F }) {
        throw IllegalArgumentException("Invalid filename: control characters are not allowed.")
    }
    val trimmed = raw.trim()
    if (trimmed.isEmpty() || trimmed == "." || trimmed == ".." || trimmed.startsWith(".")) {
        throw IllegalArgumentException("Invalid filename: must not be empty or hidden.")
    }
    if (trimmed.contains("..") || trimmed.contains("/") || trimmed.contains("\\")) {
        throw IllegalArgumentException("Invalid filename: path separators and traversal are not allowed.")
    }
    if (!trimmed.lowercase(Locale.ROOT).endsWith(".keng")) {
        throw IllegalArgumentException("Invalid filename: expected a .keng engram file.")
    }
    return trimmed
}

fun deleteImportedModelFile(entry: ModelCatalogEntry, modelsDir: File, loadedModelId: String?): Boolean {
    if (loadedModelId == entry.id) {
        throw IllegalStateException("Unload ${entry.name} before deleting its local file.")
    }
    val path = entry.filePath ?: return false
    val canonicalRoot = modelsDir.canonicalFile
    val target = File(path).canonicalFile
    val prefix = canonicalRoot.path.let { if (it.endsWith(File.separator)) it else it + File.separator }
    if (!target.path.startsWith(prefix)) {
        throw IllegalArgumentException("Refused to delete file outside app models directory.")
    }
    return if (target.exists()) target.delete() else false
}

suspend fun importLocalEngram(
    context: Context,
    uri: Uri
): Result<File> = withContext(Dispatchers.IO) {
    runCatching {
        val rawName = resolveDocumentDisplayName(context, uri)
        val cleanName = sanitizeImportedEngramFilename(rawName)
        val modelsDir = File(context.filesDir, IMPORTED_MODELS_DIR_NAME).apply { mkdirs() }
        val destFile = File(modelsDir.canonicalFile, cleanName)
        val input = context.contentResolver.openInputStream(uri)
            ?: throw IllegalStateException("Unable to open selected .keng file.")
        input.use { stream ->
            FileOutputStream(destFile).use { fos ->
                stream.copyTo(fos, IMPORT_COPY_BUFFER_BYTES)
                fos.flush()
                fos.fd.sync()
            }
        }
        destFile
    }
}

fun parsePairingUri(raw: String): Triple<tech.kyanitelabs.sandrune.MeshPeer, String?, String> {
    val trimmed = raw.trim()
    val parsed = java.net.URI(trimmed)
    if (!"sandrunes".equals(parsed.scheme, ignoreCase = true) || !"pair".equals(parsed.host, ignoreCase = true)) {
        throw IllegalArgumentException("Expected sandrunes://pair?host=...&port=... URI.")
    }
    val params = mutableMapOf<String, String>()
    for (part in (parsed.rawQuery ?: "").split("&")) {
        if (part.isEmpty()) continue
        val eq = part.indexOf('=')
        if (eq > 0) {
            val k = java.net.URLDecoder.decode(part.substring(0, eq), "UTF-8").lowercase(Locale.ROOT)
            val v = java.net.URLDecoder.decode(part.substring(eq + 1), "UTF-8")
            params[k] = v
        }
    }
    val role = (params["role"] ?: "chat").lowercase(Locale.ROOT)
    if (role != "chat" && role != "admin") {
        throw IllegalArgumentException("Pairing role must be chat or admin.")
    }
    val scheme = tech.kyanitelabs.sandrune.SandruneMeshValidator.validateScheme(params["scheme"] ?: "http")
    val hostRaw = params["host"]?.trim().orEmpty()
    val (canonHost, transport) = tech.kyanitelabs.sandrune.SandruneMeshValidator.classifyHost(hostRaw)
    val port = (params["port"] ?: "8080").toIntOrNull()
        ?: throw IllegalArgumentException("Invalid pairing port.")
    if (port !in 1..65535) {
        throw IllegalArgumentException("Pairing port out of range.")
    }
    val label = params["name"]?.trim().orEmpty().ifEmpty { canonHost }
    val token = tech.kyanitelabs.sandrune.SandruneMeshValidator.validateToken(params["token"])
    val peer = tech.kyanitelabs.sandrune.MeshPeer(
        id = tech.kyanitelabs.sandrune.SandruneMeshValidator.peerId(canonHost, port),
        name = label,
        host = canonHost,
        port = port,
        scheme = scheme,
        transport = transport
    )
    return Triple(peer, token, role)
}

fun parseManualMeshEndpoint(address: String, name: String? = null, token: String? = null): Pair<tech.kyanitelabs.sandrune.MeshPeer, String?> {
    val trimmed = address.trim()
    if (trimmed.lowercase(Locale.ROOT).startsWith("sandrunes://")) {
        val (peer, tok, _) = parsePairingUri(trimmed)
        return peer to (tok ?: tech.kyanitelabs.sandrune.SandruneMeshValidator.validateToken(token))
    }
    val withScheme = if (trimmed.contains("://")) trimmed else "http://$trimmed"
    val uri = java.net.URI(withScheme)
    val scheme = tech.kyanitelabs.sandrune.SandruneMeshValidator.validateScheme(uri.scheme ?: "http")
    val rawHost = uri.host ?: throw IllegalArgumentException("Invalid host address.")
    val (canonHost, transport) = tech.kyanitelabs.sandrune.SandruneMeshValidator.classifyHost(rawHost)
    val port = if (uri.port > 0) uri.port else tech.kyanitelabs.sandrune.SandruneMeshValidator.DEFAULT_INFERENCE_PORT
    val label = name?.trim().orEmpty().ifEmpty { canonHost }
    val validTok = tech.kyanitelabs.sandrune.SandruneMeshValidator.validateToken(token)
    return tech.kyanitelabs.sandrune.MeshPeer(
        id = tech.kyanitelabs.sandrune.SandruneMeshValidator.peerId(canonHost, port),
        name = label,
        host = canonHost,
        port = port,
        scheme = scheme,
        transport = transport
    ) to validTok
}

/**
 * Resolves a non-symlink sibling `.keng` Engram v2 table alongside [modelFile] (matching stem first,
 * or a unique `.keng` file in the same directory).
 */
fun resolveSiblingEngram(modelFile: File): File? {
    val parent = modelFile.parentFile ?: return null
    if (!parent.exists() || !parent.isDirectory) return null
    val name = modelFile.name
    val stem = if (name.lowercase(Locale.US).endsWith(".gguf")) name.substring(0, name.length - 5) else name
    val exact = File(parent, "$stem.keng")
    if (exact.exists() && exact.isFile && !Files.isSymbolicLink(exact.toPath()) && exact.length() > 0L) {
        return exact
    }
    val kengFiles = parent.listFiles()
        ?.filter { f ->
            !f.name.startsWith(".") &&
                f.name.lowercase(Locale.US).endsWith(".keng") &&
                f.isFile &&
                !Files.isSymbolicLink(f.toPath()) &&
                f.length() > 0L
        }
        ?.sortedBy { it.name.lowercase(Locale.US) }
        .orEmpty()
    val ciMatch = kengFiles.firstOrNull { f ->
        f.name.substring(0, f.name.length - 5).equals(stem, ignoreCase = true)
    }
    return ciMatch ?: if (kengFiles.size == 1) kengFiles.first() else null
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
        val siblingEngram = resolveSiblingEngram(file)?.absolutePath
        discovered.add(
            ModelCatalogEntry(
                id = entryId,
                name = stem,
                parameterScale = "Local",
                quantFormat = "GGUF",
                sizeGiB = sizeGiB,
                filePath = file.absolutePath,
                engramPath = siblingEngram
            )
        )
    }
    return discovered
}

/**
 * Returns app-private and user-visible Documents/Downloads directories scanned for local GGUF models.
 */
fun defaultModelScanDirectories(context: Context): List<File> {
    val dirs = ArrayList<File>(6)
    dirs.add(File(context.filesDir, IMPORTED_MODELS_DIR_NAME))
    runCatching { context.getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS) }.getOrNull()?.let { dirs.add(it) }
    runCatching { context.getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS) }.getOrNull()?.let { dirs.add(it) }
    runCatching { Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS) }.getOrNull()?.let { dirs.add(it) }
    runCatching { Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOCUMENTS) }.getOrNull()?.let { dirs.add(it) }
    return dirs
}

/**
 * Scans app-private `filesDir/sandrune_models` AND user-visible Documents/Downloads on `Dispatchers.IO`,
 * deduplicating by canonical path and model id, and auto-attaching sibling `.keng` Engram v2 tables.
 */
suspend fun loadPersistedModels(context: Context): List<ModelCatalogEntry> = withContext(Dispatchers.IO) {
    val merged = ArrayList<ModelCatalogEntry>()
    val seenIds = HashSet<String>()
    val seenPaths = HashSet<String>()
    for (dir in defaultModelScanDirectories(context)) {
        val entries = runCatching { discoverImportedModels(dir) }
            .onFailure { err ->
                System.err.println("[SandRunes] model scan skipped (${dir.name}): ${err.javaClass.simpleName}")
            }
            .getOrDefault(emptyList())
        for (entry in entries) {
            val canon = entry.filePath?.let { runCatching { File(it).canonicalPath }.getOrNull() } ?: entry.id
            if (seenPaths.add(canon) && seenIds.add(entry.id)) {
                merged.add(entry)
            }
        }
    }
    merged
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

fun evaluateMobileFleetPlan(state: SandruneUiState, weightsGiB: Float? = null): FleetPlanSummary {
    val targetW = (weightsGiB ?: state.models.firstOrNull { it.id == state.selectedModelId }?.sizeGiB ?: 18f).coerceAtLeast(1f)
    val localBudget = state.zeroSwapEnvelope.safeBudgetGiB
    val mode = if (targetW <= localBudget) "route" else "split"
    val placement = if (mode == "route") {
        "${state.deviceName}: full model (L0-31)"
    } else {
        "laptop-16g: L0-34 -> steam-deck-16g: L35-63"
    }
    return FleetPlanSummary(
        executionMode = mode,
        tensorParallelAllowed = false,
        peerCount = 3,
        weightsGiB = targetW,
        placementSummary = placement,
        isDemoCluster = true
    )
}

fun evaluateMobileFailoverDrill(state: SandruneUiState, plan: FleetPlanSummary?): FailoverDrillSummary {
    val effectivePlan = plan ?: evaluateMobileFleetPlan(state)
    val recovered = effectivePlan.executionMode == "route" || effectivePlan.weightsGiB <= 12f
    return FailoverDrillSummary(
        outcome = if (recovered) "RECOVERED" else "UNRECOVERABLE_CAPACITY_LOSS",
        droppedPeerName = "laptop-16g",
        modeBefore = effectivePlan.executionMode,
        modeAfter = if (recovered) "route" else "none",
        recoveryMs = if (recovered) 0.3f else 0.2f,
        duplicateReplies = 0,
        fsmTrail = if (recovered) {
            "EXECUTING -> NODE_FAULT_DETECTED -> REPLANNING -> RECOVERED"
        } else {
            "EXECUTING -> NODE_FAULT_DETECTED -> REPLANNING -> UNRECOVERABLE_CAPACITY_LOSS"
        }
    )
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
