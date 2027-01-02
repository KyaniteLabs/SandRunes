package tech.kyanitelabs.sandrune.ui

import android.content.Context
import android.net.Uri
import android.os.Environment
import android.provider.OpenableColumns
import android.os.ParcelFileDescriptor
import android.system.ErrnoException
import android.system.Os
import android.system.OsConstants
import android.system.StructStat
import androidx.compose.runtime.Immutable
import java.io.*
import java.net.URI
import java.net.URLDecoder
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.Locale
import java.util.UUID
import java.util.concurrent.atomic.AtomicBoolean
import java.nio.channels.FileLock
import kotlin.coroutines.coroutineContext
import kotlinx.coroutines.*
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import org.json.JSONObject
import tech.kyanitelabs.sandrune.MeshPeer
import tech.kyanitelabs.sandrune.NodeRole
import tech.kyanitelabs.sandrune.SandruneEngine
import tech.kyanitelabs.sandrune.SandruneMeshValidator

private const val IMPORTED_MODELS_DIR_NAME = "sandrune_models"
private const val IMPORT_COPY_BUFFER_BYTES = 65536
private const val GIB_BYTES = 1024.0 * 1024.0 * 1024.0

enum class SandruneMobileTab(val title: String) { CHAT("Chat"), SILICON("Silicon"), MODELS("Models") }

@Immutable
data class AndroidMemorySnapshot(
    val ok: Boolean = false,
    val memTotalMiB: Long = 0L,
    val memAvailableMiB: Long = 0L,
    val minHeadroomMiB: Long = 512L,
    val lowMemory: Boolean = false
) {
    val usedFraction: Float
        get() = if (memTotalMiB <= 0L) 0f else ((memTotalMiB - memAvailableMiB).coerceAtLeast(0L).toFloat() / memTotalMiB.toFloat()).coerceIn(0f, 1f)

    companion object {
        fun parse(rawJson: String): AndroidMemorySnapshot = runCatching {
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
            ModelCatalogEntry("dory2-4b-q4_k_m", "Dory 2.0", "4B looped", "Q4_K_M", 2.6f),
            ModelCatalogEntry("lfm3-1.7b-qad-q4_0", "LFM3", "1.7B hybrid", "Q4_0", 1.0f),
            ModelCatalogEntry("qwen35-4b-q4_k_m", "Qwen3.5", "4B hybrid", "Q4_K_M", 2.5f),
            ModelCatalogEntry("gemma4-e2b-q4_k_m", "Gemma-4", "E2B SWA", "Q4_K_M", 1.8f),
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
    val modelName: String, val quantFormat: String, val weightsGiB: Float, val kvGiB: Float,
    val scratchGiB: Float, val totalGiB: Float, val safeBudgetGiB: Float, val verdict: ZeroSwapVerdict
) {
    val fitsZeroSwap: Boolean get() = verdict == ZeroSwapVerdict.FITS_IN_VRAM_ZERO_SWAP || verdict == ZeroSwapVerdict.FITS_HYBRID_OFFLOAD_ZERO_SWAP
}

@Immutable
data class FleetPlanSummary(
    val executionMode: String, val tensorParallelAllowed: Boolean, val peerCount: Int,
    val weightsGiB: Float, val placementSummary: String, val isDemoCluster: Boolean
)

@Immutable
data class FailoverDrillSummary(
    val outcome: String, val droppedPeerName: String, val modeBefore: String, val modeAfter: String,
    val recoveryMs: Float, val duplicateReplies: Int, val fsmTrail: String
)

enum class ChatRole { USER, ASSISTANT, SYSTEM }

@Immutable
data class AndroidBackendInfo(
    val cpuVariant: String = "",
    val vulkanDevice: String = "",
    val gpuBackend: String = "",
    val gpuDevice: String = "",
    val gpuLayers: Int = 0,
    val isDory2: Boolean = false,
    val dory2MaxLoops: Int = 0,
    val dory2ActiveLoops: Int = 0,
    val dory2KvMode: String = "",
    val kvType: String = "",
    val nCtx: Int = 0,
    val nThreads: Int = 0,
    val estimatedKvMiB: Long = -1L,
    val estimatedTotalMiB: Long = 0L,
    val effectiveLimitMiB: Long = 0L,
    val tuneSummary: String = ""
) {
    companion object {
        fun parse(rawJson: String): AndroidBackendInfo {
            if (rawJson.isBlank()) return AndroidBackendInfo()
            return runCatching {
                val obj = JSONObject(rawJson)
                AndroidBackendInfo(
                    cpuVariant = obj.optString("cpu_variant", ""),
                    vulkanDevice = obj.optString("vulkan_device", ""),
                    gpuBackend = obj.optString("gpu_backend", ""),
                    gpuDevice = obj.optString("gpu_device", ""),
                    gpuLayers = obj.optInt("gpu_layers", 0),
                    isDory2 = obj.optBoolean("is_dory2", false),
                    dory2MaxLoops = obj.optInt("dory2_max_loops", 0),
                    dory2ActiveLoops = obj.optInt("dory2_active_loops", 0),
                    dory2KvMode = obj.optString("dory2_kv_mode", ""),
                    kvType = obj.optString("kv_type", ""),
                    nCtx = obj.optInt("n_ctx", 0),
                    nThreads = obj.optInt("n_threads", 0),
                    estimatedKvMiB = obj.optLong("estimated_kv_mib", -1L),
                    estimatedTotalMiB = obj.optLong("estimated_total_mib", 0L),
                    effectiveLimitMiB = obj.optLong("effective_limit_mib", 0L),
                    tuneSummary = obj.optString("tune_summary", "")
                )
            }.getOrDefault(AndroidBackendInfo())
        }
    }
}

@Immutable
data class ChatMessage(
    val id: Long,
    val role: ChatRole,
    val content: String,
    val tokensPerSecond: Float? = null,
    val reasoningContent: String? = null,
    val sourceLabel: String? = null
)

@Immutable
data class SiliconKernelRecord(
    val id: String, val kernelName: String, val bandwidthGBs: Float?, val roofPercent: Float?,
    val dramReferenceGBs: Float? = null, val isSLCCacheAssisted: Boolean = false
) {
    companion object {
        val defaultAndroidRecords = listOf(SiliconKernelRecord("vk-local", "Vulkan 1.4", null, null, null, false))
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
    val kvQuant: String = "auto",
    val doryActiveLoops: Int = 0,
    val doryKvMode: String = "",
    val backendInfo: AndroidBackendInfo = AndroidBackendInfo(),
    val tuneSummary: String = "",
    val nativeLoadError: String? = null,
    val lastTokensPerSecond: Float? = null,
    val memorySnapshot: AndroidMemorySnapshot = AndroidMemorySnapshot(),
    val statusError: String? = null,
    val promptDraft: String = "",
    val messages: List<ChatMessage> = emptyList(),
    val selectedMeshPeer: MeshPeer? = null,
    val fleetPlan: FleetPlanSummary? = null,
    val failoverDrill: FailoverDrillSummary? = null,
    val meshPeers: List<MeshPeer> = emptyList(),
    val meshPeerTokens: Map<String, String> = emptyMap(),
    val streamingPreview: String = ""
) {
    val chatEligibleMeshPeers: List<MeshPeer> get() = meshPeers.filter { it.role != NodeRole.CLIENT_ONLY }
    val hasActiveInferenceTarget: Boolean get() = selectedMeshPeer != null || loadedModel != null
    val loadedModel: ModelCatalogEntry? get() = models.firstOrNull { it.id == loadedModelId }
    val activeKernel: SiliconKernelRecord get() = kernelRecords.getOrElse(selectedKernelIndex) {
        kernelRecords.firstOrNull() ?: SiliconKernelRecord("fallback", "q4_K", null, null, null, false)
    }
    val roofMetrics: SiliconRoofMetrics get() = activeKernel.let {
        SiliconRoofMetrics(deviceName, it.kernelName, backend, it.roofPercent, it.bandwidthGBs, it.dramReferenceGBs, lastTokensPerSecond, it.isSLCCacheAssisted)
    }
    val zeroSwapEnvelope: ZeroSwapEnvelope
        get() {
            val model = models.firstOrNull { it.id == selectedModelId } ?: models.firstOrNull()
            val weights = (model?.sizeGiB ?: 0f).coerceAtLeast(0f)
            val useExactKv = loadedModelId != null && loadedModelId == model?.id &&
                backendInfo.estimatedKvMiB >= 0L && backendInfo.nCtx > 0
            val kvGiB = if (useExactKv) backendInfo.estimatedKvMiB / 1024f else (contextSize / 8192f) * 0.44f
            val totalGiB = weights + kvGiB + 0.40f
            val safeBudgetGiB = when {
                useExactKv && backendInfo.effectiveLimitMiB > 0L ->
                    (backendInfo.effectiveLimitMiB - memorySnapshot.minHeadroomMiB).coerceAtLeast(512L) / 1024f
                memorySnapshot.ok && memorySnapshot.memAvailableMiB > 0L ->
                    (memorySnapshot.memAvailableMiB - memorySnapshot.minHeadroomMiB).coerceAtLeast(512L) / 1024f
                else -> 4.0f
            }
            val verdict = when {
                totalGiB <= safeBudgetGiB -> ZeroSwapVerdict.FITS_IN_VRAM_ZERO_SWAP
                totalGiB <= safeBudgetGiB * 1.15f -> ZeroSwapVerdict.REJECTED_SWAP_THRASH_RISK
                else -> ZeroSwapVerdict.REJECTED_OOM_UNSAFE
            }
            return ZeroSwapEnvelope(model?.name ?: "None", model?.quantFormat ?: "GGUF", weights, kvGiB, 0.40f, totalGiB, safeBudgetGiB, verdict)
        }

    fun withImportedModel(entry: ModelCatalogEntry): SandruneUiState = copy(
        models = if (models.any { it.id == entry.id }) models.map { if (it.id == entry.id) entry else it } else listOf(entry) + models,
        selectedModelId = entry.id,
        statusError = null
    )

    fun withPersistedModels(persisted: List<ModelCatalogEntry>): SandruneUiState {
        val uniquePersisted = persisted.distinctBy { it.id }
        val persistedIds = uniquePersisted.mapTo(HashSet()) { it.id }
        val kept = models.filter { cur ->
            !persistedIds.contains(cur.id) && (!cur.id.startsWith("local-") || cur.id == loadedModelId)
        }
        return copy(models = uniquePersisted + kept)
    }
}

private fun validateBaseFilename(raw: String, ext: String, errMsg: (String) -> String): String {
    if (raw.any { it.code < 0x20 || it.code == 0x7F }) throw IllegalArgumentException("Invalid filename: control characters are not allowed.")
    val trimmed = raw.trim()
    if (trimmed.isEmpty() || trimmed == "." || trimmed == ".." || trimmed.startsWith(".")) throw IllegalArgumentException("Invalid filename: must not be empty or hidden.")
    if (trimmed.contains("..") || trimmed.contains('/') || trimmed.contains('\\')) throw IllegalArgumentException("Invalid filename: path separators and traversal are not allowed.")
    if (!trimmed.lowercase(Locale.ROOT).endsWith(ext)) throw IllegalArgumentException(errMsg(trimmed))
    return trimmed
}

private fun canonicalDirPrefix(dir: File): String = dir.canonicalFile.path.let { if (it.endsWith(File.separator)) it else it + File.separator }

private fun makeLocalEntry(file: File, name: String): ModelCatalogEntry = ModelCatalogEntry(
    id = "local-${name.lowercase(Locale.US)}",
    name = name.substring(0, name.length - 5),
    parameterScale = "Local",
    quantFormat = "GGUF",
    sizeGiB = (file.length().toDouble() / GIB_BYTES).toFloat(),
    filePath = file.absolutePath
)

private fun readExactHeader(stream: InputStream, isActiveCheck: () -> Boolean = { true }): ByteArray {
    val header = ByteArray(4)
    var read = 0
    while (read < 4) {
        if (!isActiveCheck()) throw CancellationException("Model import cancelled.")
        val n = stream.read(header, read, 4 - read)
        if (n < 0) break
        read += n
    }
    return if (read == 4) header else ByteArray(0)
}

fun validateGgufMagic(header: ByteArray): Boolean =
    header.size >= 4 && header[0] == 0x47.toByte() && header[1] == 0x47.toByte() && header[2] == 0x55.toByte() && header[3] == 0x46.toByte()

fun sanitizeImportedFilename(raw: String): String {
    val trimmed = validateBaseFilename(raw, ".gguf") { "Unsupported model file '$it'. Select a .gguf file." }
    val rawStem = trimmed.substring(0, trimmed.length - 5)
    if (rawStem.isEmpty()) throw IllegalArgumentException("Invalid filename: stem before .gguf is empty.")
    val cleanStem = buildString(rawStem.length) {
        for (ch in rawStem) {
            append(if (ch in '0'..'9' || ch in 'A'..'Z' || ch in 'a'..'z' || ch == '.' || ch == '_' || ch == '-') ch else '_')
        }
    }.trim('.', '_')
    if (cleanStem.isEmpty() || cleanStem.contains("..")) throw IllegalArgumentException("Invalid filename: sanitized stem is invalid.")
    return "$cleanStem.gguf"
}

fun sanitizeImportedEngramFilename(raw: String): String =
    validateBaseFilename(raw, ".keng") { "Invalid filename: expected a .keng engram file." }

fun importModelStreamToDirectory(
    inputStream: InputStream,
    rawDisplayName: String,
    modelsDir: File,
    loadedModelId: String? = null,
    isActiveCheck: () -> Boolean = { true }
): ModelCatalogEntry {
    val sanitizedName = sanitizeImportedFilename(rawDisplayName)
    val targetId = "local-${sanitizedName.lowercase(Locale.US)}"
    if (loadedModelId == targetId) throw IllegalStateException("Unload the currently loaded model before replacing $sanitizedName.")
    if (!isActiveCheck()) throw CancellationException("Model import cancelled.")
    if (!modelsDir.exists() && !modelsDir.mkdirs()) throw IllegalStateException("Unable to create models directory: ${modelsDir.absolutePath}")
    val canonicalDir = modelsDir.canonicalFile
    val destFile = File(canonicalDir, sanitizedName)
    if (!destFile.canonicalPath.startsWith(canonicalDirPrefix(canonicalDir))) throw IllegalArgumentException("Invalid filename: resolved path escapes models directory.")
    val header = readExactHeader(inputStream, isActiveCheck)
    if (!validateGgufMagic(header)) throw IllegalArgumentException("Invalid GGUF file: missing GGUF magic header.")

    val tmpFile = File.createTempFile(".import_", ".gguf.tmp", canonicalDir)
    try {
        FileOutputStream(tmpFile).use { fos ->
            fos.write(header, 0, 4)
            val buffer = ByteArray(IMPORT_COPY_BUFFER_BYTES)
            while (true) {
                if (!isActiveCheck()) throw CancellationException("Model import cancelled.")
                val read = inputStream.read(buffer)
                if (read < 0) break
                if (read > 0) fos.write(buffer, 0, read)
            }
            fos.flush()
            fos.fd.sync()
        }
        if (!isActiveCheck()) throw CancellationException("Model import cancelled.")
        try {
            Files.move(tmpFile.toPath(), destFile.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
        } catch (_: AtomicMoveNotSupportedException) {
            val backupFile = File(canonicalDir, ".${destFile.name}.bak")
            val hadExisting = destFile.exists()
            if (backupFile.exists() && !backupFile.delete()) throw IllegalStateException("Unable to clear stale backup file: ${backupFile.name}")
            if (hadExisting) Files.move(destFile.toPath(), backupFile.toPath(), StandardCopyOption.REPLACE_EXISTING)
            try {
                Files.move(tmpFile.toPath(), destFile.toPath(), StandardCopyOption.REPLACE_EXISTING)
                if (hadExisting && backupFile.exists() && !backupFile.delete()) throw IllegalStateException("Imported ${destFile.name} but failed to remove backup ${backupFile.name}")
            } catch (moveErr: Throwable) {
                if (hadExisting && backupFile.exists()) {
                    runCatching { Files.move(backupFile.toPath(), destFile.toPath(), StandardCopyOption.REPLACE_EXISTING) }
                        .exceptionOrNull()?.let { moveErr.addSuppressed(IllegalStateException("Rollback failed restoring ${backupFile.name} -> ${destFile.name}: ${it.message}", it)) }
                }
                throw moveErr
            }
        }
    } catch (t: Throwable) {
        tmpFile.delete()
        throw t
    }
    return makeLocalEntry(destFile, sanitizedName)
}

fun deleteImportedModelFile(entry: ModelCatalogEntry, modelsDir: File, loadedModelId: String?): Boolean {
    if (loadedModelId == entry.id) throw IllegalStateException("Unload ${entry.name} before deleting its local file.")
    val target = File(entry.filePath ?: return false).canonicalFile
    if (!target.path.startsWith(canonicalDirPrefix(modelsDir))) throw IllegalArgumentException("Refused to delete file outside app models directory.")
    return target.exists() && target.delete()
}

fun parsePairingUri(raw: String): Triple<MeshPeer, String?, String> {
    val parsed = URI(raw.trim())
    if (!"sandrunes".equals(parsed.scheme, true) || !"pair".equals(parsed.host, true)) {
        throw IllegalArgumentException("Expected sandrunes://pair?host=...&port=... URI.")
    }
    val params = (parsed.rawQuery ?: "").split("&").mapNotNull { part ->
        val eq = part.indexOf('=')
        if (eq > 0) URLDecoder.decode(part.substring(0, eq), "UTF-8").lowercase(Locale.ROOT) to URLDecoder.decode(part.substring(eq + 1), "UTF-8") else null
    }.toMap()
    val role = (params["role"] ?: "chat").lowercase(Locale.ROOT)
    if (role != "chat" && role != "admin") throw IllegalArgumentException("Pairing role must be chat or admin.")
    val scheme = SandruneMeshValidator.validateScheme(params["scheme"] ?: "http")
    val (canonHost, transport) = SandruneMeshValidator.classifyHost(params["host"]?.trim().orEmpty())
    val port = (params["port"] ?: "8080").toIntOrNull()?.takeIf { it in 1..65535 } ?: throw IllegalArgumentException("Invalid pairing port.")
    val token = SandruneMeshValidator.validateToken(params["token"])
    val peer = MeshPeer(SandruneMeshValidator.peerId(canonHost, port), params["name"]?.trim().orEmpty().ifEmpty { canonHost }, canonHost, port, scheme, transport)
    return Triple(peer, token, role)
}

fun parseManualMeshEndpoint(address: String, name: String? = null, token: String? = null): Pair<MeshPeer, String?> {
    val trimmed = address.trim()
    if (trimmed.lowercase(Locale.ROOT).startsWith("sandrunes://")) {
        val (peer, tok, _) = parsePairingUri(trimmed)
        return peer to (tok ?: SandruneMeshValidator.validateToken(token))
    }
    val uri = URI(if (trimmed.contains("://")) trimmed else "http://$trimmed")
    val scheme = SandruneMeshValidator.validateScheme(uri.scheme ?: "http")
    val (canonHost, transport) = SandruneMeshValidator.classifyHost(uri.host ?: throw IllegalArgumentException("Invalid host address."))
    val port = if (uri.port > 0) uri.port else SandruneMeshValidator.DEFAULT_INFERENCE_PORT
    return MeshPeer(SandruneMeshValidator.peerId(canonHost, port), name?.trim().orEmpty().ifEmpty { canonHost }, canonHost, port, scheme, transport) to SandruneMeshValidator.validateToken(token)
}

/** Compatibility API: KENG v1 does not bind a sidecar to its target checkpoint. */
@Deprecated("Select a trusted model-specific sidecar explicitly; no sibling inference")
@Suppress("UNUSED_PARAMETER")
fun resolveSiblingEngram(modelFile: File): File? = null

// Local file identity fences replacement races; it is not checkpoint provenance.
internal data class LocalFileIdentity(val dev: Long, val ino: Long, val size: Long,
    val mtimeSec: Long, val mtimeNs: Long, val ctimeSec: Long, val ctimeNs: Long) {
    companion object {
        fun fromStat(s: StructStat): LocalFileIdentity {
            require(OsConstants.S_ISREG(s.st_mode) && s.st_size >= 4) { "Selected file is not a regular model/sidecar." }
            return LocalFileIdentity(s.st_dev, s.st_ino, s.st_size, s.st_mtim.tv_sec, s.st_mtim.tv_nsec, s.st_ctim.tv_sec, s.st_ctim.tv_nsec)
        }
        fun capture(file: File): LocalFileIdentity = fromStat(Os.lstat(file.absolutePath))
        fun descriptor(fd: FileDescriptor): LocalFileIdentity = fromStat(Os.fstat(fd))
    }
}

// Owner marker is published only after acquiring an exclusive lease; process
// death releases the OS lock. Never scavenge an unmarked or actively locked path.
internal class ExplicitDirectoryLease private constructor(val directory: File, private val handle: RandomAccessFile, private val lease: FileLock) {
    companion object {
        private val pattern = Regex("^sandrune-explicit-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
        private const val marker = "sandrune-explicit-v1\n"
        private val allowed = setOf("owner", "lease", "selected.gguf", "selected.keng")
        private val active = java.util.concurrent.ConcurrentHashMap.newKeySet<String>()
        fun create(root: File): ExplicitDirectoryLease {
            val dir = File(root, "sandrune-explicit-${UUID.randomUUID()}")
            check(dir.mkdir()) { "Cannot create private staging directory." }
            active.add(dir.absolutePath)
            var handle: RandomAccessFile? = null
            try {
                val lock = File(dir, "lease")
                check(lock.createNewFile())
                val file = RandomAccessFile(lock, "rw"); handle = file
                val lease = file.channel.tryLock() ?: error("Cannot lease private staging directory.")
                File(dir, "owner").writeText(marker)
                return ExplicitDirectoryLease(dir, file, lease)
            } catch (t: Throwable) { dir.deleteRecursively(); try { handle?.close() } finally { active.remove(dir.absolutePath) }; throw t }
        }
        fun scavenge(root: File) {
            root.listFiles().orEmpty().forEach { dir ->
                if (active.contains(dir.absolutePath) || !pattern.matches(dir.name) || !dir.isDirectory || Files.isSymbolicLink(dir.toPath())) return@forEach
                val names = dir.list()?.toSet() ?: return@forEach
                if (!allowed.containsAll(names) || !names.containsAll(setOf("owner", "lease"))) return@forEach
                if (names.any { name -> val child = File(dir, name); !child.isFile || Files.isSymbolicLink(child.toPath()) }) return@forEach
                val owner = File(dir, "owner"); val lock = File(dir, "lease")
                if (!owner.isFile || !lock.isFile || Files.isSymbolicLink(owner.toPath()) || Files.isSymbolicLink(lock.toPath()) || owner.length() != marker.length.toLong()) return@forEach
                if (runCatching { owner.readText() }.getOrNull() != marker) return@forEach
                runCatching {
                    RandomAccessFile(lock, "rw").use { file ->
                        val acquired = file.channel.tryLock() ?: return@use
                        acquired.use { dir.deleteRecursively() }
                    }
                }
            }
        }
    }
    fun remove() {
        try { directory.deleteRecursively() }
        finally { try { lease.release() } finally { try { handle.close() } finally { active.remove(directory.absolutePath) } } }
    }
}

// Transfer is monotone: once native ownership is published, only the native
// controller's exact-context close path may remove the snapshot, even if UI
// cancellation/disposal races with the return from withContext.
internal class ExplicitLoadTransfer {
    private val transferred = AtomicBoolean(false)
    fun publish() { transferred.set(true) }
    suspend fun <T> run(load: suspend () -> T, closeOwned: suspend () -> Unit, removeUnowned: () -> Unit): T {
        try { return load() }
        catch (cancelled: CancellationException) {
            if (transferred.get()) withContext(NonCancellable + Dispatchers.IO) { closeOwned() }
            throw cancelled
        } finally { if (!transferred.get()) removeUnowned() }
    }
}

internal data class ExplicitEngramFiles(val lease: ExplicitDirectoryLease, val model: File, val engram: File,
    val modelIdentity: LocalFileIdentity, val engramIdentity: LocalFileIdentity) {
    fun verify() {
        require(LocalFileIdentity.capture(model) == modelIdentity && LocalFileIdentity.capture(engram) == engramIdentity) { "Private explicit snapshot changed." }
    }
    val transfer = ExplicitLoadTransfer()
    fun remove() { lease.remove() }
}

private const val EXPLICIT_RESERVE_BYTES = 256L * 1024 * 1024

internal fun copyChecked(input: FileInputStream, identity: LocalFileIdentity, magic: ByteArray, dest: File, active: () -> Boolean) {
    val header = readExactHeader(input, active)
    require(header.contentEquals(magic)) { "Selected file magic is invalid." }
    require(dest.createNewFile()) { "Private snapshot already exists." }
    try {
        FileOutputStream(dest).use { out ->
            out.write(header)
            val bytes = ByteArray(IMPORT_COPY_BUFFER_BYTES)
            var total = 4L
            while (true) {
                if (!active()) throw CancellationException("Explicit snapshot cancelled.")
                val n = input.read(bytes)
                if (n < 0) break
                require(n.toLong() <= identity.size - total) { "Selected file grew while staging." }
                out.write(bytes, 0, n); total += n
            }
            require(total == identity.size && LocalFileIdentity.descriptor(input.fd) == identity) { "Selected file changed while staging." }
            out.flush(); out.fd.sync()
        }
        require(dest.setReadOnly()) { "Cannot seal private snapshot." }
    } catch (t: Throwable) { dest.delete(); throw t }
}

internal suspend fun stageExplicitEngram(context: Context, model: File, expected: LocalFileIdentity, uri: Uri): ExplicitEngramFiles {
    var completed: ExplicitEngramFiles? = null
    try { return withContext(Dispatchers.IO) {
    require(!Regex("-[0-9]{5}-of-[0-9]{5}\\.gguf$", RegexOption.IGNORE_CASE).containsMatchIn(model.name)) {
        "Explicit KENG loading requires a single-file GGUF, not a split shard."
    }
    sanitizeImportedEngramFilename(resolveDocumentDisplayName(context, uri))
    val job = coroutineContext[Job]
    val active = { job?.isActive != false }
    val fd = Os.open(model.absolutePath, OsConstants.O_RDONLY or OsConstants.O_NOFOLLOW or OsConstants.O_CLOEXEC or OsConstants.O_NONBLOCK, 0)
    try {
    FileInputStream(fd).use { input ->
        require(LocalFileIdentity.descriptor(fd) == expected && LocalFileIdentity.capture(model) == expected) { "Selected model changed. Select again." }
        val picked = context.contentResolver.openFileDescriptor(uri, "r") ?: error("Unable to open selected .keng file.")
        ParcelFileDescriptor.AutoCloseInputStream(picked).use { sidecar ->
            val sideID = LocalFileIdentity.descriptor(sidecar.fd)
            val root = context.noBackupFilesDir
            ExplicitDirectoryLease.scavenge(root)
            val free = root.usableSpace
            require(free >= EXPLICIT_RESERVE_BYTES && expected.size <= free - EXPLICIT_RESERVE_BYTES && sideID.size <= free - EXPLICIT_RESERVE_BYTES - expected.size) {
                "Not enough private storage for model and KENG snapshot (256 MiB reserve)."
            }
            val lease = ExplicitDirectoryLease.create(root)
            val dir = lease.directory
            try {
                val modelCopy = File(dir, "selected.gguf"); val sideCopy = File(dir, "selected.keng")
                copyChecked(input, expected, byteArrayOf(0x47,0x47,0x55,0x46), modelCopy, active)
                copyChecked(sidecar, sideID, byteArrayOf(0x4b,0x45,0x4e,0x47), sideCopy, active)
                require(LocalFileIdentity.capture(model) == expected) { "Selected model changed. Select again." }
                ExplicitEngramFiles(lease, modelCopy, sideCopy, LocalFileIdentity.capture(modelCopy), LocalFileIdentity.capture(sideCopy)).also { completed = it }
            } catch (t: Throwable) { lease.remove(); throw t }
        }
    }
    } finally {
        if (fd.valid()) {
            try { Os.close(fd) } catch (_: ErrnoException) {}
        }
    }
    } } catch (t: Throwable) { completed?.remove(); throw t }
}


fun discoverImportedModels(modelsDir: File): List<ModelCatalogEntry> {
    if (!modelsDir.exists() || !modelsDir.isDirectory) return emptyList()
    val canonicalDir = modelsDir.canonicalFile
    val prefix = canonicalDirPrefix(canonicalDir)
    for (bak in canonicalDir.listFiles().orEmpty()) {
        val bname = bak.name
        if (!bname.startsWith(".") || !bname.endsWith(".bak") || bname.length <= 5 || Files.isSymbolicLink(bak.toPath()) || !bak.isFile) continue
        val targetName = bname.substring(1, bname.length - 4)
        if (!targetName.lowercase(Locale.US).endsWith(".gguf")) continue
        val target = File(canonicalDir, targetName)
        if (target.canonicalPath.startsWith(prefix) && (!target.exists() || target.length() == 0L)) {
            runCatching { Files.move(bak.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING) }
        }
    }
    val seenIds = HashSet<String>()
    return canonicalDir.listFiles()?.sortedBy { it.name.lowercase(Locale.US) }.orEmpty().mapNotNull { file ->
        val name = file.name
        if (name.startsWith(".") || !name.lowercase(Locale.US).endsWith(".gguf") || Files.isSymbolicLink(file.toPath()) || !file.isFile || !file.canonicalPath.startsWith(prefix)) return@mapNotNull null
        val header = runCatching { FileInputStream(file).use { readExactHeader(it) } }.getOrDefault(ByteArray(0))
        if (!validateGgufMagic(header) || !seenIds.add("local-${name.lowercase(Locale.US)}")) return@mapNotNull null
        makeLocalEntry(file, name)
    }
}

fun defaultModelScanDirectories(context: Context): List<File> = buildList(6) {
    add(File(context.filesDir, IMPORTED_MODELS_DIR_NAME))
    runCatching { context.getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS) }.getOrNull()?.let { add(it) }
    runCatching { context.getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS) }.getOrNull()?.let { add(it) }
    runCatching { Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS) }.getOrNull()?.let { add(it) }
    runCatching { Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOCUMENTS) }.getOrNull()?.let { add(it) }
}

suspend fun loadPersistedModels(context: Context): List<ModelCatalogEntry> = withContext(Dispatchers.IO) {
    val seenIds = HashSet<String>()
    val seenPaths = HashSet<String>()
    defaultModelScanDirectories(context).flatMap { dir ->
        runCatching { discoverImportedModels(dir) }
            .onFailure { System.err.println("[SandRunes] model scan skipped (${dir.name}): ${it.javaClass.simpleName}") }
            .getOrDefault(emptyList())
    }.filter { entry ->
        val canon = entry.filePath?.let { runCatching { File(it).canonicalPath }.getOrNull() } ?: entry.id
        seenPaths.add(canon) && seenIds.add(entry.id)
    }
}

private fun resolveDocumentDisplayName(context: Context, uri: Uri): String {
    context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
        val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
        if (idx >= 0 && cursor.moveToFirst()) cursor.getString(idx)?.takeIf { it.isNotBlank() }?.let { return it }
    }
    val segment = uri.lastPathSegment?.takeIf { it.isNotBlank() } ?: throw IllegalArgumentException("Could not resolve filename for selected GGUF document.")
    if (segment.contains("..")) throw IllegalArgumentException("Invalid filename: path traversal is not allowed.")
    return segment.substringAfterLast('/').substringAfterLast(':')
}

suspend fun importLocalModel(context: Context, uri: Uri, loadedModelId: String? = null): Result<ModelCatalogEntry> = withContext(Dispatchers.IO) {
    try {
        val displayName = resolveDocumentDisplayName(context, uri)
        val sanitizedName = sanitizeImportedFilename(displayName)
        if (loadedModelId == "local-${sanitizedName.lowercase(Locale.US)}") {
            throw IllegalStateException("Unload the currently loaded model before replacing $sanitizedName.")
        }
        val stream = context.contentResolver.openInputStream(uri) ?: throw IllegalStateException("Unable to open selected GGUF document stream.")
        Result.success(stream.use { importModelStreamToDirectory(it, displayName, File(context.filesDir, IMPORTED_MODELS_DIR_NAME), loadedModelId) { coroutineContext.isActive } })
    } catch (ce: CancellationException) {
        throw ce
    } catch (t: Throwable) {
        Result.failure(t)
    }
}

class SandruneEngineController : Closeable {
    private var activeEngine: SandruneEngine? = null
    private var disposed = false
    private val lock = Any()
    private val lifecycleMutex = Mutex()
    val isLoaded: Boolean get() = synchronized(lock) { activeEngine?.isOpen == true }

    suspend fun queryMemory(): AndroidMemorySnapshot = withContext(Dispatchers.IO) {
        val raw = runCatching {
            val existing = synchronized(lock) { activeEngine }
            if (existing != null && existing.isOpen) existing.getMemoryInfo() else SandruneEngine.queryMemoryInfo()
        }.getOrNull()
        raw?.let(AndroidMemorySnapshot::parse) ?: AndroidMemorySnapshot()
    }

    private var explicitFiles: ExplicitEngramFiles? = null
    private companion object {
        // If native close throws, keep the lease for the entire process rather than risk scavenging a still-mapped file.
        val failedCloseLeases = java.util.Collections.synchronizedList(mutableListOf<ExplicitEngramFiles>())
    }

    internal suspend fun loadExplicitModel(files: ExplicitEngramFiles, original: File, expected: LocalFileIdentity, nCtx: Int, nGpuLayers: Int): Result<AndroidMemorySnapshot> {
        return files.transfer.run(
            load = { loadModel(files.model.absolutePath, nCtx, nGpuLayers, files.engram.absolutePath, files, original, expected) },
            closeOwned = { lifecycleMutex.withLock { closeModelSync(expectedFiles = files) } },
            removeUnowned = { files.remove() }
        )
    }

    suspend fun queryBackendInfo(): AndroidBackendInfo = withContext(Dispatchers.IO) {
        val raw = runCatching {
            val existing = synchronized(lock) { activeEngine }
            if (existing != null && existing.isOpen) existing.getBackendInfo() else SandruneEngine.queryBackendInfo()
        }.getOrDefault("")
        AndroidBackendInfo.parse(raw)
    }

    fun getTuneSummary(): String = synchronized(lock) {
        runCatching { activeEngine?.getTuneSummary().orEmpty() }.getOrDefault("")
    }

    suspend fun formatChatHistory(roles: Array<String>, contents: Array<String>): String = withContext(Dispatchers.IO) {
        runCatching {
            val engine = synchronized(lock) { activeEngine } ?: return@runCatching ""
            engine.formatChatHistory(roles, contents)
        }.getOrDefault("")
    }

    suspend fun resetHistory() = withContext(Dispatchers.IO) {
        runCatching { synchronized(lock) { activeEngine }?.resetHistory() }
    }

    fun requestStop() {
        runCatching { synchronized(lock) { activeEngine }?.requestCancel() }
    }

    fun lastGeneratedTokenCount(): Int = synchronized(lock) {
        runCatching { activeEngine?.getLastTokenCount() ?: 0 }.getOrDefault(0)
    }

    suspend fun loadModel(
        modelPath: String,
        nCtx: Int = 2048,
        nGpuLayers: Int = 99,
        engramPath: String? = null,
        kvQuant: String = "auto",
        doryActiveLoops: Int = 0,
        doryKvMode: String = ""
    ): Result<AndroidMemorySnapshot> =
        loadModel(modelPath, nCtx, nGpuLayers, engramPath, null, null, null, kvQuant, doryActiveLoops, doryKvMode)

    private suspend fun loadModel(
        modelPath: String,
        nCtx: Int,
        nGpuLayers: Int,
        engramPath: String?,
        files: ExplicitEngramFiles?,
        original: File?,
        expected: LocalFileIdentity?,
        kvQuant: String = "auto",
        doryActiveLoops: Int = 0,
        doryKvMode: String = ""
    ): Result<AndroidMemorySnapshot> = lifecycleMutex.withLock {
        withContext(Dispatchers.IO) {
            runCatching {
                if (synchronized(lock) { disposed }) throw IllegalStateException("SandruneEngineController has been closed")
                if (files != null) {
                    require(original != null && LocalFileIdentity.capture(original) == expected) { "Selected model changed. Select again." }
                    files.verify()
                }
                closeModelSync()
                val kvCode = when (kvQuant.lowercase(Locale.ROOT)) {
                    "f16" -> 1
                    "q8_0" -> 2
                    "q4_0" -> 3
                    else -> 0
                }
                SandruneEngine.setRuntimeTuneOverrides(kvMode = kvCode, requestedCtx = nCtx)
                SandruneEngine.setDory2Config(activeLoops = doryActiveLoops, kvMode = doryKvMode.ifEmpty { null })
                val opened = SandruneEngine.open(modelPath = modelPath, nCtx = nCtx, nGpuLayers = nGpuLayers, engramPath = engramPath)
                val memory = try { AndroidMemorySnapshot.parse(opened.getMemoryInfo()) } catch (t: Throwable) { opened.close(); throw t }
                val toClose = synchronized(lock) {
                    if (disposed) opened else activeEngine.also { activeEngine = opened; explicitFiles = files; files?.transfer?.publish() }
                }
                toClose?.close()
                if (toClose === opened) throw IllegalStateException("SandruneEngineController has been closed")
                memory
            }
        }
    }

    suspend fun generate(prompt: String, maxTokens: Int = 256): Result<String> = withContext(Dispatchers.IO) {
        runCatching {
            val engine = synchronized(lock) { activeEngine } ?: throw IllegalStateException("No GGUF model is currently loaded")
            engine.generate(prompt = prompt, maxTokens = maxTokens)
        }
    }

    suspend fun generateStreaming(
        prompt: String,
        maxTokens: Int = 256,
        temperature: Float = 0.7f,
        topP: Float = 0.90f,
        onToken: (String) -> Unit
    ): Result<String> = withContext(Dispatchers.IO) {
        runCatching {
            val engine = synchronized(lock) { activeEngine } ?: throw IllegalStateException("No GGUF model is currently loaded")
            SandruneEngine.setSamplerConfig(temperature = temperature, topP = topP)
            engine.generateStreaming(prompt = prompt, maxTokens = maxTokens) { piece -> onToken(piece) }
        }
    }

    suspend fun unloadModel() = lifecycleMutex.withLock { withContext(Dispatchers.IO) { closeModelSync() } }
    override fun close() = closeModelSync(markDisposed = true)

    private fun closeModelSync(markDisposed: Boolean = false, expectedFiles: ExplicitEngramFiles? = null) {
        val (prev, staged) = synchronized(lock) {
            if (expectedFiles != null && explicitFiles !== expectedFiles) return
            if (markDisposed) disposed = true
            Pair(activeEngine, explicitFiles).also { activeEngine = null; explicitFiles = null }
        }
        try {
            prev?.requestCancel()
            prev?.close()
        } catch (t: Throwable) {
            if (staged != null) failedCloseLeases.add(staged)
            throw t
        }
        staged?.remove()
    }
}

fun evaluateMobileFleetPlan(state: SandruneUiState, weightsGiB: Float? = null): FleetPlanSummary {
    val targetW = (weightsGiB ?: state.models.firstOrNull { it.id == state.selectedModelId }?.sizeGiB ?: 18f).coerceAtLeast(1f)
    val mode = if (targetW <= state.zeroSwapEnvelope.safeBudgetGiB) "route" else "split"
    val placement = if (mode == "route") "${state.deviceName}: full model (L0-31)" else "laptop-16g: L0-34 -> steam-deck-16g: L35-63"
    return FleetPlanSummary(mode, false, 3, targetW, placement, true)
}

fun evaluateMobileFailoverDrill(state: SandruneUiState, plan: FleetPlanSummary?): FailoverDrillSummary {
    val eff = plan ?: evaluateMobileFleetPlan(state)
    val ok = eff.executionMode == "route" || eff.weightsGiB <= 12f
    val outcome = if (ok) "RECOVERED" else "UNRECOVERABLE_CAPACITY_LOSS"
    return FailoverDrillSummary(outcome, "laptop-16g", eff.executionMode, if (ok) "route" else "none", if (ok) 0.3f else 0.2f, 0, "EXECUTING -> NODE_FAULT_DETECTED -> REPLANNING -> $outcome")
}

internal fun mergeDraftAndTranscript(originalDraft: String, finalizedSegments: List<String>, activeInterim: String): String {
    val tail = (finalizedSegments + activeInterim).map { it.trim() }.filter { it.isNotEmpty() }.joinToString(" ")
    val separator = if (tail.isNotEmpty() && originalDraft.lastOrNull()?.isWhitespace() == false) " " else ""
    return originalDraft + separator + tail
}

internal fun acceptSpeechResult(sessionId: Long, activeSessionId: Long?, finishing: Boolean, final: Boolean) =
    sessionId == activeSessionId && (!finishing || final)
