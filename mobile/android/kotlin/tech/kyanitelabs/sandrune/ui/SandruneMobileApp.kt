package tech.kyanitelabs.sandrune.ui

import android.Manifest
import android.content.Context
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.semantics.*
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.TextFieldValue
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import java.io.File
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import tech.kyanitelabs.sandrune.MeshPeer
import tech.kyanitelabs.sandrune.SandruneEngine
import tech.kyanitelabs.sandrune.SandruneMeshClient
import tech.kyanitelabs.sandrune.SandruneMeshValidator

private const val THINK_LIMIT_NOTICE = "[Reached max token limit while thinking - raise Max Tokens in Settings]"
private const val FOOTNOTE_COPY = "*SLC marks effective rates assisted by the system-level cache. Tap the plate to pause or resume motion. Harmonics follow activity and memory roof utilization."
private val pillShape = RoundedCornerShape(999.dp)
private val dockTabs = listOf(SandruneMobileTab.SILICON, SandruneMobileTab.CHAT, SandruneMobileTab.MODELS)
private val dockLabels = listOf("Roof", "Chat", "Models", "Code", "Evolve")
private val runePaths = listOf(
    listOf(intArrayOf(2, 19, 2, 13, 9, 6, 14, 11, 20, 5, 20, 19), intArrayOf(16, 5, 20, 5, 20, 9)),
    listOf(intArrayOf(3, 4, 21, 4, 21, 16, 12, 16, 7, 21, 7, 16, 3, 16, 3, 4), intArrayOf(7, 10, 17, 10)),
    listOf(intArrayOf(5, 5, 19, 5, 19, 19, 5, 19, 5, 5), intArrayOf(9, 2, 9, 5), intArrayOf(15, 2, 15, 5), intArrayOf(9, 19, 9, 22), intArrayOf(15, 19, 15, 22), intArrayOf(2, 9, 5, 9), intArrayOf(2, 15, 5, 15), intArrayOf(19, 9, 22, 9), intArrayOf(19, 15, 22, 15)),
    listOf(intArrayOf(8, 7, 3, 12, 8, 17), intArrayOf(16, 7, 21, 12, 16, 17), intArrayOf(12, 4, 12, 20)),
    listOf(intArrayOf(3, 18, 10, 11, 14, 15, 21, 8), intArrayOf(15, 8, 21, 8, 21, 14), intArrayOf(3, 7, 7, 7, 7, 3)),
)

private data class SilicaViewport(val widthDp: Float, val heightDp: Float) {
    val isWide: Boolean get() = widthDp >= 720f
    val isCompactHeight: Boolean get() = heightDp > 0f && heightDp < 520f
    val useNavRail: Boolean get() = isWide || (widthDp >= 600f && isCompactHeight)
    val useTwoPane: Boolean get() = isWide && !isCompactHeight
    val isLandscapeTablet: Boolean get() = isWide && widthDp > heightDp && !isCompactHeight
    val heroStageHeight: Dp
        get() = when {
            isCompactHeight -> 184.dp
            isLandscapeTablet -> 228.dp
            isWide -> 236.dp
            else -> 216.dp
        }
}

private fun Modifier.silicaBox(
    bg: Color,
    border: Color? = null,
    radius: Dp = 10.dp,
    borderWidth: Dp = 1.dp
): Modifier {
    val shape = RoundedCornerShape(radius)
    val base = this.clip(shape).background(bg)
    return if (border != null) base.border(borderWidth, border, shape) else base
}

private fun Modifier.tabItemSemantics(label: String, isSelected: Boolean, onClick: () -> Unit): Modifier =
    this.heightIn(min = 48.dp).clickable(onClick = onClick).semantics {
        contentDescription = label
        selected = isSelected
        role = Role.Tab
    }

@Composable
private fun SilicaCard(modifier: Modifier = Modifier, radius: Dp = 14.dp, padding: Dp = 16.dp, spacing: Dp = 10.dp, content: @Composable ColumnScope.() -> Unit) {
    val colors = LocalSilicaColors.current
    Column(modifier.fillMaxWidth().silicaBox(colors.surface, colors.borderHairline, radius).padding(padding), verticalArrangement = Arrangement.spacedBy(spacing), content = content)
}

@Composable
private fun SilicaFramedCard(modifier: Modifier = Modifier, padding: Dp = 16.dp, spacing: Dp = 8.dp, content: @Composable ColumnScope.() -> Unit) {
    val colors = LocalSilicaColors.current
    Column(modifier.fillMaxWidth().silicaAsciiFrame(colors.lineStrong.copy(alpha = 0.78f), colors.borderHairline, colors.surface).padding(padding), verticalArrangement = Arrangement.spacedBy(spacing), content = content)
}

@Composable
private fun SilicaButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier, primary: Boolean = true, enabled: Boolean = true, radius: Dp = 6.dp, compact: Boolean = false, contentPadding: PaddingValues = if (compact) PaddingValues(horizontal = 10.dp, vertical = 6.dp) else PaddingValues(horizontal = 12.dp, vertical = 8.dp)) {
    val colors = LocalSilicaColors.current
    Button(
        onClick = onClick, enabled = enabled, shape = RoundedCornerShape(radius), contentPadding = contentPadding,
        colors = ButtonDefaults.buttonColors(containerColor = if (primary) colors.euvCyan else colors.surfaceWell, contentColor = if (primary) colors.onAccent else colors.textPrimary),
        modifier = modifier
    ) { Text(text, style = if (compact) SilicaTextStyles.microMono else SilicaTextStyles.captionMono) }
}

@Composable
private fun SilicaBadge(text: String, fg: Color, bg: Color, bold: Boolean = false) {
    Text(text, style = SilicaTextStyles.microMono.copy(fontWeight = if (bold) FontWeight.Bold else FontWeight.SemiBold), color = fg, modifier = Modifier.clip(RoundedCornerShape(5.dp)).background(bg).padding(horizontal = 7.dp, vertical = 3.dp))
}

@Composable
private fun SilicaProgressBar(fraction: Float, fill: Color, track: Color, radius: Dp = 4.dp, minDp: Dp = 0.dp) {
    Canvas(Modifier.fillMaxWidth().height(8.dp)) {
        val r = CornerRadius(radius.toPx(), radius.toPx())
        drawRoundRect(color = track, cornerRadius = r)
        drawRoundRect(color = fill, size = Size((size.width * fraction.coerceIn(0f, 1f)).coerceAtLeast(minDp.toPx()), size.height), cornerRadius = r)
    }
}

@Composable
private fun TwoPaneLayout(useTwoPane: Boolean, primaryWeight: Float = 0.52f, primary: @Composable ColumnScope.() -> Unit, secondary: @Composable ColumnScope.() -> Unit) {
    if (useTwoPane) {
        Row(Modifier.fillMaxSize().padding(horizontal = 16.dp), horizontalArrangement = Arrangement.spacedBy(16.dp)) {
            Column(Modifier.weight(primaryWeight).fillMaxHeight().verticalScroll(rememberScrollState()).padding(vertical = 16.dp), verticalArrangement = Arrangement.spacedBy(14.dp), content = primary)
            Column(Modifier.weight(1f - primaryWeight).fillMaxHeight().verticalScroll(rememberScrollState()).padding(vertical = 16.dp), verticalArrangement = Arrangement.spacedBy(14.dp), content = secondary)
        }
    } else {
        Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp), verticalArrangement = Arrangement.spacedBy(14.dp)) {
            primary()
            secondary()
        }
    }
}

@Composable
private fun SectionLinkRow(title: String, linkLabel: String, linkColor: Color, onLink: () -> Unit) {
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
        Text(title, style = SilicaTextStyles.microMono, color = LocalSilicaColors.current.textMuted)
        Box(Modifier.heightIn(min = 48.dp).clickable(role = Role.Button, onClick = onLink).padding(horizontal = 8.dp), contentAlignment = Alignment.Center) {
            Text(linkLabel, style = SilicaTextStyles.microMono, color = linkColor)
        }
    }
}

@Composable
private fun liveWaveMode(state: SandruneUiState, extraVoiceListening: Boolean = false): ChladniMode {
    val stream = LocalSandruneStream.current
    val streamingActive = state.isGenerating && !stream?.text.isNullOrEmpty()
    return ChladniMode.live(roofPct = state.roofMetrics.roofPercent, thinkingActive = state.isGenerating && !streamingActive, streamingActive = streamingActive, voiceListening = LocalSandruneVoiceListening.current || extraVoiceListening)
}

private fun formatOpt(value: Float?, fmt: String, fallback: String = "--"): String =
    value?.let { String.format(Locale.US, fmt, it) } ?: fallback

@Composable
private fun drawRunePath(index: Int, tint: Color, sizeDp: Dp) {
    Canvas(Modifier.size(sizeDp)) {
        val unit = size.width / 24
        val path = Path()
        for (line in runePaths[index]) {
            path.moveTo(line[0] * unit, line[1] * unit)
            for (i in 2 until line.size step 2) path.lineTo(line[i] * unit, line[i + 1] * unit)
        }
        drawPath(path, tint, style = Stroke(1.6.dp.toPx()))
    }
}

/**
 * Flagship Pale Silica Dunes & Kyanite Photolithography v6.2 Android Jetpack Compose application shell.
 */
@Composable
fun SandruneMobileApp(
    modifier: Modifier = Modifier,
    externalController: SandruneEngineController? = null,
    initialState: SandruneUiState = SandruneUiState()
) {
    val ownedController = remember(externalController) {
        if (externalController == null) SandruneEngineController() else null
    }
    val controller = externalController ?: ownedController!!
    DisposableEffect(ownedController) { onDispose { ownedController?.close() } }

    key(controller) {
        val uiStateHolder = remember(controller) { mutableStateOf(initialState) }
        val uiState = uiStateHolder.value
        var auxiliary by rememberSaveable { mutableStateOf<Int?>(null) }
        val active = auxiliary ?: dockTabs.indexOf(uiState.activeTab)
        fun updateUiState(transform: (SandruneUiState) -> SandruneUiState) {
            uiStateHolder.value = transform(uiStateHolder.value)
        }

        var nextMsgId by remember(controller) { mutableLongStateOf(1L) }
        val scope = rememberCoroutineScope()
        val context = LocalContext.current
        val haptic = LocalHapticFeedback.current
        val prefs = remember(context) { context.getSharedPreferences("sandrune_mobile_prefs", Context.MODE_PRIVATE) }
        val meshClient = remember(context) { SandruneMeshClient(context) }
        var activeGenerationJob by remember(controller) { mutableStateOf<Job?>(null) }
        var showAddPeerDialog by remember { mutableStateOf(false) }
        var addPeerInput by remember { mutableStateOf("") }
        var addPeerLabel by remember { mutableStateOf("") }
        var addPeerToken by remember { mutableStateOf("") }
        var addPeerError by remember { mutableStateOf<String?>(null) }

        val upsertMeshPeer: (MeshPeer, String?) -> Unit = { peer, tok ->
            updateUiState { cur ->
                val merged = SandruneMeshValidator.deduplicatePeers(cur.meshPeers + peer)
                val nextTokens = if (!tok.isNullOrBlank()) cur.meshPeerTokens + (peer.id to tok) else cur.meshPeerTokens
                cur.copy(meshPeers = merged, meshPeerTokens = nextTokens)
            }
        }
        val persistSettings: (Int, Int, Float) -> Unit = { ctx, maxTok, temp ->
            prefs.edit().putInt("ctx_size", ctx).putInt("max_tokens", maxTok).putFloat("temperature", temp).apply()
        }
        val persistRuntimePrefs: (Int, String, Int, String) -> Unit = { gpuL, kvQ, doryLoops, doryKv ->
            prefs.edit()
                .putInt("gpu_layers", gpuL)
                .putString("kv_quant", kvQ)
                .putInt("dory_loops", doryLoops)
                .putString("dory_kv_mode", doryKv)
                .apply()
        }
        val persistThemeMode: (SilicaThemeMode) -> Unit = { mode ->
            prefs.edit().putString("theme_mode", mode.name).apply()
        }
        val resolveDisplayDevice: (AndroidBackendInfo, Int) -> String = { info, gpuL ->
            val activeGpu = info.gpuDevice.ifBlank { info.vulkanDevice }
            when {
                gpuL == 0 && info.cpuVariant.isNotBlank() -> "CPU (${info.cpuVariant})"
                activeGpu.isNotBlank() -> activeGpu
                info.cpuVariant.isNotBlank() -> info.cpuVariant
                gpuL == 0 -> "Android CPU"
                info.gpuBackend.equals("opencl", ignoreCase = true) -> "Android OpenCL"
                else -> "Android Vulkan"
            }
        }
        val persistSavedPeers: (List<MeshPeer>, Map<String, String>) -> Unit = { peers, toks ->
            val arr = JSONArray()
            for (p in peers) {
                arr.put(JSONObject().put("id", p.id).put("name", p.name).put("host", p.host).put("port", p.port).put("scheme", p.scheme).put("transport", p.transport.name).put("token", toks[p.id] ?: ""))
            }
            prefs.edit().putString("saved_mesh_peers", arr.toString()).apply()
        }

        BackHandler(enabled = auxiliary != null || uiState.activeTab != SandruneMobileTab.CHAT) {
            if (auxiliary != null) auxiliary = null else updateUiState { it.copy(activeTab = SandruneMobileTab.CHAT) }
        }

        // A picker result is permission for this selected model and this
        // invocation only, not a persistent filename-based binding.
        var engramTarget by remember { mutableStateOf<ModelCatalogEntry?>(null) }
        var engramIdentity by remember { mutableStateOf<LocalFileIdentity?>(null) }
        val importEngramLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            val target = engramTarget
            val identity = engramIdentity
            engramTarget = null; engramIdentity = null
            val path = target?.filePath
            val current = uiStateHolder.value
            if (uri == null || target == null || identity == null || path.isNullOrBlank()) return@rememberLauncherForActivityResult
            if (current.isLoadingModel || current.isGenerating || current.loadedModelId != null ||
                current.selectedModelId != target.id || current.models.none { it.id == target.id && it.filePath == path }) {
                updateUiState { it.copy(statusError = "Model selection changed or another model is loaded. Select and load with .keng again.") }
                return@rememberLauncherForActivityResult
            }
            updateUiState { it.copy(isLoadingModel = true, statusError = null) }
            scope.launch {
                try {
                    var staged: ExplicitEngramFiles? = null
                    try {
                        val files = stageExplicitEngram(context, File(path), identity, uri)
                        staged = files
                        val fresh = uiStateHolder.value
                        if (fresh.selectedModelId != target.id || fresh.loadedModelId != null ||
                            fresh.models.none { it.id == target.id && it.filePath == path }) {
                            error("Model selection changed. Select and load with .keng again.")
                        }
                        staged = null // controller now owns cleanup even if coroutine cancellation discards the result
                        controller.loadExplicitModel(files, File(path), identity, fresh.contextSize, fresh.gpuLayers).fold(
                            onSuccess = { mem ->
                                haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                scope.launch {
                                    val info = controller.queryBackendInfo()
                                    val summary = controller.getTuneSummary()
                                    updateUiState {
                                        it.copy(
                                            loadedModelId = target.id,
                                            memorySnapshot = mem,
                                            backendInfo = info,
                                            tuneSummary = summary,
                                            deviceName = resolveDisplayDevice(info, fresh.gpuLayers)
                                        )
                                    }
                                }
                            },
                            onFailure = { err -> throw err }
                        )
                    } catch (err: Throwable) {
                        if (err is CancellationException) throw err
                        updateUiState { it.copy(statusError = err.message ?: "Explicit model load failed") }
                    } finally { staged?.remove() }
                } finally {
                    updateUiState { it.copy(isLoadingModel = false) }
                }
            }
        }

        val importModelLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            val current = uiStateHolder.value
            if (uri == null || current.isLoadingModel || current.isGenerating) return@rememberLauncherForActivityResult
            updateUiState { it.copy(isLoadingModel = true, statusError = null) }
            scope.launch {
                val res = try { importLocalModel(context = context, uri = uri, loadedModelId = current.loadedModelId) }
                catch (ce: CancellationException) {
                    updateUiState { it.copy(isLoadingModel = false) }
                    throw ce
                }
                res.fold(
                    onSuccess = { imported ->
                        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                        updateUiState { it.withImportedModel(imported).copy(isLoadingModel = false) }
                    },
                    onFailure = { err -> updateUiState { it.copy(isLoadingModel = false, statusError = err.message ?: "Failed to import GGUF model") } }
                )
            }
        }

        val refreshPersistedModels: () -> Unit = {
            scope.launch {
                val mem = controller.queryMemory()
                val info = controller.queryBackendInfo()
                val persisted = loadPersistedModels(context)
                updateUiState {
                    it.copy(
                        memorySnapshot = mem,
                        backendInfo = info,
                        deviceName = resolveDisplayDevice(info, it.gpuLayers)
                    ).withPersistedModels(persisted)
                }
            }
        }

        LaunchedEffect(controller) {
            withContext(Dispatchers.IO) { ExplicitDirectoryLease.scavenge(context.noBackupFilesDir) }
            val savedRaw = prefs.getString("saved_mesh_peers", null)
            val loadedPeers = mutableListOf<MeshPeer>()
            val loadedTokens = mutableMapOf<String, String>()
            if (!savedRaw.isNullOrBlank()) {
                runCatching {
                    val arr = JSONArray(savedRaw)
                    for (i in 0 until arr.length()) {
                        val o = arr.getJSONObject(i)
                        val host = o.optString("host")
                        val port = o.optInt("port", 8080)
                        val (canon, transport) = SandruneMeshValidator.classifyHost(host)
                        val peer = MeshPeer(
                            id = SandruneMeshValidator.peerId(canon, port),
                            name = o.optString("name", canon).ifEmpty { canon },
                            host = canon,
                            port = port,
                            scheme = SandruneMeshValidator.validateScheme(o.optString("scheme", "http")),
                            transport = transport
                        )
                        loadedPeers.add(peer)
                        val tok = o.optString("token", "")
                        if (tok.isNotBlank()) loadedTokens[peer.id] = tok
                    }
                }.onFailure {
                    System.err.println("[SandRunes] failed to restore saved mesh peers: ${it.javaClass.simpleName}")
                }
            }
            val savedTheme = runCatching {
                SilicaThemeMode.valueOf(prefs.getString("theme_mode", SilicaThemeMode.SYSTEM.name) ?: SilicaThemeMode.SYSTEM.name)
            }.getOrDefault(SilicaThemeMode.SYSTEM)
            val savedGpuLayers = prefs.getInt("gpu_layers", 99)
            val savedKvQuant = prefs.getString("kv_quant", "auto") ?: "auto"
            val savedDoryLoops = prefs.getInt("dory_loops", 0).coerceIn(0, 4)
            val savedDoryKv = prefs.getString("dory_kv_mode", "").orEmpty().let {
                if (it == "last_loop" || it == "per_loop") it else ""
            }
            val nativeErr = SandruneEngine.nativeLoadError
            updateUiState {
                it.copy(
                    themeMode = savedTheme,
                    contextSize = prefs.getInt("ctx_size", 4096),
                    maxTokens = prefs.getInt("max_tokens", 2048),
                    temperature = prefs.getFloat("temperature", 0.7f),
                    gpuLayers = savedGpuLayers,
                    backend = if (savedGpuLayers == 0) AndroidBackendType.CPU else AndroidBackendType.VULKAN_1_4,
                    kvQuant = savedKvQuant,
                    doryActiveLoops = savedDoryLoops,
                    doryKvMode = savedDoryKv,
                    nativeLoadError = nativeErr,
                    statusError = nativeErr ?: it.statusError,
                    meshPeers = SandruneMeshValidator.deduplicatePeers(it.meshPeers + loadedPeers),
                    meshPeerTokens = it.meshPeerTokens + loadedTokens
                )
            }
            refreshPersistedModels()
        }

        val appLifecycleOwner = LocalLifecycleOwner.current
        DisposableEffect(appLifecycleOwner, controller, meshClient) {
            val observer = LifecycleEventObserver { _, event ->
                when (event) {
                    Lifecycle.Event.ON_RESUME -> refreshPersistedModels()
                    Lifecycle.Event.ON_START -> runCatching { meshClient.startLanDiscovery { upsertMeshPeer(it, null) } }
                    Lifecycle.Event.ON_STOP -> runCatching { meshClient.stopLanDiscovery() }
                    else -> Unit
                }
            }
            appLifecycleOwner.lifecycle.addObserver(observer)
            onDispose {
                runCatching { meshClient.shutdown() }
                appLifecycleOwner.lifecycle.removeObserver(observer)
            }
        }

        SilicaTheme(themeMode = uiState.themeMode) {
            val colors = LocalSilicaColors.current
            val refreshTelemetry: () -> Unit = {
                scope.launch {
                    val mem = controller.queryMemory()
                    updateUiState { it.copy(memorySnapshot = mem) }
                }
            }
            val selectDestination: (Int) -> Unit = { index ->
                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                auxiliary = index.takeIf { it >= dockTabs.size }
                dockTabs.getOrNull(index)?.let { tab -> updateUiState { it.copy(activeTab = tab) } }
            }
            val goToTab: (SandruneMobileTab) -> Unit = { tab ->
                auxiliary = null
                updateUiState { it.copy(activeTab = tab) }
            }
            val openAddPeer: () -> Unit = {
                addPeerError = null
                showAddPeerDialog = true
            }
            val cycleTheme: () -> Unit = {
                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                val next = when (uiStateHolder.value.themeMode) {
                    SilicaThemeMode.SYSTEM -> SilicaThemeMode.DARK
                    SilicaThemeMode.DARK -> SilicaThemeMode.LIGHT
                    SilicaThemeMode.LIGHT -> SilicaThemeMode.SYSTEM
                }
                persistThemeMode(next)
                updateUiState { it.copy(themeMode = next) }
            }
            val handleToggleLoadModel: (ModelCatalogEntry) -> Unit = { entry ->
                val current = uiStateHolder.value
                if (!current.isLoadingModel && !current.isGenerating) {
                    if (current.loadedModelId == entry.id) {
                        updateUiState { it.copy(isLoadingModel = true, statusError = null) }
                        scope.launch {
                            var unloadErr: String? = null
                            try {
                                controller.unloadModel()
                            } catch (ce: CancellationException) {
                                throw ce
                            } catch (t: Throwable) {
                                unloadErr = t.message ?: "Model unload failed"
                            } finally {
                                val info = controller.queryBackendInfo()
                                updateUiState {
                                    it.copy(
                                        isLoadingModel = false,
                                        loadedModelId = null,
                                        backendInfo = info,
                                        tuneSummary = "",
                                        deviceName = resolveDisplayDevice(info, it.gpuLayers),
                                        statusError = unloadErr
                                    )
                                }
                            }
                        }
                    } else if (entry.filePath.isNullOrBlank()) {
                        updateUiState { it.copy(statusError = "Select a local GGUF file path for ${entry.name} before loading.") }
                    } else {
                        val path = entry.filePath
                        updateUiState { it.copy(isLoadingModel = true, statusError = null) }
                        scope.launch {
                            controller.loadModel(
                                modelPath = path,
                                nCtx = current.contextSize,
                                nGpuLayers = current.gpuLayers,
                                engramPath = null,
                                kvQuant = current.kvQuant,
                                doryActiveLoops = current.doryActiveLoops,
                                doryKvMode = current.doryKvMode
                            ).fold(
                                onSuccess = { mem ->
                                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                    val info = controller.queryBackendInfo()
                                    val summary = controller.getTuneSummary()
                                    updateUiState {
                                        it.copy(
                                            isLoadingModel = false,
                                            loadedModelId = entry.id,
                                            memorySnapshot = mem,
                                            backendInfo = info,
                                            tuneSummary = summary,
                                            deviceName = resolveDisplayDevice(info, current.gpuLayers)
                                        )
                                    }
                                },
                                onFailure = { err -> updateUiState { it.copy(isLoadingModel = false, loadedModelId = null, statusError = err.message ?: "Model load failed") } }
                            )
                        }
                    }
                }
            }
            val handleRetryOnCpu: () -> Unit = {
                val cur = uiStateHolder.value
                val sel = cur.models.firstOrNull { it.id == cur.selectedModelId && !it.filePath.isNullOrBlank() }
                persistRuntimePrefs(0, cur.kvQuant, cur.doryActiveLoops, cur.doryKvMode)
                updateUiState { it.copy(gpuLayers = 0, backend = AndroidBackendType.CPU, statusError = null) }
                if (sel != null) {
                    handleToggleLoadModel(sel)
                }
            }
            val handleStopGeneration: () -> Unit = {
                controller.requestStop()
                activeGenerationJob?.cancel()
                activeGenerationJob = null
                updateUiState { cur ->
                    val partial = cur.streamingPreview.trim()
                    val nextMsgs = if (partial.isNotEmpty()) cur.messages + ChatMessage(nextMsgId++, ChatRole.ASSISTANT, "$partial\n[Generation stopped]", sourceLabel = cur.selectedMeshPeer?.name ?: if (cur.gpuLayers == 0) "CPU" else cur.backend.label) else cur.messages
                    cur.copy(isGenerating = false, streamingPreview = "", messages = nextMsgs)
                }
            }
            val handleSendPrompt: () -> Unit = {
                val current = uiStateHolder.value
                val prompt = current.promptDraft.trim()
                if (prompt.isNotEmpty() && !current.isGenerating && !current.isLoadingModel) {
                    val maxTokensSnapshot = current.maxTokens
                    val tempSnapshot = current.temperature
                    val topPSnapshot = current.topP
                    val remotePeer = current.selectedMeshPeer
                    val remoteToken = remotePeer?.let { current.meshPeerTokens[it.id] }
                    val priorHistory = current.messages
                    val originLabel = remotePeer?.name ?: if (current.gpuLayers == 0) "CPU" else current.backend.label
                    updateUiState {
                        it.copy(
                            promptDraft = "",
                            isGenerating = true,
                            streamingPreview = "",
                            statusError = null,
                            messages = it.messages + ChatMessage(nextMsgId++, ChatRole.USER, prompt)
                        )
                    }
                    lateinit var launchedJob: Job
                    launchedJob = scope.launch {
                        val startMs = System.nanoTime()
                        fun fail(err: Throwable, fallback: String) {
                            if (err is CancellationException) throw err
                            val msg = err.message ?: fallback
                            updateUiState { cur ->
                                cur.copy(
                                    isGenerating = false,
                                    streamingPreview = "",
                                    statusError = msg,
                                    promptDraft = cur.promptDraft.ifEmpty { prompt },
                                    messages = cur.messages + ChatMessage(nextMsgId++, ChatRole.SYSTEM, msg)
                                )
                            }
                        }
                        if (remotePeer != null) {
                            val meshHistory = buildList {
                                for (m in priorHistory) {
                                    if (m.role == ChatRole.USER) {
                                        add(SandruneMeshClient.MeshChatMessage(role = "user", content = m.content))
                                    } else if (m.role == ChatRole.ASSISTANT) {
                                        add(SandruneMeshClient.MeshChatMessage(role = "assistant", content = if (m.content == THINK_LIMIT_NOTICE) "" else m.content, reasoningContent = m.reasoningContent))
                                    }
                                }
                                add(SandruneMeshClient.MeshChatMessage(role = "user", content = prompt))
                            }
                            var lastPushNs = 0L
                            val remoteRes = withContext(Dispatchers.IO) {
                                runCatching {
                                    meshClient.streamChatMessages(
                                        peer = remotePeer,
                                        messages = meshHistory,
                                        token = remoteToken,
                                        maxTokens = maxTokensSnapshot,
                                        temperature = tempSnapshot,
                                        topP = topPSnapshot,
                                        onDelta = { partial ->
                                            val now = System.nanoTime()
                                            if (now - lastPushNs >= 40_000_000L && launchedJob.isActive) {
                                                lastPushNs = now
                                                scope.launch(Dispatchers.Main) {
                                                    if (launchedJob.isActive && uiStateHolder.value.isGenerating) {
                                                        updateUiState { it.copy(streamingPreview = partial) }
                                                    }
                                                }
                                            }
                                        }
                                    )
                                }
                            }
                            val elapsedSec = max(0.001f, (System.nanoTime() - startMs) / 1_000_000_000f)
                            remoteRes.fold(
                                onSuccess = { reply ->
                                    val visible = reply.visibleContent.ifEmpty { if (reply.finishReason == "length" && reply.reasoningContent.isNotEmpty()) THINK_LIMIT_NOTICE else "" }
                                    val tps = max(1, (visible + " " + reply.reasoningContent).trim().split(Regex("\\s+")).size) / elapsedSec
                                    updateUiState {
                                        it.copy(
                                            isGenerating = false,
                                            streamingPreview = "",
                                            lastTokensPerSecond = tps,
                                            messages = it.messages + ChatMessage(nextMsgId++, ChatRole.ASSISTANT, visible, tps, reply.reasoningContent.ifEmpty { null }, sourceLabel = originLabel)
                                        )
                                    }
                                },
                                onFailure = { fail(it, "Remote mesh generation failed") }
                            )
                        } else {
                            val roles = mutableListOf<String>()
                            val contents = mutableListOf<String>()
                            for (m in priorHistory.takeLast(32)) {
                                if (m.role == ChatRole.USER) {
                                    roles.add("user")
                                    contents.add(m.content)
                                } else if (m.role == ChatRole.ASSISTANT && m.content.isNotBlank()) {
                                    roles.add("assistant")
                                    contents.add(m.content)
                                }
                            }
                            roles.add("user")
                            contents.add(prompt)
                            val formattedPrompt = controller.formatChatHistory(roles.toTypedArray(), contents.toTypedArray()).ifEmpty { prompt }
                            val streamBuf = StringBuilder()
                            var lastPushNs = 0L
                            val res = controller.generateStreaming(
                                prompt = formattedPrompt,
                                maxTokens = maxTokensSnapshot,
                                temperature = tempSnapshot,
                                topP = topPSnapshot,
                                onToken = { piece ->
                                    streamBuf.append(piece)
                                    val now = System.nanoTime()
                                    if (now - lastPushNs >= 40_000_000L && launchedJob.isActive) {
                                        lastPushNs = now
                                        val snap = streamBuf.toString()
                                        scope.launch(Dispatchers.Main) {
                                            if (launchedJob.isActive && uiStateHolder.value.isGenerating) {
                                                updateUiState { it.copy(streamingPreview = snap) }
                                            }
                                        }
                                    }
                                }
                            )
                            val elapsedSec = max(0.001f, (System.nanoTime() - startMs) / 1_000_000_000f)
                            res.fold(
                                onSuccess = { output ->
                                    val nativeToks = controller.lastGeneratedTokenCount()
                                    val tokCount = if (nativeToks > 0) nativeToks else max(1, output.trim().split(Regex("\\s+")).size)
                                    val tps = tokCount / elapsedSec
                                    updateUiState { it.copy(isGenerating = false, streamingPreview = "", lastTokensPerSecond = tps, messages = it.messages + ChatMessage(nextMsgId++, ChatRole.ASSISTANT, output, tps, sourceLabel = originLabel)) }
                                },
                                onFailure = { fail(it, "Generation failed") }
                            )
                        }
                        if (activeGenerationJob === launchedJob) activeGenerationJob = null
                    }
                    activeGenerationJob = launchedJob
                }
            }

            val movableWorkspace = remember {
                movableContentOf<SandruneUiState, Int?, SilicaViewport> { curState, curAux, vp ->
                    val curActive = curAux ?: dockTabs.indexOf(curState.activeTab)
                    val selectKernel: (Int) -> Unit = { idx ->
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        updateUiState { it.copy(selectedKernelIndex = idx) }
                    }
                    if (curAux != null) {
                        if (curActive == 3) {
                            CodeReceiptsScreen(
                                state = curState,
                                viewport = vp,
                                onSelectKernel = selectKernel,
                                onSelectMeshPeer = { peer ->
                                    updateUiState { it.copy(selectedMeshPeer = peer, messages = emptyList(), statusError = null) }
                                    if (peer != null) goToTab(SandruneMobileTab.CHAT)
                                },
                                onAddMeshPeer = openAddPeer,
                                onRemoveMeshPeer = { peerId ->
                                    updateUiState { cur ->
                                        val nextPeers = cur.meshPeers.filterNot { it.id == peerId }
                                        val nextToks = cur.meshPeerTokens - peerId
                                        persistSavedPeers(nextPeers, nextToks)
                                        cur.copy(meshPeers = nextPeers, meshPeerTokens = nextToks, selectedMeshPeer = if (cur.selectedMeshPeer?.id == peerId) null else cur.selectedMeshPeer)
                                    }
                                }
                            )
                        } else {
                            EvolveLedgerScreen(state = curState, viewport = vp, onOpenChat = { goToTab(SandruneMobileTab.CHAT) })
                        }
                    } else when (curState.activeTab) {
                        SandruneMobileTab.CHAT -> ChatScreen(
                            state = curState,
                            viewport = vp,
                            onPromptChange = { draft -> updateUiState { it.copy(promptDraft = draft) } },
                            onOpenModels = { goToTab(SandruneMobileTab.MODELS) },
                            onConnectMesh = openAddPeer,
                            onSelectMeshPeer = { peer -> updateUiState { it.copy(selectedMeshPeer = peer, messages = emptyList(), statusError = null) } },
                            onToggleLoadModel = handleToggleLoadModel,
                            onClear = {
                                scope.launch { controller.resetHistory() }
                                updateUiState { it.copy(messages = emptyList(), statusError = null) }
                            },
                            onSend = handleSendPrompt,
                            onStop = handleStopGeneration
                        )
                        SandruneMobileTab.SILICON -> SiliconTelemetryScreen(
                            state = curState,
                            viewport = vp,
                            onSelectKernel = selectKernel,
                            onSelectBackend = { backend ->
                                if (backend != AndroidBackendType.NNAPI) {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    val cur = uiStateHolder.value
                                    val nextGpu = if (backend == AndroidBackendType.CPU) 0 else if (cur.gpuLayers == 0) 99 else cur.gpuLayers
                                    persistRuntimePrefs(nextGpu, cur.kvQuant, cur.doryActiveLoops, cur.doryKvMode)
                                    val note = if (cur.loadedModelId != null && nextGpu != cur.gpuLayers) "Unload and reload model to apply backend change." else null
                                    updateUiState { it.copy(backend = backend, gpuLayers = nextGpu, statusError = note ?: it.statusError, deviceName = resolveDisplayDevice(it.backendInfo, nextGpu)) }
                                }
                            },
                            onOpenChat = { goToTab(SandruneMobileTab.CHAT) },
                            onOpenModels = { goToTab(SandruneMobileTab.MODELS) },
                            onToggleLoadModel = handleToggleLoadModel,
                            onPlanFleet = {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                updateUiState { s -> s.copy(fleetPlan = evaluateMobileFleetPlan(s)) }
                            },
                            onFailoverDrill = {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                updateUiState { s ->
                                    val p = s.fleetPlan ?: evaluateMobileFleetPlan(s)
                                    s.copy(fleetPlan = p, failoverDrill = evaluateMobileFailoverDrill(s, p))
                                }
                            }
                        )
                        SandruneMobileTab.MODELS -> ModelsSettingsScreen(
                            state = curState,
                            viewport = vp,
                            onImportModel = { importModelLauncher.launch(arrayOf("*/*")) },
                            onImportEngram = {
                                val cur = uiStateHolder.value
                                val selected = cur.models.firstOrNull { it.id == cur.selectedModelId && !it.filePath.isNullOrBlank() }
                                if (selected != null && cur.loadedModelId == null && !cur.isLoadingModel && !cur.isGenerating) {
                                    val identity = runCatching { LocalFileIdentity.capture(File(requireNotNull(selected.filePath))) }.getOrNull()
                                    if (identity == null) {
                                        updateUiState { it.copy(statusError = "Model identity unavailable. Select again.") }
                                    } else {
                                        engramTarget = selected; engramIdentity = identity
                                        importEngramLauncher.launch(arrayOf("*/*"))
                                    }
                                }
                            },
                            onConnectMesh = openAddPeer,
                            onDeleteModel = { entry ->
                                scope.launch {
                                    val delRes = withContext(Dispatchers.IO) {
                                        runCatching { deleteImportedModelFile(entry, File(context.filesDir, "sandrune_models"), uiStateHolder.value.loadedModelId) }
                                    }
                                    delRes.fold(
                                        onSuccess = {
                                            updateUiState { s ->
                                                val remaining = s.models.filterNot { it.id == entry.id }
                                                val nextSel = if (s.selectedModelId == entry.id) remaining.firstOrNull()?.id.orEmpty() else s.selectedModelId
                                                s.copy(models = remaining, selectedModelId = nextSel, statusError = null)
                                            }
                                        },
                                        onFailure = { err -> updateUiState { it.copy(statusError = err.message ?: "Delete failed") } }
                                    )
                                }
                            },
                            onUpdateSettings = { ctx, maxTok, temp, persist ->
                                if (persist) persistSettings(ctx, maxTok, temp)
                                updateUiState { it.copy(contextSize = ctx, maxTokens = maxTok, temperature = temp) }
                            },
                            onUpdateRuntime = { gpuL, kvQ, doryLoops, doryKv ->
                                persistRuntimePrefs(gpuL, kvQ, doryLoops, doryKv)
                                val cur = uiStateHolder.value
                                val changed = gpuL != cur.gpuLayers || kvQ != cur.kvQuant || doryLoops != cur.doryActiveLoops || doryKv != cur.doryKvMode
                                val note = if (cur.loadedModelId != null && changed) "Unload and reload model to apply runtime change." else null
                                updateUiState {
                                    it.copy(
                                        gpuLayers = gpuL,
                                        backend = if (gpuL == 0) AndroidBackendType.CPU else AndroidBackendType.VULKAN_1_4,
                                        kvQuant = kvQ,
                                        doryActiveLoops = doryLoops,
                                        doryKvMode = doryKv,
                                        deviceName = resolveDisplayDevice(it.backendInfo, gpuL),
                                        statusError = note
                                    )
                                }
                            },
                            onRetryOnCpu = handleRetryOnCpu,
                            onSelectModel = { id -> updateUiState { it.copy(selectedModelId = id) } },
                            onToggleLoadModel = handleToggleLoadModel,
                            onSelectThemeMode = { mode ->
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                persistThemeMode(mode)
                                updateUiState { it.copy(themeMode = mode) }
                            }
                        )
                    }
                }
            }

            if (showAddPeerDialog) {
                AlertDialog(
                    onDismissRequest = { showAddPeerDialog = false },
                    title = { Text("Add Tailnet / LAN Host", style = SilicaTextStyles.sectionHeading, color = colors.textPrimary) },
                    text = {
                        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                            OutlinedTextField(value = addPeerInput, onValueChange = { addPeerInput = it }, label = { Text("host:port or sandrunes://pair?...") }, singleLine = true)
                            OutlinedTextField(value = addPeerLabel, onValueChange = { addPeerLabel = it }, label = { Text("Label (optional)") }, singleLine = true)
                            OutlinedTextField(value = addPeerToken, onValueChange = { addPeerToken = it }, label = { Text("Bearer token (optional)") }, singleLine = true, visualTransformation = PasswordVisualTransformation())
                            addPeerError?.let { Text(it, style = SilicaTextStyles.microMono, color = colors.criticalRed) }
                        }
                    },
                    confirmButton = {
                        TextButton(onClick = {
                            runCatching { parseManualMeshEndpoint(addPeerInput, addPeerLabel, addPeerToken) }.fold(
                                onSuccess = { (peer, tok) ->
                                    val cur = uiStateHolder.value
                                    val nextPeers = SandruneMeshValidator.deduplicatePeers(cur.meshPeers + peer)
                                    val nextToks = if (!tok.isNullOrBlank()) cur.meshPeerTokens + (peer.id to tok) else cur.meshPeerTokens
                                    persistSavedPeers(nextPeers, nextToks)
                                    updateUiState { it.copy(meshPeers = nextPeers, meshPeerTokens = nextToks, selectedMeshPeer = peer, statusError = null) }
                                    addPeerInput = ""
                                    addPeerLabel = ""
                                    addPeerToken = ""
                                    addPeerError = null
                                    showAddPeerDialog = false
                                },
                                onFailure = { err -> addPeerError = err.message ?: "Invalid host or pairing URI" }
                            )
                        }) { Text("Save") }
                    },
                    dismissButton = { TextButton(onClick = { showAddPeerDialog = false }) { Text("Cancel") } }
                )
            }

            BoxWithConstraints(modifier = modifier.fillMaxSize().background(colors.background)) {
                SilicaAsciiBackground(modifier = Modifier.fillMaxSize())
                val viewport = SilicaViewport(widthDp = maxWidth.value, heightDp = maxHeight.value)
                Scaffold(
                    modifier = Modifier.fillMaxSize(),
                    containerColor = Color.Transparent,
                    contentWindowInsets = WindowInsets.safeDrawing,
                    topBar = { if (!viewport.useNavRail) SilicaTopHeader(dockLabels[active], uiState.backend.label, refreshTelemetry) },
                    bottomBar = { if (!viewport.useNavRail) WaferDock(active, selectDestination) }
                ) { innerPadding ->
                    BoxWithConstraints(Modifier.fillMaxSize().padding(innerPadding).consumeWindowInsets(innerPadding)) {
                        val safeViewport = SilicaViewport(widthDp = maxWidth.value, heightDp = maxHeight.value)
                        if (viewport.useNavRail) {
                            Row(Modifier.fillMaxSize()) {
                                WaferNavRail(active, safeViewport.isCompactHeight, uiState.themeMode, selectDestination, cycleTheme, refreshTelemetry)
                                Box(Modifier.width(1.dp).fillMaxHeight().background(colors.borderHairline))
                                Column(Modifier.weight(1f).fillMaxHeight()) {
                                    WideCommandHeader(active, safeViewport.isCompactHeight, uiState, { goToTab(SandruneMobileTab.MODELS) }) {
                                        updateUiState { it.copy(messages = emptyList(), statusError = null) }
                                    }
                                    HorizontalDivider(color = colors.borderHairline, thickness = 1.dp)
                                    Box(Modifier.weight(1f).fillMaxWidth()) { movableWorkspace(uiState, auxiliary, safeViewport) }
                                }
                            }
                        } else {
                            movableWorkspace(uiState, auxiliary, safeViewport)
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun SilicaTopHeader(title: String, subtitle: String, onRefresh: () -> Unit) {
    val colors = LocalSilicaColors.current
    Row(Modifier.fillMaxWidth().background(colors.background).statusBarsPadding().padding(horizontal = 18.dp, vertical = 12.dp), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            SilicaLogoMark(color = colors.euvCyan, modifier = Modifier.size(24.dp))
            Text(title, style = SilicaTextStyles.screenTitle, color = colors.textPrimary)
        }
        Box(Modifier.heightIn(min = 48.dp).clip(RoundedCornerShape(8.dp)).clickable(onClick = onRefresh).semantics {
            contentDescription = "Backend $subtitle. Tap to refresh telemetry."
            role = Role.Button
        }.padding(horizontal = 8.dp), contentAlignment = Alignment.Center) {
            Text(subtitle, style = SilicaTextStyles.captionMono, color = colors.euvCyan)
        }
    }
}

@Composable
private fun WaferNavRail(active: Int, compactHeight: Boolean, themeMode: SilicaThemeMode, onSelect: (Int) -> Unit, onCycleTheme: () -> Unit, onRefresh: () -> Unit) {
    val colors = LocalSilicaColors.current
    Column(Modifier.width(if (compactHeight) 64.dp else 80.dp).fillMaxHeight().background(colors.surface).statusBarsPadding().navigationBarsPadding().verticalScroll(rememberScrollState()).padding(vertical = if (compactHeight) 6.dp else 10.dp), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(if (compactHeight) 4.dp else 6.dp)) {
        if (!compactHeight) {
            Box(Modifier.size(40.dp).silicaBox(colors.surfaceWell, colors.borderHairline, 8.dp), contentAlignment = Alignment.Center) {
                SilicaLogoMark(color = colors.euvCyan, modifier = Modifier.size(24.dp))
            }
            Text("SR", style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.Bold), color = colors.euvCyan)
            HorizontalDivider(Modifier.width(36.dp), color = colors.borderHairline, thickness = 1.dp)
        }
        dockLabels.forEachIndexed { index, label ->
            val isSelected = (active == index)
            val tint = if (isSelected) colors.euvCyan else colors.textMuted
            Row(Modifier.fillMaxWidth().heightIn(min = if (compactHeight) 48.dp else 54.dp).clickable(role = Role.Tab) { onSelect(index) }.semantics {
                selected = isSelected
                contentDescription = label
            }, verticalAlignment = Alignment.CenterVertically) {
                Box(Modifier.size(3.dp, if (compactHeight) 24.dp else 32.dp).background(if (isSelected) tint else Color.Transparent))
                Column(Modifier.weight(1f).padding(horizontal = 5.dp, vertical = 4.dp).silicaBox(if (isSelected) colors.euvCyanSoft else Color.Transparent, radius = 8.dp).padding(vertical = if (compactHeight) 4.dp else 6.dp), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(if (compactHeight) 2.dp else 4.dp)) {
                    drawRunePath(index, tint, if (compactHeight) 18.dp else 22.dp)
                    Text(label, style = SilicaTextStyles.microMono, color = tint, maxLines = 1, overflow = TextOverflow.Ellipsis)
                }
            }
        }
        Spacer(Modifier.height(if (compactHeight) 2.dp else 12.dp))
        HorizontalDivider(Modifier.width(36.dp), color = colors.borderHairline, thickness = 1.dp)
        RailAction(themeMode.displayName, "Cycle appearance: ${themeMode.displayName}", onCycleTheme)
        RailAction("Sync", "Refresh silicon telemetry", onRefresh)
    }
}

@Composable
private fun RailAction(label: String, a11y: String, onClick: () -> Unit) {
    Column(Modifier.heightIn(min = 48.dp).clip(RoundedCornerShape(8.dp)).clickable(role = Role.Button, onClick = onClick).semantics { contentDescription = a11y }.padding(horizontal = 6.dp, vertical = 6.dp), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.Center) {
        Text(label, style = SilicaTextStyles.microMono, color = LocalSilicaColors.current.textSecondary, maxLines = 1, overflow = TextOverflow.Ellipsis)
    }
}

@Composable
private fun WideCommandHeader(active: Int, compactHeight: Boolean, state: SandruneUiState, onOpenModels: () -> Unit, onClearChat: () -> Unit) {
    val colors = LocalSilicaColors.current
    val metrics = state.roofMetrics
    val mem = state.memorySnapshot
    val titles = listOf("01 // SILICON ROOF", "02 // WORKBENCH CHAT", "03 // LOCAL MODELS", "04 // ROOF RECEIPTS", "05 // EVOLVE LEDGER")
    Row(Modifier.fillMaxWidth().background(colors.surface).statusBarsPadding().padding(horizontal = 14.dp, vertical = if (compactHeight) 5.dp else 9.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        Column(Modifier.widthIn(min = 130.dp, max = 230.dp)) {
            Text(titles[active.coerceIn(0, titles.lastIndex)], style = SilicaTextStyles.captionMono.copy(fontWeight = FontWeight.Bold), color = colors.euvCyan, maxLines = 1, overflow = TextOverflow.Ellipsis)
            Text("SANDRUNES by KyaniteLabs \u00B7 ${metrics.backend.label}", style = SilicaTextStyles.microMono, color = colors.textMuted, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
        Row(Modifier.weight(1f).horizontalScroll(rememberScrollState()), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(Modifier.heightIn(min = 48.dp).silicaBox(colors.surfaceWell, colors.borderHairline, 999.dp).clickable(role = Role.Button, onClick = onOpenModels).semantics { contentDescription = "Active model status, open Models" }.padding(horizontal = 10.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Box(Modifier.size(7.dp).clip(CircleShape).background(if (state.loadedModel != null) colors.roofVerified else colors.slcAmber))
                Text(state.loadedModel?.let { "${it.name} ${it.parameterScale}" } ?: "No model loaded", style = SilicaTextStyles.microMono, color = colors.textPrimary, maxLines = 1, overflow = TextOverflow.Ellipsis)
            }
            Row(Modifier.silicaBox(colors.surfaceWell, colors.borderHairline, 999.dp).padding(horizontal = 10.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Text(formatOpt(metrics.roofPercent, "%.1f%%", "--%"), style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.SemiBold), color = colors.euvCyan)
                Text(formatOpt(metrics.bandwidthGBs, "%.1f GB/s", "-- GB/s"), style = SilicaTextStyles.microMono, color = colors.textSecondary)
                Text(metrics.memoryPathBadge, style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.SemiBold), color = if (metrics.isSLCCacheAssisted) colors.slcBadgeText else colors.roofVerified)
            }
            state.lastTokensPerSecond?.let { Text(String.format(Locale.US, "%.1f t/s", it), style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.SemiBold), color = colors.roofVerified, modifier = Modifier.clip(pillShape).background(colors.roofVerified.copy(alpha = 0.14f)).padding(horizontal = 8.dp, vertical = 6.dp)) }
            if (mem.ok && mem.memTotalMiB > 0) Text(String.format(Locale.US, "%.1f/%.1f GiB", mem.memAvailableMiB / 1024f, mem.memTotalMiB / 1024f), style = SilicaTextStyles.microMono, color = if (mem.lowMemory) colors.criticalRed else colors.textSecondary, modifier = Modifier.clip(pillShape).background(colors.surfaceWell).padding(horizontal = 8.dp, vertical = 6.dp))
        }
        if (active == 1 && state.messages.isNotEmpty()) {
            Text("Clear", style = SilicaTextStyles.captionMono.copy(fontWeight = FontWeight.SemiBold), color = colors.euvCyan, modifier = Modifier.heightIn(min = 48.dp).clickable(role = Role.Button, onClick = onClearChat).semantics { contentDescription = "Clear conversation" }.padding(horizontal = 10.dp, vertical = 14.dp))
        }
    }
}

@Composable
private fun WaferDock(active: Int, onSelect: (Int) -> Unit) {
    val colors = LocalSilicaColors.current
    Row(Modifier.fillMaxWidth().background(colors.surface).navigationBarsPadding()) {
        dockLabels.forEachIndexed { index, label ->
            val tint = if (active == index) colors.euvCyan else colors.textMuted
            Column(
                modifier = Modifier.weight(1f).clickable(role = Role.Tab) { onSelect(index) }.semantics { selected = active == index }.padding(top = 8.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(5.dp)
            ) {
                drawRunePath(index, tint, 24.dp)
                Text(label, style = SilicaTextStyles.microMono, color = tint)
                Box(Modifier.size(32.dp, 3.dp).background(if (active == index) tint else Color.Transparent))
            }
        }
    }
}

@Composable
private fun ChatScreen(
    state: SandruneUiState,
    viewport: SilicaViewport,
    onPromptChange: (String) -> Unit,
    onOpenModels: () -> Unit,
    onConnectMesh: () -> Unit,
    onSelectMeshPeer: (MeshPeer?) -> Unit,
    onToggleLoadModel: (ModelCatalogEntry) -> Unit,
    onClear: () -> Unit,
    onSend: () -> Unit,
    onStop: () -> Unit
) {
    val isWide = viewport.useTwoPane
    val colors = LocalSilicaColors.current
    val listState = rememberLazyListState()
    val starterPrompts = remember {
        listOf(
            "Explain Vulkan memory bandwidth limits and how quantization reduces DRAM traffic.",
            "Compare KV-cache memory growth at 4k vs 32k context under mobile memory headroom.",
            "Outline a race-free coroutine pattern for streaming token generation."
        )
    }

    val context = LocalContext.current
    var draft by rememberSaveable(stateSaver = TextFieldValue.Saver) { mutableStateOf(TextFieldValue(state.promptDraft, TextRange(state.promptDraft.length))) }
    val speech = remember(context) {
        LocalSpeechDictation(context) { value ->
            draft = value
            onPromptChange(value.text)
        }
    }
    val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { speech.permissionResult(it) }
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    DisposableEffect(lifecycle, speech) {
        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_RESUME -> speech.resume()
                Lifecycle.Event.ON_PAUSE -> speech.pause()
                Lifecycle.Event.ON_STOP -> speech.interrupt()
                else -> Unit
            }
        }
        lifecycle.addObserver(observer)
        onDispose {
            lifecycle.removeObserver(observer)
            speech.interrupt()
        }
    }
    LaunchedEffect(state.promptDraft) {
        if (state.promptDraft != draft.text) {
            speech.interrupt()
            draft = TextFieldValue(state.promptDraft, TextRange(state.promptDraft.length))
        }
    }
    LaunchedEffect(state.messages.size) {
        if (state.messages.isNotEmpty()) listState.scrollToItem(state.messages.size - 1)
    }

    val chatPane: @Composable (Modifier) -> Unit = { paneModifier ->
        Column(paneModifier.fillMaxHeight().imePadding()) {
            if (!viewport.useNavRail) {
                Row(Modifier.fillMaxWidth().background(colors.surface).padding(horizontal = 16.dp, vertical = 10.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Box(Modifier.size(8.dp).clip(CircleShape).background(if (state.hasActiveInferenceTarget) colors.roofVerified else colors.slcAmber))
                    Text(state.selectedMeshPeer?.let { "Fleet: ${it.name}" } ?: state.loadedModel?.let { "${it.name} ${it.parameterScale}" } ?: "No model loaded", style = SilicaTextStyles.captionMono, color = colors.textPrimary, modifier = Modifier.weight(1f).heightIn(min = 48.dp).clickable(role = Role.Button) { onOpenModels() }.semantics { contentDescription = "Model status. Open Models" }.wrapContentHeight(Alignment.CenterVertically))
                    state.lastTokensPerSecond?.let { Text(String.format(Locale.US, "%.1f t/s", it), style = SilicaTextStyles.captionMono, color = colors.accentCopper) }
                    if (state.messages.isNotEmpty()) {
                        Box(Modifier.heightIn(min = 48.dp).clip(RoundedCornerShape(8.dp)).clickable(onClick = onClear).semantics {
                            contentDescription = "Clear conversation"
                            role = Role.Button
                        }.padding(horizontal = 8.dp), contentAlignment = Alignment.Center) {
                            Text("Clear", style = SilicaTextStyles.captionMono, color = colors.textMuted)
                        }
                    }
                }
                HorizontalDivider(color = colors.borderHairline, thickness = 1.dp)
            }
            state.statusError?.let {
                Text(it, style = SilicaTextStyles.captionMono, color = colors.criticalRed, modifier = Modifier.fillMaxWidth().background(colors.faultSoft).padding(horizontal = 16.dp, vertical = 8.dp))
            }
            if (state.chatEligibleMeshPeers.isNotEmpty()) {
                Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(horizontal = 12.dp, vertical = 6.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    SilicaButton("Local", { onSelectMeshPeer(null) }, primary = state.selectedMeshPeer == null, compact = true, radius = 999.dp)
                    state.chatEligibleMeshPeers.forEach { peer ->
                        SilicaButton(peer.name, { onSelectMeshPeer(peer) }, primary = state.selectedMeshPeer?.id == peer.id, compact = true, radius = 999.dp)
                    }
                }
            }
            LazyColumn(
                state = listState,
                modifier = Modifier.weight(1f).fillMaxWidth(),
                contentPadding = PaddingValues(16.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
                horizontalAlignment = if (isWide) Alignment.CenterHorizontally else Alignment.Start
            ) {
                if (state.messages.isEmpty()) {
                    item {
                        SilicaFramedCard(Modifier.then(if (isWide) Modifier.widthIn(max = 740.dp) else Modifier), padding = 18.dp, spacing = 10.dp) {
                            Text("ON-DEVICE VULKAN INFERENCE", style = SilicaTextStyles.microMono, color = colors.textMuted)
                            Text(if (state.hasActiveInferenceTarget) "Ready for prompts." else "Load a local GGUF model or connect to a Fleet Mesh peer.", style = SilicaTextStyles.sectionHeading, color = colors.textPrimary)
                            Text("Inference runs locally through Sandrune JNI with Vulkan 1.4 compute, or streams remotely from a LAN/Tailnet Fleet Mesh peer.", style = SilicaTextStyles.body, color = colors.textSecondary)
                            if (!state.hasActiveInferenceTarget) {
                                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                    SilicaButton("Open Models", onOpenModels, radius = 10.dp)
                                    SilicaButton("Connect to Fleet Mesh", onConnectMesh, primary = false, radius = 10.dp)
                                }
                            } else {
                                Text("DRAFT STARTERS (POPULATES INPUT ONLY)", style = SilicaTextStyles.microMono, color = colors.textMuted)
                                starterPrompts.forEach { starter ->
                                    Row(
                                        modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp).silicaBox(colors.surfaceWell, colors.borderHairline, 10.dp).clickable(role = Role.Button) { onPromptChange(starter) }.padding(horizontal = 12.dp, vertical = 10.dp),
                                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                                        verticalAlignment = Alignment.CenterVertically
                                    ) {
                                        Text(">", style = SilicaTextStyles.captionMono, color = colors.accentCopper)
                                        Text(starter, style = SilicaTextStyles.body.copy(fontSize = 13.sp), color = colors.textPrimary)
                                    }
                                }
                            }
                        }
                    }
                } else {
                    items(state.messages, key = { it.id }) { msg ->
                        val isUser = (msg.role == ChatRole.USER)
                        Row(
                            modifier = Modifier.then(if (isWide) Modifier.widthIn(max = 740.dp) else Modifier).fillMaxWidth(),
                            horizontalArrangement = if (isUser) Arrangement.End else Arrangement.Start
                        ) {
                            Column(
                                modifier = Modifier.fillMaxWidth(0.86f).silicaBox(if (isUser) colors.euvCyanSoft else colors.surface, if (isUser) colors.euvCyan.copy(alpha = 0.45f) else colors.borderHairline, 12.dp).padding(12.dp),
                                verticalArrangement = Arrangement.spacedBy(4.dp)
                            ) {
                                if (msg.role == ChatRole.ASSISTANT) {
                                    AgentOutput(msg.content, stream = msg.reasoningContent?.takeIf { it.isNotEmpty() }?.let { SandruneStreamSnapshot(reasoningText = it, text = msg.content) })
                                } else {
                                    Text(msg.content, style = SilicaTextStyles.body, color = if (msg.role == ChatRole.SYSTEM) colors.criticalRed else colors.textPrimary)
                                }
                                msg.tokensPerSecond?.let { Text(String.format(Locale.US, "%.1f t/s \u00B7 %s", it, msg.sourceLabel ?: state.backend.label), style = SilicaTextStyles.microMono, color = colors.textMuted) }
                            }
                        }
                    }
                }
            }
            if (state.isGenerating) {
                val liveSnap = state.streamingPreview.takeIf { it.isNotEmpty() }?.let { SandruneStreamSnapshot(reasoningText = "", text = it) }
                CompositionLocalProvider(LocalSandruneStream provides liveSnap) {
                    StreamingOutput()
                }
            }
            HorizontalDivider(color = colors.borderHairline, thickness = 1.dp)
            Row(
                modifier = Modifier.fillMaxWidth().background(colors.surface).padding(horizontal = 12.dp, vertical = 10.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                SilicaButton(if (speech.active) "Stop" else "Mic", {
                    if (speech.active) speech.stop() else speech.start(draft) { permission.launch(Manifest.permission.RECORD_AUDIO) }
                }, primary = false, contentPadding = PaddingValues(horizontal = 8.dp))
                OutlinedTextField(
                    value = draft,
                    onValueChange = { value ->
                        if (value.text != draft.text) speech.interrupt()
                        draft = value
                        onPromptChange(value.text)
                    },
                    modifier = Modifier.weight(1f).semantics { contentDescription = "Prompt input" },
                    placeholder = { Text("Ask local model...", style = SilicaTextStyles.body, color = colors.textMuted) },
                    maxLines = 4, shape = RoundedCornerShape(12.dp),
                    colors = OutlinedTextFieldDefaults.colors(focusedBorderColor = colors.euvCyan, unfocusedBorderColor = colors.borderHairline, focusedContainerColor = colors.surfaceWell, unfocusedContainerColor = colors.surfaceWell, focusedTextColor = colors.textPrimary, unfocusedTextColor = colors.textPrimary)
                )
                if (speech.active) {
                    key("cancel") {
                        Button(onClick = { speech.cancel() }, modifier = Modifier.semantics { contentDescription = "Cancel dictation" }) {
                            Text("Cancel", style = SilicaTextStyles.captionMono)
                        }
                    }
                } else if (state.isGenerating) {
                    key("stop") {
                        Button(
                            onClick = onStop,
                            shape = RoundedCornerShape(12.dp),
                            colors = ButtonDefaults.buttonColors(containerColor = colors.criticalRed, contentColor = colors.onAccent),
                            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 14.dp),
                            modifier = Modifier.semantics { contentDescription = "Stop generation" }
                        ) { Text("Stop", style = SilicaTextStyles.captionMono.copy(fontWeight = FontWeight.SemiBold)) }
                    }
                } else {
                    key("send") {
                        Button(
                            onClick = { if (!speech.active) onSend() },
                            enabled = !state.isGenerating && !state.isLoadingModel && state.promptDraft.isNotBlank(),
                            shape = RoundedCornerShape(12.dp),
                            colors = ButtonDefaults.buttonColors(containerColor = colors.euvCyan, contentColor = colors.onAccent),
                            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 14.dp),
                            modifier = Modifier.semantics { contentDescription = "Send prompt" }
                        ) { Text(if (state.isGenerating) "..." else "Send", style = SilicaTextStyles.captionMono.copy(fontWeight = FontWeight.SemiBold)) }
                    }
                }
            }
            if (speech.status.isNotEmpty()) Text(speech.status, color = colors.textMuted, style = SilicaTextStyles.microMono, modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 2.dp))
        }
    }

    if (isWide) {
        Row(Modifier.fillMaxSize()) {
            chatPane(Modifier.weight(0.62f))
            Box(Modifier.width(1.dp).fillMaxHeight().background(colors.borderHairline))
            Column(
                modifier = Modifier.weight(0.38f).fillMaxHeight().background(colors.surfaceWell.copy(alpha = 0.65f)).verticalScroll(rememberScrollState()).padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp)
            ) {
                Text("LIVE SILICON TELEMETRY", style = SilicaTextStyles.microMono, color = colors.textMuted)
                SiliconRoofGauge(metrics = state.roofMetrics, waveMode = liveWaveMode(state, speech.active), stageHeight = 204.dp, animateActive = state.isGenerating || speech.active)
                SilicaFramedCard(padding = 14.dp) {
                    SilicaAsciiHeaderRail(title = "Memory Rail", rightTag = "UMA")
                    MemoryRail(state)
                }
                RoofReceipt(state.roofMetrics)
                SilicaFramedCard(padding = 14.dp) {
                    SilicaAsciiHeaderRail(title = "Active Model", rightTag = "GGUF")
                    SectionLinkRow("LOCAL MODEL SWITCHER", "All Models", colors.accentCopper, onOpenModels)
                    if (state.models.isEmpty()) {
                        Text("No local GGUF models staged yet. Open Models to import a local file.", style = SilicaTextStyles.body.copy(fontSize = 12.sp), color = colors.textSecondary)
                    } else {
                        state.models.take(4).forEach { entry ->
                            val isLoaded = (state.loadedModelId == entry.id)
                            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                Column(Modifier.weight(1f)) {
                                    Text("${entry.name} \u00B7 ${entry.parameterScale}", style = SilicaTextStyles.captionMono, color = if (isLoaded) colors.euvCyan else colors.textPrimary, maxLines = 1, overflow = TextOverflow.Ellipsis)
                                    Text(String.format(Locale.US, "%s \u00B7 %.1f GiB", entry.quantFormat, entry.sizeGiB), style = SilicaTextStyles.microMono, color = colors.textMuted)
                                }
                                SilicaButton(
                                    text = if (isLoaded) "Unload" else "Load",
                                    onClick = { onToggleLoadModel(entry) },
                                    primary = !isLoaded,
                                    enabled = !state.isLoadingModel && !state.isGenerating,
                                    compact = true,
                                    radius = 7.dp,
                                    modifier = Modifier.semantics { contentDescription = "${if (isLoaded) "Unload" else "Load"} ${entry.name}" }
                                )
                            }
                        }
                    }
                }
            }
        }
    } else {
        chatPane(Modifier.fillMaxSize())
    }
}

@Composable
private fun SiliconTelemetryScreen(
    state: SandruneUiState,
    viewport: SilicaViewport,
    onSelectKernel: (Int) -> Unit,
    onSelectBackend: (AndroidBackendType) -> Unit,
    onOpenChat: () -> Unit,
    onOpenModels: () -> Unit,
    onToggleLoadModel: (ModelCatalogEntry) -> Unit,
    onPlanFleet: () -> Unit,
    onFailoverDrill: () -> Unit
) {
    val useTwoPane = viewport.useTwoPane
    val colors = LocalSilicaColors.current
    val metrics = state.roofMetrics
    val liveMode = liveWaveMode(state)
    val floorText = formatOpt(metrics.marginAboveFloor, "%+.1f pt")
    val goalText = metrics.marginToGoal?.let { String.format(Locale.US, "%.1f pt", max(0f, it)) } ?: "--"
    val availText = if (state.memorySnapshot.ok) "${state.memorySnapshot.memAvailableMiB} MiB" else "Pending"

    val kernelSelector: @Composable () -> Unit = {
        if (state.kernelRecords.size > 1) {
            Row(Modifier.fillMaxWidth().silicaBox(colors.surfaceWell, colors.borderHairline, 12.dp).padding(4.dp), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                state.kernelRecords.forEachIndexed { idx, rec ->
                    val isSelected = (idx == state.selectedKernelIndex)
                    Box(
                        modifier = Modifier.weight(1f).silicaBox(if (isSelected) colors.surface else Color.Transparent, radius = 9.dp).tabItemSemantics("Kernel ${rec.kernelName}", isSelected) { onSelectKernel(idx) },
                        contentAlignment = Alignment.Center
                    ) {
                        Text(rec.kernelName, style = SilicaTextStyles.captionMono.copy(fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Normal), color = if (isSelected) colors.textPrimary else colors.textMuted)
                    }
                }
            }
        }
    }

    val backendSelector: @Composable () -> Unit = {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            AndroidBackendType.entries.forEach { backend ->
                val isSelected = (backend == state.backend)
                val supported = backend != AndroidBackendType.NNAPI
                Box(
                    modifier = Modifier.weight(1f).silicaBox(if (isSelected) colors.euvCyanSoft else Color.Transparent, if (isSelected) null else colors.borderHairline, 9.dp).then(
                        if (supported) Modifier.tabItemSemantics("Backend ${backend.label}", isSelected) { onSelectBackend(backend) }
                        else Modifier.heightIn(min = 48.dp).semantics { contentDescription = "Backend ${backend.label} unavailable in this build" }
                    ),
                    contentAlignment = Alignment.Center
                ) {
                    Text(if (supported) backend.label else "${backend.label} (N/A)", style = SilicaTextStyles.captionMono, color = if (!supported) colors.textMuted else if (isSelected) colors.euvCyan else colors.textSecondary)
                }
            }
        }
    }

    val marginsBlock: @Composable () -> Unit = {
        Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                MetricTile("Above 99.0% floor", floorText, if ((metrics.marginAboveFloor ?: -1f) >= 0f) colors.roofVerified else colors.accentCopper, Modifier.weight(1f))
                MetricTile("To 99.9% goal", goalText, colors.textPrimary, Modifier.weight(1f))
            }
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                MetricTile("MemAvailable", availText, if (state.memorySnapshot.lowMemory) colors.criticalRed else colors.textPrimary, Modifier.weight(1f))
                MetricTile("Headroom floor", "${state.memorySnapshot.minHeadroomMiB} MiB", colors.textPrimary, Modifier.weight(1f))
            }
        }
    }

    val analysisBlock: @Composable () -> Unit = {
        if (viewport.isLandscapeTablet) {
            Row(
                modifier = Modifier.fillMaxWidth().silicaBox(colors.surface, colors.borderHairline, 14.dp).padding(18.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(16.dp)
            ) {
                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("KERNEL ANALYSIS", style = SilicaTextStyles.microMono, color = colors.textMuted)
                    Text(buildAnalysisTitle(metrics), style = SilicaTextStyles.sectionHeading, color = colors.textPrimary)
                    Text(buildAnalysisBody(metrics), style = SilicaTextStyles.body, color = colors.textSecondary)
                }
                Box(Modifier.width(1.dp).height(84.dp).background(colors.borderHairline))
                Column(Modifier.widthIn(min = 112.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Column {
                        Text("Above floor", style = SilicaTextStyles.microMono, color = colors.textMuted)
                        Text(floorText, style = SilicaTextStyles.telemetryValue, color = if ((metrics.marginAboveFloor ?: -1f) >= 0f) colors.roofVerified else colors.accentCopper)
                    }
                    Column {
                        Text("To 99.9% goal", style = SilicaTextStyles.microMono, color = colors.textMuted)
                        Text(goalText, style = SilicaTextStyles.telemetryValue, color = colors.accentCopper)
                    }
                }
            }
        } else {
            SilicaCard(spacing = 8.dp) {
                Text("KERNEL ANALYSIS", style = SilicaTextStyles.microMono, color = colors.textMuted)
                Text(buildAnalysisTitle(metrics), style = SilicaTextStyles.sectionHeading, color = colors.textPrimary)
                Text(buildAnalysisBody(metrics), style = SilicaTextStyles.body, color = colors.textSecondary)
            }
        }
    }

    Column(
        modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = if (useTwoPane) 16.dp else 10.dp, vertical = if (useTwoPane) 16.dp else 12.dp),
        verticalArrangement = Arrangement.spacedBy(if (useTwoPane) 16.dp else 14.dp)
    ) {
        Column(Modifier.fillMaxWidth().silicaAsciiFrame(colors.lineStrong.copy(alpha = 0.78f), colors.euvCyan, colors.dieBackground)) {
            SilicaAsciiHeaderRail(title = "Chladni // ${liveMode.label}", rightTag = "SILICON ROOF", modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp))
            SiliconRoofGauge(metrics = metrics, waveMode = liveMode, stageHeight = viewport.heroStageHeight, animateActive = state.isGenerating)
            HardwareTelemetryStrip(metrics = metrics, fourColumn = useTwoPane)
        }

        if (useTwoPane) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(16.dp), verticalAlignment = Alignment.Top) {
                Column(Modifier.weight(0.58f), verticalArrangement = Arrangement.spacedBy(14.dp)) {
                    kernelSelector()
                    backendSelector()
                    SilicaFramedCard {
                        SilicaAsciiHeaderRail(title = "Roof Receipts", rightTag = "DRAM")
                        Text("LOCAL ROOF RECEIPTS", style = SilicaTextStyles.microMono, color = colors.textMuted)
                        if (state.kernelRecords.isEmpty()) {
                            Text("No kernel telemetry records collected yet. Tap Sync to refresh.", style = SilicaTextStyles.body.copy(fontSize = 13.sp), color = colors.textSecondary)
                        } else {
                            state.kernelRecords.forEachIndexed { idx, rec ->
                                val isSel = (idx == state.selectedKernelIndex)
                                val bwSpoken = formatOpt(rec.bandwidthGBs, "%.1f GB/s", "bandwidth pending")
                                val pctSpoken = if (rec.isSLCCacheAssisted) "SLC cache assisted" else formatOpt(rec.roofPercent, "%.1f percent", "unavailable")
                                Box(
                                    modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp).clip(RoundedCornerShape(8.dp)).border(1.dp, if (isSel) colors.euvCyan else colors.borderHairline, RoundedCornerShape(8.dp)).clickable(role = Role.Button) { onSelectKernel(idx) }.semantics(mergeDescendants = true) {
                                        selected = isSel
                                        contentDescription = "Kernel ${rec.kernelName}, $bwSpoken, $pctSpoken"
                                    }
                                ) { RoofReceipt(state.copy(selectedKernelIndex = idx).roofMetrics) }
                            }
                        }
                    }
                    analysisBlock()
                    SilicaMonolithStrip(waveMode = liveMode)
                    Text(FOOTNOTE_COPY, style = SilicaTextStyles.body.copy(fontSize = 12.sp, lineHeight = 18.sp), color = colors.textMuted, modifier = Modifier.padding(horizontal = 4.dp))
                }
                Column(Modifier.weight(0.42f), verticalArrangement = Arrangement.spacedBy(14.dp)) {
                    SilicaFramedCard {
                        SilicaAsciiHeaderRail(title = "Memory Rail", rightTag = "UMA")
                        Text("MEMORY & THROUGHPUT RAIL", style = SilicaTextStyles.microMono, color = colors.textMuted)
                        MemoryRail(state)
                    }
                    marginsBlock()
                    FleetPlannerCard(state.fleetPlan, state.failoverDrill, onPlanFleet, onFailoverDrill)
                    SilicaFramedCard {
                        SilicaAsciiHeaderRail(title = "Live Stream", rightTag = "SSE")
                        SectionLinkRow("LIVE STREAM & TRACE MONITOR", "Open Chat", colors.euvCyan, onOpenChat)
                        if (state.isGenerating) {
                            StreamingOutput()
                        } else {
                            state.messages.lastOrNull { it.role == ChatRole.ASSISTANT }?.let { key(it.id) { AgentOutput(it.content) } }
                                ?: Text("No local turns recorded yet. Open Chat to stream tokens alongside live roof telemetry.", style = SilicaTextStyles.body.copy(fontSize = 13.sp), color = colors.textSecondary)
                        }
                    }
                    SilicaFramedCard {
                        SilicaAsciiHeaderRail(title = "Active Model", rightTag = "GGUF")
                        SectionLinkRow("LOADED MODEL", "Manage Models", colors.euvCyan, onOpenModels)
                        val loaded = state.loadedModel
                        if (loaded != null) {
                            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                                Column(Modifier.weight(1f)) {
                                    Text("${loaded.name} \u00B7 ${loaded.parameterScale}", style = SilicaTextStyles.sectionHeading.copy(fontSize = 15.sp), color = colors.textPrimary)
                                    Text(String.format(Locale.US, "%s \u00B7 %.1f GiB", loaded.quantFormat, loaded.sizeGiB), style = SilicaTextStyles.captionMono, color = colors.textMuted)
                                }
                                SilicaButton("Unload", { onToggleLoadModel(loaded) }, primary = false, enabled = !state.isLoadingModel && !state.isGenerating, modifier = Modifier.semantics { contentDescription = "Unload ${loaded.name}" })
                            }
                        } else {
                            Text("No local GGUF loaded. Select or import a model to start local inference.", style = SilicaTextStyles.body.copy(fontSize = 13.sp), color = colors.textSecondary)
                        }
                    }
                }
            }
        } else {
            MemoryRail(state)
            if (state.isGenerating) {
                val liveSnap = state.streamingPreview.takeIf { it.isNotEmpty() }?.let { SandruneStreamSnapshot(reasoningText = "", text = it) }
                CompositionLocalProvider(LocalSandruneStream provides liveSnap) {
                    StreamingOutput()
                }
            }
            state.messages.lastOrNull()?.takeIf { it.role == ChatRole.ASSISTANT }?.let { key(it.id) { AgentOutput(it.content) } }
            RoofReceipt(metrics)
            kernelSelector()
            backendSelector()
            marginsBlock()
            FleetPlannerCard(state.fleetPlan, state.failoverDrill, onPlanFleet, onFailoverDrill)
            analysisBlock()
            SilicaMonolithStrip(waveMode = liveMode)
            Text(FOOTNOTE_COPY, style = SilicaTextStyles.body.copy(fontSize = 12.sp, lineHeight = 18.sp), color = colors.textMuted, modifier = Modifier.padding(horizontal = 4.dp))
        }
    }
}

@Composable
private fun FleetPlannerCard(plan: FleetPlanSummary?, drill: FailoverDrillSummary?, onPlanFleet: () -> Unit, onFailoverDrill: () -> Unit) {
    val colors = LocalSilicaColors.current
    SilicaCard(radius = 10.dp) {
        Text("03B // FLEET PLANNER & FAILOVER DRILL", style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.Bold), color = colors.euvCyan)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            SilicaButton("Plan Fleet", onPlanFleet)
            SilicaButton("Unplug Drill", onFailoverDrill, primary = false)
        }
        if (plan != null) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                SilicaBadge(plan.executionMode.uppercase(Locale.US), colors.euvCyan, colors.euvCyanSoft)
                SilicaBadge(if (plan.tensorParallelAllowed) "TP >=40G: OK" else "TP >=40G: BLOCKED", if (plan.tensorParallelAllowed) colors.roofVerified else colors.slcAmber, colors.surfaceWell)
                if (plan.isDemoCluster) Text("DEMO", style = SilicaTextStyles.microMono, color = colors.textMuted)
            }
            Text(String.format(Locale.US, "%.1f GiB \u00B7 %d peer(s) \u00B7 %s", plan.weightsGiB, plan.peerCount, plan.placementSummary), style = SilicaTextStyles.captionMono, color = colors.textSecondary)
        } else {
            Text("Plan route/split/TP across LAN & Tailnet peers (TP strictly gated at >=40 Gbps) and verify deterministic unplug recovery.", style = SilicaTextStyles.body.copy(fontSize = 13.sp), color = colors.textSecondary)
        }
        drill?.let {
            val ok = it.outcome == "RECOVERED"
            Column(Modifier.fillMaxWidth().silicaBox(colors.surfaceWell, colors.borderHairline, 8.dp).padding(10.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                    Text("DEMO SIMULATION \u00B7 ${it.outcome}", style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.Bold), color = if (ok) colors.roofVerified else colors.criticalRed)
                    Text("${it.modeBefore} -> ${it.modeAfter} \u00B7 dup ${it.duplicateReplies}", style = SilicaTextStyles.microMono, color = colors.textMuted)
                }
                Text("Dropped: ${it.droppedPeerName} \u00B7 ${it.fsmTrail}", style = SilicaTextStyles.microMono, color = colors.textSecondary)
            }
        }
    }
}

@Composable
private fun ZeroSwapEnvelopeCard(envelope: ZeroSwapEnvelope) {
    val colors = LocalSilicaColors.current
    val badgeColor = when (envelope.verdict) {
        ZeroSwapVerdict.FITS_IN_VRAM_ZERO_SWAP -> colors.roofVerified
        ZeroSwapVerdict.FITS_HYBRID_OFFLOAD_ZERO_SWAP -> colors.euvCyan
        ZeroSwapVerdict.REJECTED_SWAP_THRASH_RISK -> colors.slcAmber
        ZeroSwapVerdict.REJECTED_OOM_UNSAFE -> colors.criticalRed
    }
    SilicaCard(radius = 10.dp, spacing = 8.dp) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
            Text("02C // ZERO-SWAP ENVELOPE", style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.Bold), color = colors.euvCyan)
            SilicaBadge(envelope.verdict.shortLabel, badgeColor, badgeColor.copy(alpha = 0.14f))
        }
        Text(String.format(Locale.US, "%s (%s) \u00B7 %.2f GiB total vs %.2f GiB safe budget", envelope.modelName, envelope.quantFormat, envelope.totalGiB, envelope.safeBudgetGiB), style = SilicaTextStyles.captionMono, color = colors.textPrimary)
        Text(String.format(Locale.US, "Weights %.2fG + KV %.2fG + Scratch %.2fG \u00B7 Zero-swap gate", envelope.weightsGiB, envelope.kvGiB, envelope.scratchGiB), style = SilicaTextStyles.microMono, color = colors.textMuted)
    }
}

@Composable
private fun HardwareTelemetryStrip(metrics: SiliconRoofMetrics, fourColumn: Boolean) {
    val colors = LocalSilicaColors.current
    val bwText = formatOpt(metrics.bandwidthGBs, "%.1f GB/s", "Pending")
    val rateText = metrics.tokensPerSecond?.let { String.format(Locale.US, "%.1f t/s", it) } ?: metrics.verdict.label

    @Composable
    fun Cell(kicker: String, value: String, tint: Color, modifier: Modifier) {
        Column(modifier.background(colors.surfaceHi).padding(horizontal = 12.dp, vertical = 9.dp).semantics(mergeDescendants = true) { contentDescription = "$kicker: $value" }, verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Text(kicker, style = SilicaTextStyles.microMono, color = colors.textMuted, maxLines = 1)
            Text(value, style = SilicaTextStyles.captionMono.copy(fontWeight = FontWeight.SemiBold), color = tint, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
    }

    HorizontalDivider(color = colors.borderHairline, thickness = 1.dp)
    if (fourColumn) {
        Row(Modifier.fillMaxWidth().background(colors.borderHairline), horizontalArrangement = Arrangement.spacedBy(1.dp)) {
            Cell("DEVICE", metrics.deviceName, colors.sandGold, Modifier.weight(1f))
            Cell("KERNEL", "${metrics.kernelName} \u00B7 ${metrics.backend.label}", colors.accentCopper, Modifier.weight(1f))
            Cell("BANDWIDTH", bwText, colors.roofVerified, Modifier.weight(1f))
            Cell("STATUS", "${metrics.memoryPathBadge} \u00B7 $rateText", colors.euvCyan, Modifier.weight(1f))
        }
    } else {
        Column(Modifier.fillMaxWidth().background(colors.borderHairline), verticalArrangement = Arrangement.spacedBy(1.dp)) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(1.dp)) {
                Cell("DEVICE", metrics.deviceName, colors.sandGold, Modifier.weight(1f))
                Cell("KERNEL", "${metrics.kernelName} \u00B7 ${metrics.backend.label}", colors.accentCopper, Modifier.weight(1f))
            }
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(1.dp)) {
                Cell("BANDWIDTH", bwText, colors.roofVerified, Modifier.weight(1f))
                Cell("STATUS", "${metrics.memoryPathBadge} \u00B7 $rateText", colors.euvCyan, Modifier.weight(1f))
            }
        }
    }
}

@Composable
private fun SilicaMonolithStrip(waveMode: ChladniMode) {
    val colors = LocalSilicaColors.current
    val reduceMotion = systemReduceMotion()
    var frame by remember { mutableIntStateOf(0) }
    LaunchedEffect(reduceMotion) {
        if (reduceMotion) {
            frame = 0
            return@LaunchedEffect
        }
        while (true) {
            delay(140)
            frame++
        }
    }
    val activeFrame = if (reduceMotion) 0 else frame
    SilicaCard(
        modifier = Modifier.clearAndSetSemantics { contentDescription = "SandRunes lithography monolith illustration, mode ${waveMode.label}" },
        radius = 12.dp,
        padding = 14.dp
    ) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text("LITHOGRAPHY SILICON MONOLITH", style = SilicaTextStyles.microMono, color = colors.textMuted)
            Text("MODE ${waveMode.label}", style = SilicaTextStyles.microMono, color = colors.sandGold)
        }
        Canvas(Modifier.fillMaxWidth().height(82.dp).clip(RoundedCornerShape(8.dp)).border(1.dp, colors.borderHairline, RoundedCornerShape(8.dp))) {
            val w = max(1f, size.width)
            val h = max(1f, size.height)
            drawRect(colors.dieBackground)
            val d1 = Path().apply {
                moveTo(0f, h)
                var x = 0f
                while (x <= w) {
                    lineTo(x, h * 0.62f - abs(sin(x * 0.025 + 0.4).toFloat()) * h * 0.16f)
                    x += 4f
                }
                lineTo(w, h)
                close()
            }
            drawPath(d1, colors.duneOchre.copy(alpha = if (colors.isDark) 0.55f else 0.28f))
            drawRect(colors.surfaceWell, topLeft = Offset(0f, h * 0.78f), size = Size(w, h * 0.22f))
            val traceY = h * 0.84f
            drawLine(colors.euvCyan.copy(alpha = 0.45f), Offset(10f, traceY), Offset(w - 10f, traceY), 1.5.dp.toPx())
            val pulseX = 12f + ((activeFrame * 6) % max(24, (w - 24f).toInt())).toFloat()
            drawRect(colors.euvCyan, topLeft = Offset(pulseX, traceY - 2f), size = Size(14f, 4f))
            val mw = min(44.dp.toPx(), w * 0.18f)
            val mh = h * 0.66f
            val mx = (w - mw) * 0.5f
            val my = h * 0.14f
            drawRect(colors.surface, topLeft = Offset(mx, my), size = Size(mw, mh))
            drawRect(colors.accentCopper, topLeft = Offset(mx, my), size = Size(mw, mh), style = Stroke(1.5.dp.toPx()))
            drawRect(colors.euvCyan, topLeft = Offset(mx, my), size = Size(mw, 2.5.dp.toPx()))
            val activePin = activeFrame % 7
            repeat(7) { pin ->
                val py = my + 8f + pin * ((mh - 16f) / 6f)
                val pinCol = if (pin == activePin) colors.euvCyan else colors.sandGold.copy(alpha = 0.75f)
                drawRect(pinCol, topLeft = Offset(mx - 5f, py), size = Size(4f, 2.5f))
                drawRect(pinCol, topLeft = Offset(mx + mw + 1f, py), size = Size(4f, 2.5f))
            }
        }
    }
}

@Composable
private fun MetricTile(label: String, value: String, valueColor: Color, modifier: Modifier = Modifier) {
    val colors = LocalSilicaColors.current
    Column(
        modifier = modifier.silicaBox(colors.surface, colors.borderHairline, 12.dp).padding(14.dp).semantics(mergeDescendants = true) { contentDescription = "$label: $value" },
        verticalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        Text(label, style = SilicaTextStyles.microMono, color = colors.textMuted)
        Text(value, style = SilicaTextStyles.telemetryValue, color = valueColor)
    }
}

@Composable
private fun ModelsSettingsScreen(
    state: SandruneUiState,
    viewport: SilicaViewport,
    onImportModel: () -> Unit,
    onImportEngram: () -> Unit,
    onConnectMesh: () -> Unit,
    onDeleteModel: (ModelCatalogEntry) -> Unit,
    onUpdateSettings: (Int, Int, Float, Boolean) -> Unit,
    onUpdateRuntime: (Int, String, Int, String) -> Unit,
    onRetryOnCpu: () -> Unit,
    onSelectModel: (String) -> Unit,
    onToggleLoadModel: (ModelCatalogEntry) -> Unit,
    onSelectThemeMode: (SilicaThemeMode) -> Unit
) {
    val colors = LocalSilicaColors.current
    val mem = state.memorySnapshot
    var pendingDelete by remember { mutableStateOf<ModelCatalogEntry?>(null) }

    @Composable
    fun OptionRow(label: String, readout: String, values: List<Int>, selectedValue: Int, fmt: (Int) -> String, onPick: (Int) -> Unit) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(label, style = SilicaTextStyles.body, color = colors.textSecondary)
            Text(readout, style = SilicaTextStyles.telemetryMono, color = colors.textPrimary)
        }
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            values.forEach { v ->
                SilicaButton(fmt(v), { onPick(v) }, Modifier.weight(1f), primary = selectedValue == v, compact = true, contentPadding = PaddingValues(horizontal = 4.dp, vertical = 6.dp))
            }
        }
    }

    val memoryCard: @Composable () -> Unit = {
        Column(Modifier.fillMaxWidth().silicaBox(colors.surfaceWell, colors.borderHairline, 14.dp).padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text("MEMORY HEADROOM", style = SilicaTextStyles.microMono, color = colors.textMuted)
                val statusLabel = when {
                    !mem.ok -> "UNAVAILABLE"
                    mem.lowMemory -> "LOW MEMORY"
                    else -> "HEADROOM OK"
                }
                val statusColor = when {
                    !mem.ok -> colors.textMuted
                    mem.lowMemory -> colors.criticalRed
                    else -> colors.roofVerified
                }
                Text(statusLabel, style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.SemiBold), color = statusColor)
            }
            Text(if (mem.ok) "${mem.memAvailableMiB} MiB free of ${mem.memTotalMiB} MiB (floor ${mem.minHeadroomMiB} MiB)" else "Memory telemetry reads /proc/meminfo via Sandrune JNI", style = SilicaTextStyles.telemetryMono, color = colors.textPrimary)
            SilicaProgressBar(mem.usedFraction, if (mem.lowMemory) colors.criticalRed else colors.euvCyan, colors.borderHairline)
        }
    }

    val errorBanner: @Composable () -> Unit = {
        state.statusError?.let { msg ->
            Column(Modifier.fillMaxWidth().silicaBox(colors.surface, colors.criticalRed.copy(alpha = 0.4f), 10.dp).padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(msg, style = SilicaTextStyles.captionMono, color = colors.criticalRed)
                if (state.gpuLayers > 0 && state.loadedModelId == null && state.models.any { it.id == state.selectedModelId && !it.filePath.isNullOrBlank() }) {
                    SilicaButton("Retry on CPU (0 GPU layers)", onRetryOnCpu, primary = false, compact = true)
                }
            }
        }
    }

    val libraryCard: @Composable () -> Unit = {
        SilicaCard {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                Text("03 // LOCAL GGUF LIBRARY", style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.Bold), color = colors.euvCyan)
                SilicaButton("Import GGUF", onImportModel, primary = false, enabled = !state.isLoadingModel && !state.isGenerating, modifier = Modifier.semantics { contentDescription = "Import local GGUF model" })
            }
            TextButton(
                onClick = onImportEngram,
                modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp),
                enabled = !state.isLoadingModel && !state.isGenerating && state.loadedModelId == null &&
                    state.models.any { it.id == state.selectedModelId && !it.filePath.isNullOrBlank() }
            ) { Text("Load selected + .keng", style = SilicaTextStyles.microMono, color = colors.textSecondary) }
            if (state.models.none { it.filePath != null }) {
                Column(Modifier.fillMaxWidth().silicaBox(colors.surfaceWell, radius = 8.dp).padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("No imported local GGUF yet. Use Import GGUF (Android Scoped Storage picker) or connect directly to a remote Fleet Mesh host.", style = SilicaTextStyles.captionMono, color = colors.textSecondary)
                    SilicaButton("Connect to Fleet Mesh", onConnectMesh, primary = false, compact = true)
                }
            }
            if (state.models.isEmpty()) {
                Text("No models in library. Tap Import GGUF or Connect to Fleet Mesh.", style = SilicaTextStyles.body.copy(fontSize = 13.sp), color = colors.textSecondary)
            } else {
                state.models.forEachIndexed { idx, entry ->
                    val isSelected = (entry.id == state.selectedModelId)
                    val isLoaded = (entry.id == state.loadedModelId)
                    val hasFile = entry.filePath != null
                    Row(Modifier.fillMaxWidth().clickable { onSelectModel(entry.id) }.padding(vertical = 8.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        Column(Modifier.weight(1f)) {
                            Text("${entry.name} \u00B7 ${entry.parameterScale}", style = SilicaTextStyles.sectionHeading.copy(fontSize = 15.sp), color = if (isSelected) colors.euvCyan else colors.textPrimary)
                            Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
                                Text(entry.quantFormat, style = SilicaTextStyles.captionMono, color = colors.textMuted)
                                if (!hasFile) Text("REFERENCE SPEC", style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.SemiBold), color = colors.slcBadgeText)
                                if (entry.engramPath != null) Text("UNVERIFIED .keng", style = SilicaTextStyles.microMono, color = colors.textMuted)
                            }
                        }
                        Text(String.format(Locale.US, "%.1f GiB", entry.sizeGiB), style = SilicaTextStyles.telemetryMono, color = colors.textSecondary)
                        if (hasFile && !isLoaded) TextButton(onClick = { pendingDelete = entry }) { Text("Del", style = SilicaTextStyles.microMono, color = colors.criticalRed) }
                        SilicaButton(
                            text = if (!hasFile) "Import GGUF" else if (isLoaded) "Unload" else "Load",
                            onClick = { if (hasFile) onToggleLoadModel(entry) else onImportModel() },
                            primary = !isLoaded,
                            enabled = !state.isLoadingModel && !state.isGenerating,
                            modifier = Modifier.semantics { contentDescription = "${if (!hasFile) "Import GGUF for" else if (isLoaded) "Unload" else "Load"} ${entry.name} ${entry.parameterScale}" }
                        )
                    }
                    if (idx < state.models.lastIndex) HorizontalDivider(color = colors.borderHairline, thickness = 1.dp)
                }
            }
        }
    }

    val settingsCard: @Composable () -> Unit = {
        SilicaCard(radius = 10.dp, spacing = 12.dp) {
            Text("04 // APPEARANCE & RUNTIME", style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.Bold), color = colors.euvCyan)
            Row(Modifier.fillMaxWidth().silicaBox(colors.surfaceWell, radius = 8.dp).padding(4.dp), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                SilicaThemeMode.entries.forEach { mode ->
                    val isSelected = (mode == state.themeMode)
                    Box(
                        modifier = Modifier.weight(1f).silicaBox(if (isSelected) colors.euvCyanSoft else Color.Transparent, radius = 6.dp).tabItemSemantics("Appearance ${mode.displayName}", isSelected) { onSelectThemeMode(mode) },
                        contentAlignment = Alignment.Center
                    ) { Text(mode.displayName, style = SilicaTextStyles.captionMono, color = if (isSelected) colors.euvCyan else colors.textMuted) }
                }
            }
            OptionRow("Context window", "${state.contextSize} tokens", listOf(2048, 4096, 8192, 16384), state.contextSize, { "${it / 1024}k" }) { onUpdateSettings(it, state.maxTokens, state.temperature, true) }
            OptionRow("Max tokens", "${state.maxTokens}", listOf(512, 1024, 2048, 4096), state.maxTokens, { "$it" }) { onUpdateSettings(state.contextSize, it, state.temperature, true) }
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text("Temperature", style = SilicaTextStyles.body, color = colors.textSecondary)
                Text(String.format(Locale.US, "%.2f", state.temperature), style = SilicaTextStyles.telemetryMono, color = colors.textPrimary)
            }
            Slider(
                value = state.temperature,
                onValueChange = { onUpdateSettings(state.contextSize, state.maxTokens, it, false) },
                onValueChangeFinished = { onUpdateSettings(state.contextSize, state.maxTokens, state.temperature, true) },
                valueRange = 0f..1.5f
            )
            OptionRow("Vulkan GPU layers", if (state.gpuLayers == 0) "0 (CPU only)" else "${state.gpuLayers}", listOf(0, 33, 66, 99), state.gpuLayers, { if (it == 0) "CPU" else "$it" }) {
                onUpdateRuntime(it, state.kvQuant, state.doryActiveLoops, state.doryKvMode)
            }
            val kvOptions = listOf("auto", "q4_0", "q8_0", "f16")
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text("KV cache quant", style = SilicaTextStyles.body, color = colors.textSecondary)
                Text(state.kvQuant, style = SilicaTextStyles.telemetryMono, color = colors.textPrimary)
            }
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                kvOptions.forEach { mode ->
                    SilicaButton(mode, { onUpdateRuntime(state.gpuLayers, mode, state.doryActiveLoops, state.doryKvMode) }, Modifier.weight(1f), primary = state.kvQuant == mode, compact = true, contentPadding = PaddingValues(horizontal = 4.dp, vertical = 6.dp))
                }
            }
            HorizontalDivider(color = colors.borderHairline, thickness = 1.dp)
            Text("DORY 2.0 LOOPED RUNTIME", style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.Bold), color = colors.euvCyan)
            OptionRow("Active loops", if (state.doryActiveLoops == 0) "Auto" else "${state.doryActiveLoops}", listOf(0, 1, 2, 3, 4), state.doryActiveLoops, { if (it == 0) "Auto" else "$it" }) {
                onUpdateRuntime(state.gpuLayers, state.kvQuant, it, state.doryKvMode)
            }
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text("Dory KV mode", style = SilicaTextStyles.body, color = colors.textSecondary)
                Text(state.doryKvMode.ifEmpty { "auto" }, style = SilicaTextStyles.telemetryMono, color = colors.textPrimary)
            }
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                listOf("" to "Auto", "last_loop" to "last_loop", "per_loop" to "per_loop").forEach { (value, label) ->
                    SilicaButton(label, { onUpdateRuntime(state.gpuLayers, state.kvQuant, state.doryActiveLoops, value) }, Modifier.weight(1f), primary = state.doryKvMode == value, compact = true, contentPadding = PaddingValues(horizontal = 4.dp, vertical = 6.dp))
                }
            }
            Text("Applied on model load. Self-speculative loop_draft is available in the Android CLI bundle.", style = SilicaTextStyles.microMono, color = colors.textMuted)
            val activeGpu = state.backendInfo.gpuDevice.ifBlank { state.backendInfo.vulkanDevice }
            val activeGpuLabel = when {
                state.backendInfo.gpuBackend.equals("opencl", ignoreCase = true) -> "OpenCL"
                state.backendInfo.gpuBackend.equals("vulkan", ignoreCase = true) || state.backendInfo.vulkanDevice.isNotBlank() -> "Vulkan"
                else -> "GPU"
            }
            if (state.backendInfo.cpuVariant.isNotBlank() || activeGpu.isNotBlank() || state.tuneSummary.isNotBlank()) {
                HorizontalDivider(color = colors.borderHairline, thickness = 1.dp)
                Text("ACTIVE BACKEND", style = SilicaTextStyles.microMono, color = colors.textMuted)
                if (state.backendInfo.cpuVariant.isNotBlank()) Text("CPU variant: ${state.backendInfo.cpuVariant}", style = SilicaTextStyles.captionMono, color = colors.textSecondary)
                if (activeGpu.isNotBlank()) Text("$activeGpuLabel: $activeGpu", style = SilicaTextStyles.captionMono, color = colors.textSecondary)
                if (state.backendInfo.isDory2) Text("Dory 2.0: ${state.backendInfo.dory2ActiveLoops}/${state.backendInfo.dory2MaxLoops} loops (${state.backendInfo.dory2KvMode})", style = SilicaTextStyles.captionMono, color = colors.euvCyan)
                if (state.tuneSummary.isNotBlank()) Text(state.tuneSummary, style = SilicaTextStyles.microMono, color = colors.textMuted)
            }
        }
    }

    pendingDelete?.let { target ->
        AlertDialog(
            onDismissRequest = { pendingDelete = null },
            title = { Text("Delete local model?", style = SilicaTextStyles.sectionHeading, color = colors.textPrimary) },
            text = { Text("Remove ${target.name} (${String.format(Locale.US, "%.1f GiB", target.sizeGiB)}) from device storage.", style = SilicaTextStyles.body, color = colors.textSecondary) },
            confirmButton = {
                TextButton(onClick = {
                    pendingDelete = null
                    onDeleteModel(target)
                }) { Text("Delete", color = colors.criticalRed) }
            },
            dismissButton = { TextButton(onClick = { pendingDelete = null }) { Text("Cancel") } }
        )
    }

    TwoPaneLayout(
        useTwoPane = viewport.useTwoPane,
        primaryWeight = 0.58f,
        primary = {
            if (!viewport.useTwoPane) {
                memoryCard()
                ZeroSwapEnvelopeCard(state.zeroSwapEnvelope)
            }
            errorBanner()
            libraryCard()
        },
        secondary = {
            if (viewport.useTwoPane) {
                memoryCard()
                ZeroSwapEnvelopeCard(state.zeroSwapEnvelope)
                SilicaCard(spacing = 8.dp) {
                    Text("SEGMENTED MEMORY RAIL", style = SilicaTextStyles.microMono, color = colors.textMuted)
                    MemoryRail(state)
                }
            }
            settingsCard()
        }
    )
}

@Composable
private fun CodeReceiptsScreen(
    state: SandruneUiState,
    viewport: SilicaViewport,
    onSelectKernel: (Int) -> Unit,
    onSelectMeshPeer: (MeshPeer?) -> Unit,
    onAddMeshPeer: () -> Unit,
    onRemoveMeshPeer: (String) -> Unit
) {
    val colors = LocalSilicaColors.current
    val liveMode = liveWaveMode(state)
    TwoPaneLayout(
        useTwoPane = viewport.useTwoPane,
        primary = {
            SilicaCard {
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                    Text("03A // LIVE FLEET MESH & PAIRING", style = SilicaTextStyles.microMono, color = colors.euvCyan)
                    TextButton(onClick = onAddMeshPeer) { Text("+ Pair / Host", style = SilicaTextStyles.microMono, color = colors.euvCyan) }
                }
                if (state.chatEligibleMeshPeers.isEmpty()) {
                    Text("No fleet peers discovered. Tap + Pair / Host to add a Tailnet host or paste a sandrunes://pair URI.", style = SilicaTextStyles.body.copy(fontSize = 13.sp), color = colors.textSecondary)
                } else {
                    state.chatEligibleMeshPeers.forEach { peer ->
                        val isSel = state.selectedMeshPeer?.id == peer.id
                        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Column(Modifier.weight(1f)) {
                                Text(peer.name, style = SilicaTextStyles.captionMono, color = if (isSel) colors.euvCyan else colors.textPrimary)
                                Text("${peer.host}:${peer.port}", style = SilicaTextStyles.microMono, color = colors.textMuted)
                            }
                            TextButton(onClick = { onRemoveMeshPeer(peer.id) }) { Text("Del", style = SilicaTextStyles.microMono, color = colors.criticalRed) }
                            SilicaButton(if (isSel) "Active" else "Connect", { onSelectMeshPeer(if (isSel) null else peer) }, primary = !isSel, compact = true)
                        }
                    }
                }
            }
            SilicaCard {
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                    Text("CODE MODE / LOCAL ROOF RECEIPTS", style = SilicaTextStyles.microMono, color = colors.textMuted)
                    val verifiedCount = state.kernelRecords.count { it.bandwidthGBs != null && it.roofPercent != null }
                    Text("$verifiedCount verified", style = SilicaTextStyles.microMono, color = if (verifiedCount > 0) colors.roofVerified else colors.textMuted)
                }
                if (state.kernelRecords.isEmpty()) {
                    Text("No local roof receipts recorded yet. Tap Sync to collect device kernel telemetry.", style = SilicaTextStyles.body.copy(fontSize = 13.sp), color = colors.textSecondary)
                } else {
                    state.kernelRecords.forEachIndexed { idx, rec ->
                        val isSel = (idx == state.selectedKernelIndex)
                        val bwSpoken = formatOpt(rec.bandwidthGBs, "%.1f gigabytes per second", "bandwidth pending")
                        val pctSpoken = if (rec.isSLCCacheAssisted) "SLC cache assisted" else formatOpt(rec.roofPercent, "%.1f percent", "roof unavailable")
                        Column(
                            modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp).silicaBox(colors.surfaceWell, if (isSel) colors.euvCyan else colors.borderHairline, 10.dp, if (isSel) 1.5.dp else 1.dp).clickable(role = Role.Button) { onSelectKernel(idx) }.semantics(mergeDescendants = true) {
                                selected = isSel
                                contentDescription = "Roof receipt ${rec.kernelName}, $bwSpoken, $pctSpoken"
                            }
                        ) {
                            RoofReceipt(state.copy(selectedKernelIndex = idx).roofMetrics)
                            Row(Modifier.fillMaxWidth().padding(start = 12.dp, end = 12.dp, bottom = 8.dp), horizontalArrangement = Arrangement.SpaceBetween) {
                                Text(formatOpt(rec.bandwidthGBs, "Measured %.1f GB/s", "Bandwidth pending"), style = SilicaTextStyles.microMono, color = colors.textMuted)
                                rec.dramReferenceGBs?.let { Text(String.format(Locale.US, "Ref %.1f GB/s", it), style = SilicaTextStyles.microMono, color = colors.textMuted) }
                            }
                        }
                    }
                }
            }
        },
        secondary = {
            SiliconRoofGauge(metrics = state.roofMetrics, waveMode = liveMode, stageHeight = if (viewport.isCompactHeight) 184.dp else 216.dp, animateActive = state.isGenerating)
            SilicaCard(spacing = 8.dp) {
                Text("ACTIVE KERNEL MEMORY RAIL", style = SilicaTextStyles.microMono, color = colors.textMuted)
                MemoryRail(state)
            }
        }
    )
}

@Composable
private fun EvolveLedgerScreen(state: SandruneUiState, viewport: SilicaViewport, onOpenChat: () -> Unit) {
    val colors = LocalSilicaColors.current
    val rates = state.messages.mapNotNull { it.tokensPerSecond }
    val peak = rates.maxOrNull()
    val mean = if (rates.isEmpty()) null else rates.sum() / rates.size
    val barPeak = max(0.001f, peak ?: 1f)
    TwoPaneLayout(
        useTwoPane = viewport.useTwoPane,
        primary = {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    MetricTile("Measured runs", "${rates.size}", colors.textPrimary, Modifier.weight(1f))
                    MetricTile("Latest rate", formatOpt(rates.lastOrNull(), "%.1f t/s"), colors.roofVerified, Modifier.weight(1f))
                }
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    MetricTile("Session mean", formatOpt(mean, "%.1f t/s"), colors.euvCyan, Modifier.weight(1f))
                    MetricTile("Session peak", formatOpt(peak, "%.1f t/s"), colors.accentCopper, Modifier.weight(1f))
                }
            }
            SilicaCard(spacing = 12.dp) {
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                    Text("EVOLVE / LOCAL THROUGHPUT HISTORY", style = SilicaTextStyles.microMono, color = colors.textMuted)
                    Text("0-based scale", style = SilicaTextStyles.microMono, color = colors.textMuted)
                }
                if (rates.isEmpty()) {
                    Text("No measured inference runs in this session yet.", style = SilicaTextStyles.body, color = colors.textSecondary)
                    SilicaButton("Run a prompt in Chat", onOpenChat, radius = 9.dp)
                } else {
                    rates.forEachIndexed { idx, rate ->
                        Column(verticalArrangement = Arrangement.spacedBy(5.dp)) {
                            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                                Text("Run ${idx + 1}", style = SilicaTextStyles.captionMono, color = colors.textSecondary)
                                Text(String.format(Locale.US, "%.1f t/s", rate), style = SilicaTextStyles.telemetryMono, color = colors.textPrimary)
                            }
                            SilicaProgressBar(rate / barPeak, if (idx == rates.lastIndex) colors.accentCopper else colors.euvCyan, colors.surfaceWell, radius = 3.dp, minDp = 4.dp)
                        }
                    }
                }
            }
        },
        secondary = {
            SilicaCard(spacing = 8.dp) {
                Text("MEMORY & SPARKLINE", style = SilicaTextStyles.microMono, color = colors.textMuted)
                MemoryRail(state)
            }
            SiliconRoofGauge(metrics = state.roofMetrics, waveMode = liveWaveMode(state), stageHeight = if (viewport.isCompactHeight) 184.dp else 216.dp, animateActive = state.isGenerating)
        }
    )
}

private fun buildAnalysisTitle(metrics: SiliconRoofMetrics): String {
    if (metrics.isSLCCacheAssisted) return "Cache changes the comparison."
    val gap = metrics.marginToGoal ?: return "Reference roof required."
    return if (gap <= 0f) "Roof goal reached." else String.format(Locale.US, "%.1f points to goal.", gap)
}

private fun buildAnalysisBody(metrics: SiliconRoofMetrics): String {
    if (metrics.isSLCCacheAssisted) {
        val ref = formatOpt(metrics.dramReferenceGBs, "%.1f GB/s", "the measured DRAM roof")
        return "The system-level cache lifts effective throughput above $ref. Report this figure with the *SLC marker rather than claiming higher DRAM bandwidth."
    }
    val above = metrics.marginAboveFloor ?: return "Run a matching cold-DRAM roof calibration on this device to calculate the exact roof percentage."
    return if (above >= 0f) {
        String.format(Locale.US, "The %s kernel clears the 99.0%% floor by %.1f percentage points on %s.", metrics.kernelName, above, metrics.backend.label)
    } else {
        String.format(Locale.US, "The %s kernel sits %.1f percentage points below the 99.0%% floor.", metrics.kernelName, abs(above))
    }
}

@Composable
private fun SilicaLogoMark(color: Color, modifier: Modifier = Modifier) {
    val colors = LocalSilicaColors.current
    Canvas(modifier = modifier) {
        val u = size.minDimension / 24f
        val ox = (size.width - u * 24f) * 0.5f
        val oy = (size.height - u * 24f) * 0.5f
        fun pt(x: Float, y: Float) = Offset(ox + x * u, oy + y * u)
        fun Path.poly(coords: List<Pair<Float, Float>>) {
            coords.forEachIndexed { idx, (x, y) ->
                val p = pt(x, y)
                if (idx == 0) moveTo(p.x, p.y) else lineTo(p.x, p.y)
            }
        }
        val bracketStroke = Stroke(width = max(1.3.dp.toPx(), 1.6f * u), cap = StrokeCap.Square, join = StrokeJoin.Miter)
        val corners = listOf(
            listOf(2f to 7f, 2f to 2f, 7f to 2f),
            listOf(17f to 2f, 22f to 2f, 22f to 7f),
            listOf(22f to 17f, 22f to 22f, 17f to 22f),
            listOf(7f to 22f, 2f to 22f, 2f to 17f)
        )
        drawPath(Path().apply { corners.forEach { poly(it) } }, color, style = bracketStroke)
        val sCoords = listOf(18f to 6f, 8f to 6f, 6f to 8f, 6f to 11f, 8f to 12f, 16f to 12f, 18f to 13f, 18f to 16f, 16f to 18f, 6f to 18f)
        drawPath(Path().apply { poly(sCoords) }, colors.duneOchre, style = Stroke(width = max(1.6.dp.toPx(), 2.0f * u), cap = StrokeCap.Square, join = StrokeJoin.Miter))
        val viaR = max(1.3.dp.toPx(), 1.6f * u)
        drawCircle(color = colors.accentCopper, radius = viaR, center = pt(18f, 6f))
        drawCircle(color = colors.roofVerified, radius = viaR, center = pt(6f, 18f))
    }
}

@Composable
private fun RoofReceipt(metrics: SiliconRoofMetrics) {
    val colors = LocalSilicaColors.current
    val value = if (metrics.isSLCCacheAssisted) "*SLC" else formatOpt(metrics.roofPercent, "%.1f%%", "Unavailable")
    Row(Modifier.fillMaxWidth().background(colors.surfaceWell).padding(12.dp)) {
        Text("sr.roof(\"${metrics.kernelName}\")", Modifier.weight(1f), style = SilicaTextStyles.captionMono, color = colors.accentCopper)
        Text(value, style = SilicaTextStyles.captionMono, color = colors.textPrimary)
    }
}

data class SandruneStreamSnapshot(val reasoningText: String, val text: String, val reasoningTokenCount: Int? = null)

val LocalSandruneVoiceListening = compositionLocalOf { false }
val LocalSandruneStream = compositionLocalOf<SandruneStreamSnapshot?> { null }

@Composable
private fun StreamingOutput() {
    val snapshot = LocalSandruneStream.current
    Column(Modifier.fillMaxWidth().heightIn(max = 220.dp).verticalScroll(rememberScrollState())) {
        if (snapshot != null) AgentOutput(snapshot.text, snapshot)
        WaferCursor()
    }
}

@Composable
private fun WaferCursor() {
    val reduced = systemReduceMotion()
    var lit by remember { mutableStateOf(true) }
    LaunchedEffect(reduced) {
        while (!reduced) {
            delay(500)
            lit = !lit
        }
    }
    Text(if (lit || reduced) "Generating \u258C" else "Generating ", Modifier.padding(8.dp), style = SilicaTextStyles.captionMono, color = LocalSilicaColors.current.euvCyan)
}

private val thought = Regex("""(?is)<(think|thinking)>(.*?)(?:</\1>|$)""")

@Composable
private fun AgentOutput(content: String, stream: SandruneStreamSnapshot? = null) {
    val colors = LocalSilicaColors.current
    val clipboard = LocalClipboardManager.current
    val reasoningText = stream?.reasoningText ?: remember(content) { thought.findAll(content).joinToString("\n") { it.groupValues[2] }.trim() }
    val text = stream?.text ?: remember(content) { thought.replace(content, "").trim() }
    var expanded by rememberSaveable { mutableStateOf(false) }
    var copied by remember { mutableStateOf(false) }
    LaunchedEffect(copied) {
        if (copied) {
            delay(1500L)
            copied = false
        }
    }
    if (reasoningText.isNotEmpty()) {
        val count = stream?.reasoningTokenCount?.toString() ?: "~" + reasoningText.split(Regex("\\s+")).size
        Column(
            Modifier.fillMaxWidth().background(colors.euvCyanSoft)
                .drawBehind { drawLine(colors.euvCyan, Offset.Zero, Offset(0f, size.height), 4.dp.toPx()) }
                .padding(horizontal = 10.dp)
        ) {
            Box(
                modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp).clickable(role = Role.Button) { expanded = !expanded }.semantics { stateDescription = if (expanded) "Expanded" else "Collapsed" },
                contentAlignment = Alignment.CenterStart
            ) {
                Text((if (expanded) "- " else "+ ") + "<THINKING TRACE>  $count tok", style = SilicaTextStyles.captionMono, color = colors.euvCyan)
            }
            if (expanded) SelectionContainer { Text(reasoningText, Modifier.padding(bottom = 10.dp), style = SilicaTextStyles.captionMono, color = colors.textSecondary) }
        }
    }
    if (text.isNotEmpty()) {
        SelectionContainer { Text(text, style = SilicaTextStyles.body, color = colors.textPrimary) }
        Box(
            modifier = Modifier.heightIn(min = 48.dp).clickable(role = Role.Button) {
                clipboard.setText(AnnotatedString(text))
                copied = true
            }.semantics { contentDescription = "Copy reply" }.padding(horizontal = 4.dp),
            contentAlignment = Alignment.CenterStart
        ) {
            Text(if (copied) "Copied" else "Copy", style = SilicaTextStyles.microMono, color = colors.textMuted)
        }
    }
}

private fun sparkline(samples: List<Float>): String {
    val peak = max(0.001f, samples.maxOrNull() ?: 0f)
    fun level(value: Float) = (value / peak * 4 + 0.5f).toInt().coerceIn(0, 4)
    val left = intArrayOf(0, 64, 68, 70, 71)
    val right = intArrayOf(0, 128, 160, 176, 184)
    return samples.takeLast(20).chunked(2).joinToString("") {
        (0x2800 + left[level(it[0])] + right[level(it.getOrNull(1) ?: 0f)]).toChar().toString()
    }
}

@Composable
private fun MemoryRail(state: SandruneUiState) {
    val colors = LocalSilicaColors.current
    val mem = state.memorySnapshot
    val used = (mem.usedFraction * 16 + 0.5f).toInt()
    val history = state.messages.mapNotNull { it.tokensPerSecond }
    val label = if (mem.memTotalMiB > 0) String.format(Locale.US, "UMA %.1f / %.1f GiB", mem.usedFraction * mem.memTotalMiB / 1024f, mem.memTotalMiB / 1024f) else "UMA unavailable"
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Row {
            Text(state.loadedModel?.name ?: "No model loaded", Modifier.weight(1f), style = SilicaTextStyles.captionMono, color = colors.textPrimary)
            state.lastTokensPerSecond?.let { Text(String.format(Locale.US, "%.1f t/s", it), style = SilicaTextStyles.captionMono, color = colors.roofVerified) }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(3.dp)) {
            repeat(16) { i ->
                val tint = when {
                    i >= used -> colors.borderHairline
                    mem.lowMemory -> colors.criticalRed
                    i == used - 1 -> colors.euvCyan
                    i == used - 2 -> colors.accentCopper
                    else -> colors.roofVerified
                }
                Box(Modifier.weight(1f).height(7.dp).background(tint))
            }
        }
        Row {
            Text(label, Modifier.weight(1f), style = SilicaTextStyles.microMono, color = colors.textSecondary)
            val reduced = systemReduceMotion()
            var visible by remember(history, reduced) { mutableStateOf(if (reduced) history.size else 0) }
            LaunchedEffect(history, reduced) {
                if (reduced) return@LaunchedEffect
                visible = max(0, history.size - 20)
                while (visible < history.size) {
                    delay(55)
                    visible++
                }
            }
            Text(sparkline(history.take(visible)), Modifier.clearAndSetSemantics { }, style = SilicaTextStyles.captionMono, color = colors.euvCyan)
        }
    }
}
