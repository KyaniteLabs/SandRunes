package tech.kyanitelabs.sandrune.ui

import android.Manifest
import android.content.Context
import androidx.activity.compose.BackHandler
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.input.TextFieldValue
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.compositionLocalOf
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.movableContentOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

private data class SilicaViewport(
    val widthDp: Float,
    val heightDp: Float
) {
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

/**
 * Flagship Pale Silica Dunes & Kyanite Photolithography v6.2 Android Jetpack Compose application shell.
 * Edge-to-edge Material 3 layout with Chat, Silicon Telemetry, and Models tabs.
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

    DisposableEffect(ownedController) {
        onDispose {
            ownedController?.close()
        }
    }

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
        val meshClient = remember(context) { tech.kyanitelabs.sandrune.SandruneMeshClient(context) }
        var activeGenerationJob by remember(controller) { mutableStateOf<kotlinx.coroutines.Job?>(null) }
        var showAddPeerDialog by remember { mutableStateOf(false) }
        var addPeerInput by remember { mutableStateOf("") }
        var addPeerLabel by remember { mutableStateOf("") }
        var addPeerToken by remember { mutableStateOf("") }
        var addPeerError by remember { mutableStateOf<String?>(null) }

        val upsertMeshPeer: (tech.kyanitelabs.sandrune.MeshPeer, String?) -> Unit = { peer, tok ->
            updateUiState { cur ->
                val merged = tech.kyanitelabs.sandrune.SandruneMeshValidator.deduplicatePeers(cur.meshPeers + peer)
                val nextTokens = if (!tok.isNullOrBlank()) cur.meshPeerTokens + (peer.id to tok) else cur.meshPeerTokens
                cur.copy(meshPeers = merged, meshPeerTokens = nextTokens)
            }
        }

        val persistSettings: (Int, Int, Float) -> Unit = { ctx, maxTok, temp ->
            prefs.edit()
                .putInt("ctx_size", ctx)
                .putInt("max_tokens", maxTok)
                .putFloat("temperature", temp)
                .apply()
        }

        val persistSavedPeers: (List<tech.kyanitelabs.sandrune.MeshPeer>, Map<String, String>) -> Unit = { peers, toks ->
            val arr = org.json.JSONArray()
            for (p in peers) {
                val obj = org.json.JSONObject()
                    .put("id", p.id)
                    .put("name", p.name)
                    .put("host", p.host)
                    .put("port", p.port)
                    .put("scheme", p.scheme)
                    .put("transport", p.transport.name)
                    .put("token", toks[p.id] ?: "")
                arr.put(obj)
            }
            prefs.edit().putString("saved_mesh_peers", arr.toString()).apply()
        }

        BackHandler(enabled = auxiliary != null || uiState.activeTab != SandruneMobileTab.CHAT) {
            if (auxiliary != null) {
                auxiliary = null
            } else {
                updateUiState { it.copy(activeTab = SandruneMobileTab.CHAT) }
            }
        }

        val importEngramLauncher = rememberLauncherForActivityResult(
            contract = ActivityResultContracts.OpenDocument()
        ) { uri ->
            if (uri == null) return@rememberLauncherForActivityResult
            scope.launch {
                val res = importLocalEngram(context, uri)
                res.fold(
                    onSuccess = {
                        val persisted = loadPersistedModels(context)
                        updateUiState { it.withPersistedModels(persisted).copy(statusError = null) }
                    },
                    onFailure = { err ->
                        updateUiState { it.copy(statusError = err.message ?: "Failed to import .keng file") }
                    }
                )
            }
        }

        val importModelLauncher = rememberLauncherForActivityResult(
            contract = ActivityResultContracts.OpenDocument()
        ) { uri ->
            if (uri == null) return@rememberLauncherForActivityResult
            val current = uiStateHolder.value
            if (current.isLoadingModel || current.isGenerating) return@rememberLauncherForActivityResult
            val activeLoadedId = current.loadedModelId
            updateUiState { it.copy(isLoadingModel = true, statusError = null) }
            scope.launch {
                val res = try {
                    importLocalModel(
                        context = context,
                        uri = uri,
                        loadedModelId = activeLoadedId
                    )
                } catch (ce: CancellationException) {
                    updateUiState { it.copy(isLoadingModel = false) }
                    throw ce
                }
                res.fold(
                    onSuccess = { imported ->
                        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                        updateUiState {
                            it.withImportedModel(imported).copy(isLoadingModel = false)
                        }
                    },
                    onFailure = { err ->
                        updateUiState {
                            it.copy(
                                isLoadingModel = false,
                                statusError = err.message ?: "Failed to import GGUF model"
                            )
                        }
                    }
                )
            }
        }

        val refreshPersistedModels: () -> Unit = {
            scope.launch {
                val mem = controller.queryMemory()
                val persisted = loadPersistedModels(context)
                updateUiState { it.copy(memorySnapshot = mem).withPersistedModels(persisted) }
            }
        }

        LaunchedEffect(controller) {
            val savedCtx = prefs.getInt("ctx_size", 4096)
            val savedMaxTok = prefs.getInt("max_tokens", 2048)
            val savedTemp = prefs.getFloat("temperature", 0.7f)
            val savedRaw = prefs.getString("saved_mesh_peers", null)
            val loadedPeers = mutableListOf<tech.kyanitelabs.sandrune.MeshPeer>()
            val loadedTokens = mutableMapOf<String, String>()
            if (!savedRaw.isNullOrBlank()) {
                runCatching {
                    val arr = org.json.JSONArray(savedRaw)
                    for (i in 0 until arr.length()) {
                        val o = arr.getJSONObject(i)
                        val host = o.optString("host")
                        val port = o.optInt("port", 8080)
                        val (canon, transport) = tech.kyanitelabs.sandrune.SandruneMeshValidator.classifyHost(host)
                        val peer = tech.kyanitelabs.sandrune.MeshPeer(
                            id = tech.kyanitelabs.sandrune.SandruneMeshValidator.peerId(canon, port),
                            name = o.optString("name", canon).ifEmpty { canon },
                            host = canon,
                            port = port,
                            scheme = tech.kyanitelabs.sandrune.SandruneMeshValidator.validateScheme(o.optString("scheme", "http")),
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
            updateUiState {
                it.copy(
                    contextSize = savedCtx,
                    maxTokens = savedMaxTok,
                    temperature = savedTemp,
                    meshPeers = tech.kyanitelabs.sandrune.SandruneMeshValidator.deduplicatePeers(it.meshPeers + loadedPeers),
                    meshPeerTokens = it.meshPeerTokens + loadedTokens
                )
            }
            refreshPersistedModels()
        }

        val appLifecycleOwner = LocalLifecycleOwner.current
        DisposableEffect(appLifecycleOwner, controller, meshClient) {
            val observer = LifecycleEventObserver { _, event ->
                if (event == Lifecycle.Event.ON_RESUME) {
                    refreshPersistedModels()
                } else if (event == Lifecycle.Event.ON_START) {
                    runCatching {
                        meshClient.startLanDiscovery { discovered ->
                            upsertMeshPeer(discovered, null)
                        }
                    }
                } else if (event == Lifecycle.Event.ON_STOP) {
                    runCatching { meshClient.stopLanDiscovery() }
                }
            }
            appLifecycleOwner.lifecycle.addObserver(observer)
            onDispose {
                runCatching { meshClient.stopLanDiscovery() }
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
        val cycleTheme: () -> Unit = {
            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
            val next = when (uiStateHolder.value.themeMode) {
                SilicaThemeMode.SYSTEM -> SilicaThemeMode.DARK
                SilicaThemeMode.DARK -> SilicaThemeMode.LIGHT
                SilicaThemeMode.LIGHT -> SilicaThemeMode.SYSTEM
            }
            updateUiState { it.copy(themeMode = next) }
        }
        val handleToggleLoadModel: (ModelCatalogEntry) -> Unit = { entry ->
            val current = uiStateHolder.value
            if (!current.isLoadingModel && !current.isGenerating) {
                if (current.loadedModelId == entry.id) {
                    updateUiState { it.copy(isLoadingModel = true, statusError = null) }
                    scope.launch {
                        try {
                            controller.unloadModel()
                        } finally {
                            updateUiState {
                                it.copy(
                                    isLoadingModel = false,
                                    loadedModelId = null,
                                    statusError = null
                                )
                            }
                        }
                    }
                } else {
                    val path = entry.filePath
                    if (path.isNullOrBlank()) {
                        updateUiState {
                            it.copy(
                                statusError = "Select a local GGUF file path for ${entry.name} before loading."
                            )
                        }
                    } else {
                        val ctxSize = current.contextSize
                        val nGpu = current.gpuLayers
                        val resolvedEngram = entry.engramPath ?: resolveSiblingEngram(java.io.File(path))?.absolutePath
                        updateUiState { it.copy(isLoadingModel = true, statusError = null) }
                        scope.launch {
                            val res = controller.loadModel(
                                modelPath = path,
                                nCtx = ctxSize,
                                nGpuLayers = nGpu,
                                engramPath = resolvedEngram
                            )
                            res.fold(
                                onSuccess = { mem ->
                                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                    updateUiState {
                                        it.copy(
                                            isLoadingModel = false,
                                            loadedModelId = entry.id,
                                            memorySnapshot = mem
                                        )
                                    }
                                },
                                onFailure = { err ->
                                    updateUiState {
                                        it.copy(
                                            isLoadingModel = false,
                                            loadedModelId = null,
                                            statusError = err.message ?: "Model load failed"
                                        )
                                    }
                                }
                            )
                        }
                    }
                }
            }
        }
        val handleStopGeneration: () -> Unit = {
            activeGenerationJob?.cancel()
            activeGenerationJob = null
            updateUiState { cur ->
                val partial = cur.streamingPreview.trim()
                val nextMsgs = if (partial.isNotEmpty()) {
                    cur.messages + ChatMessage(nextMsgId++, ChatRole.ASSISTANT, "$partial\n[Generation stopped]")
                } else {
                    cur.messages
                }
                cur.copy(isGenerating = false, streamingPreview = "", messages = nextMsgs)
            }
        }
        val handleSendPrompt: () -> Unit = {
            val current = uiStateHolder.value
            val prompt = current.promptDraft.trim()
            if (prompt.isNotEmpty() && !current.isGenerating && !current.isLoadingModel) {
                val maxTokensSnapshot = current.maxTokens
                val remotePeer = current.selectedMeshPeer
                val remoteToken = remotePeer?.let { current.meshPeerTokens[it.id] }
                val priorHistory = current.messages
                val userMsg = ChatMessage(nextMsgId++, ChatRole.USER, prompt)
                updateUiState {
                    it.copy(
                        promptDraft = "",
                        isGenerating = true,
                        streamingPreview = "",
                        statusError = null,
                        messages = it.messages + userMsg
                    )
                }
                activeGenerationJob = scope.launch {
                    val startMs = System.nanoTime()
                    if (remotePeer != null) {
                        val meshHistory = buildList<tech.kyanitelabs.sandrune.SandruneMeshClient.MeshChatMessage> {
                            for (m in priorHistory) {
                                if (m.role == ChatRole.USER) {
                                    add(
                                        tech.kyanitelabs.sandrune.SandruneMeshClient.MeshChatMessage(
                                            role = "user",
                                            content = m.content
                                        )
                                    )
                                } else if (m.role == ChatRole.ASSISTANT) {
                                    val cleanContent = if (m.content == "[Reached max token limit while thinking - raise Max Tokens in Settings]") "" else m.content
                                    add(
                                        tech.kyanitelabs.sandrune.SandruneMeshClient.MeshChatMessage(
                                            role = "assistant",
                                            content = cleanContent,
                                            reasoningContent = m.reasoningContent
                                        )
                                    )
                                }
                            }
                            add(
                                tech.kyanitelabs.sandrune.SandruneMeshClient.MeshChatMessage(
                                    role = "user",
                                    content = prompt
                                )
                            )
                        }
                        val remoteRes = kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) {
                            runCatching {
                                meshClient.streamChatMessages(
                                    peer = remotePeer,
                                    messages = meshHistory,
                                    token = remoteToken,
                                    maxTokens = maxTokensSnapshot,
                                    onDelta = { partial ->
                                        updateUiState { cur -> cur.copy(streamingPreview = partial) }
                                    }
                                )
                            }
                        }
                        val elapsedSec = max(0.001f, (System.nanoTime() - startMs) / 1_000_000_000f)
                        remoteRes.fold(
                            onSuccess = { reply ->
                                val hitLengthLimit = reply.finishReason == "length"
                                val visible = reply.visibleContent.ifEmpty {
                                    if (hitLengthLimit && reply.reasoningContent.isNotEmpty()) {
                                        "[Reached max token limit while thinking - raise Max Tokens in Settings]"
                                    } else {
                                        ""
                                    }
                                }
                                val approxTokens = max(1, (visible + " " + reply.reasoningContent).trim().split(Regex("\\s+")).size)
                                val tps = approxTokens / elapsedSec
                                val botMsg = ChatMessage(
                                    id = nextMsgId++,
                                    role = ChatRole.ASSISTANT,
                                    content = visible,
                                    tokensPerSecond = tps,
                                    reasoningContent = reply.reasoningContent.ifEmpty { null }
                                )
                                updateUiState {
                                    it.copy(
                                        isGenerating = false,
                                        streamingPreview = "",
                                        lastTokensPerSecond = tps,
                                        messages = it.messages + botMsg
                                    )
                                }
                            },
                            onFailure = { err ->
                                if (err is CancellationException) throw err
                                val msg = err.message ?: "Remote mesh generation failed"
                                val sysMsg = ChatMessage(nextMsgId++, ChatRole.SYSTEM, msg)
                                updateUiState {
                                    it.copy(
                                        isGenerating = false,
                                        streamingPreview = "",
                                        statusError = msg,
                                        messages = it.messages + sysMsg
                                    )
                                }
                            }
                        )
                    } else {
                        val res = controller.generate(prompt, maxTokensSnapshot)
                        val elapsedSec = max(0.001f, (System.nanoTime() - startMs) / 1_000_000_000f)
                        res.fold(
                            onSuccess = { output ->
                                val approxTokens = max(1, output.trim().split(Regex("\\s+")).size)
                                val tps = approxTokens / elapsedSec
                                val botMsg = ChatMessage(nextMsgId++, ChatRole.ASSISTANT, output, tps)
                                updateUiState {
                                    it.copy(
                                        isGenerating = false,
                                        streamingPreview = "",
                                        lastTokensPerSecond = tps,
                                        messages = it.messages + botMsg
                                    )
                                }
                            },
                            onFailure = { err ->
                                if (err is CancellationException) throw err
                                val msg = err.message ?: "Generation failed"
                                val sysMsg = ChatMessage(nextMsgId++, ChatRole.SYSTEM, msg)
                                updateUiState {
                                    it.copy(
                                        isGenerating = false,
                                        streamingPreview = "",
                                        statusError = msg,
                                        messages = it.messages + sysMsg
                                    )
                                }
                            }
                        )
                    }
                    activeGenerationJob = null
                }
            }
        }

        val movableWorkspace = remember {
            movableContentOf<SandruneUiState, Int?, SilicaViewport> { curState, curAux, vp ->
                val curActive = curAux ?: dockTabs.indexOf(curState.activeTab)
                if (curAux != null) {
                    if (curActive == 3) {
                        CodeReceiptsScreen(
                            state = curState,
                            viewport = vp,
                            onSelectKernel = { idx ->
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                updateUiState { it.copy(selectedKernelIndex = idx) }
                            },
                            onSelectMeshPeer = { peer ->
                                updateUiState { it.copy(selectedMeshPeer = peer, messages = emptyList(), statusError = null) }
                                if (peer != null) {
                                    auxiliary = null
                                    updateUiState { it.copy(activeTab = SandruneMobileTab.CHAT) }
                                }
                            },
                            onAddMeshPeer = {
                                addPeerError = null
                                showAddPeerDialog = true
                            },
                            onRemoveMeshPeer = { peerId ->
                                updateUiState { cur ->
                                    val nextPeers = cur.meshPeers.filterNot { it.id == peerId }
                                    val nextToks = cur.meshPeerTokens - peerId
                                    persistSavedPeers(nextPeers, nextToks)
                                    cur.copy(
                                        meshPeers = nextPeers,
                                        meshPeerTokens = nextToks,
                                        selectedMeshPeer = if (cur.selectedMeshPeer?.id == peerId) null else cur.selectedMeshPeer
                                    )
                                }
                            }
                        )
                    } else {
                        EvolveLedgerScreen(
                            state = curState,
                            viewport = vp,
                            onOpenChat = {
                                auxiliary = null
                                updateUiState { it.copy(activeTab = SandruneMobileTab.CHAT) }
                            }
                        )
                    }
                } else when (curState.activeTab) {
                    SandruneMobileTab.CHAT -> ChatScreen(
                        state = curState,
                        viewport = vp,
                        onPromptChange = { draft -> updateUiState { it.copy(promptDraft = draft) } },
                        onOpenModels = {
                            auxiliary = null
                            updateUiState { it.copy(activeTab = SandruneMobileTab.MODELS) }
                        },
                        onConnectMesh = {
                            addPeerError = null
                            showAddPeerDialog = true
                        },
                        onSelectMeshPeer = { peer ->
                            updateUiState { it.copy(selectedMeshPeer = peer, messages = emptyList(), statusError = null) }
                        },
                        onToggleLoadModel = handleToggleLoadModel,
                        onClear = {
                            updateUiState { it.copy(messages = emptyList(), statusError = null) }
                        },
                        onSend = handleSendPrompt,
                        onStop = handleStopGeneration
                    )

                    SandruneMobileTab.SILICON -> SiliconTelemetryScreen(
                        state = curState,
                        viewport = vp,
                        onSelectKernel = { idx ->
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            updateUiState { it.copy(selectedKernelIndex = idx) }
                        },
                        onSelectBackend = { backend ->
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            updateUiState { it.copy(backend = backend) }
                        },
                        onOpenChat = {
                            auxiliary = null
                            updateUiState { it.copy(activeTab = SandruneMobileTab.CHAT) }
                        },
                        onOpenModels = {
                            auxiliary = null
                            updateUiState { it.copy(activeTab = SandruneMobileTab.MODELS) }
                        },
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
                        onImportModel = {
                            importModelLauncher.launch(arrayOf("*/*"))
                        },
                        onImportEngram = {
                            importEngramLauncher.launch(arrayOf("*/*"))
                        },
                        onConnectMesh = {
                            addPeerError = null
                            showAddPeerDialog = true
                        },
                        onDeleteModel = { entry ->
                            runCatching {
                                deleteImportedModelFile(entry, java.io.File(context.filesDir, "sandrune_models"), curState.loadedModelId)
                            }.fold(
                                onSuccess = {
                                    updateUiState { s ->
                                        s.copy(
                                            models = s.models.filterNot { it.id == entry.id },
                                            statusError = null
                                        )
                                    }
                                },
                                onFailure = { err ->
                                    updateUiState { it.copy(statusError = err.message ?: "Delete failed") }
                                }
                            )
                        },
                        onUpdateSettings = { ctx, maxTok, temp ->
                            persistSettings(ctx, maxTok, temp)
                            updateUiState { it.copy(contextSize = ctx, maxTokens = maxTok, temperature = temp) }
                        },
                        onSelectModel = { id ->
                            updateUiState { it.copy(selectedModelId = id) }
                        },
                        onToggleLoadModel = handleToggleLoadModel,
                        onSelectThemeMode = { mode ->
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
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
                        OutlinedTextField(
                            value = addPeerInput,
                            onValueChange = { addPeerInput = it },
                            label = { Text("host:port or sandrunes://pair?...") },
                            singleLine = true
                        )
                        OutlinedTextField(
                            value = addPeerLabel,
                            onValueChange = { addPeerLabel = it },
                            label = { Text("Label (optional)") },
                            singleLine = true
                        )
                        OutlinedTextField(
                            value = addPeerToken,
                            onValueChange = { addPeerToken = it },
                            label = { Text("Bearer token (optional)") },
                            singleLine = true
                        )
                        addPeerError?.let { err ->
                            Text(err, style = SilicaTextStyles.microMono, color = colors.criticalRed)
                        }
                    }
                },
                confirmButton = {
                    TextButton(onClick = {
                        runCatching {
                            parseManualMeshEndpoint(addPeerInput, addPeerLabel, addPeerToken)
                        }.fold(
                            onSuccess = { (peer, tok) ->
                                val cur = uiStateHolder.value
                                val nextPeers = tech.kyanitelabs.sandrune.SandruneMeshValidator.deduplicatePeers(cur.meshPeers + peer)
                                val nextToks = if (!tok.isNullOrBlank()) cur.meshPeerTokens + (peer.id to tok) else cur.meshPeerTokens
                                persistSavedPeers(nextPeers, nextToks)
                                updateUiState {
                                    it.copy(
                                        meshPeers = nextPeers,
                                        meshPeerTokens = nextToks,
                                        selectedMeshPeer = peer,
                                        statusError = null
                                    )
                                }
                                addPeerInput = ""
                                addPeerLabel = ""
                                addPeerToken = ""
                                addPeerError = null
                                showAddPeerDialog = false
                            },
                            onFailure = { err ->
                                addPeerError = err.message ?: "Invalid host or pairing URI"
                            }
                        )
                    }) { Text("Save") }
                },
                dismissButton = {
                    TextButton(onClick = { showAddPeerDialog = false }) { Text("Cancel") }
                }
            )
        }

        BoxWithConstraints(modifier = modifier.fillMaxSize().background(colors.background)) {
            SilicaAsciiBackground(modifier = Modifier.fillMaxSize())
            val viewport = SilicaViewport(widthDp = maxWidth.value, heightDp = maxHeight.value)

            Scaffold(
                modifier = Modifier.fillMaxSize(),
                containerColor = Color.Transparent,
                contentWindowInsets = WindowInsets.safeDrawing,
                topBar = {
                    if (!viewport.useNavRail) {
                        SilicaTopHeader(
                            title = dockLabels[active],
                            subtitle = uiState.backend.label,
                            onRefresh = refreshTelemetry
                        )
                    }
                },
                bottomBar = {
                    if (!viewport.useNavRail) {
                        WaferDock(active, selectDestination)
                    }
                }
            ) { innerPadding ->
                BoxWithConstraints(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(innerPadding)
                        .consumeWindowInsets(innerPadding)
                ) {
                    val safeViewport = SilicaViewport(widthDp = maxWidth.value, heightDp = maxHeight.value)
                    if (viewport.useNavRail) {
                        Row(Modifier.fillMaxSize()) {
                            WaferNavRail(
                                active = active,
                                compactHeight = safeViewport.isCompactHeight,
                                themeMode = uiState.themeMode,
                                onSelect = selectDestination,
                                onCycleTheme = cycleTheme,
                                onRefresh = refreshTelemetry
                            )
                            Box(Modifier.width(1.dp).fillMaxHeight().background(colors.borderHairline))
                            Column(Modifier.weight(1f).fillMaxHeight()) {
                                WideCommandHeader(
                                    active = active,
                                    compactHeight = safeViewport.isCompactHeight,
                                    state = uiState,
                                    onOpenModels = {
                                        auxiliary = null
                                        updateUiState { it.copy(activeTab = SandruneMobileTab.MODELS) }
                                    },
                                    onClearChat = {
                                        updateUiState { it.copy(messages = emptyList(), statusError = null) }
                                    }
                                )
                                HorizontalDivider(color = colors.borderHairline, thickness = 1.dp)
                                Box(Modifier.weight(1f).fillMaxWidth()) {
                                    movableWorkspace(uiState, auxiliary, safeViewport)
                                }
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
private fun SilicaTopHeader(
    title: String,
    subtitle: String,
    onRefresh: () -> Unit
) {
    val colors = LocalSilicaColors.current
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .background(colors.background)
            .statusBarsPadding()
            .padding(horizontal = 18.dp, vertical = 12.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            SilicaLogoMark(color = colors.euvCyan, modifier = Modifier.size(24.dp))
            Text(
                text = title,
                style = SilicaTextStyles.screenTitle,
                color = colors.textPrimary
            )
        }

        Box(
            modifier = Modifier
                .heightIn(min = 48.dp)
                .clip(RoundedCornerShape(8.dp))
                .clickable(onClick = onRefresh)
                .semantics {
                    contentDescription = "Backend $subtitle. Tap to refresh telemetry."
                    role = Role.Button
                }
                .padding(horizontal = 8.dp),
            contentAlignment = Alignment.Center
        ) {
            Text(
                text = subtitle,
                style = SilicaTextStyles.captionMono,
                color = colors.euvCyan
            )
        }
    }
}

private val dockTabs = listOf(SandruneMobileTab.SILICON, SandruneMobileTab.CHAT, SandruneMobileTab.MODELS)
private val dockLabels = listOf("Roof", "Chat", "Models", "Code", "Evolve")
private val runePaths = listOf(
    listOf(intArrayOf(2, 19, 2, 13, 9, 6, 14, 11, 20, 5, 20, 19), intArrayOf(16, 5, 20, 5, 20, 9)),
    listOf(intArrayOf(3, 4, 21, 4, 21, 16, 12, 16, 7, 21, 7, 16, 3, 16, 3, 4), intArrayOf(7, 10, 17, 10)),
    listOf(intArrayOf(5, 5, 19, 5, 19, 19, 5, 19, 5, 5), intArrayOf(9, 2, 9, 5), intArrayOf(15, 2, 15, 5), intArrayOf(9, 19, 9, 22), intArrayOf(15, 19, 15, 22), intArrayOf(2, 9, 5, 9), intArrayOf(2, 15, 5, 15), intArrayOf(19, 9, 22, 9), intArrayOf(19, 15, 22, 15)),
    listOf(intArrayOf(8, 7, 3, 12, 8, 17), intArrayOf(16, 7, 21, 12, 16, 17), intArrayOf(12, 4, 12, 20)),
    listOf(intArrayOf(3, 18, 10, 11, 14, 15, 21, 8), intArrayOf(15, 8, 21, 8, 21, 14), intArrayOf(3, 7, 7, 7, 7, 3)),

)

@Composable
private fun WaferNavRail(
    active: Int,
    compactHeight: Boolean,
    themeMode: SilicaThemeMode,
    onSelect: (Int) -> Unit,
    onCycleTheme: () -> Unit,
    onRefresh: () -> Unit
) {
    val colors = LocalSilicaColors.current
    Column(
        modifier = Modifier
            .width(if (compactHeight) 64.dp else 80.dp)
            .fillMaxHeight()
            .background(colors.surface)
            .statusBarsPadding()
            .navigationBarsPadding()
            .verticalScroll(rememberScrollState())
            .padding(vertical = if (compactHeight) 6.dp else 10.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(if (compactHeight) 4.dp else 6.dp)
    ) {
        if (!compactHeight) {
            Box(
                modifier = Modifier
                    .size(40.dp)
                    .clip(RoundedCornerShape(8.dp))
                    .background(colors.surfaceWell)
                    .border(1.dp, colors.borderHairline, RoundedCornerShape(8.dp)),
                contentAlignment = Alignment.Center
            ) {
                SilicaLogoMark(color = colors.euvCyan, modifier = Modifier.size(24.dp))
            }
            Text("SR", style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.Bold), color = colors.euvCyan)
            HorizontalDivider(modifier = Modifier.width(36.dp), color = colors.borderHairline, thickness = 1.dp)
        }

        dockLabels.forEachIndexed { index, label ->
            val isSelected = (active == index)
            val tint = if (isSelected) colors.euvCyan else colors.textMuted
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(min = if (compactHeight) 48.dp else 54.dp)
                    .clickable(role = Role.Tab) { onSelect(index) }
                    .semantics {
                        selected = isSelected
                        contentDescription = label
                    },
                verticalAlignment = Alignment.CenterVertically
            ) {
                Box(
                    modifier = Modifier
                        .size(width = 3.dp, height = if (compactHeight) 24.dp else 32.dp)
                        .background(if (isSelected) tint else Color.Transparent)
                )
                Column(
                    modifier = Modifier
                        .weight(1f)
                        .padding(horizontal = 5.dp, vertical = 4.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .background(if (isSelected) colors.euvCyanSoft else Color.Transparent)
                        .padding(vertical = if (compactHeight) 4.dp else 6.dp),
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(if (compactHeight) 2.dp else 4.dp)
                ) {
                    Canvas(Modifier.size(if (compactHeight) 18.dp else 22.dp)) {
                        val unit = size.width / 24
                        val path = Path()
                        for (line in runePaths[index]) {
                            path.moveTo(line[0] * unit, line[1] * unit)
                            for (i in 2 until line.size step 2) path.lineTo(line[i] * unit, line[i + 1] * unit)
                        }
                        drawPath(path, tint, style = Stroke(1.6.dp.toPx()))
                    }
                    Text(label, style = SilicaTextStyles.microMono, color = tint, maxLines = 1, overflow = TextOverflow.Ellipsis)
                }
            }
        }

        Spacer(Modifier.height(if (compactHeight) 2.dp else 12.dp))
        HorizontalDivider(modifier = Modifier.width(36.dp), color = colors.borderHairline, thickness = 1.dp)

        Column(
            modifier = Modifier
                .heightIn(min = 48.dp)
                .clip(RoundedCornerShape(8.dp))
                .clickable(role = Role.Button, onClick = onCycleTheme)
                .semantics { contentDescription = "Cycle appearance: ${themeMode.displayName}" }
                .padding(horizontal = 6.dp, vertical = 6.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center
        ) {
            Text(themeMode.displayName, style = SilicaTextStyles.microMono, color = colors.textSecondary, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }

        Column(
            modifier = Modifier
                .heightIn(min = 48.dp)
                .clip(RoundedCornerShape(8.dp))
                .clickable(role = Role.Button, onClick = onRefresh)
                .semantics { contentDescription = "Refresh silicon telemetry" }
                .padding(horizontal = 6.dp, vertical = 6.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center
        ) {
            Text("Sync", style = SilicaTextStyles.microMono, color = colors.textSecondary, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
    }
}

@Composable
private fun WideCommandHeader(
    active: Int,
    compactHeight: Boolean,
    state: SandruneUiState,
    onOpenModels: () -> Unit,
    onClearChat: () -> Unit
) {
    val colors = LocalSilicaColors.current
    val metrics = state.roofMetrics
    val mem = state.memorySnapshot
    val titles = listOf("01 // SILICON ROOF", "02 // WORKBENCH CHAT", "03 // LOCAL MODELS", "04 // ROOF RECEIPTS", "05 // EVOLVE LEDGER")
    val sectionTitle = titles[active.coerceIn(0, titles.lastIndex)]
    val pillShape = RoundedCornerShape(999.dp)

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .background(colors.surface)
            .statusBarsPadding()
            .padding(horizontal = 14.dp, vertical = if (compactHeight) 5.dp else 9.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Column(modifier = Modifier.widthIn(min = 130.dp, max = 230.dp)) {
            Text(
                text = sectionTitle,
                style = SilicaTextStyles.captionMono.copy(fontWeight = FontWeight.Bold),
                color = colors.euvCyan,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            Text(
                text = "SANDRUNES by KyaniteLabs \u00B7 ${metrics.backend.label}",
                style = SilicaTextStyles.microMono,
                color = colors.textMuted,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }

        Row(
            modifier = Modifier
                .weight(1f)
                .horizontalScroll(rememberScrollState()),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Row(
                modifier = Modifier
                    .heightIn(min = 48.dp)
                    .clip(pillShape)
                    .background(colors.surfaceWell)
                    .border(1.dp, colors.borderHairline, pillShape)
                    .clickable(role = Role.Button, onClick = onOpenModels)
                    .semantics { contentDescription = "Active model status, open Models" }
                    .padding(horizontal = 10.dp, vertical = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                Box(
                    modifier = Modifier
                        .size(7.dp)
                        .clip(CircleShape)
                        .background(if (state.loadedModel != null) colors.roofVerified else colors.slcAmber)
                )
                Text(
                    text = state.loadedModel?.let { "${it.name} ${it.parameterScale}" } ?: "No model loaded",
                    style = SilicaTextStyles.microMono,
                    color = colors.textPrimary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }

            Row(
                modifier = Modifier
                    .clip(pillShape)
                    .background(colors.surfaceWell)
                    .border(1.dp, colors.borderHairline, pillShape)
                    .padding(horizontal = 10.dp, vertical = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                Text(
                    text = metrics.roofPercent?.let { String.format(Locale.US, "%.1f%%", it) } ?: "--%",
                    style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.SemiBold),
                    color = colors.euvCyan
                )
                Text(
                    text = metrics.bandwidthGBs?.let { String.format(Locale.US, "%.1f GB/s", it) } ?: "-- GB/s",
                    style = SilicaTextStyles.microMono,
                    color = colors.textSecondary
                )
                Text(
                    text = metrics.memoryPathBadge,
                    style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.SemiBold),
                    color = if (metrics.isSLCCacheAssisted) colors.slcBadgeText else colors.roofVerified
                )
            }

            state.lastTokensPerSecond?.let { tps ->
                Text(
                    text = String.format(Locale.US, "%.1f t/s", tps),
                    style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.SemiBold),
                    color = colors.roofVerified,
                    modifier = Modifier
                        .clip(pillShape)
                        .background(colors.roofVerified.copy(alpha = 0.14f))
                        .padding(horizontal = 8.dp, vertical = 6.dp)
                )
            }

            if (mem.ok && mem.memTotalMiB > 0) {
                Text(
                    text = String.format(Locale.US, "%.1f/%.1f GiB", mem.memAvailableMiB / 1024f, mem.memTotalMiB / 1024f),
                    style = SilicaTextStyles.microMono,
                    color = if (mem.lowMemory) colors.criticalRed else colors.textSecondary,
                    modifier = Modifier
                        .clip(pillShape)
                        .background(colors.surfaceWell)
                        .padding(horizontal = 8.dp, vertical = 6.dp)
                )
            }
        }

        if (active == 1 && state.messages.isNotEmpty()) {
            Text(
                text = "Clear",
                style = SilicaTextStyles.captionMono.copy(fontWeight = FontWeight.SemiBold),
                color = colors.euvCyan,
                modifier = Modifier
                    .heightIn(min = 48.dp)
                    .clickable(role = Role.Button, onClick = onClearChat)
                    .semantics { contentDescription = "Clear conversation" }
                    .padding(horizontal = 10.dp, vertical = 14.dp)
            )
        }
    }
}

@Composable
private fun WaferDock(active: Int, onSelect: (Int) -> Unit) {
    val colors = LocalSilicaColors.current
    Row(Modifier.fillMaxWidth().background(colors.surface).navigationBarsPadding()) {
        dockLabels.forEachIndexed { index, label ->
            val tint = if (active == index) colors.euvCyan else colors.textMuted
            Column(Modifier.weight(1f).clickable(role = Role.Tab) { onSelect(index) }
                .semantics { selected = active == index }.padding(top = 8.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(5.dp)) {
                Canvas(Modifier.size(24.dp)) {
                    val unit = size.width / 24
                    val path = Path()
                    for (line in runePaths[index]) {
                        path.moveTo(line[0]*unit, line[1]*unit)
                        for (i in 2 until line.size step 2) path.lineTo(line[i]*unit, line[i+1]*unit)
                    }
                    drawPath(path, tint, style = Stroke(1.6.dp.toPx()))
                }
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
    onSelectMeshPeer: (tech.kyanitelabs.sandrune.MeshPeer?) -> Unit,
    onToggleLoadModel: (ModelCatalogEntry) -> Unit,
    onClear: () -> Unit,
    onSend: () -> Unit,
    onStop: () -> Unit
) {
    val isWide = viewport.useTwoPane
    val colors = LocalSilicaColors.current
    val listState = rememberLazyListState()
    val stream = LocalSandruneStream.current
    val streamingActive = state.isGenerating && !stream?.text.isNullOrEmpty()
    val starterPrompts = remember {
        listOf(
            "Explain Vulkan memory bandwidth limits and how quantization reduces DRAM traffic.",
            "Compare KV-cache memory growth at 4k vs 32k context under mobile memory headroom.",
            "Outline a race-free coroutine pattern for streaming token generation."
        )
    }

    val context = LocalContext.current
    var draft by remember { mutableStateOf(TextFieldValue(state.promptDraft, TextRange(state.promptDraft.length))) }
    val speech = remember(context) {
        LocalSpeechDictation(context) { value ->
            draft = value
            onPromptChange(value.text)
        }
    }
    val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
        speech.permissionResult(it)
    }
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
        if (state.messages.isNotEmpty()) {
            listState.scrollToItem(state.messages.size - 1)
        }
    }

    val chatPane: @Composable (Modifier) -> Unit = { paneModifier ->
    Column(
        modifier = paneModifier
            .fillMaxHeight()
            .imePadding()
    ) {
        if (!viewport.useNavRail) {
        // Live inference status strip.
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .background(colors.surface)
                .padding(horizontal = 16.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Box(
                modifier = Modifier
                    .size(8.dp)
                    .clip(CircleShape)
                    .background(if (state.hasActiveInferenceTarget) colors.roofVerified else colors.slcAmber)
            )
            Text(
                text = state.selectedMeshPeer?.let { "Fleet: ${it.name}" }
                    ?: state.loadedModel?.let { "${it.name} ${it.parameterScale}" }
                    ?: "No model loaded",
                style = SilicaTextStyles.captionMono,
                color = colors.textPrimary,
                modifier = Modifier.weight(1f).clickable { onConnectMesh() }
            )
            state.lastTokensPerSecond?.let { tps ->
                Text(
                    text = String.format(Locale.US, "%.1f t/s", tps),
                    style = SilicaTextStyles.captionMono,
                    color = colors.accentCopper
                )
            }
            if (state.messages.isNotEmpty()) {
                Box(
                    modifier = Modifier
                        .heightIn(min = 48.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .clickable(onClick = onClear)
                        .semantics {
                            contentDescription = "Clear conversation"
                            role = Role.Button
                        }
                        .padding(horizontal = 8.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = "Clear",
                        style = SilicaTextStyles.captionMono,
                        color = colors.textMuted
                    )
                }
            }
        }

        HorizontalDivider(color = colors.borderHairline, thickness = 1.dp)
        }

        if (state.statusError != null) {
            Text(
                text = state.statusError,
                style = SilicaTextStyles.captionMono,
                color = colors.criticalRed,
                modifier = Modifier
                    .fillMaxWidth()
                    .background(colors.faultSoft)
                    .padding(horizontal = 16.dp, vertical = 8.dp)
            )
        }

        if (state.chatEligibleMeshPeers.isNotEmpty()) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState())
                    .padding(horizontal = 12.dp, vertical = 6.dp),
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                val localSel = state.selectedMeshPeer == null
                Button(
                    onClick = { onSelectMeshPeer(null) },
                    colors = ButtonDefaults.buttonColors(
                        containerColor = if (localSel) colors.euvCyan else colors.surfaceWell,
                        contentColor = if (localSel) colors.onAccent else colors.textSecondary
                    ),
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp)
                ) { Text("Local", style = SilicaTextStyles.microMono) }
                state.chatEligibleMeshPeers.forEach { peer ->
                    val sel = state.selectedMeshPeer?.id == peer.id
                    Button(
                        onClick = { onSelectMeshPeer(peer) },
                        colors = ButtonDefaults.buttonColors(
                            containerColor = if (sel) colors.euvCyan else colors.surfaceWell,
                            contentColor = if (sel) colors.onAccent else colors.textSecondary
                        ),
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp)
                    ) { Text(peer.name, style = SilicaTextStyles.microMono) }
                }
            }
        }

        LazyColumn(
            state = listState,
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth(),
            contentPadding = PaddingValues(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
            horizontalAlignment = if (isWide) Alignment.CenterHorizontally else Alignment.Start
        ) {
            if (state.messages.isEmpty()) {
                item {
                    Column(
                        modifier = Modifier
                            .then(if (isWide) Modifier.widthIn(max = 740.dp) else Modifier)
                            .fillMaxWidth()
                            .silicaAsciiFrame(
                                borderColor = colors.lineStrong.copy(alpha = 0.78f),
                                cornerColor = colors.borderHairline,
                                backgroundColor = colors.surface
                            )
                            .padding(18.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        Text(
                            text = "ON-DEVICE VULKAN INFERENCE",
                            style = SilicaTextStyles.microMono,
                            color = colors.textMuted
                        )
                        Text(
                            text = if (state.hasActiveInferenceTarget) "Ready for prompts." else "Load a local GGUF model or connect to a Fleet Mesh peer.",
                            style = SilicaTextStyles.sectionHeading,
                            color = colors.textPrimary
                        )
                        Text(
                            text = "Inference runs locally through Sandrune JNI with Vulkan 1.4 compute, or streams remotely from a LAN/Tailnet Fleet Mesh peer.",
                            style = SilicaTextStyles.body,
                            color = colors.textSecondary
                        )
                        if (!state.hasActiveInferenceTarget) {
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                Button(
                                    onClick = onOpenModels,
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = colors.euvCyan,
                                        contentColor = colors.onAccent
                                    ),
                                    shape = RoundedCornerShape(10.dp)
                                ) {
                                    Text("Open Models", style = SilicaTextStyles.captionMono)
                                }
                                Button(
                                    onClick = onConnectMesh,
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = colors.surfaceWell,
                                        contentColor = colors.euvCyan
                                    ),
                                    shape = RoundedCornerShape(10.dp)
                                ) {
                                    Text("Connect to Fleet Mesh", style = SilicaTextStyles.captionMono)
                                }
                            }
                        } else {
                            Text(
                                text = "DRAFT STARTERS (POPULATES INPUT ONLY)",
                                style = SilicaTextStyles.microMono,
                                color = colors.textMuted
                            )
                            starterPrompts.forEach { starter ->
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .heightIn(min = 48.dp)
                                        .clip(RoundedCornerShape(10.dp))
                                        .background(colors.surfaceWell)
                                        .border(1.dp, colors.borderHairline, RoundedCornerShape(10.dp))
                                        .clickable(role = Role.Button) { onPromptChange(starter) }
                                        .padding(horizontal = 12.dp, vertical = 10.dp),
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
                    val bubbleShape = RoundedCornerShape(12.dp)
                    val bubbleBg = if (isUser) colors.euvCyanSoft else colors.surface
                    val bubbleBorder = if (isUser) colors.euvCyan.copy(alpha = 0.45f) else colors.borderHairline

                    Row(
                        modifier = Modifier
                            .then(if (isWide) Modifier.widthIn(max = 740.dp) else Modifier)
                            .fillMaxWidth(),
                        horizontalArrangement = if (isUser) Arrangement.End else Arrangement.Start
                    ) {
                        Column(
                            modifier = Modifier
                                .fillMaxWidth(0.86f)
                                .clip(bubbleShape)
                                .background(bubbleBg)
                                .border(1.dp, bubbleBorder, bubbleShape)
                                .padding(12.dp),
                            verticalArrangement = Arrangement.spacedBy(4.dp)
                        ) {
                            if (msg.role == ChatRole.ASSISTANT) {
                                AgentOutput(
                                    msg.content,
                                    stream = msg.reasoningContent?.takeIf { it.isNotEmpty() }?.let {
                                        SandruneStreamSnapshot(reasoningText = it, text = msg.content)
                                    }
                                )
                            } else Text(
                                text = msg.content,
                                style = SilicaTextStyles.body,
                                color = if (msg.role == ChatRole.SYSTEM) colors.criticalRed else colors.textPrimary
                            )
                            msg.tokensPerSecond?.let { tps ->
                                Text(
                                    text = String.format(Locale.US, "%.1f t/s \u00B7 %s", tps, state.backend.label),
                                    style = SilicaTextStyles.microMono,
                                    color = colors.textMuted
                                )
                            }
                        }
                    }
                }
            }
        }

        if (state.isGenerating) {
            if (state.streamingPreview.isNotEmpty()) {
                Text(
                    text = state.streamingPreview,
                    style = SilicaTextStyles.body,
                    color = colors.textPrimary,
                    modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 6.dp)
                )
            }
            StreamingOutput()
        }
        HorizontalDivider(color = colors.borderHairline, thickness = 1.dp)

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .background(colors.surface)
                .padding(horizontal = 12.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Button(
                onClick = {
                    if (speech.active) speech.stop()
                    else speech.start(draft) { permission.launch(Manifest.permission.RECORD_AUDIO) }
                },
                colors = ButtonDefaults.buttonColors(containerColor = colors.surfaceWell, contentColor = colors.euvCyan),
                contentPadding = PaddingValues(horizontal = 8.dp)
            ) { Text(if (speech.active) "Stop" else "Mic", style = SilicaTextStyles.captionMono) }
            OutlinedTextField(
                value = draft,
                onValueChange = { value ->
                    if (value.text != draft.text) speech.interrupt()
                    draft = value
                    onPromptChange(value.text)
                },
                modifier = Modifier
                    .weight(1f)
                    .semantics { contentDescription = "Prompt input" },
                placeholder = {
                    Text("Ask local model...", style = SilicaTextStyles.body, color = colors.textMuted)
                },
                maxLines = 4,
                shape = RoundedCornerShape(12.dp),
                colors = OutlinedTextFieldDefaults.colors(
                    focusedBorderColor = colors.euvCyan,
                    unfocusedBorderColor = colors.borderHairline,
                    focusedContainerColor = colors.surfaceWell,
                    unfocusedContainerColor = colors.surfaceWell,
                    focusedTextColor = colors.textPrimary,
                    unfocusedTextColor = colors.textPrimary
                )
            )

            if (speech.active) {
                key("cancel") {
                    Button(
                        onClick = { speech.cancel() },
                        modifier = Modifier.semantics { contentDescription = "Cancel dictation" }
                    ) { Text("Cancel", style = SilicaTextStyles.captionMono) }
                }
            } else if (state.isGenerating) {
                key("stop") {
                    Button(
                        onClick = onStop,
                        shape = RoundedCornerShape(12.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = colors.criticalRed,
                            contentColor = colors.onAccent
                        ),
                        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 14.dp),
                        modifier = Modifier.semantics { contentDescription = "Stop generation" }
                    ) {
                        Text(
                            text = "Stop",
                            style = SilicaTextStyles.captionMono.copy(fontWeight = FontWeight.SemiBold)
                        )
                    }
                }
            } else {
                key("send") {
                    Button(
                        onClick = { if (!speech.active) onSend() },
                        enabled = !state.isGenerating && !state.isLoadingModel && state.promptDraft.isNotBlank(),
                        shape = RoundedCornerShape(12.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = colors.euvCyan,
                            contentColor = colors.onAccent
                        ),
                        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 14.dp),
                        modifier = Modifier.semantics { contentDescription = "Send prompt" }
                    ) {
                        Text(
                            text = if (state.isGenerating) "..." else "Send",
                            style = SilicaTextStyles.captionMono.copy(fontWeight = FontWeight.SemiBold)
                        )
                    }
                }
            }
        }
        if (speech.status.isNotEmpty()) {
            Text(speech.status, color = colors.textMuted, style = SilicaTextStyles.microMono)
        }
    }
    }

    if (isWide) {
        Row(Modifier.fillMaxSize()) {
            chatPane(Modifier.weight(0.62f))
            Box(Modifier.width(1.dp).fillMaxHeight().background(colors.borderHairline))
            Column(
                modifier = Modifier
                    .weight(0.38f)
                    .fillMaxHeight()
                    .background(colors.surfaceWell.copy(alpha = 0.65f))
                    .verticalScroll(rememberScrollState())
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp)
            ) {
                Text("LIVE SILICON TELEMETRY", style = SilicaTextStyles.microMono, color = colors.textMuted)
                SiliconRoofGauge(
                    metrics = state.roofMetrics,
                    waveMode = ChladniMode.live(
                        roofPct = state.roofMetrics.roofPercent,
                        thinkingActive = state.isGenerating && !streamingActive,
                        streamingActive = streamingActive,
                        voiceListening = LocalSandruneVoiceListening.current || speech.active
                    ),
                    stageHeight = 204.dp
                )
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .silicaAsciiFrame(
                            borderColor = colors.lineStrong.copy(alpha = 0.78f),
                            cornerColor = colors.borderHairline,
                            backgroundColor = colors.surface
                        )
                        .padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    SilicaAsciiHeaderRail(title = "Memory Rail", rightTag = "UMA")
                    MemoryRail(state)
                }
                RoofReceipt(state.roofMetrics)
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .silicaAsciiFrame(
                            borderColor = colors.lineStrong.copy(alpha = 0.78f),
                            cornerColor = colors.borderHairline,
                            backgroundColor = colors.surface
                        )
                        .padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    SilicaAsciiHeaderRail(title = "Active Model", rightTag = "GGUF")
                    Row(
                        Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text("LOCAL MODEL SWITCHER", style = SilicaTextStyles.microMono, color = colors.textMuted)
                        Box(
                            modifier = Modifier
                                .heightIn(min = 48.dp)
                                .clickable(role = Role.Button, onClick = onOpenModels)
                                .padding(horizontal = 8.dp),
                            contentAlignment = Alignment.Center
                        ) {
                            Text(
                                text = "All Models",
                                style = SilicaTextStyles.microMono,
                                color = colors.accentCopper
                            )
                        }
                    }
                    if (state.models.isEmpty()) {
                        Text(
                            text = "No local GGUF models staged yet. Open Models to import a local file.",
                            style = SilicaTextStyles.body.copy(fontSize = 12.sp),
                            color = colors.textSecondary
                        )
                    } else {
                        state.models.take(4).forEach { entry ->
                            val isLoaded = (state.loadedModelId == entry.id)
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                Column(Modifier.weight(1f)) {
                                    Text(
                                        text = "${entry.name} \u00B7 ${entry.parameterScale}",
                                        style = SilicaTextStyles.captionMono,
                                        color = if (isLoaded) colors.euvCyan else colors.textPrimary,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                    Text(
                                        text = String.format(Locale.US, "%s \u00B7 %.1f GiB", entry.quantFormat, entry.sizeGiB),
                                        style = SilicaTextStyles.microMono,
                                        color = colors.textMuted
                                    )
                                }
                                Button(
                                    onClick = { onToggleLoadModel(entry) },
                                    enabled = !state.isLoadingModel && !state.isGenerating,
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = if (isLoaded) colors.surfaceWell else colors.euvCyan,
                                        contentColor = if (isLoaded) colors.textPrimary else colors.onAccent
                                    ),
                                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                                    shape = RoundedCornerShape(7.dp),
                                    modifier = Modifier.semantics {
                                        contentDescription = "${if (isLoaded) "Unload" else "Load"} ${entry.name}"
                                    }
                                ) {
                                    Text(if (isLoaded) "Unload" else "Load", style = SilicaTextStyles.microMono)
                                }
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
    val stream = LocalSandruneStream.current
    val streamingActive = state.isGenerating && !stream?.text.isNullOrEmpty()
    val liveMode = ChladniMode.live(
        roofPct = metrics.roofPercent,
        thinkingActive = state.isGenerating && !streamingActive,
        streamingActive = streamingActive,
        voiceListening = LocalSandruneVoiceListening.current
    )

    val kernelSelector: @Composable () -> Unit = {
        if (state.kernelRecords.size > 1) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(12.dp))
                    .background(colors.surfaceWell)
                    .border(1.dp, colors.borderHairline, RoundedCornerShape(12.dp))
                    .padding(4.dp),
                horizontalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                state.kernelRecords.forEachIndexed { idx, rec ->
                    val isSelected = (idx == state.selectedKernelIndex)
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .heightIn(min = 48.dp)
                            .clip(RoundedCornerShape(9.dp))
                            .background(if (isSelected) colors.surface else Color.Transparent)
                            .clickable { onSelectKernel(idx) }
                            .semantics {
                                contentDescription = "Kernel ${rec.kernelName}"
                                selected = isSelected
                                role = Role.Tab
                            },
                        contentAlignment = Alignment.Center
                    ) {
                        Text(
                            text = rec.kernelName,
                            style = SilicaTextStyles.captionMono.copy(
                                fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Normal
                            ),
                            color = if (isSelected) colors.textPrimary else colors.textMuted
                        )
                    }
                }
            }
        }
    }

    val backendSelector: @Composable () -> Unit = {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            AndroidBackendType.entries.forEach { backend ->
                val isSelected = (backend == state.backend)
                val chipShape = RoundedCornerShape(9.dp)
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .heightIn(min = 48.dp)
                        .clip(chipShape)
                        .background(
                            if (isSelected) colors.euvCyanSoft else Color.Transparent
                        )
                        .border(
                            width = 1.dp,
                            color = if (isSelected) Color.Transparent else colors.borderHairline,
                            shape = chipShape
                        )
                        .clickable { onSelectBackend(backend) }
                        .semantics {
                            contentDescription = "Backend ${backend.label}"
                            selected = isSelected
                            role = Role.Tab
                        },
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = backend.label,
                        style = SilicaTextStyles.captionMono,
                        color = if (isSelected) colors.euvCyan else colors.textSecondary
                    )
                }
            }
        }
    }

    val floorText = metrics.marginAboveFloor?.let { String.format(Locale.US, "%+.1f pt", it) } ?: "--"
    val goalText = metrics.marginToGoal?.let { String.format(Locale.US, "%.1f pt", max(0f, it)) } ?: "--"
    val availText = if (state.memorySnapshot.ok) "${state.memorySnapshot.memAvailableMiB} MiB" else "Pending"
    val headroomText = "${state.memorySnapshot.minHeadroomMiB} MiB"

    val marginsBlock: @Composable () -> Unit = {
        Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                MetricTile(
                    label = "Above 99.0% floor",
                    value = floorText,
                    valueColor = if ((metrics.marginAboveFloor ?: -1f) >= 0f) colors.roofVerified else colors.accentCopper,
                    modifier = Modifier.weight(1f)
                )
                MetricTile(
                    label = "To 99.9% goal",
                    value = goalText,
                    valueColor = colors.textPrimary,
                    modifier = Modifier.weight(1f)
                )
            }
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                MetricTile(
                    label = "MemAvailable",
                    value = availText,
                    valueColor = if (state.memorySnapshot.lowMemory) colors.criticalRed else colors.textPrimary,
                    modifier = Modifier.weight(1f)
                )
                MetricTile(
                    label = "Headroom floor",
                    value = headroomText,
                    valueColor = colors.textPrimary,
                    modifier = Modifier.weight(1f)
                )
            }
        }
    }

    val analysisBlock: @Composable () -> Unit = {
        val cardShape = RoundedCornerShape(14.dp)
        if (viewport.isLandscapeTablet) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(cardShape)
                    .background(colors.surface)
                    .border(1.dp, colors.borderHairline, cardShape)
                    .padding(18.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(16.dp)
            ) {
                Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(text = "KERNEL ANALYSIS", style = SilicaTextStyles.microMono, color = colors.textMuted)
                    Text(text = buildAnalysisTitle(metrics), style = SilicaTextStyles.sectionHeading, color = colors.textPrimary)
                    Text(text = buildAnalysisBody(metrics), style = SilicaTextStyles.body, color = colors.textSecondary)
                }
                Box(Modifier.width(1.dp).height(84.dp).background(colors.borderHairline))
                Column(modifier = Modifier.widthIn(min = 112.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Column {
                        Text("Above floor", style = SilicaTextStyles.microMono, color = colors.textMuted)
                        Text(
                            floorText,
                            style = SilicaTextStyles.telemetryValue,
                            color = if ((metrics.marginAboveFloor ?: -1f) >= 0f) colors.roofVerified else colors.accentCopper
                        )
                    }
                    Column {
                        Text("To 99.9% goal", style = SilicaTextStyles.microMono, color = colors.textMuted)
                        Text(goalText, style = SilicaTextStyles.telemetryValue, color = colors.accentCopper)
                    }
                }
            }
        } else {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(cardShape)
                    .background(colors.surface)
                    .border(1.dp, colors.borderHairline, cardShape)
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text(text = "KERNEL ANALYSIS", style = SilicaTextStyles.microMono, color = colors.textMuted)
                Text(text = buildAnalysisTitle(metrics), style = SilicaTextStyles.sectionHeading, color = colors.textPrimary)
                Text(text = buildAnalysisBody(metrics), style = SilicaTextStyles.body, color = colors.textSecondary)
            }
        }
    }

    // Single structural hero slot preserves Chladni pause state and grain positions across rotation/resize.
    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = if (useTwoPane) 16.dp else 10.dp, vertical = if (useTwoPane) 16.dp else 12.dp),
        verticalArrangement = Arrangement.spacedBy(if (useTwoPane) 16.dp else 14.dp)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .silicaAsciiFrame(
                    borderColor = colors.lineStrong.copy(alpha = 0.78f),
                    cornerColor = colors.euvCyan,
                    backgroundColor = colors.dieBackground
                )
        ) {
            SilicaAsciiHeaderRail(
                title = "Chladni // ${liveMode.label}",
                rightTag = "SILICON ROOF",
                modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
            )
            SiliconRoofGauge(
                metrics = metrics,
                waveMode = liveMode,
                stageHeight = viewport.heroStageHeight
            )
            HardwareTelemetryStrip(metrics = metrics, fourColumn = useTwoPane)
        }

        if (useTwoPane) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(16.dp),
                verticalAlignment = Alignment.Top
            ) {
                Column(
                    modifier = Modifier.weight(0.58f),
                    verticalArrangement = Arrangement.spacedBy(14.dp)
                ) {
                    kernelSelector()
                    backendSelector()
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .silicaAsciiFrame(
                                borderColor = colors.lineStrong.copy(alpha = 0.78f),
                                cornerColor = colors.borderHairline,
                                backgroundColor = colors.surface
                            )
                            .padding(16.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        SilicaAsciiHeaderRail(title = "Roof Receipts", rightTag = "DRAM")
                        Text("LOCAL ROOF RECEIPTS", style = SilicaTextStyles.microMono, color = colors.textMuted)
                        if (state.kernelRecords.isEmpty()) {
                            Text(
                                text = "No kernel telemetry records collected yet. Tap Sync to refresh.",
                                style = SilicaTextStyles.body.copy(fontSize = 13.sp),
                                color = colors.textSecondary
                            )
                        } else {
                            state.kernelRecords.forEachIndexed { idx, rec ->
                                val isSel = (idx == state.selectedKernelIndex)
                                val rowMetrics = state.copy(selectedKernelIndex = idx).roofMetrics
                                val bwSpoken = rec.bandwidthGBs?.let { String.format(Locale.US, "%.1f GB/s", it) } ?: "bandwidth pending"
                                val pctSpoken = if (rec.isSLCCacheAssisted) "SLC cache assisted" else rec.roofPercent?.let { String.format(Locale.US, "%.1f percent", it) } ?: "unavailable"
                                Box(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .heightIn(min = 48.dp)
                                        .clip(RoundedCornerShape(8.dp))
                                        .border(
                                            1.dp,
                                            if (isSel) colors.euvCyan else colors.borderHairline,
                                            RoundedCornerShape(8.dp)
                                        )
                                        .clickable(role = Role.Button) { onSelectKernel(idx) }
                                        .semantics(mergeDescendants = true) {
                                            selected = isSel
                                            contentDescription = "Kernel ${rec.kernelName}, $bwSpoken, $pctSpoken"
                                        }
                                ) {
                                    RoofReceipt(rowMetrics)
                                }
                            }
                        }
                    }
                    analysisBlock()
                    SilicaMonolithStrip(waveMode = liveMode)
                    Text(
                        text = "*SLC marks effective rates assisted by the system-level cache. Tap the plate to pause or resume motion. Harmonics follow activity and memory roof utilization.",
                        style = SilicaTextStyles.body.copy(fontSize = 12.sp, lineHeight = 18.sp),
                        color = colors.textMuted,
                        modifier = Modifier.padding(horizontal = 4.dp)
                    )
                }

                Column(
                    modifier = Modifier.weight(0.42f),
                    verticalArrangement = Arrangement.spacedBy(14.dp)
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .silicaAsciiFrame(
                                borderColor = colors.lineStrong.copy(alpha = 0.78f),
                                cornerColor = colors.borderHairline,
                                backgroundColor = colors.surface
                            )
                            .padding(16.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        SilicaAsciiHeaderRail(title = "Memory Rail", rightTag = "UMA")
                        Text("MEMORY & THROUGHPUT RAIL", style = SilicaTextStyles.microMono, color = colors.textMuted)
                        MemoryRail(state)
                    }
                    marginsBlock()
                    FleetPlannerCard(
                        plan = state.fleetPlan,
                        drill = state.failoverDrill,
                        onPlanFleet = onPlanFleet,
                        onFailoverDrill = onFailoverDrill
                    )
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .silicaAsciiFrame(
                                borderColor = colors.lineStrong.copy(alpha = 0.78f),
                                cornerColor = colors.borderHairline,
                                backgroundColor = colors.surface
                            )
                            .padding(16.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        SilicaAsciiHeaderRail(title = "Live Stream", rightTag = "SSE")
                        Row(
                            Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text("LIVE STREAM & TRACE MONITOR", style = SilicaTextStyles.microMono, color = colors.textMuted)
                            Box(
                                modifier = Modifier
                                    .heightIn(min = 48.dp)
                                    .clickable(role = Role.Button, onClick = onOpenChat)
                                    .padding(horizontal = 8.dp),
                                contentAlignment = Alignment.Center
                            ) {
                                Text("Open Chat", style = SilicaTextStyles.microMono, color = colors.euvCyan)
                            }
                        }
                        if (state.isGenerating) {
                            StreamingOutput()
                        } else {
                            val lastAssistant = state.messages.lastOrNull { it.role == ChatRole.ASSISTANT }
                            if (lastAssistant != null) {
                                key(lastAssistant.id) { AgentOutput(lastAssistant.content) }
                            } else {
                                Text(
                                    text = "No local turns recorded yet. Open Chat to stream tokens alongside live roof telemetry.",
                                    style = SilicaTextStyles.body.copy(fontSize = 13.sp),
                                    color = colors.textSecondary
                                )
                            }
                        }
                    }
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .silicaAsciiFrame(
                                borderColor = colors.lineStrong.copy(alpha = 0.78f),
                                cornerColor = colors.borderHairline,
                                backgroundColor = colors.surface
                            )
                            .padding(16.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        SilicaAsciiHeaderRail(title = "Active Model", rightTag = "GGUF")
                        Row(
                            Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text("LOADED MODEL", style = SilicaTextStyles.microMono, color = colors.textMuted)
                            Box(
                                modifier = Modifier
                                    .heightIn(min = 48.dp)
                                    .clickable(role = Role.Button, onClick = onOpenModels)
                                    .padding(horizontal = 8.dp),
                                contentAlignment = Alignment.Center
                            ) {
                                Text("Manage Models", style = SilicaTextStyles.microMono, color = colors.euvCyan)
                            }
                        }
                        val loaded = state.loadedModel
                        if (loaded != null) {
                            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                                Column(Modifier.weight(1f)) {
                                    Text("${loaded.name} \u00B7 ${loaded.parameterScale}", style = SilicaTextStyles.sectionHeading.copy(fontSize = 15.sp), color = colors.textPrimary)
                                    Text(String.format(Locale.US, "%s \u00B7 %.1f GiB", loaded.quantFormat, loaded.sizeGiB), style = SilicaTextStyles.captionMono, color = colors.textMuted)
                                }
                                Button(
                                    onClick = { onToggleLoadModel(loaded) },
                                    enabled = !state.isLoadingModel && !state.isGenerating,
                                    colors = ButtonDefaults.buttonColors(containerColor = colors.surfaceWell, contentColor = colors.textPrimary),
                                    modifier = Modifier.semantics { contentDescription = "Unload ${loaded.name}" }
                                ) { Text("Unload", style = SilicaTextStyles.captionMono) }
                            }
                        } else {
                            Text(
                                text = "No local GGUF loaded. Select or import a model to start local inference.",
                                style = SilicaTextStyles.body.copy(fontSize = 13.sp),
                                color = colors.textSecondary
                            )
                        }
                    }
                }
            }
        } else {
            MemoryRail(state)
            if (state.isGenerating) {
            if (state.streamingPreview.isNotEmpty()) {
                Text(
                    text = state.streamingPreview,
                    style = SilicaTextStyles.body,
                    color = colors.textPrimary,
                    modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 6.dp)
                )
            }
            StreamingOutput()
        }
            state.messages.lastOrNull()?.takeIf { it.role == ChatRole.ASSISTANT }?.let {
                key(it.id) { AgentOutput(it.content) }
            }
            RoofReceipt(metrics)
            kernelSelector()
            backendSelector()
            marginsBlock()
            FleetPlannerCard(
                plan = state.fleetPlan,
                drill = state.failoverDrill,
                onPlanFleet = onPlanFleet,
                onFailoverDrill = onFailoverDrill
            )
            analysisBlock()
            SilicaMonolithStrip(waveMode = liveMode)
            Text(
                text = "*SLC marks effective rates assisted by the system-level cache. Tap the plate to pause or resume motion. Harmonics follow activity and memory roof utilization.",
                style = SilicaTextStyles.body.copy(fontSize = 12.sp, lineHeight = 18.sp),
                color = colors.textMuted,
                modifier = Modifier.padding(horizontal = 4.dp)
            )
        }
    }
}

@Composable
private fun FleetPlannerCard(
    plan: FleetPlanSummary?,
    drill: FailoverDrillSummary?,
    onPlanFleet: () -> Unit,
    onFailoverDrill: () -> Unit
) {
    val colors = LocalSilicaColors.current
    val shape = RoundedCornerShape(10.dp)
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(shape)
            .background(colors.surface)
            .border(1.dp, colors.borderHairline, shape)
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Text(
            text = "03B // FLEET PLANNER & FAILOVER DRILL",
            style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.Bold),
            color = colors.euvCyan
        )
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(
                onClick = onPlanFleet,
                shape = RoundedCornerShape(6.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = colors.euvCyan,
                    contentColor = colors.onAccent
                )
            ) {
                Text("Plan Fleet", style = SilicaTextStyles.captionMono)
            }
            Button(
                onClick = onFailoverDrill,
                shape = RoundedCornerShape(6.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = colors.surfaceWell,
                    contentColor = colors.textPrimary
                )
            ) {
                Text("Unplug Drill", style = SilicaTextStyles.captionMono)
            }
        }
        if (plan != null) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                Text(
                    text = plan.executionMode.uppercase(Locale.US),
                    style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.SemiBold),
                    color = colors.euvCyan,
                    modifier = Modifier
                        .clip(RoundedCornerShape(5.dp))
                        .background(colors.euvCyanSoft)
                        .padding(horizontal = 7.dp, vertical = 3.dp)
                )
                Text(
                    text = if (plan.tensorParallelAllowed) "TP >=40G: OK" else "TP >=40G: BLOCKED",
                    style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.SemiBold),
                    color = if (plan.tensorParallelAllowed) colors.roofVerified else colors.slcAmber,
                    modifier = Modifier
                        .clip(RoundedCornerShape(5.dp))
                        .background(colors.surfaceWell)
                        .padding(horizontal = 7.dp, vertical = 3.dp)
                )
                if (plan.isDemoCluster) {
                    Text("DEMO", style = SilicaTextStyles.microMono, color = colors.textMuted)
                }
            }
            Text(
                text = String.format(Locale.US, "%.1f GiB \u00B7 %d peer(s) \u00B7 %s", plan.weightsGiB, plan.peerCount, plan.placementSummary),
                style = SilicaTextStyles.captionMono,
                color = colors.textSecondary
            )
        } else {
            Text(
                text = "Plan route/split/TP across LAN & Tailnet peers (TP strictly gated at >=40 Gbps) and verify deterministic unplug recovery.",
                style = SilicaTextStyles.body.copy(fontSize = 13.sp),
                color = colors.textSecondary
            )
        }
        if (drill != null) {
            val ok = drill.outcome == "RECOVERED"
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(8.dp))
                    .background(colors.surfaceWell)
                    .border(1.dp, colors.borderHairline, RoundedCornerShape(8.dp))
                    .padding(10.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                    Text(
                        text = drill.outcome,
                        style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.Bold),
                        color = if (ok) colors.roofVerified else colors.criticalRed
                    )
                    Text(
                        text = "${drill.modeBefore} -> ${drill.modeAfter} \u00B7 dup ${drill.duplicateReplies}",
                        style = SilicaTextStyles.microMono,
                        color = colors.textMuted
                    )
                }
                Text(
                    text = "Dropped: ${drill.droppedPeerName} \u00B7 ${drill.fsmTrail}",
                    style = SilicaTextStyles.microMono,
                    color = colors.textSecondary
                )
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
    val shape = RoundedCornerShape(10.dp)
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(shape)
            .background(colors.surface)
            .border(1.dp, colors.borderHairline, shape)
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = "02C // ZERO-SWAP ENVELOPE",
                style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.Bold),
                color = colors.euvCyan
            )
            Text(
                text = envelope.verdict.shortLabel,
                style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.SemiBold),
                color = badgeColor,
                modifier = Modifier
                    .clip(RoundedCornerShape(5.dp))
                    .background(badgeColor.copy(alpha = 0.14f))
                    .padding(horizontal = 7.dp, vertical = 3.dp)
            )
        }
        Text(
            text = String.format(Locale.US, "%s (%s) \u00B7 %.2f GiB total vs %.2f GiB safe budget", envelope.modelName, envelope.quantFormat, envelope.totalGiB, envelope.safeBudgetGiB),
            style = SilicaTextStyles.captionMono,
            color = colors.textPrimary
        )
        Text(
            text = String.format(Locale.US, "Weights %.2fG + KV %.2fG + Scratch %.2fG \u00B7 Zero-swap gate", envelope.weightsGiB, envelope.kvGiB, envelope.scratchGiB),
            style = SilicaTextStyles.microMono,
            color = colors.textMuted
        )
    }
}

@Composable
private fun HardwareTelemetryStrip(metrics: SiliconRoofMetrics, fourColumn: Boolean) {
    val colors = LocalSilicaColors.current
    val bwText = metrics.bandwidthGBs?.let { String.format(Locale.US, "%.1f GB/s", it) } ?: "Pending"
    val rateText = metrics.tokensPerSecond?.let { String.format(Locale.US, "%.1f t/s", it) } ?: metrics.verdict.label

    @Composable
    fun Cell(kicker: String, value: String, tint: Color, modifier: Modifier) {
        Column(
            modifier = modifier
                .background(colors.surfaceHi)
                .padding(horizontal = 12.dp, vertical = 9.dp)
                .semantics(mergeDescendants = true) { contentDescription = "$kicker: $value" },
            verticalArrangement = Arrangement.spacedBy(2.dp)
        ) {
            Text(kicker, style = SilicaTextStyles.microMono, color = colors.textMuted, maxLines = 1)
            Text(value, style = SilicaTextStyles.captionMono.copy(fontWeight = FontWeight.SemiBold), color = tint, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
    }

    HorizontalDivider(color = colors.borderHairline, thickness = 1.dp)
    if (fourColumn) {
        Row(
            modifier = Modifier.fillMaxWidth().background(colors.borderHairline),
            horizontalArrangement = Arrangement.spacedBy(1.dp)
        ) {
            Cell("DEVICE", metrics.deviceName, colors.sandGold, Modifier.weight(1f))
            Cell("KERNEL", "${metrics.kernelName} \u00B7 ${metrics.backend.label}", colors.accentCopper, Modifier.weight(1f))
            Cell("BANDWIDTH", bwText, colors.roofVerified, Modifier.weight(1f))
            Cell("STATUS", "${metrics.memoryPathBadge} \u00B7 $rateText", colors.euvCyan, Modifier.weight(1f))
        }
    } else {
        Column(
            modifier = Modifier.fillMaxWidth().background(colors.borderHairline),
            verticalArrangement = Arrangement.spacedBy(1.dp)
        ) {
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
    val shape = RoundedCornerShape(12.dp)
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(shape)
            .background(colors.surface)
            .border(1.dp, colors.borderHairline, shape)
            .padding(14.dp)
            .clearAndSetSemantics {
                contentDescription = "SandRunes lithography monolith illustration, mode ${waveMode.label}"
            },
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text("LITHOGRAPHY SILICON MONOLITH", style = SilicaTextStyles.microMono, color = colors.textMuted)
            Text("MODE ${waveMode.label}", style = SilicaTextStyles.microMono, color = colors.sandGold)
        }
        Canvas(
            modifier = Modifier
                .fillMaxWidth()
                .height(82.dp)
                .clip(RoundedCornerShape(8.dp))
                .border(1.dp, colors.borderHairline, RoundedCornerShape(8.dp))
        ) {
            val w = max(1f, size.width)
            val h = max(1f, size.height)
            drawRect(colors.dieBackground)
            val d1 = Path().apply {
                moveTo(0f, h)
                var x = 0f
                while (x <= w) {
                    val y = h * 0.62f - abs(sin(x * 0.025 + 0.4).toFloat()) * h * 0.16f
                    lineTo(x, y)
                    x += 4f
                }
                lineTo(w, h)
                close()
            }
            drawPath(d1, colors.duneOchre.copy(alpha = if (colors.isDark) 0.55f else 0.28f))
            drawRect(colors.surfaceWell, topLeft = Offset(0f, h * 0.78f), size = Size(w, h * 0.22f))
            val traceY = h * 0.84f
            drawLine(colors.euvCyan.copy(alpha = 0.45f), Offset(10f, traceY), Offset(w - 10f, traceY), 1.5.dp.toPx())
            val span = max(24, (w - 24f).toInt())
            val pulseX = 12f + ((activeFrame * 6) % span).toFloat()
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
private fun MetricTile(
    label: String,
    value: String,
    valueColor: Color,
    modifier: Modifier = Modifier
) {
    val colors = LocalSilicaColors.current
    val shape = RoundedCornerShape(12.dp)
    Column(
        modifier = modifier
            .clip(shape)
            .background(colors.surface)
            .border(1.dp, colors.borderHairline, shape)
            .padding(14.dp)
            .semantics(mergeDescendants = true) {
                contentDescription = "$label: $value"
            },
        verticalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        Text(text = label, style = SilicaTextStyles.microMono, color = colors.textMuted)
        Text(text = value, style = SilicaTextStyles.telemetryValue, color = valueColor)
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
    onUpdateSettings: (Int, Int, Float) -> Unit,
    onSelectModel: (String) -> Unit,
    onToggleLoadModel: (ModelCatalogEntry) -> Unit,
    onSelectThemeMode: (SilicaThemeMode) -> Unit
) {
    val isWide = viewport.useTwoPane
    val colors = LocalSilicaColors.current
    val mem = state.memorySnapshot

    val memoryCard: @Composable () -> Unit = {
        val wellShape = RoundedCornerShape(14.dp)
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(wellShape)
                .background(colors.surfaceWell)
                .border(1.dp, colors.borderHairline, wellShape)
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text("MEMORY HEADROOM", style = SilicaTextStyles.microMono, color = colors.textMuted)
                Text(
                    text = if (mem.lowMemory) "LOW MEMORY" else "HEADROOM OK",
                    style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.SemiBold),
                    color = if (mem.lowMemory) colors.criticalRed else colors.roofVerified
                )
            }
            Text(
                text = if (mem.ok) {
                    "${mem.memAvailableMiB} MiB free of ${mem.memTotalMiB} MiB (floor ${mem.minHeadroomMiB} MiB)"
                } else {
                    "Memory telemetry reads /proc/meminfo via Sandrune JNI"
                },
                style = SilicaTextStyles.telemetryMono,
                color = colors.textPrimary
            )
            Canvas(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(8.dp)
            ) {
                val r = CornerRadius(4.dp.toPx(), 4.dp.toPx())
                drawRoundRect(color = colors.borderHairline, cornerRadius = r)
                    drawRoundRect(
                        color = if (mem.lowMemory) colors.criticalRed else colors.euvCyan,
                        size = Size(size.width * mem.usedFraction, size.height),
                        cornerRadius = r
                    )
            }
        }
    }

    val errorBanner: @Composable () -> Unit = {
        state.statusError?.let { err ->
            Text(
                text = err,
                style = SilicaTextStyles.captionMono,
                color = colors.criticalRed,
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(10.dp))
                    .background(colors.surface)
                    .border(1.dp, colors.criticalRed.copy(alpha = 0.4f), RoundedCornerShape(10.dp))
                    .padding(12.dp)
            )
        }
    }

    val libraryCard: @Composable () -> Unit = {
        val cardShape = RoundedCornerShape(14.dp)
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(cardShape)
                .background(colors.surface)
                .border(1.dp, colors.borderHairline, cardShape)
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text("03 // LOCAL GGUF LIBRARY", style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.Bold), color = colors.euvCyan)
                Button(
                    onClick = onImportModel,
                    enabled = !state.isLoadingModel && !state.isGenerating,
                    shape = RoundedCornerShape(6.dp),
                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = colors.surfaceWell,
                        contentColor = colors.euvCyan
                    ),
                    modifier = Modifier.semantics {
                        contentDescription = "Import local GGUF model"
                    }
                ) {
                    Text(
                        text = "Import GGUF",
                        style = SilicaTextStyles.captionMono
                    )
                }
                TextButton(onClick = onImportEngram) {
                    Text(".keng", style = SilicaTextStyles.microMono, color = colors.textSecondary)
                }
            }

            if (state.models.none { it.filePath != null }) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(8.dp))
                        .background(colors.surfaceWell)
                        .padding(12.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Text(
                        text = "No imported local GGUF yet. Use Import GGUF (Android Scoped Storage picker) or connect directly to a remote Fleet Mesh host.",
                        style = SilicaTextStyles.captionMono,
                        color = colors.textSecondary
                    )
                    Button(
                        onClick = onConnectMesh,
                        colors = ButtonDefaults.buttonColors(
                            containerColor = colors.surface,
                            contentColor = colors.euvCyan
                        ),
                        shape = RoundedCornerShape(6.dp)
                    ) {
                        Text("Connect to Fleet Mesh", style = SilicaTextStyles.microMono)
                    }
                }
            }

            if (state.models.isEmpty()) {
                Text(
                    text = "No models in library. Tap Import GGUF or Connect to Fleet Mesh.",
                    style = SilicaTextStyles.body.copy(fontSize = 13.sp),
                    color = colors.textSecondary
                )
            } else {
                state.models.forEachIndexed { idx, entry ->
                val isSelected = (entry.id == state.selectedModelId)
                val isLoaded = (entry.id == state.loadedModelId)
                val hasFile = entry.filePath != null
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable { onSelectModel(entry.id) }
                        .padding(vertical = 8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "${entry.name} \u00B7 ${entry.parameterScale}",
                            style = SilicaTextStyles.sectionHeading.copy(fontSize = 15.sp),
                            color = if (isSelected) colors.euvCyan else colors.textPrimary
                        )
                        Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
                            Text(
                                text = entry.quantFormat,
                                style = SilicaTextStyles.captionMono,
                                color = colors.textMuted
                            )
                            if (!hasFile) {
                                Text(
                                    text = "REFERENCE SPEC",
                                    style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.SemiBold),
                                    color = colors.slcBadgeText
                                )
                            }
                            if (entry.engramPath != null) {
                                Text(
                                    text = "ENGRAM .keng",
                                    style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.SemiBold),
                                    color = colors.roofVerified
                                )
                            }
                        }
                    }
                    Text(
                        text = String.format(Locale.US, "%.1f GiB", entry.sizeGiB),
                        style = SilicaTextStyles.telemetryMono,
                        color = colors.textSecondary
                    )
                    if (hasFile && !isLoaded) {
                        TextButton(onClick = { onDeleteModel(entry) }) {
                            Text("Del", style = SilicaTextStyles.microMono, color = colors.criticalRed)
                        }
                    }
                    Button(
                        onClick = { if (hasFile) onToggleLoadModel(entry) else onImportModel() },
                        enabled = !state.isLoadingModel && !state.isGenerating,
                        shape = RoundedCornerShape(6.dp),
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = if (isLoaded) colors.surfaceWell else colors.euvCyan,
                            contentColor = if (isLoaded) colors.textPrimary else colors.onAccent
                        ),
                        modifier = Modifier.semantics {
                            contentDescription = "${if (!hasFile) "Import GGUF for" else if (isLoaded) "Unload" else "Load"} ${entry.name} ${entry.parameterScale}"
                        }
                    ) {
                        Text(
                            text = if (!hasFile) "Import GGUF" else if (isLoaded) "Unload" else "Load",
                            style = SilicaTextStyles.captionMono
                        )
                    }
                }
                if (idx < state.models.lastIndex) {
                    HorizontalDivider(color = colors.borderHairline, thickness = 1.dp)
                }
            }
            }
        }
    }

    val settingsCard: @Composable () -> Unit = {
        val cardShape = RoundedCornerShape(10.dp)
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(cardShape)
                .background(colors.surface)
                .border(1.dp, colors.borderHairline, cardShape)
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Text("04 // APPEARANCE & RUNTIME", style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.Bold), color = colors.euvCyan)

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(8.dp))
                    .background(colors.surfaceWell)
                    .padding(4.dp),
                horizontalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                SilicaThemeMode.entries.forEach { mode ->
                    val isSelected = (mode == state.themeMode)
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .heightIn(min = 48.dp)
                            .clip(RoundedCornerShape(6.dp))
                            .background(if (isSelected) colors.euvCyanSoft else Color.Transparent)
                            .clickable { onSelectThemeMode(mode) }
                            .semantics {
                                contentDescription = "Appearance ${mode.displayName}"
                                selected = isSelected
                                role = Role.Tab
                            },
                        contentAlignment = Alignment.Center
                    ) {
                        Text(
                            text = mode.displayName,
                            style = SilicaTextStyles.captionMono,
                            color = if (isSelected) colors.euvCyan else colors.textMuted
                        )
                    }
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text("Context window", style = SilicaTextStyles.body, color = colors.textSecondary)
                Text("${state.contextSize} tokens", style = SilicaTextStyles.telemetryMono, color = colors.textPrimary)
            }
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                listOf(2048, 4096, 8192, 16384).forEach { ctx ->
                    val sel = state.contextSize == ctx
                    Button(
                        onClick = { onUpdateSettings(ctx, state.maxTokens, state.temperature) },
                        modifier = Modifier.weight(1f),
                        shape = RoundedCornerShape(6.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = if (sel) colors.euvCyan else colors.surfaceWell,
                            contentColor = if (sel) colors.onAccent else colors.textSecondary
                        ),
                        contentPadding = PaddingValues(horizontal = 4.dp, vertical = 6.dp)
                    ) { Text("${ctx / 1024}k", style = SilicaTextStyles.microMono) }
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text("Max tokens", style = SilicaTextStyles.body, color = colors.textSecondary)
                Text("${state.maxTokens}", style = SilicaTextStyles.telemetryMono, color = colors.textPrimary)
            }
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                listOf(512, 1024, 2048, 4096).forEach { tok ->
                    val sel = state.maxTokens == tok
                    Button(
                        onClick = { onUpdateSettings(state.contextSize, tok, state.temperature) },
                        modifier = Modifier.weight(1f),
                        shape = RoundedCornerShape(6.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = if (sel) colors.euvCyan else colors.surfaceWell,
                            contentColor = if (sel) colors.onAccent else colors.textSecondary
                        ),
                        contentPadding = PaddingValues(horizontal = 4.dp, vertical = 6.dp)
                    ) { Text("$tok", style = SilicaTextStyles.microMono) }
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text("Temperature", style = SilicaTextStyles.body, color = colors.textSecondary)
                Text(String.format(Locale.US, "%.2f", state.temperature), style = SilicaTextStyles.telemetryMono, color = colors.textPrimary)
            }
            Slider(
                value = state.temperature,
                onValueChange = { onUpdateSettings(state.contextSize, state.maxTokens, it) },
                valueRange = 0f..1.5f
            )

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text("Vulkan GPU layers", style = SilicaTextStyles.body, color = colors.textSecondary)
                Text("${state.gpuLayers}", style = SilicaTextStyles.telemetryMono, color = colors.textPrimary)
            }
        }
    }

    if (isWide) {
        Row(
            modifier = Modifier.fillMaxSize().padding(horizontal = 16.dp),
            horizontalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            Column(
                modifier = Modifier
                    .weight(0.58f)
                    .fillMaxHeight()
                    .verticalScroll(rememberScrollState())
                    .padding(vertical = 16.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp)
            ) {
                errorBanner()
                libraryCard()
            }
            Column(
                modifier = Modifier
                    .weight(0.42f)
                    .fillMaxHeight()
                    .verticalScroll(rememberScrollState())
                    .padding(vertical = 16.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp)
            ) {
                memoryCard()
                ZeroSwapEnvelopeCard(state.zeroSwapEnvelope)
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(14.dp))
                        .background(colors.surface)
                        .border(1.dp, colors.borderHairline, RoundedCornerShape(14.dp))
                        .padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Text("SEGMENTED MEMORY RAIL", style = SilicaTextStyles.microMono, color = colors.textMuted)
                    MemoryRail(state)
                }
                settingsCard()
            }
        }
    } else {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            memoryCard()
            ZeroSwapEnvelopeCard(state.zeroSwapEnvelope)
            errorBanner()
            libraryCard()
            settingsCard()
        }
    }
}

@Composable
private fun CodeReceiptsScreen(
    state: SandruneUiState,
    viewport: SilicaViewport,
    onSelectKernel: (Int) -> Unit,
    onSelectMeshPeer: (tech.kyanitelabs.sandrune.MeshPeer?) -> Unit,
    onAddMeshPeer: () -> Unit,
    onRemoveMeshPeer: (String) -> Unit
) {
    val isWide = viewport.useTwoPane
    val colors = LocalSilicaColors.current
    val stream = LocalSandruneStream.current
    val streamingActive = state.isGenerating && !stream?.text.isNullOrEmpty()
    val liveMode = ChladniMode.live(
        roofPct = state.roofMetrics.roofPercent,
        thinkingActive = state.isGenerating && !streamingActive,
        streamingActive = streamingActive,
        voiceListening = LocalSandruneVoiceListening.current
    )

    val meshCard: @Composable () -> Unit = {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(14.dp))
                .background(colors.surface)
                .border(1.dp, colors.borderHairline, RoundedCornerShape(14.dp))
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                Text("03A // LIVE FLEET MESH & PAIRING", style = SilicaTextStyles.microMono, color = colors.euvCyan)
                TextButton(onClick = onAddMeshPeer) {
                    Text("+ Pair / Host", style = SilicaTextStyles.microMono, color = colors.euvCyan)
                }
            }
            if (state.chatEligibleMeshPeers.isEmpty()) {
                Text(
                    text = "No fleet peers discovered. Tap + Pair / Host to add a Tailnet host or paste a sandrunes://pair URI.",
                    style = SilicaTextStyles.body.copy(fontSize = 13.sp),
                    color = colors.textSecondary
                )
            } else {
                state.chatEligibleMeshPeers.forEach { peer ->
                    val isSel = state.selectedMeshPeer?.id == peer.id
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(peer.name, style = SilicaTextStyles.captionMono, color = if (isSel) colors.euvCyan else colors.textPrimary)
                            Text("${peer.host}:${peer.port}", style = SilicaTextStyles.microMono, color = colors.textMuted)
                        }
                        TextButton(onClick = { onRemoveMeshPeer(peer.id) }) {
                            Text("Del", style = SilicaTextStyles.microMono, color = colors.criticalRed)
                        }
                        Button(
                            onClick = { onSelectMeshPeer(if (isSel) null else peer) },
                            colors = ButtonDefaults.buttonColors(
                                containerColor = if (isSel) colors.surfaceWell else colors.euvCyan,
                                contentColor = if (isSel) colors.textPrimary else colors.onAccent
                            ),
                            shape = RoundedCornerShape(6.dp)
                        ) { Text(if (isSel) "Active" else "Connect", style = SilicaTextStyles.microMono) }
                    }
                }
            }
        }
    }

    val receiptsCard: @Composable () -> Unit = {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(14.dp))
                .background(colors.surface)
                .border(1.dp, colors.borderHairline, RoundedCornerShape(14.dp))
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text("CODE MODE / LOCAL ROOF RECEIPTS", style = SilicaTextStyles.microMono, color = colors.textMuted)
                Text("${state.kernelRecords.size} verified", style = SilicaTextStyles.microMono, color = colors.roofVerified)
            }
            if (state.kernelRecords.isEmpty()) {
                Text(
                    text = "No local roof receipts recorded yet. Tap Sync to collect device kernel telemetry.",
                    style = SilicaTextStyles.body.copy(fontSize = 13.sp),
                    color = colors.textSecondary
                )
            } else {
                state.kernelRecords.forEachIndexed { idx, rec ->
                    val isSel = (idx == state.selectedKernelIndex)
                    val rowMetrics = state.copy(selectedKernelIndex = idx).roofMetrics
                    val bwSpoken = rec.bandwidthGBs?.let { String.format(Locale.US, "%.1f gigabytes per second", it) } ?: "bandwidth pending"
                    val pctSpoken = if (rec.isSLCCacheAssisted) "SLC cache assisted" else rec.roofPercent?.let { String.format(Locale.US, "%.1f percent", it) } ?: "roof unavailable"
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(min = 48.dp)
                            .clip(RoundedCornerShape(10.dp))
                            .background(colors.surfaceWell)
                            .border(
                                width = if (isSel) 1.5.dp else 1.dp,
                                color = if (isSel) colors.euvCyan else colors.borderHairline,
                                shape = RoundedCornerShape(10.dp)
                            )
                            .clickable(role = Role.Button) { onSelectKernel(idx) }
                            .semantics(mergeDescendants = true) {
                                selected = isSel
                                contentDescription = "Roof receipt ${rec.kernelName}, $bwSpoken, $pctSpoken"
                            }
                    ) {
                        RoofReceipt(rowMetrics)
                        Row(
                            modifier = Modifier.fillMaxWidth().padding(start = 12.dp, end = 12.dp, bottom = 8.dp),
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Text(
                                text = rec.bandwidthGBs?.let { String.format(Locale.US, "Measured %.1f GB/s", it) } ?: "Bandwidth pending",
                                style = SilicaTextStyles.microMono,
                                color = colors.textMuted
                            )
                            rec.dramReferenceGBs?.let { ref ->
                                Text(
                                    text = String.format(Locale.US, "Ref %.1f GB/s", ref),
                                    style = SilicaTextStyles.microMono,
                                    color = colors.textMuted
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    val inspectorColumn: @Composable () -> Unit = {
        Column(verticalArrangement = Arrangement.spacedBy(14.dp)) {
            SiliconRoofGauge(
                metrics = state.roofMetrics,
                waveMode = liveMode,
                stageHeight = if (viewport.isCompactHeight) 184.dp else 216.dp
            )
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(14.dp))
                    .background(colors.surface)
                    .border(1.dp, colors.borderHairline, RoundedCornerShape(14.dp))
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text("ACTIVE KERNEL MEMORY RAIL", style = SilicaTextStyles.microMono, color = colors.textMuted)
                MemoryRail(state)
            }
        }
    }

    if (isWide) {
        Row(
            modifier = Modifier.fillMaxSize().padding(horizontal = 16.dp),
            horizontalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            Column(
                modifier = Modifier
                    .weight(0.52f)
                    .fillMaxHeight()
                    .verticalScroll(rememberScrollState())
                    .padding(vertical = 16.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp)
            ) {
                meshCard()
                receiptsCard()
            }
            Column(
                modifier = Modifier
                    .weight(0.48f)
                    .fillMaxHeight()
                    .verticalScroll(rememberScrollState())
                    .padding(vertical = 16.dp)
            ) {
                inspectorColumn()
            }
        }
    } else {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            meshCard()
            receiptsCard()
            inspectorColumn()
        }
    }
}

@Composable
private fun EvolveLedgerScreen(
    state: SandruneUiState,
    viewport: SilicaViewport,
    onOpenChat: () -> Unit
) {
    val isWide = viewport.useTwoPane
    val colors = LocalSilicaColors.current
    val rates = state.messages.mapNotNull { it.tokensPerSecond }
    val peak = rates.maxOrNull()
    val mean = if (rates.isEmpty()) null else rates.sum() / rates.size
    val latest = rates.lastOrNull()
    val stream = LocalSandruneStream.current
    val streamingActive = state.isGenerating && !stream?.text.isNullOrEmpty()
    val liveMode = ChladniMode.live(
        roofPct = state.roofMetrics.roofPercent,
        thinkingActive = state.isGenerating && !streamingActive,
        streamingActive = streamingActive,
        voiceListening = LocalSandruneVoiceListening.current
    )

    val kpiBlock: @Composable () -> Unit = {
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                MetricTile("Measured runs", "${rates.size}", colors.textPrimary, Modifier.weight(1f))
                MetricTile("Latest rate", latest?.let { String.format(Locale.US, "%.1f t/s", it) } ?: "--", colors.roofVerified, Modifier.weight(1f))
            }
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                MetricTile("Session mean", mean?.let { String.format(Locale.US, "%.1f t/s", it) } ?: "--", colors.euvCyan, Modifier.weight(1f))
                MetricTile("Session peak", peak?.let { String.format(Locale.US, "%.1f t/s", it) } ?: "--", colors.accentCopper, Modifier.weight(1f))
            }
        }
    }

    val ledgerCard: @Composable () -> Unit = {
        val barPeak = max(0.001f, peak ?: 1f)
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(14.dp))
                .background(colors.surface)
                .border(1.dp, colors.borderHairline, RoundedCornerShape(14.dp))
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text("EVOLVE / LOCAL THROUGHPUT HISTORY", style = SilicaTextStyles.microMono, color = colors.textMuted)
                Text("0-based scale", style = SilicaTextStyles.microMono, color = colors.textMuted)
            }
            if (rates.isEmpty()) {
                Text(
                    text = "No measured inference runs in this session yet.",
                    style = SilicaTextStyles.body,
                    color = colors.textSecondary
                )
                Button(
                    onClick = onOpenChat,
                    colors = ButtonDefaults.buttonColors(
                        containerColor = colors.euvCyan,
                        contentColor = colors.onAccent
                    ),
                    shape = RoundedCornerShape(9.dp)
                ) {
                    Text("Run a prompt in Chat", style = SilicaTextStyles.captionMono)
                }
            } else {
                rates.forEachIndexed { idx, rate ->
                    val frac = (rate / barPeak).coerceIn(0f, 1f)
                    Column(verticalArrangement = Arrangement.spacedBy(5.dp)) {
                        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                            Text(String.format(Locale.US, "Run %d", idx + 1), style = SilicaTextStyles.captionMono, color = colors.textSecondary)
                            Text(String.format(Locale.US, "%.1f t/s", rate), style = SilicaTextStyles.telemetryMono, color = colors.textPrimary)
                        }
                        Canvas(Modifier.fillMaxWidth().height(8.dp)) {
                            val r = CornerRadius(3.dp.toPx(), 3.dp.toPx())
                            drawRoundRect(colors.surfaceWell, cornerRadius = r)
                            drawRoundRect(
                                color = if (idx == rates.lastIndex) colors.accentCopper else colors.euvCyan,
                                size = Size((size.width * frac).coerceAtLeast(4.dp.toPx()), size.height),
                                cornerRadius = r
                            )
                        }
                    }
                }
            }
        }
    }

    val saturationPanel: @Composable () -> Unit = {
        Column(verticalArrangement = Arrangement.spacedBy(14.dp)) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(14.dp))
                    .background(colors.surface)
                    .border(1.dp, colors.borderHairline, RoundedCornerShape(14.dp))
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text("MEMORY & SPARKLINE", style = SilicaTextStyles.microMono, color = colors.textMuted)
                MemoryRail(state)
            }
            SiliconRoofGauge(
                metrics = state.roofMetrics,
                waveMode = liveMode,
                stageHeight = if (viewport.isCompactHeight) 184.dp else 216.dp
            )
        }
    }

    if (isWide) {
        Row(
            modifier = Modifier.fillMaxSize().padding(horizontal = 16.dp),
            horizontalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            Column(
                modifier = Modifier
                    .weight(0.52f)
                    .fillMaxHeight()
                    .verticalScroll(rememberScrollState())
                    .padding(vertical = 16.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp)
            ) {
                kpiBlock()
                ledgerCard()
            }
            Column(
                modifier = Modifier
                    .weight(0.48f)
                    .fillMaxHeight()
                    .verticalScroll(rememberScrollState())
                    .padding(vertical = 16.dp)
            ) {
                saturationPanel()
            }
        }
    } else {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            kpiBlock()
            ledgerCard()
            saturationPanel()
        }
    }
}

private fun buildAnalysisTitle(metrics: SiliconRoofMetrics): String {
    if (metrics.isSLCCacheAssisted) {
        return "Cache changes the comparison."
    }
    val gap = metrics.marginToGoal
    if (gap != null) {
        return if (gap <= 0f) {
            "Roof goal reached."
        } else {
            String.format(Locale.US, "%.1f points to goal.", gap)
        }
    }
    return "Reference roof required."
}

private fun buildAnalysisBody(metrics: SiliconRoofMetrics): String {
    if (metrics.isSLCCacheAssisted) {
        val ref = metrics.dramReferenceGBs?.let { String.format(Locale.US, "%.1f GB/s", it) } ?: "the measured DRAM roof"
        return "The system-level cache lifts effective throughput above $ref. Report this figure with the *SLC marker rather than claiming higher DRAM bandwidth."
    }
    val above = metrics.marginAboveFloor
    if (above != null) {
        return if (above >= 0f) {
            String.format(
                Locale.US,
                "The %s kernel clears the 99.0%% floor by %.1f percentage points on %s.",
                metrics.kernelName,
                above,
                metrics.backend.label
            )
        } else {
            String.format(
                Locale.US,
                "The %s kernel sits %.1f percentage points below the 99.0%% floor.",
                metrics.kernelName,
                abs(above)
            )
        }
    }
    return "Run a matching cold-DRAM roof calibration on this device to calculate the exact roof percentage."
}

@Composable
private fun SilicaLogoMark(color: Color, modifier: Modifier = Modifier) {
    val colors = LocalSilicaColors.current
    Canvas(modifier = modifier) {
        val u = size.minDimension / 24f
        val ox = (size.width - u * 24f) * 0.5f
        val oy = (size.height - u * 24f) * 0.5f
        fun pt(x: Float, y: Float) = Offset(ox + x * u, oy + y * u)

        val bracketStroke = Stroke(width = max(1.3.dp.toPx(), 1.6f * u), cap = StrokeCap.Square, join = StrokeJoin.Miter)
        val brackets = Path().apply {
            moveTo(pt(2f, 7f).x, pt(2f, 7f).y); lineTo(pt(2f, 2f).x, pt(2f, 2f).y); lineTo(pt(7f, 2f).x, pt(7f, 2f).y)
            moveTo(pt(17f, 2f).x, pt(17f, 2f).y); lineTo(pt(22f, 2f).x, pt(22f, 2f).y); lineTo(pt(22f, 7f).x, pt(22f, 7f).y)
            moveTo(pt(22f, 17f).x, pt(22f, 17f).y); lineTo(pt(22f, 22f).x, pt(22f, 22f).y); lineTo(pt(17f, 22f).x, pt(17f, 22f).y)
            moveTo(pt(7f, 22f).x, pt(7f, 22f).y); lineTo(pt(2f, 22f).x, pt(2f, 22f).y); lineTo(pt(2f, 17f).x, pt(2f, 17f).y)
        }
        drawPath(brackets, color, style = bracketStroke)

        val sTrace = Path().apply {
            moveTo(pt(18f, 6f).x, pt(18f, 6f).y)
            lineTo(pt(8f, 6f).x, pt(8f, 6f).y)
            lineTo(pt(6f, 8f).x, pt(6f, 8f).y)
            lineTo(pt(6f, 11f).x, pt(6f, 11f).y)
            lineTo(pt(8f, 12f).x, pt(8f, 12f).y)
            lineTo(pt(16f, 12f).x, pt(16f, 12f).y)
            lineTo(pt(18f, 13f).x, pt(18f, 13f).y)
            lineTo(pt(18f, 16f).x, pt(18f, 16f).y)
            lineTo(pt(16f, 18f).x, pt(16f, 18f).y)
            lineTo(pt(6f, 18f).x, pt(6f, 18f).y)
        }
        drawPath(
            sTrace,
            colors.duneOchre,
            style = Stroke(width = max(1.6.dp.toPx(), 2.0f * u), cap = StrokeCap.Square, join = StrokeJoin.Miter)
        )

        val viaR = max(1.3.dp.toPx(), 1.6f * u)
        drawCircle(color = colors.accentCopper, radius = viaR, center = pt(18f, 6f))
        drawCircle(color = colors.roofVerified, radius = viaR, center = pt(6f, 18f))
    }
}


@Composable
private fun RoofReceipt(metrics: SiliconRoofMetrics) {
    val colors = LocalSilicaColors.current
    val value = if (metrics.isSLCCacheAssisted) "*SLC" else
        metrics.roofPercent?.let { String.format(Locale.US, "%.1f%%", it) } ?: "Unavailable"
    Row(Modifier.fillMaxWidth().background(colors.surfaceWell).padding(12.dp)) {
        Text("sr.roof(\"" + metrics.kernelName + "\")", Modifier.weight(1f),
            style = SilicaTextStyles.captionMono, color = colors.accentCopper)
        Text(value, style = SilicaTextStyles.captionMono, color = colors.textPrimary)
    }
}

/** A host with incremental decode can provide the current turn without changing the JNI contract. */
data class SandruneStreamSnapshot(
    val reasoningText: String,
    val text: String,
    val reasoningTokenCount: Int? = null
)

// Chat releases its recognizer on disposal. Hosts can report capture visible across tabs.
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
            kotlinx.coroutines.delay(500)
            lit = !lit
        }
    }
    Text(if (lit || reduced) "Generating \u258C" else "Generating ",
        Modifier.padding(8.dp), style = SilicaTextStyles.captionMono, color = LocalSilicaColors.current.euvCyan)
}

private val thought = Regex("""(?is)<(think|thinking)>(.*?)(?:</\1>|$)""")

@Composable
private fun AgentOutput(content: String, stream: SandruneStreamSnapshot? = null) {
    val colors = LocalSilicaColors.current
    val reasoningText = stream?.reasoningText ?: remember(content) { thought.findAll(content).joinToString("\n") { it.groupValues[2] }.trim() }
    val text = stream?.text ?: remember(content) { thought.replace(content, "").trim() }
    var expanded by androidx.compose.runtime.saveable.rememberSaveable { mutableStateOf(false) }
    if (reasoningText.isNotEmpty()) {
        val count = stream?.reasoningTokenCount?.toString()
            ?: "~" + reasoningText.split(Regex("\\s+")).size
        Column(Modifier.fillMaxWidth().background(colors.euvCyanSoft)
            .drawBehind { drawLine(colors.euvCyan, Offset.Zero, Offset(0f, size.height), 4.dp.toPx()) }
            .padding(horizontal = 10.dp)) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(min = 48.dp)
                    .clickable(role = Role.Button) { expanded = !expanded }
                    .semantics { stateDescription = if (expanded) "Expanded" else "Collapsed" },
                contentAlignment = Alignment.CenterStart
            ) {
                Text(
                    (if (expanded) "- " else "+ ") + "<THINKING TRACE>  $count tok",
                    style = SilicaTextStyles.captionMono,
                    color = colors.euvCyan
                )
            }
            if (expanded) Text(reasoningText, Modifier.padding(bottom = 10.dp),
                style = SilicaTextStyles.captionMono, color = colors.textSecondary)
        }
    }
    if (text.isNotEmpty()) Text(text, style = SilicaTextStyles.body, color = colors.textPrimary)
}

// Two measured rates per cell, bottom to top in each Braille column.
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
    val label = if (mem.memTotalMiB > 0) String.format(Locale.US, "UMA %.1f / %.1f GiB",
        mem.usedFraction * mem.memTotalMiB / 1024f, mem.memTotalMiB / 1024f) else "UMA unavailable"
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Row {
            Text(state.loadedModel?.name ?: "No model loaded", Modifier.weight(1f),
                style = SilicaTextStyles.captionMono, color = colors.textPrimary)
            state.lastTokensPerSecond?.let {
                Text(String.format(Locale.US, "%.1f t/s", it), style = SilicaTextStyles.captionMono, color = colors.roofVerified)
            }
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
                    kotlinx.coroutines.delay(55)
                    visible++
                }
            }
            Text(sparkline(history.take(visible)), Modifier.clearAndSetSemantics { },
                style = SilicaTextStyles.captionMono, color = colors.euvCyan)
        }
    }
}
