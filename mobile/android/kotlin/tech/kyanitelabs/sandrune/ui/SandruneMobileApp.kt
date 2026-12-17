package tech.kyanitelabs.sandrune.ui

import android.Manifest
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
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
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
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.launch
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max

/**
 * Flagship Silica Reticle v4.1 Android Jetpack Compose application shell.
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
        fun updateUiState(transform: (SandruneUiState) -> SandruneUiState) {
            uiStateHolder.value = transform(uiStateHolder.value)
        }

        var nextMsgId by remember(controller) { mutableLongStateOf(1L) }
        val scope = rememberCoroutineScope()
        val context = LocalContext.current
        val haptic = LocalHapticFeedback.current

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

        LaunchedEffect(controller) {
            val mem = controller.queryMemory()
            val persisted = loadPersistedModels(context)
            updateUiState { it.copy(memorySnapshot = mem).withPersistedModels(persisted) }
        }

    SilicaTheme(themeMode = uiState.themeMode) {
        val colors = LocalSilicaColors.current

        Scaffold(
            modifier = modifier.fillMaxSize(),
            containerColor = colors.background,
            contentWindowInsets = WindowInsets.safeDrawing,
            topBar = {
                SilicaTopHeader(
                    title = uiState.activeTab.title,
                    subtitle = uiState.backend.label,
                    onRefresh = {
                        scope.launch {
                            val mem = controller.queryMemory()
                            updateUiState { it.copy(memorySnapshot = mem) }
                        }
                    }
                )
            },
            bottomBar = {
                SilicaBottomNavigation(
                    activeTab = uiState.activeTab,
                    onSelectTab = { tab ->
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        updateUiState { it.copy(activeTab = tab) }
                    }
                )
            }
        ) { innerPadding ->
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(innerPadding)
                    .consumeWindowInsets(innerPadding)
            ) {
                when (uiState.activeTab) {
                    SandruneMobileTab.CHAT -> ChatScreen(
                        state = uiState,
                        onPromptChange = { draft -> updateUiState { it.copy(promptDraft = draft) } },
                        onOpenModels = {
                            updateUiState { it.copy(activeTab = SandruneMobileTab.MODELS) }
                        },
                        onClear = {
                            updateUiState { it.copy(messages = emptyList(), statusError = null) }
                        },
                        onSend = {
                            val current = uiStateHolder.value
                            val prompt = current.promptDraft.trim()
                            if (prompt.isEmpty() || current.isGenerating || current.isLoadingModel) return@ChatScreen
                            val maxTokensSnapshot = current.maxTokens
                            val userMsg = ChatMessage(nextMsgId++, ChatRole.USER, prompt)
                            updateUiState {
                                it.copy(
                                    promptDraft = "",
                                    isGenerating = true,
                                    statusError = null,
                                    messages = it.messages + userMsg
                                )
                            }
                            scope.launch {
                                val startMs = System.nanoTime()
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
                                                lastTokensPerSecond = tps,
                                                messages = it.messages + botMsg
                                            )
                                        }
                                    },
                                    onFailure = { err ->
                                        val msg = err.message ?: "Generation failed"
                                        val sysMsg = ChatMessage(nextMsgId++, ChatRole.SYSTEM, msg)
                                        updateUiState {
                                            it.copy(
                                                isGenerating = false,
                                                statusError = msg,
                                                messages = it.messages + sysMsg
                                            )
                                        }
                                    }
                                )
                            }
                        }
                    )

                    SandruneMobileTab.SILICON -> SiliconTelemetryScreen(
                        state = uiState,
                        onCycleWaveMode = {
                            updateUiState {
                                val next = (it.waveModeIndex + 1) % ChladniMode.canonicalModes.size
                                it.copy(waveModeIndex = next)
                            }
                        },
                        onSelectKernel = { idx ->
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            updateUiState { it.copy(selectedKernelIndex = idx) }
                        },
                        onSelectBackend = { backend ->
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            updateUiState { it.copy(backend = backend) }
                        }
                    )

                    SandruneMobileTab.MODELS -> ModelsSettingsScreen(
                        state = uiState,
                        onImportModel = {
                            importModelLauncher.launch(arrayOf("*/*"))
                        },
                        onSelectModel = { id ->
                            updateUiState { it.copy(selectedModelId = id) }
                        },
                        onToggleLoadModel = { entry ->
                            val current = uiStateHolder.value
                            if (current.isLoadingModel || current.isGenerating) return@ModelsSettingsScreen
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
                                    updateUiState { it.copy(isLoadingModel = true, statusError = null) }
                                    scope.launch {
                                        val res = controller.loadModel(
                                            modelPath = path,
                                            nCtx = ctxSize,
                                            nGpuLayers = nGpu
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
                        },
                        onSelectThemeMode = { mode ->
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            updateUiState { it.copy(themeMode = mode) }
                        }
                    )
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
            SilicaLogoMark(color = colors.accentCopper, modifier = Modifier.size(24.dp))
            Text(
                text = title,
                style = SilicaTextStyles.screenTitle,
                color = colors.textPrimary
            )
        }

        Text(
            text = subtitle,
            style = SilicaTextStyles.captionMono,
            color = colors.accentCopper,
            modifier = Modifier
                .clip(RoundedCornerShape(8.dp))
                .clickable(onClick = onRefresh)
                .semantics {
                    contentDescription = "Backend $subtitle. Tap to refresh telemetry."
                    role = Role.Button
                }
                .padding(horizontal = 8.dp, vertical = 6.dp)
        )
    }
}

@Composable
private fun SilicaBottomNavigation(
    activeTab: SandruneMobileTab,
    onSelectTab: (SandruneMobileTab) -> Unit
) {
    val colors = LocalSilicaColors.current
    NavigationBar(
        modifier = Modifier.navigationBarsPadding(),
        containerColor = colors.surface,
        tonalElevation = 0.dp,
        windowInsets = WindowInsets(0, 0, 0, 0)
    ) {
        SandruneMobileTab.entries.forEach { tab ->
            val selected = (tab == activeTab)
            NavigationBarItem(
                selected = selected,
                onClick = { onSelectTab(tab) },
                icon = {
                    SilicaTabIcon(
                        tab = tab,
                        tint = if (selected) colors.accentCopper else colors.textMuted,
                        modifier = Modifier.size(22.dp)
                    )
                },
                label = {
                    Text(
                        text = tab.title,
                        style = SilicaTextStyles.microMono.copy(
                            fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium
                        )
                    )
                },
                colors = NavigationBarItemDefaults.colors(
                    selectedIconColor = colors.accentCopper,
                    selectedTextColor = colors.accentCopper,
                    unselectedIconColor = colors.textMuted,
                    unselectedTextColor = colors.textMuted,
                    indicatorColor = colors.accentCopper.copy(alpha = 0.16f)
                )
            )
        }
    }
}

@Composable
private fun ChatScreen(
    state: SandruneUiState,
    onPromptChange: (String) -> Unit,
    onOpenModels: () -> Unit,
    onClear: () -> Unit,
    onSend: () -> Unit
) {
    val colors = LocalSilicaColors.current
    val listState = rememberLazyListState()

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
            listState.animateScrollToItem(state.messages.size - 1)
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .imePadding()
    ) {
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
                    .background(if (state.loadedModel != null) colors.roofVerified else colors.slcAmber)
            )
            Text(
                text = state.loadedModel?.let { "${it.name} ${it.parameterScale}" } ?: "No model loaded",
                style = SilicaTextStyles.captionMono,
                color = colors.textPrimary,
                modifier = Modifier.weight(1f)
            )
            state.lastTokensPerSecond?.let { tps ->
                Text(
                    text = String.format(Locale.US, "%.1f t/s", tps),
                    style = SilicaTextStyles.captionMono,
                    color = colors.accentCopper
                )
            }
            if (state.messages.isNotEmpty()) {
                Text(
                    text = "Clear",
                    style = SilicaTextStyles.captionMono,
                    color = colors.textMuted,
                    modifier = Modifier
                        .clickable(onClick = onClear)
                        .semantics {
                            contentDescription = "Clear conversation"
                            role = Role.Button
                        }
                        .padding(horizontal = 6.dp, vertical = 4.dp)
                )
            }
        }

        HorizontalDivider(color = colors.borderHairline, thickness = 1.dp)

        LazyColumn(
            state = listState,
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth(),
            contentPadding = PaddingValues(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            if (state.messages.isEmpty()) {
                item {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(14.dp))
                            .background(colors.surface)
                            .border(1.dp, colors.borderHairline, RoundedCornerShape(14.dp))
                            .padding(16.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Text(
                            text = "ON-DEVICE VULKAN INFERENCE",
                            style = SilicaTextStyles.microMono,
                            color = colors.textMuted
                        )
                        Text(
                            text = if (state.loadedModel != null) "Ready for prompts." else "Load a local GGUF model to start.",
                            style = SilicaTextStyles.sectionHeading,
                            color = colors.textPrimary
                        )
                        Text(
                            text = "Inference runs locally through Sandrune JNI with Vulkan 1.4 compute and low-memory headroom guards.",
                            style = SilicaTextStyles.body,
                            color = colors.textSecondary
                        )
                        if (state.loadedModel == null) {
                            Button(
                                onClick = onOpenModels,
                                colors = ButtonDefaults.buttonColors(
                                    containerColor = colors.accentCopper,
                                    contentColor = colors.onAccent
                                ),
                                shape = RoundedCornerShape(10.dp)
                            ) {
                                Text("Open Models", style = SilicaTextStyles.captionMono)
                            }
                        }
                    }
                }
            } else {
                items(state.messages, key = { it.id }) { msg ->
                    val isUser = (msg.role == ChatRole.USER)
                    val bubbleShape = RoundedCornerShape(12.dp)
                    val bubbleBg = if (isUser) colors.accentCopper.copy(alpha = 0.18f) else colors.surface
                    val bubbleBorder = if (isUser) colors.accentCopper.copy(alpha = 0.45f) else colors.borderHairline

                    Row(
                        modifier = Modifier.fillMaxWidth(),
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
                            Text(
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
                colors = ButtonDefaults.buttonColors(containerColor = colors.surfaceWell, contentColor = colors.accentCopper),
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
                    focusedBorderColor = colors.accentCopper,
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
            } else {
                key("send") {
                    Button(
                        onClick = { if (!speech.active) onSend() },
                        enabled = !state.isGenerating && !state.isLoadingModel && state.promptDraft.isNotBlank(),
                        shape = RoundedCornerShape(12.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = colors.accentCopper,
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

@Composable
private fun SiliconTelemetryScreen(
    state: SandruneUiState,
    onCycleWaveMode: () -> Unit,
    onSelectKernel: (Int) -> Unit,
    onSelectBackend: (AndroidBackendType) -> Unit
) {
    val colors = LocalSilicaColors.current
    val metrics = state.roofMetrics

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        SiliconRoofGauge(
            metrics = metrics,
            waveModeIndex = state.waveModeIndex,
            onCycleWaveMode = onCycleWaveMode
        )

        // Kernel segmented selector matching v4.1 handset spec.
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
                        .height(40.dp)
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

        // Backend pills (Vulkan 1.4 / NNAPI / CPU).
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
                        .height(40.dp)
                        .clip(chipShape)
                        .background(
                            if (isSelected) colors.accentCopper.copy(alpha = 0.16f) else Color.Transparent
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
                        color = if (isSelected) colors.accentCopper else colors.textSecondary
                    )
                }
            }
        }

        // Two-column margin readout cards.
        val floorText = metrics.marginAboveFloor?.let { String.format(Locale.US, "%+.1f pt", it) } ?: "--"
        val goalText = metrics.marginToGoal?.let { String.format(Locale.US, "%.1f pt", max(0f, it)) } ?: "--"
        val availText = if (state.memorySnapshot.ok) {
            "${state.memorySnapshot.memAvailableMiB} MiB"
        } else {
            "Pending"
        }
        val headroomText = "${state.memorySnapshot.minHeadroomMiB} MiB"

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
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

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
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

        // Analysis narrative card.
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(14.dp))
                .background(colors.surface)
                .border(1.dp, colors.borderHairline, RoundedCornerShape(14.dp))
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Text(
                text = "KERNEL ANALYSIS",
                style = SilicaTextStyles.microMono,
                color = colors.textMuted
            )
            Text(
                text = buildAnalysisTitle(metrics),
                style = SilicaTextStyles.sectionHeading,
                color = colors.textPrimary
            )
            Text(
                text = buildAnalysisBody(metrics),
                style = SilicaTextStyles.body,
                color = colors.textSecondary
            )
        }

        Text(
            text = "*SLC marks effective rates assisted by the system-level cache. Tap the standing-wave canvas to cycle Chladni modes (2,3), (3,5), (4,5), and (3,7).",
            style = SilicaTextStyles.body.copy(fontSize = 12.sp, lineHeight = 18.sp),
            color = colors.textMuted,
            modifier = Modifier.padding(horizontal = 4.dp)
        )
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
    onImportModel: () -> Unit,
    onSelectModel: (String) -> Unit,
    onToggleLoadModel: (ModelCatalogEntry) -> Unit,
    onSelectThemeMode: (SilicaThemeMode) -> Unit
) {
    val colors = LocalSilicaColors.current
    val mem = state.memorySnapshot

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        // Memory budget card backed by nativeGetMemoryInfo().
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
                    color = if (mem.lowMemory) colors.criticalRed else colors.accentCopper,
                    size = Size(size.width * mem.usedFraction, size.height),
                    cornerRadius = r
                )
            }
        }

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

        // Local GGUF library list.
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
                Text("LOCAL GGUF LIBRARY", style = SilicaTextStyles.microMono, color = colors.textMuted)
                Button(
                    onClick = onImportModel,
                    enabled = !state.isLoadingModel && !state.isGenerating,
                    shape = RoundedCornerShape(8.dp),
                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = colors.surfaceWell,
                        contentColor = colors.accentCopper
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
            }

            state.models.forEachIndexed { idx, entry ->
                val isSelected = (entry.id == state.selectedModelId)
                val isLoaded = (entry.id == state.loadedModelId)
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
                            color = if (isSelected) colors.accentCopper else colors.textPrimary
                        )
                        Text(
                            text = entry.quantFormat,
                            style = SilicaTextStyles.captionMono,
                            color = colors.textMuted
                        )
                    }
                    Text(
                        text = String.format(Locale.US, "%.1f GiB", entry.sizeGiB),
                        style = SilicaTextStyles.telemetryMono,
                        color = colors.textSecondary
                    )
                    Button(
                        onClick = { onToggleLoadModel(entry) },
                        enabled = !state.isLoadingModel && !state.isGenerating,
                        shape = RoundedCornerShape(8.dp),
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = if (isLoaded) colors.surfaceWell else colors.accentCopper,
                            contentColor = if (isLoaded) colors.textPrimary else colors.onAccent
                        ),
                        modifier = Modifier.semantics {
                            contentDescription = "${if (isLoaded) "Unload" else "Load"} ${entry.name} ${entry.parameterScale}"
                        }
                    ) {
                        Text(
                            text = if (isLoaded) "Unload" else "Load",
                            style = SilicaTextStyles.captionMono
                        )
                    }
                }
                if (idx < state.models.lastIndex) {
                    HorizontalDivider(color = colors.borderHairline, thickness = 1.dp)
                }
            }
        }

        // Appearance and runtime parameters.
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(cardShape)
                .background(colors.surface)
                .border(1.dp, colors.borderHairline, cardShape)
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Text("APPEARANCE & RUNTIME", style = SilicaTextStyles.microMono, color = colors.textMuted)

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(10.dp))
                    .background(colors.surfaceWell)
                    .padding(4.dp),
                horizontalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                SilicaThemeMode.entries.forEach { mode ->
                    val isSelected = (mode == state.themeMode)
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .height(38.dp)
                            .clip(RoundedCornerShape(8.dp))
                            .background(if (isSelected) colors.surface else Color.Transparent)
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
                            color = if (isSelected) colors.accentCopper else colors.textMuted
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

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text("Vulkan GPU layers", style = SilicaTextStyles.body, color = colors.textSecondary)
                Text("${state.gpuLayers}", style = SilicaTextStyles.telemetryMono, color = colors.textPrimary)
            }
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
    Canvas(modifier = modifier) {
        val stroke = Stroke(width = 1.8.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round)
        val pad = size.width * 0.08f
        drawRoundRect(
            color = color,
            topLeft = Offset(pad, pad),
            size = Size(size.width - pad * 2f, size.height - pad * 2f),
            cornerRadius = CornerRadius(size.width * 0.22f, size.width * 0.22f),
            style = stroke
        )
        drawCircle(
            color = color,
            radius = size.width * 0.25f,
            center = Offset(size.width * 0.5f, size.height * 0.5f),
            style = stroke
        )
        drawLine(
            color = color,
            start = Offset(size.width * 0.22f, size.height * 0.22f),
            end = Offset(size.width * 0.78f, size.height * 0.78f),
            strokeWidth = 1.6.dp.toPx(),
            cap = StrokeCap.Round
        )
        drawLine(
            color = color,
            start = Offset(size.width * 0.22f, size.height * 0.78f),
            end = Offset(size.width * 0.78f, size.height * 0.22f),
            strokeWidth = 1.6.dp.toPx(),
            cap = StrokeCap.Round
        )
    }
}

@Composable
private fun SilicaTabIcon(tab: SandruneMobileTab, tint: Color, modifier: Modifier = Modifier) {
    Canvas(modifier = modifier) {
        val stroke = Stroke(width = 1.7.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round)
        val w = size.width
        val h = size.height
        when (tab) {
            SandruneMobileTab.CHAT -> {
                val bubble = Path().apply {
                    moveTo(w * 0.16f, h * 0.22f)
                    lineTo(w * 0.84f, h * 0.22f)
                    lineTo(w * 0.84f, h * 0.68f)
                    lineTo(w * 0.42f, h * 0.68f)
                    lineTo(w * 0.22f, h * 0.84f)
                    lineTo(w * 0.22f, h * 0.68f)
                    lineTo(w * 0.16f, h * 0.68f)
                    close()
                }
                drawPath(bubble, color = tint, style = stroke)
            }

            SandruneMobileTab.SILICON -> {
                val wave = Path().apply {
                    moveTo(w * 0.08f, h * 0.50f)
                    lineTo(w * 0.26f, h * 0.50f)
                    lineTo(w * 0.38f, h * 0.16f)
                    lineTo(w * 0.58f, h * 0.84f)
                    lineTo(w * 0.72f, h * 0.38f)
                    lineTo(w * 0.82f, h * 0.50f)
                    lineTo(w * 0.92f, h * 0.50f)
                }
                drawPath(wave, color = tint, style = stroke)
            }

            SandruneMobileTab.MODELS -> {
                val top = Path().apply {
                    moveTo(w * 0.50f, h * 0.14f)
                    lineTo(w * 0.88f, h * 0.34f)
                    lineTo(w * 0.50f, h * 0.54f)
                    lineTo(w * 0.12f, h * 0.34f)
                    close()
                }
                val mid = Path().apply {
                    moveTo(w * 0.12f, h * 0.54f)
                    lineTo(w * 0.50f, h * 0.74f)
                    lineTo(w * 0.88f, h * 0.54f)
                }
                val bot = Path().apply {
                    moveTo(w * 0.12f, h * 0.70f)
                    lineTo(w * 0.50f, h * 0.90f)
                    lineTo(w * 0.88f, h * 0.70f)
                }
                drawPath(top, color = tint, style = stroke)
                drawPath(mid, color = tint, style = stroke)
                drawPath(bot, color = tint, style = stroke)
            }
        }
    }
}
