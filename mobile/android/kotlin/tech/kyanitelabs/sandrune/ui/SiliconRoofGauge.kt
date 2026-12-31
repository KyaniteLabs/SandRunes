package tech.kyanitelabs.sandrune.ui

import android.os.Build
import android.os.PowerManager
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.spring
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.util.Locale
import kotlin.math.*
import kotlinx.coroutines.delay

enum class AndroidBackendType(val label: String) { VULKAN_1_4("Vulkan 1.4"), NNAPI("NNAPI"), CPU("CPU") }

enum class SiliconRoofVerdict(val label: String) {
    BELOW_FLOOR("Below floor"), FLOOR_CLEARED("Floor cleared"), GOAL_REACHED("Goal reached"),
    CACHE_ASSISTED("Effective *SLC"), ROOF_UNAVAILABLE("Roof unavailable")
}

@Immutable
data class SiliconRoofMetrics(
    val deviceName: String, val kernelName: String, val backend: AndroidBackendType = AndroidBackendType.VULKAN_1_4,
    val roofPercent: Float?, val bandwidthGBs: Float?, val dramReferenceGBs: Float? = null,
    val tokensPerSecond: Float? = null, val isSLCCacheAssisted: Boolean = false, val thermalCelsius: Float? = null
) {
    val clampedFullFraction: Float get() = roofPercent?.let { (it / 100f).coerceIn(0f, 1f) } ?: 0f
    val vernierFraction: Float get() = roofPercent?.let { ((it - VERNIER_MIN_PERCENT) / (VERNIER_MAX_PERCENT - VERNIER_MIN_PERCENT)).coerceIn(0f, 1f) } ?: 0f
    val marginAboveFloor: Float? get() = roofPercent?.let { it - FLOOR_PERCENT }
    val marginToGoal: Float? get() = roofPercent?.let { GOAL_PERCENT - it }
    val memoryPathBadge: String get() = if (isSLCCacheAssisted) "*SLC" else "DRAM"
    val verdict: SiliconRoofVerdict
        get() = when {
            isSLCCacheAssisted -> SiliconRoofVerdict.CACHE_ASSISTED
            roofPercent == null -> SiliconRoofVerdict.ROOF_UNAVAILABLE
            roofPercent >= GOAL_PERCENT -> SiliconRoofVerdict.GOAL_REACHED
            roofPercent >= FLOOR_PERCENT -> SiliconRoofVerdict.FLOOR_CLEARED
            else -> SiliconRoofVerdict.BELOW_FLOOR
        }

    fun buildRateSummaryLine(): String = listOfNotNull(
        bandwidthGBs?.let { String.format(Locale.US, "%.1f GB/s", it) },
        tokensPerSecond?.let { String.format(Locale.US, "%.1f t/s", it) },
        if (isSLCCacheAssisted) "Effective *SLC" else null,
        backend.label
    ).joinToString(" \u00B7 ")

    val accessibilitySummary: String get() = accessibilitySummary("unavailable")

    internal fun accessibilitySummary(systemLevel: String): String {
        val thermal = thermalCelsius?.let { String.format(Locale.US, "%.1f degrees Celsius", it) } ?: systemLevel
        return listOfNotNull(
            roofPercent?.let { String.format(Locale.US, "Memory roof %.1f percent.", it) } ?: "Memory roof unavailable.",
            deviceName, kernelName, "using", backend.label,
            bandwidthGBs?.let { String.format(Locale.US, "%.1f gigabytes per second.", it) } ?: "Bandwidth unavailable.",
            tokensPerSecond?.let { String.format(Locale.US, "%.1f tokens per second.", it) },
            if (isSLCCacheAssisted) "System-level cache assisted." else "Direct DRAM path.",
            "Floor 99.0 percent. Goal 99.9 percent.", "Thermal state", "$thermal."
        ).joinToString(" ").trim().replace(Regex("\\s+"), " ")
    }

    fun buildAccessibilitySummary(): String = accessibilitySummary

    companion object {
        const val FLOOR_PERCENT: Float = 99.0f
        const val GOAL_PERCENT: Float = 99.9f
        const val VERNIER_MIN_PERCENT: Float = 98.0f
        const val VERNIER_MAX_PERCENT: Float = 100.0f
        const val VERNIER_TICK_COUNT: Int = 81
        const val FLOOR_TICK_INDEX: Int = 40
        const val GOAL_TICK_INDEX: Int = 76
    }
}

@Composable
fun SiliconRoofGauge(
    metrics: SiliconRoofMetrics, waveMode: ChladniMode, modifier: Modifier = Modifier, stageHeight: Dp = 216.dp, animateActive: Boolean = false
) {
    val colors = LocalSilicaColors.current
    val reduceMotion = systemReduceMotion()
    val animateWave = !reduceMotion && animateActive
    var clockPhase by remember { mutableFloatStateOf(ChladniFieldMath.STATIC_PHASE) }
    LaunchedEffect(animateWave) {
        if (!animateWave) {
            clockPhase = ChladniFieldMath.STATIC_PHASE
            return@LaunchedEffect
        }
        while (true) {
            delay(50)
            clockPhase += 0.05f
        }
    }
    val resolvedStageHeight = (if (stageHeight.value.isFinite()) stageHeight.value else 216f).coerceIn(184f, 360f).dp
    val power = LocalContext.current.getSystemService(PowerManager::class.java)
    var thermal by remember(power) { mutableStateOf("unavailable") }
    LaunchedEffect(power) {
        if (Build.VERSION.SDK_INT >= 29 && power != null) {
            while (true) {
                thermal = when (power.currentThermalStatus) {
                    PowerManager.THERMAL_STATUS_NONE -> "Nominal"
                    PowerManager.THERMAL_STATUS_LIGHT -> "Fair"
                    PowerManager.THERMAL_STATUS_MODERATE -> "Warm"
                    else -> "Thermal limit"
                }
                delay(1000L)
            }
        }
    }
    val spec = if (reduceMotion) snap() else spring<Float>(dampingRatio = 0.82f, stiffness = Spring.StiffnessMediumLow)
    val animatedFullFraction by animateFloatAsState(metrics.clampedFullFraction, spec, label = "roofArcFraction")
    val animatedVernierFraction by animateFloatAsState(metrics.vernierFraction, spec, label = "roofVernierFraction")
    val shape = RoundedCornerShape(12.dp)

    Column(modifier.fillMaxWidth().clip(shape).background(colors.dieBackground).border(1.dp, colors.borderHairline, shape)) {
        BoxWithConstraints(Modifier.fillMaxWidth().height(resolvedStageHeight)) {
            val wideHero = maxWidth >= 520.dp
            val dialHeight = (resolvedStageHeight - (if (wideHero) 64.dp else 78.dp)).coerceAtLeast(84.dp)
            val hudWeight = if (wideHero) 0.46f else 0.48f
            val spacerWeight = if (wideHero) 0.12f else 0.08f
            val plateWeight = if (wideHero) 0.42f else 0.44f
            val hPadDp = if (wideHero) 16.dp else 10.dp
            val gapDp = if (wideHero) 14.dp else 6.dp

            Canvas(Modifier.fillMaxSize()) {
                val w = max(1f, size.width)
                val h = max(1f, size.height)
                drawRect(Brush.verticalGradient(listOf(colors.diePanelTop, colors.dieBackground, colors.diePanelBottom)))
                val drift = (if (reduceMotion) ChladniFieldMath.STATIC_PHASE else clockPhase) * 0.14f
                fun drawDune(baseFrac: Float, amp: Float, freq: Float, ph: Float, fill: Color, crest: Color) {
                    val baseY = h * baseFrac
                    val path = Path().apply {
                        moveTo(0f, h)
                        var x = 0f
                        while (x <= w) {
                            val r = sin((x / w * PI * freq + ph + drift * 0.08)).toFloat()
                            val mag = abs(r).toDouble().pow(0.78).toFloat() * amp
                            lineTo(x, baseY - if (r >= 0f) mag else -mag)
                            x += 4f
                        }
                        lineTo(w, h)
                        close()
                    }
                    drawPath(path, fill)
                    drawPath(path, crest, style = Stroke(1.15.dp.toPx()))
                }
                val dunes = if (colors.isDark) listOf(
                    Triple(0.62f to h * 0.11f, 2.1f to 0.35f, colors.duneUmber.copy(alpha = 0.65f) to colors.euvCyan.copy(alpha = 0.24f)),
                    Triple(0.76f to h * 0.09f, 2.6f to 1.95f, colors.surface.copy(alpha = 0.78f) to colors.euvCyan.copy(alpha = 0.28f)),
                    Triple(0.89f to h * 0.06f, 3.0f to 3.70f, colors.surfaceHi.copy(alpha = 0.86f) to colors.accentCopper.copy(alpha = 0.36f))
                ) else listOf(
                    Triple(0.62f to h * 0.11f, 2.1f to 0.35f, colors.surfaceWell.copy(alpha = 0.65f) to colors.surface.copy(alpha = 0.85f)),
                    Triple(0.76f to h * 0.09f, 2.6f to 1.95f, colors.surfaceWell.copy(alpha = 0.78f) to colors.euvCyan.copy(alpha = 0.24f)),
                    Triple(0.89f to h * 0.06f, 3.0f to 3.70f, colors.surfaceHi.copy(alpha = 0.86f) to colors.roofVerified.copy(alpha = 0.28f))
                )
                dunes.forEach { (geom, wave, cols) -> drawDune(geom.first, geom.second, wave.first, wave.second, cols.first, cols.second) }

                val padPx = hPadDp.toPx()
                val gapPx = gapDp.toPx()
                val usableW = max(16f, w - 2f * padPx - 2f * gapPx)
                val totalW = hudWeight + spacerWeight + plateWeight
                val busStartX = (padPx + usableW * (hudWeight / totalW)).coerceIn(4f, w - 12f)
                val busEndX = (w - padPx - usableW * (plateWeight / totalW)).coerceIn(busStartX + 8f, w - 4f)
                val elbow = busStartX + max(8f, busEndX - busStartX) * 0.45f
                repeat(12) { i ->
                    val py = h * (0.12f + i * 0.068f)
                    val isCyan = (i % 3 == 0)
                    val tint = if (isCyan) colors.euvCyan else colors.accentCopper
                    val pulseColor = if (isCyan) colors.euvCyan else if (colors.isDark) colors.duneCream else colors.accentCopper
                    val dyOff = if (i % 2 == 0) -5.dp.toPx() else 5.dp.toPx()
                    drawPath(Path().apply {
                        moveTo(busStartX, py)
                        lineTo(elbow, py)
                        lineTo(elbow + abs(dyOff), py + dyOff)
                        lineTo(busEndX, py + dyOff)
                    }, tint.copy(alpha = if (colors.isDark) 0.34f else 0.36f), style = Stroke(1.05.dp.toPx()))
                    drawCircle(tint.copy(alpha = 0.65f), 1.8.dp.toPx(), Offset(busStartX, py))
                    drawCircle(tint.copy(alpha = 0.65f), 1.8.dp.toPx(), Offset(busEndX, py + dyOff))
                    val u = (((if (reduceMotion) ChladniFieldMath.STATIC_PHASE else clockPhase) * 0.22f + i * 0.17f) % 1f).let { if (it < 0f) it + 1f else it }
                    drawRect(pulseColor.copy(alpha = sin(u * PI).toFloat() * 0.85f), Offset(busStartX + (elbow - busStartX) * u - 4.dp.toPx(), py - 1.2.dp.toPx()), Size(8.dp.toPx(), 2.4.dp.toPx()))
                }
            }

            Row(Modifier.fillMaxSize().padding(horizontal = hPadDp, vertical = 10.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(gapDp)) {
                val hudShape = RoundedCornerShape(9.dp)
                Box(
                    Modifier.weight(hudWeight).fillMaxHeight().clip(hudShape)
                        .background(colors.surfaceWell.copy(alpha = if (colors.isDark) 0.86f else 0.92f))
                        .border(1.dp, colors.lineStrong.copy(alpha = 0.75f), hudShape)
                        .clearAndSetSemantics { contentDescription = metrics.accessibilitySummary(thermal) }
                ) {
                    Box(Modifier.fillMaxWidth().height(2.dp).background(Brush.horizontalGradient(listOf(colors.euvCyan, colors.roofVerified, colors.duneOchre))))
                    Column(Modifier.fillMaxSize().padding(if (wideHero) 12.dp else 8.dp), verticalArrangement = Arrangement.SpaceBetween) {
                        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.SpaceBetween) {
                            Text("${metrics.backend.label.uppercase(Locale.US)} / ROOF", style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.Bold), color = colors.euvCyan, maxLines = 1, overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f))
                            Text(metrics.memoryPathBadge, style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.SemiBold), color = if (metrics.isSLCCacheAssisted) colors.slcBadgeText else colors.roofVerified, modifier = Modifier.clip(RoundedCornerShape(999.dp)).background((if (metrics.isSLCCacheAssisted) colors.slcAmber else colors.roofVerified).copy(alpha = 0.16f)).padding(horizontal = 6.dp, vertical = 2.dp))
                        }
                        Row(Modifier.fillMaxWidth().weight(1f), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(if (wideHero) 10.dp else 4.dp)) {
                            Box(Modifier.weight(1f).height(dialHeight), contentAlignment = Alignment.Center) {
                                Canvas(Modifier.matchParentSize()) {
                                    val r = size.minDimension * 0.39f
                                    val origin = center - Offset(r, r)
                                    val arc = Size(r * 2, r * 2)
                                    val stroke = Stroke(r * 0.115f)
                                    drawArc(colors.dieTrackFill, 135f, 270f, false, origin, arc, style = stroke)
                                    drawArc(colors.euvCyan, 135f, 270f * animatedFullFraction, false, origin, arc, style = stroke)
                                    repeat(12) { i ->
                                        val angle = Math.toRadians(135.0 + i * 270.0 / 11)
                                        val axis = Offset(cos(angle).toFloat(), sin(angle).toFloat())
                                        drawLine(colors.dieTextMuted, center + axis * (r * 1.1f), center + axis * (r * if (i % 3 == 0) 1.24f else 1.17f), 1.dp.toPx())
                                    }
                                }
                                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                    Text(metrics.roofPercent?.let { String.format(Locale.US, "%.1f%%", it) } ?: "--%", style = SilicaTextStyles.telemetryValue, color = colors.dieTextPrimary, maxLines = 1)
                                    Text(metrics.bandwidthGBs?.let { String.format(Locale.US, "%.1f GB/s", it) } ?: "-- GB/s", style = SilicaTextStyles.microMono, color = colors.roofVerified, maxLines = 1)
                                }
                            }
                            if (wideHero) {
                                Column(Modifier.weight(0.95f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                                    Text(metrics.kernelName, style = SilicaTextStyles.telemetryMono.copy(fontWeight = FontWeight.SemiBold), color = colors.euvCyan, maxLines = 1)
                                    Text(metrics.verdict.label, style = SilicaTextStyles.captionMono, color = colors.dieTextSecondary, maxLines = 1)
                                    metrics.tokensPerSecond?.let { Text(String.format(Locale.US, "%.1f t/s", it), style = SilicaTextStyles.captionMono.copy(fontWeight = FontWeight.SemiBold), color = colors.roofVerified) }
                                }
                            }
                        }
                        if (!wideHero) {
                            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                                Text(metrics.verdict.label, style = SilicaTextStyles.microMono, color = colors.dieTextMuted)
                                metrics.tokensPerSecond?.let { Text(String.format(Locale.US, "%.1f t/s", it), style = SilicaTextStyles.microMono, color = colors.roofVerified) }
                            }
                        }
                    }
                }
                Spacer(Modifier.weight(spacerWeight))
                ChladniWaveCanvas(mode = waveMode, modifier = Modifier.weight(plateWeight).fillMaxHeight())
            }
        }
        HorizontalDivider(color = colors.dieDivider, thickness = 1.dp)
        val pct = metrics.roofPercent
        if (pct != null) DualScaleFooter(metrics, pct, animatedFullFraction, animatedVernierFraction) else ReferenceFooter(metrics)
    }
}

@Composable
private fun DualScaleFooter(
    metrics: SiliconRoofMetrics,
    percent: Float,
    fullFraction: Float = metrics.clampedFullFraction,
    vernierFraction: Float = metrics.vernierFraction
) {
    val colors = LocalSilicaColors.current
    val summary = String.format(Locale.US, "Memory roof %.1f percent. Full scale 0 to 100 percent. Magnified vernier 98 to 100 percent. Floor 99.0 percent. Goal 99.9 percent.", percent)
    val fullScaleBlock: @Composable (Modifier) -> Unit = { m ->
        Column(m, verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Full scale", style = SilicaTextStyles.body.copy(fontSize = 12.sp, fontWeight = FontWeight.Medium), color = colors.dieTextPrimary)
                Text("0\u2013100%", style = SilicaTextStyles.microMono, color = colors.dieTextMuted)
            }
            Canvas(Modifier.fillMaxWidth().height(6.dp)) {
                val r = CornerRadius(2.dp.toPx(), 2.dp.toPx())
                drawRoundRect(colors.dieTrackFill, cornerRadius = r)
                drawRoundRect(Brush.horizontalGradient(listOf(colors.euvCyan, colors.roofVerified, colors.duneOchre)), size = Size(size.width * fullFraction, size.height), cornerRadius = r)
                for (step in 1 until 20) drawLine(colors.onAccent, Offset(size.width * (step / 20f), 0f), Offset(size.width * (step / 20f), size.height), 1.2f)
            }
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text("0", style = SilicaTextStyles.microMono, color = colors.dieTextMuted)
                Text("50", style = SilicaTextStyles.microMono, color = colors.dieTextMuted)
                Text("100%", style = SilicaTextStyles.microMono, color = colors.dieTextMuted)
            }
        }
    }
    val vernierBlock: @Composable (Modifier) -> Unit = { m ->
        Column(m, verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Text("Vernier", style = SilicaTextStyles.body.copy(fontSize = 12.sp, fontWeight = FontWeight.Medium), color = colors.dieTextPrimary)
                Spacer(Modifier.size(8.dp))
                Text("98\u2013100% \u00B7 50\u00D7", style = SilicaTextStyles.microMono, color = colors.dieTextMuted)
                Spacer(Modifier.weight(1f))
                Text(String.format(Locale.US, "%.1f%%", percent), style = SilicaTextStyles.captionMono.copy(fontWeight = FontWeight.SemiBold), color = colors.accentBright)
            }
            VernierRulerCanvas(vernierFraction, Modifier.fillMaxWidth().height(24.dp))
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text("98", style = SilicaTextStyles.microMono, color = colors.dieTextMuted)
                Text("floor 99.0", style = SilicaTextStyles.microMono, color = colors.dieTextMuted)
                Text("goal 99.9", style = SilicaTextStyles.microMono, color = colors.accentBright)
            }
        }
    }
    BoxWithConstraints(
        Modifier.fillMaxWidth().background(Brush.verticalGradient(listOf(colors.diePanelTop, colors.diePanelBottom)))
            .padding(horizontal = 16.dp, vertical = 14.dp).semantics(mergeDescendants = true) { contentDescription = summary }
    ) {
        if (maxWidth >= 520.dp) {
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(18.dp)) {
                fullScaleBlock(Modifier.weight(0.38f))
                Box(Modifier.width(1.dp).height(54.dp).background(colors.dieDivider))
                vernierBlock(Modifier.weight(0.62f))
            }
        } else {
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                fullScaleBlock(Modifier.fillMaxWidth())
                HorizontalDivider(color = colors.dieDivider, thickness = 1.dp)
                vernierBlock(Modifier.fillMaxWidth())
            }
        }
    }
}

@Composable
private fun VernierRulerCanvas(fraction: Float, modifier: Modifier = Modifier) {
    val colors = LocalSilicaColors.current
    Canvas(modifier) {
        val w = max(1f, size.width)
        val baseY = 4.dp.toPx()
        drawLine(colors.textMuted, Offset(0f, baseY), Offset(w, baseY), 1.dp.toPx())
        val total = SiliconRoofMetrics.VERNIER_TICK_COUNT
        for (i in 0 until total) {
            val x = w * (i.toFloat() / (total - 1).toFloat())
            val (heightDp, color) = when {
                i == SiliconRoofMetrics.GOAL_TICK_INDEX -> 17f to colors.accentBright
                i == SiliconRoofMetrics.FLOOR_TICK_INDEX -> 14f to colors.roofVerified
                i % 20 == 0 -> 13f to colors.textPrimary
                i % 4 == 0 -> 8f to colors.textMuted
                else -> 4f to colors.lineStrong
            }
            drawLine(color, Offset(x, baseY), Offset(x, baseY + heightDp.dp.toPx()), 1.dp.toPx())
        }
        val clamped = fraction.coerceIn(0f, 1f)
        val markX = w * clamped
        drawLine(colors.euvCyan, Offset(markX, 0f), Offset(markX, size.height), 2.dp.toPx())
        if (clamped in 0.005f..0.995f) {
            val pad = 5.dp.toPx()
            val cx = markX.coerceIn(pad, w - pad)
            val half = 4.5.dp.toPx()
            drawPath(Path().apply {
                moveTo(cx - half, 0f)
                lineTo(cx + half, 0f)
                lineTo(cx, 5.5.dp.toPx())
                close()
            }, colors.euvCyan)
        }
    }
}

@Composable
private fun ReferenceFooter(metrics: SiliconRoofMetrics) {
    val colors = LocalSilicaColors.current
    Row(
        Modifier.fillMaxWidth().background(Brush.verticalGradient(listOf(colors.diePanelTop, colors.diePanelBottom))).padding(horizontal = 16.dp, vertical = 12.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(metrics.deviceName, style = SilicaTextStyles.captionMono, color = colors.dieTextSecondary)
        Text(metrics.dramReferenceGBs?.let { String.format(Locale.US, "DRAM roof %.1f GB/s", it) } ?: "Roof calibration required", style = SilicaTextStyles.captionMono, color = colors.dieTextMuted)
    }
}
