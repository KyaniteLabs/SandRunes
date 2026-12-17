package tech.kyanitelabs.sandrune.ui

import android.os.Build
import android.os.PowerManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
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
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.util.Locale
import kotlin.math.max
import kotlin.math.min

/**
 * Android compute backend selector for telemetry display.
 */
enum class AndroidBackendType(val label: String) {
    VULKAN_1_4("Vulkan 1.4"),
    NNAPI("NNAPI"),
    CPU("CPU")
}

/**
 * Evaluation verdict for the SandRunes 99.0% floor and 99.9% goal.
 */
enum class SiliconRoofVerdict(val label: String) {
    BELOW_FLOOR("Below floor"),
    FLOOR_CLEARED("Floor cleared"),
    GOAL_REACHED("Goal reached"),
    CACHE_ASSISTED("Effective *SLC"),
    ROOF_UNAVAILABLE("Roof unavailable")
}

/**
 * Pure telemetry model for the dual-scale Silicon Roof gauge (0-100% + 98-100% vernier).
 */
@Immutable
data class SiliconRoofMetrics(
    val deviceName: String,
    val kernelName: String,
    val backend: AndroidBackendType = AndroidBackendType.VULKAN_1_4,
    val roofPercent: Float?,
    val bandwidthGBs: Float?,
    val dramReferenceGBs: Float? = null,
    val tokensPerSecond: Float? = null,
    val isSLCCacheAssisted: Boolean = false,
    val thermalCelsius: Float? = null
) {
    val clampedFullFraction: Float
        get() = roofPercent?.let { max(0f, min(1f, it / 100f)) } ?: 0f

    val vernierFraction: Float
        get() = roofPercent?.let {
            val span = VERNIER_MAX_PERCENT - VERNIER_MIN_PERCENT
            max(0f, min(1f, (it - VERNIER_MIN_PERCENT) / span))
        } ?: 0f

    val marginAboveFloor: Float?
        get() = roofPercent?.let { it - FLOOR_PERCENT }

    val marginToGoal: Float?
        get() = roofPercent?.let { GOAL_PERCENT - it }

    val memoryPathBadge: String
        get() = if (isSLCCacheAssisted) "*SLC" else "DRAM"

    val verdict: SiliconRoofVerdict
        get() {
            if (isSLCCacheAssisted) return SiliconRoofVerdict.CACHE_ASSISTED
            val pct = roofPercent ?: return SiliconRoofVerdict.ROOF_UNAVAILABLE
            return when {
                pct >= GOAL_PERCENT -> SiliconRoofVerdict.GOAL_REACHED
                pct >= FLOOR_PERCENT -> SiliconRoofVerdict.FLOOR_CLEARED
                else -> SiliconRoofVerdict.BELOW_FLOOR
            }
        }

    fun buildRateSummaryLine(): String {
        val parts = mutableListOf<String>()
        bandwidthGBs?.let { parts.add(String.format(Locale.US, "%.1f GB/s", it)) }
        tokensPerSecond?.let { parts.add(String.format(Locale.US, "%.1f t/s", it)) }
        if (isSLCCacheAssisted) {
            parts.add("Effective *SLC")
        }
        parts.add(backend.label)
        return parts.joinToString(" \u00B7 ")
    }

    val accessibilitySummary: String
        get() = accessibilitySummary("unavailable")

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

/**
 * Flagship Silica Reticle v6.0 Silicon Roof Gauge with Chladni backdrop and 98-100% vernier scale.
 */
@Composable
fun SiliconRoofGauge(
    metrics: SiliconRoofMetrics,
    waveMode: ChladniMode,
    modifier: Modifier = Modifier
) {
    val colors = LocalSilicaColors.current
    val power = LocalContext.current.getSystemService(PowerManager::class.java)
    val thermal = if (Build.VERSION.SDK_INT >= 29 && power != null) {
        when (power.currentThermalStatus) {
            PowerManager.THERMAL_STATUS_NONE -> "Nominal"
            PowerManager.THERMAL_STATUS_LIGHT -> "Fair"
            PowerManager.THERMAL_STATUS_MODERATE -> "Warm"
            else -> "Thermal limit"
        }
    } else "unavailable"
    val shape = RoundedCornerShape(10.dp)

    Column(
        modifier = modifier
            .fillMaxWidth()
            .clip(shape)
            .background(colors.dieBackground)
            .border(1.dp, colors.borderHairline, shape)
    ) {
        Row(Modifier.fillMaxWidth().padding(10.dp).height(180.dp)) {
            Column(Modifier.weight(0.42f).clearAndSetSemantics {
                contentDescription = metrics.accessibilitySummary(thermal)
            }, horizontalAlignment = Alignment.CenterHorizontally) {
                Box(Modifier.fillMaxWidth().height(132.dp), contentAlignment = Alignment.Center) {
                    Canvas(Modifier.matchParentSize()) {
                        val r = size.minDimension * 0.39f
                        val origin = center - Offset(r, r)
                        val arc = Size(r*2, r*2)
                        val stroke = Stroke(r * 0.105f)
                        drawArc(colors.dieTrackFill, 135f, 270f, false, origin, arc, style = stroke)
                        drawArc(colors.accentCopper, 135f, 270f * metrics.clampedFullFraction,
                            false, origin, arc, style = stroke)
                        repeat(12) { i ->
                            val angle = Math.toRadians(135.0 + i * 270.0 / 11)
                            val axis = Offset(kotlin.math.cos(angle).toFloat(), kotlin.math.sin(angle).toFloat())
                            val end = if (i % 3 == 0) 1.22f else 1.16f
                            drawLine(colors.dieTextMuted, center + axis * (r*1.1f), center + axis * (r*end), 1.dp.toPx())
                        }
                    }
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Text(metrics.roofPercent?.let { String.format(Locale.US, "%.1f%%", it) } ?: "--%",
                            style = SilicaTextStyles.telemetryValue, color = colors.textPrimary)
                        Text(metrics.bandwidthGBs?.let { String.format(Locale.US, "%.1f GB/s", it) } ?: "-- GB/s",
                            style = SilicaTextStyles.microMono, color = colors.roofVerified)
                    }
                }
                Text(metrics.memoryPathBadge, style = SilicaTextStyles.captionMono, color = colors.euvCyan)
                Text(metrics.verdict.label, style = SilicaTextStyles.microMono, color = colors.textMuted)
                metrics.tokensPerSecond?.let {
                    Text(String.format(Locale.US, "%.1f t/s", it), style = SilicaTextStyles.microMono,
                        color = colors.roofVerified)
                }
            }
            Canvas(Modifier.weight(0.16f).height(132.dp)) {
                repeat(6) { i ->
                    val tint = if (i % 2 == 0) colors.euvCyan else colors.accentCopper
                    val y = size.height * (i + 1) / 7
                    val d = min(5.dp.toPx(), size.width / 4)
                    val end = y + if (i % 2 == 0) -d else d
                    val path = Path().apply {
                        moveTo(0f, y)
                        lineTo(center.x - d/2, y)
                        lineTo(center.x + d/2, end)
                        lineTo(size.width, end)
                    }
                    drawPath(path, tint.copy(alpha = 0.55f), style = Stroke(1.dp.toPx()))
                    drawCircle(tint, 2.dp.toPx(), Offset(0f, y))
                    drawCircle(tint, 2.dp.toPx(), Offset(size.width, end))
                }
            }
            ChladniWaveCanvas(waveMode, Modifier.weight(0.42f))
        }
        HorizontalDivider(color = colors.dieDivider, thickness = 1.dp)

        val pct = metrics.roofPercent
        if (pct != null) {
            DualScaleFooter(metrics = metrics, percent = pct)
        } else {
            ReferenceFooter(metrics = metrics)
        }
    }
}

@Composable
private fun DualScaleFooter(
    metrics: SiliconRoofMetrics,
    percent: Float
) {
    val colors = LocalSilicaColors.current
    val summary = String.format(
        Locale.US,
        "Memory roof %.1f percent. Full scale 0 to 100 percent. Magnified vernier 98 to 100 percent. Floor 99.0 percent. Goal 99.9 percent.",
        percent
    )

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(
                Brush.verticalGradient(
                    listOf(colors.diePanelTop, colors.diePanelBottom)
                )
            )
            .padding(horizontal = 16.dp, vertical = 14.dp)
            .semantics(mergeDescendants = true) {
                contentDescription = summary
            },
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        // Full 0-100% segmented bar.
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Text(
                text = "Full scale",
                style = SilicaTextStyles.body.copy(fontSize = 12.sp, fontWeight = FontWeight.Medium),
                color = colors.dieTextPrimary
            )
            Text(
                text = "0\u2013100%",
                style = SilicaTextStyles.microMono,
                color = colors.dieTextMuted
            )
            Canvas(
                modifier = Modifier
                    .weight(1f)
                    .height(6.dp)
            ) {
                val r = CornerRadius(2.dp.toPx(), 2.dp.toPx())
                drawRoundRect(color = colors.dieTrackFill, cornerRadius = r)
                drawRoundRect(
                    brush = Brush.horizontalGradient(
                        listOf(colors.accentCopper, colors.accentBright)
                    ),
                    size = Size(size.width * metrics.clampedFullFraction, size.height),
                    cornerRadius = r
                )
                for (step in 1 until 20) {
                    val x = size.width * (step / 20f)
                    drawLine(
                        color = colors.onAccent,
                        start = Offset(x, 0f),
                        end = Offset(x, size.height),
                        strokeWidth = 1.2f
                    )
                }
            }
        }

        HorizontalDivider(color = colors.dieDivider, thickness = 1.dp)

        // Magnified 98-100% (50x) Vernier ruler.
        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "Vernier",
                    style = SilicaTextStyles.body.copy(fontSize = 12.sp, fontWeight = FontWeight.Medium),
                    color = colors.dieTextPrimary
                )
                Spacer(modifier = Modifier.size(8.dp))
                Text(
                    text = "98\u2013100% \u00B7 50\u00D7",
                    style = SilicaTextStyles.microMono,
                    color = colors.dieTextMuted
                )
                Spacer(modifier = Modifier.weight(1f))
                Text(
                    text = String.format(Locale.US, "%.1f%%", percent),
                    style = SilicaTextStyles.captionMono.copy(fontWeight = FontWeight.SemiBold),
                    color = colors.accentBright
                )
            }

            VernierRulerCanvas(
                fraction = metrics.vernierFraction,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(24.dp)
            )

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text("98", style = SilicaTextStyles.microMono, color = colors.dieTextMuted)
                Text("floor 99.0", style = SilicaTextStyles.microMono, color = colors.dieTextMuted)
                Text("goal 99.9", style = SilicaTextStyles.microMono, color = colors.accentBright)
            }
        }
    }
}

@Composable
private fun VernierRulerCanvas(
    fraction: Float,
    modifier: Modifier = Modifier
) {
    val colors = LocalSilicaColors.current
    Canvas(modifier = modifier) {
        val w = max(1f, size.width)
        val baselineY = 4.dp.toPx()

        drawLine(
            color = colors.textMuted,
            start = Offset(0f, baselineY),
            end = Offset(w, baselineY),
            strokeWidth = 1.dp.toPx()
        )

        val total = SiliconRoofMetrics.VERNIER_TICK_COUNT
        for (i in 0 until total) {
            val x = w * (i.toFloat() / (total - 1).toFloat())
            val tickHeightDp: Float
            val tickColor: Color

            when {
                i == SiliconRoofMetrics.GOAL_TICK_INDEX -> {
                    tickHeightDp = 17f
                    tickColor = colors.accentBright
                }
                i == SiliconRoofMetrics.FLOOR_TICK_INDEX -> {
                    tickHeightDp = 14f
                    tickColor = colors.roofVerified
                }
                i % 20 == 0 -> {
                    tickHeightDp = 13f
                    tickColor = colors.textPrimary
                }
                i % 4 == 0 -> {
                    tickHeightDp = 8f
                    tickColor = colors.textMuted
                }
                else -> {
                    tickHeightDp = 4f
                    tickColor = colors.lineStrong
                }
            }

            drawLine(
                color = tickColor,
                start = Offset(x, baselineY),
                end = Offset(x, baselineY + tickHeightDp.dp.toPx()),
                strokeWidth = 1.dp.toPx()
            )
        }

        val clamped = max(0f, min(1f, fraction))
        val markX = w * clamped
        drawLine(
            color = colors.accentCopper,
            start = Offset(markX, 0f),
            end = Offset(markX, size.height),
            strokeWidth = 2.dp.toPx()
        )

        if (clamped > 0.005f && clamped < 0.995f) {
            val pad = 5.dp.toPx()
            val cx = max(pad, min(w - pad, markX))
            val half = 4.5.dp.toPx()
            val tipY = 5.5.dp.toPx()
            val chevron = Path().apply {
                moveTo(cx - half, 0f)
                lineTo(cx + half, 0f)
                lineTo(cx, tipY)
                close()
            }
            drawPath(path = chevron, color = colors.accentCopper)
        }
    }
}

@Composable
private fun ReferenceFooter(metrics: SiliconRoofMetrics) {
    val colors = LocalSilicaColors.current
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .background(
                Brush.verticalGradient(
                    listOf(colors.diePanelTop, colors.diePanelBottom)
                )
            )
            .padding(horizontal = 16.dp, vertical = 12.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            text = metrics.deviceName,
            style = SilicaTextStyles.captionMono,
            color = colors.dieTextSecondary
        )
        Text(
            text = metrics.dramReferenceGBs?.let {
                String.format(Locale.US, "DRAM roof %.1f GB/s", it)
            } ?: "Roof calibration required",
            style = SilicaTextStyles.captionMono,
            color = colors.dieTextMuted
        )
    }
}
