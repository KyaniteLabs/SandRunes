package tech.kyanitelabs.sandrune.ui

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
import androidx.compose.foundation.shape.CircleShape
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

    fun buildAccessibilitySummary(): String {
        val pathText = if (isSLCCacheAssisted) {
            "System-level cache assisted."
        } else {
            "Direct DRAM path."
        }
        val pct = roofPercent
        return if (pct != null) {
            val pctStr = String.format(Locale.US, "%.1f", pct)
            val bwStr = bandwidthGBs?.let { String.format(Locale.US, ", %.1f gigabytes per second", it) } ?: ""
            val tpsStr = tokensPerSecond?.let { String.format(Locale.US, ", %.1f tokens per second", it) } ?: ""
            "Memory roof $pctStr percent on $deviceName $kernelName using ${backend.label}$bwStr$tpsStr. $pathText Full range 0 to 100 percent. Magnified vernier 98 to 100 percent. Floor 99.0 percent. Goal 99.9 percent."
        } else {
            val bwStr = bandwidthGBs?.let { String.format(Locale.US, "%.1f gigabytes per second", it) } ?: "unavailable"
            "Bandwidth $bwStr on $deviceName $kernelName using ${backend.label}. $pathText"
        }
    }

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
 * Flagship Silica Reticle v4.1 Silicon Roof Gauge with Chladni backdrop and 98-100% vernier scale.
 */
@Composable
fun SiliconRoofGauge(
    metrics: SiliconRoofMetrics,
    waveModeIndex: Int,
    onCycleWaveMode: () -> Unit,
    modifier: Modifier = Modifier
) {
    val colors = LocalSilicaColors.current
    val shape = RoundedCornerShape(14.dp)

    Column(
        modifier = modifier
            .fillMaxWidth()
            .clip(shape)
            .background(colors.dieBackground)
            .border(1.dp, colors.borderHairline, shape)
    ) {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(178.dp)
        ) {
            ChladniWaveCanvas(
                modeIndex = waveModeIndex,
                onCycleMode = onCycleWaveMode,
                roofPercent = metrics.roofPercent,
                isInteractive = true,
                modifier = Modifier.matchParentSize()
            )

            ReadingOverlay(
                metrics = metrics,
                modifier = Modifier
                    .align(Alignment.CenterStart)
                    .padding(horizontal = 16.dp, vertical = 14.dp)
            )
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
private fun ReadingOverlay(
    metrics: SiliconRoofMetrics,
    modifier: Modifier = Modifier
) {
    val colors = LocalSilicaColors.current
    val dotColor = when (metrics.verdict) {
        SiliconRoofVerdict.GOAL_REACHED,
        SiliconRoofVerdict.FLOOR_CLEARED -> Color(0xFF39B980)
        SiliconRoofVerdict.CACHE_ASSISTED -> Color(0xFFE2A441)
        SiliconRoofVerdict.BELOW_FLOOR,
        SiliconRoofVerdict.ROOF_UNAVAILABLE -> Color(0xFFFF994C)
    }

    Column(
        modifier = modifier.semantics(mergeDescendants = true) {
            contentDescription = metrics.buildAccessibilitySummary()
        },
        verticalArrangement = Arrangement.spacedBy(5.dp)
    ) {
        Row(
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Box(
                modifier = Modifier
                    .size(7.dp)
                    .clip(CircleShape)
                    .background(dotColor)
            )

            Text(
                text = if (metrics.roofPercent != null) "MEMORY ROOF" else "BANDWIDTH",
                style = SilicaTextStyles.microMono,
                color = colors.dieTextSecondary
            )

            MemoryPathPill(isSLCCacheAssisted = metrics.isSLCCacheAssisted)

            metrics.thermalCelsius?.let { tempC ->
                Text(
                    text = String.format(Locale.US, "%.0f C", tempC),
                    style = SilicaTextStyles.microMono,
                    color = if (tempC >= 48f) Color(0xFFE2A441) else colors.dieTextMuted,
                    modifier = Modifier
                        .clip(RoundedCornerShape(999.dp))
                        .background(Color(0x14FFFFFF))
                        .padding(horizontal = 6.dp, vertical = 2.dp)
                )
            }
        }

        Row(
            verticalAlignment = Alignment.Bottom,
            horizontalArrangement = Arrangement.spacedBy(4.dp)
        ) {
            val pct = metrics.roofPercent
            val bw = metrics.bandwidthGBs
            if (pct != null) {
                Text(
                    text = String.format(Locale.US, "%.1f", pct),
                    style = SilicaTextStyles.heroReading,
                    color = colors.dieTextPrimary
                )
                Text(
                    text = "%",
                    style = SilicaTextStyles.telemetryValue.copy(fontSize = 20.sp),
                    color = Color(0xFFF5A15E),
                    modifier = Modifier.padding(bottom = 6.dp)
                )
            } else if (bw != null) {
                Text(
                    text = String.format(Locale.US, "%.1f", bw),
                    style = SilicaTextStyles.bandwidthReading,
                    color = colors.dieTextPrimary
                )
                Text(
                    text = "GB/s",
                    style = SilicaTextStyles.telemetryMono.copy(fontSize = 15.sp),
                    color = Color(0xFFF5A15E),
                    modifier = Modifier.padding(bottom = 6.dp)
                )
            } else {
                Text(
                    text = "--",
                    style = SilicaTextStyles.heroReading,
                    color = colors.dieTextMuted
                )
            }
        }

        Text(
            text = "${metrics.deviceName} \u00B7 ${metrics.kernelName}",
            style = SilicaTextStyles.captionMono,
            color = colors.dieTextSecondary
        )

        Text(
            text = metrics.buildRateSummaryLine(),
            style = SilicaTextStyles.microMono,
            color = colors.dieTextMuted
        )
    }
}

@Composable
private fun MemoryPathPill(isSLCCacheAssisted: Boolean) {
    val tint = if (isSLCCacheAssisted) Color(0xFFE2A441) else Color(0xFF39B980)
    val label = if (isSLCCacheAssisted) "*SLC" else "DRAM"
    Text(
        text = label,
        style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.SemiBold),
        color = tint,
        modifier = Modifier
            .clip(RoundedCornerShape(999.dp))
            .background(tint.copy(alpha = 0.16f))
            .border(0.8.dp, tint.copy(alpha = 0.45f), RoundedCornerShape(999.dp))
            .padding(horizontal = 7.dp, vertical = 2.dp)
    )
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
                        listOf(Color(0xFFB9612F), Color(0xFFFFB772))
                    ),
                    size = Size(size.width * metrics.clampedFullFraction, size.height),
                    cornerRadius = r
                )
                for (step in 1 until 20) {
                    val x = size.width * (step / 20f)
                    drawLine(
                        color = Color(0xFF171718),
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
                    color = Color(0xFFFFB46D)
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
                Text("goal 99.9", style = SilicaTextStyles.microMono, color = Color(0xFFFFC18C))
            }
        }
    }
}

@Composable
private fun VernierRulerCanvas(
    fraction: Float,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier) {
        val w = max(1f, size.width)
        val baselineY = 4.dp.toPx()

        drawLine(
            color = Color(0xFFB1A99C),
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
                    tickColor = Color(0xFFFFAD67)
                }
                i == SiliconRoofMetrics.FLOOR_TICK_INDEX -> {
                    tickHeightDp = 14f
                    tickColor = Color(0xFF39B980)
                }
                i % 20 == 0 -> {
                    tickHeightDp = 13f
                    tickColor = Color(0xFFF0EDE6)
                }
                i % 4 == 0 -> {
                    tickHeightDp = 8f
                    tickColor = Color(0xFFB6B0A7)
                }
                else -> {
                    tickHeightDp = 4f
                    tickColor = Color(0xFF77746E)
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
            color = Color(0xFFFFA05A),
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
            drawPath(path = chevron, color = Color(0xFFFFAB63))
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
