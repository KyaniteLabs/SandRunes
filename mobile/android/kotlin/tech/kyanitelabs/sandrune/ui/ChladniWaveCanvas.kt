package tech.kyanitelabs.sandrune.ui

import android.content.Context
import android.provider.Settings
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.unit.dp
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * Harmonic eigenmode `(m, n)` for the Chladni standing-wave indicator.
 */
@Immutable
data class ChladniMode(val m: Int, val n: Int) {
    val label: String
        get() = "($m,$n)"

    companion object {
        val canonicalModes: List<ChladniMode> = listOf(
            ChladniMode(2, 3),
            ChladniMode(3, 5),
            ChladniMode(4, 5),
            ChladniMode(3, 7)
        )

        fun modeAt(index: Int): ChladniMode {
            val count = canonicalModes.size
            val safeIndex = ((index % count) + count) % count
            return canonicalModes[safeIndex]
        }
    }
}

/**
 * Pure Chladni standing-wave field math matching iOS ChladniFieldMath 1:1.
 */
object ChladniFieldMath {
    const val STATIC_PHASE: Float = 0.65f

    fun amplitude(nx: Float, ny: Float, mode: ChladniMode, phase: Float): Float {
        val pi = PI.toFloat()
        val m = mode.m.toFloat()
        val n = mode.n.toFloat()
        val termA = cos(m * pi * nx * 0.5f + phase * 0.18f) * cos(n * pi * ny * 0.5f)
        val termB = cos(n * pi * nx * 0.5f - phase * 0.14f) * cos(m * pi * ny * 0.5f)
        return abs(termA - termB)
    }

    fun carrierOffset(nx: Float, mode: ChladniMode, phase: Float): Float {
        val pi = PI.toFloat()
        val env = 0.52f + 0.48f * cos(nx * 1.35f)
        val primary = sin(nx * pi * mode.m.toFloat() + phase) * 0.32f
        val harmonic = cos(nx * pi * (mode.n.toFloat() * 0.5f) - phase * 0.7f) * 0.18f
        return (primary + harmonic) * env
    }

    fun nodalTolerance(roofPercent: Float?): Float {
        val pct = roofPercent ?: 98.6f
        val lock = max(0f, min(1f, (pct - 90f) / 10f))
        return 0.22f - lock * 0.05f
    }
}

/**
 * Reads Android's system reduced-motion setting (`ANIMATOR_DURATION_SCALE == 0`).
 */
fun isReducedMotionEnabled(context: Context): Boolean {
    return runCatching {
        val scale = Settings.Global.getFloat(
            context.contentResolver,
            Settings.Global.ANIMATOR_DURATION_SCALE,
            1.0f
        )
        scale <= 0.0f
    }.getOrDefault(false)
}

/**
 * Interactive Chladni standing-wave Canvas with tap-to-cycle modes and reduced-motion fallback.
 */
@Composable
fun ChladniWaveCanvas(
    modeIndex: Int,
    onCycleMode: () -> Unit,
    modifier: Modifier = Modifier,
    roofPercent: Float? = null,
    isInteractive: Boolean = true,
    reducedMotionOverride: Boolean? = null
) {
    val context = LocalContext.current
    val haptic = LocalHapticFeedback.current
    val reduceMotion = reducedMotionOverride ?: remember(context) { isReducedMotionEnabled(context) }
    val activeMode = ChladniMode.modeAt(modeIndex)

    var phase by remember { mutableFloatStateOf(ChladniFieldMath.STATIC_PHASE) }

    LaunchedEffect(reduceMotion) {
        if (reduceMotion) {
            phase = ChladniFieldMath.STATIC_PHASE
            return@LaunchedEffect
        }
        var startNanos = 0L
        while (true) {
            withFrameNanos { frameTimeNanos ->
                if (startNanos == 0L) {
                    startNanos = frameTimeNanos
                }
                val elapsedSeconds = (frameTimeNanos - startNanos) / 1_000_000_000f
                phase = elapsedSeconds * 1.1f
            }
        }
    }

    val interactiveModifier = if (isInteractive) {
        modifier
            .semantics {
                contentDescription = "Standing wave indicator. Tap to cycle Chladni mode."
                stateDescription = "Mode ${activeMode.label}"
                role = Role.Button
            }
            .clickable {
                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                onCycleMode()
            }
    } else {
        modifier.semantics {
            contentDescription = "Standing wave indicator"
            stateDescription = "Mode ${activeMode.label}"
        }
    }

    Box(modifier = interactiveModifier) {
        Canvas(modifier = Modifier.fillMaxSize()) {
            drawChladniField(
                mode = activeMode,
                phase = if (reduceMotion) ChladniFieldMath.STATIC_PHASE else phase,
                roofPercent = roofPercent
            )
        }

        if (isInteractive) {
            Row(
                modifier = Modifier
                    .align(Alignment.BottomEnd)
                    .padding(10.dp)
                    .clip(RoundedCornerShape(999.dp))
                    .background(Color(0xB818120D))
                    .border(1.dp, Color(0x4DFBD8A4), RoundedCornerShape(999.dp))
                    .padding(horizontal = 9.dp, vertical = 4.dp),
                horizontalArrangement = Arrangement.spacedBy(5.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "MODE ${activeMode.label}",
                    style = SilicaTextStyles.microMono,
                    color = Color(0xFFFFD6A8)
                )
            }
        }
    }
}

private fun DrawScope.drawChladniField(
    mode: ChladniMode,
    phase: Float,
    roofPercent: Float?
) {
    val w = max(1f, size.width)
    val h = max(1f, size.height)

    // Obsidian silicon substrate background.
    drawRect(color = Color(0xFF0E0F10))

    // Warm copper radial glow centered on the right die face.
    val glowCenter = Offset(w * 0.72f, h * 0.48f)
    val glowRadius = max(w * 0.48f, h * 0.85f)
    drawRect(
        brush = Brush.radialGradient(
            colors = listOf(
                Color(0x3DD48454),
                Color(0x1A7A3D1B),
                Color(0x000E0F10)
            ),
            center = glowCenter,
            radius = glowRadius
        )
    )

    // Perspective silicon die framing lines.
    drawSiliconDieOutline(w, h)

    // Chladni standing-wave dot-matrix + traveling harmonic carrier ribbon.
    val tol = ChladniFieldMath.nodalTolerance(roofPercent)
    val cols = max(24, min(56, (w / 14f).toInt()))
    val rows = max(14, min(26, (h / 14f).toInt()))
    val stepX = w / cols.toFloat()
    val stepY = h / rows.toFloat()
    val baseRadius = max(1.6f, min(3.4f, min(stepX, stepY) * 0.22f))

    for (col in 0 until cols) {
        val nx = (col.toFloat() / max(1, cols - 1).toFloat()) * 2f - 1f
        val carrier = ChladniFieldMath.carrierOffset(nx, mode, phase)
        val ribbonRow = rows * 0.5f + carrier * rows * 0.34f
        val xPos = (col + 0.5f) * stepX
        val horizontalMask = max(0.18f, min(1f, (xPos / w - 0.16f) / 0.34f))

        for (row in 0 until rows) {
            val ny = (row.toFloat() / max(1, rows - 1).toFloat()) * 2f - 1f
            val yPos = (row + 0.5f) * stepY
            val amp = ChladniFieldMath.amplitude(nx, ny, mode, phase)
            val ribDist = abs(row.toFloat() - ribbonRow)

            if (ribDist < 0.72f) {
                drawCircle(
                    color = Color(0xFFFFCB8B).copy(alpha = 0.90f * horizontalMask),
                    radius = baseRadius * 1.15f,
                    center = Offset(xPos, yPos)
                )
            } else if (amp < tol) {
                val lum = 1f - (amp / tol)
                val alpha = (if (lum > 0.62f) 0.84f else (0.24f + lum * 0.46f)) * horizontalMask
                val dotColor = if (lum > 0.62f) {
                    Color(0xFFF09A4A).copy(alpha = alpha)
                } else {
                    Color(0xFFBA682C).copy(alpha = alpha)
                }
                drawCircle(
                    color = dotColor,
                    radius = if (lum > 0.62f) baseRadius else baseRadius * 0.82f,
                    center = Offset(xPos, yPos)
                )
            } else if ((col % 4 == 0) && (row % 4 == 0)) {
                drawCircle(
                    color = Color(0xFF9B8C7C).copy(alpha = 0.14f * horizontalMask),
                    radius = baseRadius * 0.55f,
                    center = Offset(xPos, yPos)
                )
            }
        }
    }

    // Left legibility scrim for dominant telemetry reading.
    drawRect(
        brush = Brush.horizontalGradient(
            0.0f to Color(0xF50E0F10),
            0.34f to Color(0xE00E0F10),
            0.62f to Color(0x000E0F10),
            1.0f to Color(0x240E0F10)
        )
    )
}

private fun DrawScope.drawSiliconDieOutline(w: Float, h: Float) {
    val cx = w * 0.74f
    val cy = h * 0.50f
    val halfW = min(w * 0.24f, h * 0.62f)
    val halfH = halfW * 0.54f

    val outer = Path().apply {
        moveTo(cx, cy - halfH)
        lineTo(cx + halfW, cy)
        lineTo(cx, cy + halfH)
        lineTo(cx - halfW, cy)
        close()
    }
    drawPath(
        path = outer,
        color = Color(0x47D48454),
        style = Stroke(width = 1.5f)
    )

    val scale = 0.84f
    val inner = Path().apply {
        moveTo(cx, cy - halfH * scale)
        lineTo(cx + halfW * scale, cy)
        lineTo(cx, cy + halfH * scale)
        lineTo(cx - halfW * scale, cy)
        close()
    }
    drawPath(
        path = inner,
        color = Color(0x24FFD49B),
        style = Stroke(width = 1.0f)
    )
}
