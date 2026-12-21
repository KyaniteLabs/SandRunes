package tech.kyanitelabs.sandrune.ui

import android.content.Context
import android.database.ContentObserver
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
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
import kotlin.random.Random
import kotlinx.coroutines.delay

/**
 * Harmonic eigenmode `(m, n)` for the Chladni standing-wave indicator.
 */
@Immutable
data class ChladniMode(val m: Int, val n: Int) {
    val label: String
        get() = "($m,$n)"

    companion object {
        fun live(
            roofPct: Float?,
            thinkingActive: Boolean,
            streamingActive: Boolean,
            voiceListening: Boolean
        ): ChladniMode = when {
            voiceListening -> ChladniMode(3, 7)
            thinkingActive -> ChladniMode(3, 5)
            streamingActive -> ChladniMode(4, 5)
            roofPct != null && roofPct >= SiliconRoofMetrics.GOAL_PERCENT -> ChladniMode(4, 5)
            roofPct != null && roofPct >= SiliconRoofMetrics.FLOOR_PERCENT -> ChladniMode(3, 5)
            else -> ChladniMode(2, 3)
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

@Composable
internal fun systemReduceMotion(): Boolean {
    val context = LocalContext.current
    var reduced by remember(context) { mutableStateOf(isReducedMotionEnabled(context)) }
    DisposableEffect(context) {
        val observer = object : ContentObserver(Handler(Looper.getMainLooper())) {
            override fun onChange(selfChange: Boolean) {
                reduced = isReducedMotionEnabled(context)
            }
        }
        val uri = Settings.Global.getUriFor(Settings.Global.ANIMATOR_DURATION_SCALE)
        context.contentResolver.registerContentObserver(uri, false, observer)
        reduced = isReducedMotionEnabled(context)
        onDispose { context.contentResolver.unregisterContentObserver(observer) }
    }
    return reduced
}

/**
 * Interactive Chladni standing-wave Canvas with tap-to-pause motion and reduced-motion fallback.
 */
@Composable
fun ChladniWaveCanvas(
    mode: ChladniMode,
    modifier: Modifier = Modifier,
    isInteractive: Boolean = true,
    reducedMotionOverride: Boolean? = null
) {
    val haptic = LocalHapticFeedback.current
    val reduceMotion = reducedMotionOverride ?: systemReduceMotion()
    val colors = LocalSilicaColors.current
    var frozenM by rememberSaveable { mutableIntStateOf(-1) }
    var frozenN by rememberSaveable { mutableIntStateOf(-1) }
    val frozenMode = if (frozenM > 0 && frozenN > 0) ChladniMode(frozenM, frozenN) else null
    val paused = frozenMode != null
    val activeMode = frozenMode ?: mode
    val togglePause = {
        if (paused) {
            frozenM = -1
            frozenN = -1
        } else {
            frozenM = mode.m
            frozenN = mode.n
        }
    }
    val grains = remember { SandPlate(activeMode) }
    var frame by remember { mutableFloatStateOf(0f) }
    LaunchedEffect(activeMode, reduceMotion, isInteractive) {
        if (reduceMotion || !isInteractive) {
            repeat(14) { grains.step(activeMode) }
            frame++
        }
    }
    androidx.compose.runtime.key(activeMode, paused, isInteractive) {
        LaunchedEffect(reduceMotion, isInteractive) {
            if (reduceMotion || paused || !isInteractive) return@LaunchedEffect
            // Finite 6.0s damped settling (150 ticks x 40ms) -> 0% idle battery drain once settled.
            repeat(150) { stepIdx ->
                delay(40)
                val damp = max(0f, 1f - stepIdx / 150f)
                grains.step(activeMode, damp)
                frame++
            }
        }
    }
    Column(modifier, horizontalAlignment = Alignment.CenterHorizontally) {
        val tap = if (isInteractive && !reduceMotion) Modifier.clickable(
            role = Role.Button, onClickLabel = if (paused) "Resume motion" else "Pause motion"
        ) {
            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
            togglePause()
        } else Modifier
        Canvas(Modifier.weight(1f).fillMaxWidth().then(tap).semantics {
            contentDescription = "Chladni plate"
            stateDescription = "Mode " + activeMode.label + if (reduceMotion || !isInteractive) ", static" else if (paused) ", paused" else ", running"
        }) {
            val tickVal = frame // Subscribe to simulation ticks in the draw phase.
            val side = size.minDimension
            val origin = center - Offset(side / 2, side / 2)
            val square = Size(side, side)
            drawRect(colors.dieBackground, origin, square)

            // Etched wafer lithography reticle grid (minor + major pitch).
            val minorStep = max(12.dp.toPx(), side / 12f)
            var stepIdx = 1
            var pos = minorStep
            while (pos < side) {
                val isMajor = (stepIdx % 3 == 0)
                val gridColor = if (isMajor) colors.lineStrong.copy(alpha = 0.42f) else colors.dieDivider.copy(alpha = 0.45f)
                val gridWidth = if (isMajor) 0.9.dp.toPx() else 0.6.dp.toPx()
                drawLine(gridColor, Offset(origin.x + pos, origin.y), Offset(origin.x + pos, origin.y + side), gridWidth)
                drawLine(gridColor, Offset(origin.x, origin.y + pos), Offset(origin.x + side, origin.y + pos), gridWidth)
                pos += minorStep
                stepIdx++
            }

            // Outer wafer frame + L-bracket EUV cyan optical corner fiducials.
            drawRect(colors.lineStrong, origin, square, style = Stroke(1.dp.toPx()))
            val fid = min(10.dp.toPx(), side * 0.08f)
            val fidStroke = 1.4.dp.toPx()
            drawLine(colors.euvCyan, Offset(origin.x, origin.y + fid), Offset(origin.x, origin.y), fidStroke)
            drawLine(colors.euvCyan, Offset(origin.x, origin.y), Offset(origin.x + fid, origin.y), fidStroke)
            drawLine(colors.euvCyan, Offset(origin.x + side - fid, origin.y), Offset(origin.x + side, origin.y), fidStroke)
            drawLine(colors.euvCyan, Offset(origin.x + side, origin.y), Offset(origin.x + side, origin.y + fid), fidStroke)
            drawLine(colors.euvCyan, Offset(origin.x, origin.y + side - fid), Offset(origin.x, origin.y + side), fidStroke)
            drawLine(colors.euvCyan, Offset(origin.x, origin.y + side), Offset(origin.x + fid, origin.y + side), fidStroke)
            drawLine(colors.euvCyan, Offset(origin.x + side - fid, origin.y + side), Offset(origin.x + side, origin.y + side), fidStroke)
            drawLine(colors.euvCyan, Offset(origin.x + side, origin.y + side), Offset(origin.x + side, origin.y + side - fid), fidStroke)

            val buzzColor = (if (colors.isDark) colors.accentCopper else colors.duneOchre).copy(alpha = 0.45f)
            val quartz = (if (colors.isDark) colors.sandGold else colors.accentCopper).copy(alpha = 0.88f)
            val ridgeCore = if (colors.isDark) colors.duneCream else colors.dieTextPrimary
            val glintColor = if (colors.isDark) colors.euvCyan.copy(alpha = 0.85f) else colors.euvCyan
            val phase = if (reduceMotion) ChladniFieldMath.STATIC_PHASE else tickVal * 0.62f
            val halfSide = side * 0.48f

            for (i in grains.x.indices) {
                val e = grains.energy[i]
                val vib = if (!paused && !reduceMotion && e > 0.14f) {
                    sin(phase + i * 0.37f) * min(0.018f, e * 0.012f) * side
                } else 0f
                val point = Offset(center.x + halfSide * grains.x[i], center.y + halfSide * grains.y[i] + vib)
                when {
                    e > 0.24f -> drawCircle(buzzColor, side * 0.0034f, point)
                    e > 0.08f -> drawCircle(quartz, side * 0.0046f, point)
                    i % 7 == 0 -> drawCircle(glintColor, side * 0.0054f, point)
                    else -> drawCircle(ridgeCore, side * 0.0054f, point)
                }
            }
        }
        if (isInteractive && !reduceMotion) {
            TextButton(onClick = togglePause, modifier = Modifier.heightIn(min = 48.dp)) {
                Text((if (paused) "Resume " else "Pause ") + activeMode.label, style = SilicaTextStyles.microMono, color = colors.euvCyan)
            }
        } else {
            Text(activeMode.label, Modifier.heightIn(min = 48.dp), color = colors.euvCyan)
        }
    }
}

private class SandPlate(mode: ChladniMode) {
    private fun noise() = Random.nextFloat() * 2f - 1f
    val x = FloatArray(5500) { noise() }
    val y = FloatArray(x.size) { noise() }
    val energy = FloatArray(x.size) { 0.5f }

    init { repeat(14) { step(mode) } }

    fun step(mode: ChladniMode, damping: Float = 1f) {
        val m = PI.toFloat() * mode.m
        val n = PI.toFloat() * mode.n
        for (i in x.indices) {
            val u = x[i]
            val v = y[i]
            val z = cos(m*u)*cos(n*v) - cos(n*u)*cos(m*v)
            val gu = -m*sin(m*u)*cos(n*v) + n*sin(n*u)*cos(m*v)
            val gv = -n*cos(m*u)*sin(n*v) + m*cos(n*u)*sin(m*v)
            // Orthogonal projection regularized at stationary points.
            val drift = -0.42f * z / (gu*gu + gv*gv + 0.55f)
            val kick = (0.044f * abs(z) + 0.002f) * damping
            x[i] = reflect(u + gu*drift + noise()*kick)
            y[i] = reflect(v + gv*drift + noise()*kick)
            energy[i] = abs(z) * damping
        }
    }

    private fun reflect(a: Float) = if (abs(a) > 0.985f) kotlin.math.sign(a) * (1.97f - abs(a)) else a
}
