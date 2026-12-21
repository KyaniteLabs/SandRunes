package tech.kyanitelabs.sandrune.ui

import android.provider.Settings
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableDoubleStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.delay
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * Appearance override for the Pale Silica Dunes & Kyanite Photolithography v6.2 Android visual system.
 */
enum class SilicaThemeMode(val displayName: String) {
    SYSTEM("System"),
    DARK("Dark"),
    LIGHT("Light")
}

/**
 * Canonical Pale Silica Dunes & Kyanite Photolithography v6.2 hex tokens mirrored 1:1 with iOS SilicaTheme.swift.
 */
object SilicaHexTokens {
    const val DARK_BACKGROUND = "#0B0E12"
    const val DARK_SURFACE = "#11161D"
    const val DARK_SURFACE_HI = "#18202A"
    const val DARK_SURFACE_WELL = "#070A0D"
    const val DARK_TEXT_PRIMARY = "#F4EFE2"
    const val DARK_TEXT_MUTED = "#AAB6C2"
    const val DARK_BORDER_HAIRLINE = "#212C38"
    const val DARK_LINE_STRONG = "#344659"
    const val DARK_ACCENT_COPPER = "#EADBB8"
    const val DARK_ACCENT_BRIGHT = "#DFC896"
    const val DARK_SAND_GOLD = "#DFC896"
    const val DARK_EUV_CYAN = "#4BC2D6"
    const val DARK_ROOF_VERIFIED = "#56D6B4"
    const val DARK_CRITICAL_RED = "#F26B7A"
    const val DARK_ON_ACCENT = "#0B0E12"
    const val DARK_TEXT_SECONDARY = "#AAB6C2"
    const val DARK_DIE_BACKGROUND = "#070A0D"
    const val DARK_DIE_TEXT_PRIMARY = "#F4EFE2"
    const val DARK_DIE_TEXT_SECONDARY = "#AAB6C2"
    const val DARK_DIE_TEXT_MUTED = "#AAB6C2"
    const val DARK_DIE_PANEL_TOP = "#18202A"
    const val DARK_DIE_PANEL_BOTTOM = "#070A0D"
    const val DARK_DIE_DIVIDER = "#212C38"
    const val DARK_DIE_TRACK_FILL = "#344659"
    const val DARK_SLC_AMBER = "#DFC896"
    const val DARK_SLC_BADGE_TEXT = "#DFC896"
    const val DARK_DUNE_CREAM = "#EADBB8"
    const val DARK_DUNE_OCHRE = "#CBE84E"
    const val DARK_DUNE_UMBER = "#18202A"
    const val DARK_FOCUS_RING = "#F4EFE2"
    const val DARK_COPPER_SOFT_ALPHA = 0.16f
    const val DARK_EUV_CYAN_SOFT_ALPHA = 0.14f
    const val DARK_ROOF_OK_SOFT_ALPHA = 0.16f
    const val DARK_FAULT_SOFT_ALPHA = 0.16f
    const val DARK_GOLD_SOFT_ALPHA = 0.16f
    const val DARK_LINE_SOFT_ALPHA = 0.16f
    const val LIGHT_BACKGROUND = "#F5F1E6"
    const val LIGHT_SURFACE = "#FAF8F1"
    const val LIGHT_SURFACE_HI = "#E1DAC7"
    const val LIGHT_SURFACE_WELL = "#EAE4D4"
    const val LIGHT_TEXT_PRIMARY = "#12171D"
    const val LIGHT_TEXT_MUTED = "#3C4752"
    const val LIGHT_BORDER_HAIRLINE = "#CFC6B2"
    const val LIGHT_LINE_STRONG = "#9C927E"
    const val LIGHT_ACCENT_COPPER = "#09586B"
    const val LIGHT_ACCENT_BRIGHT = "#08634B"
    const val LIGHT_SAND_GOLD = "#425900"
    const val LIGHT_EUV_CYAN = "#09586B"
    const val LIGHT_ROOF_VERIFIED = "#08634B"
    const val LIGHT_CRITICAL_RED = "#B4233C"
    const val LIGHT_ON_ACCENT = "#FAF8F1"
    const val LIGHT_TEXT_SECONDARY = "#3C4752"
    const val LIGHT_DIE_BACKGROUND = "#FAF8F1"
    const val LIGHT_DIE_TEXT_PRIMARY = "#12171D"
    const val LIGHT_DIE_TEXT_SECONDARY = "#3C4752"
    const val LIGHT_DIE_TEXT_MUTED = "#3C4752"
    const val LIGHT_DIE_PANEL_TOP = "#FAF8F1"
    const val LIGHT_DIE_PANEL_BOTTOM = "#EAE4D4"
    const val LIGHT_DIE_DIVIDER = "#CFC6B2"
    const val LIGHT_DIE_TRACK_FILL = "#9C927E"
    const val LIGHT_SLC_AMBER = "#425900"
    const val LIGHT_SLC_BADGE_TEXT = "#425900"
    const val LIGHT_DUNE_CREAM = "#EADBB8"
    const val LIGHT_DUNE_OCHRE = "#425900"
    const val LIGHT_DUNE_UMBER = "#18202A"
    const val LIGHT_FOCUS_RING = "#12171D"
    const val LIGHT_COPPER_SOFT_ALPHA = 0.12f
    const val LIGHT_EUV_CYAN_SOFT_ALPHA = 0.12f
    const val LIGHT_ROOF_OK_SOFT_ALPHA = 0.12f
    const val LIGHT_FAULT_SOFT_ALPHA = 0.12f
    const val LIGHT_GOLD_SOFT_ALPHA = 0.12f
    const val LIGHT_LINE_SOFT_ALPHA = 0.12f
}

@Immutable
data class SilicaColors(
    val isDark: Boolean,
    val background: Color,
    val surface: Color,
    val surfaceWell: Color,
    val dieBackground: Color,
    val diePanelTop: Color,
    val diePanelBottom: Color,
    val accentCopper: Color,
    val accentBright: Color,
    val roofVerified: Color,
    val slcAmber: Color,
    val slcBadgeText: Color,
    val textPrimary: Color,
    val textSecondary: Color,
    val textMuted: Color,
    val dieTextPrimary: Color,
    val dieTextSecondary: Color,
    val dieTextMuted: Color,
    val borderHairline: Color,
    val dieDivider: Color,
    val dieTrackFill: Color,
    val criticalRed: Color,
    val onAccent: Color
) {
    val surfaceHi: Color get() = if (isDark) Color(0xFF18202A) else Color(0xFFE1DAC7)
    val lineStrong: Color get() = if (isDark) Color(0xFF344659) else Color(0xFF9C927E)
    val sandGold: Color get() = if (isDark) Color(0xFFDFC896) else Color(0xFF425900)
    val euvCyan: Color get() = if (isDark) Color(0xFF4BC2D6) else Color(0xFF09586B)
    val duneCream: Color get() = if (isDark) Color(0xFFEADBB8) else Color(0xFFEADBB8)
    val duneOchre: Color get() = if (isDark) Color(0xFFCBE84E) else Color(0xFF425900)
    val duneUmber: Color get() = if (isDark) Color(0xFF18202A) else Color(0xFF18202A)
    val focusRing: Color get() = if (isDark) Color(0xFFF4EFE2) else Color(0xFF12171D)
    val copperSoft: Color get() = accentCopper.copy(alpha = if (isDark) SilicaHexTokens.DARK_COPPER_SOFT_ALPHA else SilicaHexTokens.LIGHT_COPPER_SOFT_ALPHA)
    val euvCyanSoft: Color get() = euvCyan.copy(alpha = if (isDark) SilicaHexTokens.DARK_EUV_CYAN_SOFT_ALPHA else SilicaHexTokens.LIGHT_EUV_CYAN_SOFT_ALPHA)
    val roofOkSoft: Color get() = roofVerified.copy(alpha = if (isDark) SilicaHexTokens.DARK_ROOF_OK_SOFT_ALPHA else SilicaHexTokens.LIGHT_ROOF_OK_SOFT_ALPHA)
    val faultSoft: Color get() = criticalRed.copy(alpha = if (isDark) SilicaHexTokens.DARK_FAULT_SOFT_ALPHA else SilicaHexTokens.LIGHT_FAULT_SOFT_ALPHA)
    val goldSoft: Color get() = sandGold.copy(alpha = if (isDark) SilicaHexTokens.DARK_GOLD_SOFT_ALPHA else SilicaHexTokens.LIGHT_GOLD_SOFT_ALPHA)
    val lineSoft: Color get() = lineStrong.copy(alpha = if (isDark) SilicaHexTokens.DARK_LINE_SOFT_ALPHA else SilicaHexTokens.LIGHT_LINE_SOFT_ALPHA)
}

val DarkSilicaColors = SilicaColors(
    isDark = true,
    background = Color(0xFF0B0E12),
    surface = Color(0xFF11161D),
    surfaceWell = Color(0xFF070A0D),
    textPrimary = Color(0xFFF4EFE2),
    textMuted = Color(0xFFAAB6C2),
    borderHairline = Color(0xFF212C38),
    accentCopper = Color(0xFFEADBB8),
    accentBright = Color(0xFFDFC896),
    roofVerified = Color(0xFF56D6B4),
    criticalRed = Color(0xFFF26B7A),
    onAccent = Color(0xFF0B0E12),
    textSecondary = Color(0xFFAAB6C2),
    dieBackground = Color(0xFF070A0D),
    dieTextPrimary = Color(0xFFF4EFE2),
    dieTextSecondary = Color(0xFFAAB6C2),
    dieTextMuted = Color(0xFFAAB6C2),
    diePanelTop = Color(0xFF18202A),
    diePanelBottom = Color(0xFF070A0D),
    dieDivider = Color(0xFF212C38),
    dieTrackFill = Color(0xFF344659),
    slcAmber = Color(0xFFDFC896),
    slcBadgeText = Color(0xFFDFC896),
)

val LightSilicaColors = SilicaColors(
    isDark = false,
    background = Color(0xFFF5F1E6),
    surface = Color(0xFFFAF8F1),
    surfaceWell = Color(0xFFEAE4D4),
    textPrimary = Color(0xFF12171D),
    textMuted = Color(0xFF3C4752),
    borderHairline = Color(0xFFCFC6B2),
    accentCopper = Color(0xFF09586B),
    accentBright = Color(0xFF08634B),
    roofVerified = Color(0xFF08634B),
    criticalRed = Color(0xFFB4233C),
    onAccent = Color(0xFFFAF8F1),
    textSecondary = Color(0xFF3C4752),
    dieBackground = Color(0xFFFAF8F1),
    dieTextPrimary = Color(0xFF12171D),
    dieTextSecondary = Color(0xFF3C4752),
    dieTextMuted = Color(0xFF3C4752),
    diePanelTop = Color(0xFFFAF8F1),
    diePanelBottom = Color(0xFFEAE4D4),
    dieDivider = Color(0xFFCFC6B2),
    dieTrackFill = Color(0xFF9C927E),
    slcAmber = Color(0xFF425900),
    slcBadgeText = Color(0xFF425900),
)

val LocalSilicaColors = staticCompositionLocalOf { DarkSilicaColors }

/**
 * Tabular monospace and clean sans typography styles for Pale Silica Dunes & Kyanite Photolithography v6.2.
 */
object SilicaTextStyles {
    val heroReading = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 44.sp,
        lineHeight = 46.sp,
        letterSpacing = (-1.8).sp,
        fontFeatureSettings = "tnum"
    )

    val bandwidthReading = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 38.sp,
        lineHeight = 42.sp,
        letterSpacing = (-1.4).sp,
        fontFeatureSettings = "tnum"
    )

    val screenTitle = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 26.sp,
        lineHeight = 32.sp,
        letterSpacing = (-0.5).sp
    )

    val sectionHeading = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 18.sp,
        lineHeight = 24.sp
    )

    val body = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 14.sp,
        lineHeight = 21.sp
    )

    val telemetryValue = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Medium,
        fontSize = 19.sp,
        lineHeight = 24.sp,
        fontFeatureSettings = "tnum"
    )

    val telemetryMono = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Normal,
        fontSize = 13.sp,
        lineHeight = 18.sp,
        fontFeatureSettings = "tnum"
    )

    val captionMono = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Medium,
        fontSize = 11.sp,
        lineHeight = 15.sp,
        letterSpacing = 0.6.sp,
        fontFeatureSettings = "tnum"
    )

    val microMono = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Medium,
        fontSize = 10.sp,
        lineHeight = 14.sp,
        letterSpacing = 0.8.sp,
        fontFeatureSettings = "tnum"
    )
}

private val SilicaMaterialTypography = Typography(
    headlineMedium = SilicaTextStyles.screenTitle,
    titleMedium = SilicaTextStyles.sectionHeading,
    bodyMedium = SilicaTextStyles.body,
    labelMedium = SilicaTextStyles.captionMono,
    labelSmall = SilicaTextStyles.microMono
)

@Composable
fun SilicaTheme(
    themeMode: SilicaThemeMode = SilicaThemeMode.SYSTEM,
    content: @Composable () -> Unit
) {
    val useDark = when (themeMode) {
        SilicaThemeMode.SYSTEM -> isSystemInDarkTheme()
        SilicaThemeMode.DARK -> true
        SilicaThemeMode.LIGHT -> false
    }

    val silicaColors = if (useDark) DarkSilicaColors else LightSilicaColors
    val materialScheme = if (useDark) {
        darkColorScheme(
            primary = silicaColors.accentCopper,
            onPrimary = silicaColors.onAccent,
            secondary = silicaColors.roofVerified,
            tertiary = silicaColors.slcAmber,
            background = silicaColors.background,
            onBackground = silicaColors.textPrimary,
            surface = silicaColors.surface,
            onSurface = silicaColors.textPrimary,
            surfaceVariant = silicaColors.surfaceWell,
            onSurfaceVariant = silicaColors.textSecondary,
            outline = silicaColors.borderHairline,
            error = silicaColors.criticalRed
        )
    } else {
        lightColorScheme(
            primary = silicaColors.accentCopper,
            onPrimary = silicaColors.onAccent,
            secondary = silicaColors.roofVerified,
            tertiary = silicaColors.slcAmber,
            background = silicaColors.background,
            onBackground = silicaColors.textPrimary,
            surface = silicaColors.surface,
            onSurface = silicaColors.textPrimary,
            surfaceVariant = silicaColors.surfaceWell,
            onSurfaceVariant = silicaColors.textSecondary,
            outline = silicaColors.borderHairline,
            error = silicaColors.criticalRed
        )
    }

    CompositionLocalProvider(LocalSilicaColors provides silicaColors) {
        MaterialTheme(
            colorScheme = materialScheme,
            typography = SilicaMaterialTypography,
            content = content
        )
    }
}

/**
 * Photolithographic ASCII topographic & wafer coordinate field backdrop (mirrors iOS SilicaAsciiBackground).
 * Animates gently at ~15 fps and freezes cleanly when system animator duration scale is 0 (Reduce Motion).
 */
@Composable
fun SilicaAsciiBackground(modifier: Modifier = Modifier) {
    val colors = LocalSilicaColors.current
    val context = LocalContext.current
    val reduceMotion = remember(context) {
        try {
            Settings.Global.getFloat(context.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f) == 0f
        } catch (_: Exception) {
            false
        }
    }
    var phase by remember { mutableDoubleStateOf(0.0) }
    LaunchedEffect(reduceMotion) {
        if (reduceMotion) return@LaunchedEffect
        while (true) {
            delay(66L)
            phase = (phase + 0.066) % 3600.0
        }
    }
    Canvas(modifier = modifier.clearAndSetSemantics {}.background(colors.background)) {
        val cw = 18.dp.toPx()
        val ch = 24.dp.toPx()
        val cols = max(1, ceil(size.width / cw).toInt())
        val rows = max(1, ceil(size.height / ch).toInt())
        val ph = if (reduceMotion) 0.0 else phase * 0.85
        val scanPos = if (reduceMotion) 18.0 else (phase * 7.5) % 48.0
        val cDot = colors.textMuted.copy(alpha = if (colors.isDark) 0.14f else 0.15f)
        val cMid = colors.accentCopper.copy(alpha = if (colors.isDark) 0.21f else 0.20f)
        val cCrest = colors.sandGold.copy(alpha = if (colors.isDark) 0.30f else 0.28f)
        val cEuv = colors.euvCyan.copy(alpha = if (colors.isDark) 0.24f else 0.23f)
        val cEuvHot = colors.euvCyan.copy(alpha = if (colors.isDark) 0.50f else 0.46f)
        val strokePx = 1.dp.toPx()
        val hotStrokePx = 1.4.dp.toPx()
        val armPx = 3.2.dp.toPx()
        val dashPx = 2.5.dp.toPx()
        val eqGapPx = 1.5.dp.toPx()
        val dotPx = 1.8.dp.toPx()

        for (r in 0 until rows) {
            val v = (r.toDouble() / max(1, rows).toDouble()) * 2.0 - 1.0
            val cy = r * ch + ch * 0.5f
            val rowPulse = !reduceMotion && (r % 10 == 4)
            val pktCol = if (rowPulse) ((phase * 12.0 + r * 7.0) % max(1, cols).toDouble()).toInt() else -1
            for (c in 0 until cols) {
                val cx = c * cw + cw * 0.5f
                val diag = (c * 0.62 + r * 0.94) % 48.0
                val rawDist = abs(diag - scanPos)
                val inScan = min(rawDist, 48.0 - rawDist) < 2.2
                if (c % 8 == 0 && r % 6 == 0) {
                    val col = if (inScan) cEuvHot else cEuv
                    val sw = if (inScan) hotStrokePx else strokePx
                    drawLine(col, Offset(cx - armPx, cy), Offset(cx + armPx, cy), strokeWidth = sw)
                    drawLine(col, Offset(cx, cy - armPx), Offset(cx, cy + armPx), strokeWidth = sw)
                    continue
                }
                if (rowPulse && abs(c - pktCol) <= 1) {
                    drawLine(if (c == pktCol) cEuvHot else cCrest, Offset(cx - 3.dp.toPx(), cy), Offset(cx + 3.dp.toPx(), cy), strokeWidth = hotStrokePx)
                    continue
                }
                val u = (c.toDouble() / max(1, cols).toDouble()) * 2.0 - 1.0
                val dune = sin(u * 3.5 - ph + cos(v * 2.2 + ph * 0.45) * 0.72) * cos(v * 2.5 - ph * 0.35)
                val wave = (cos(2.0 * PI * (u * 0.68 + ph * 0.04)) * cos(3.0 * PI * (v * 0.68 - ph * 0.03)) -
                    cos(3.0 * PI * (u * 0.68 + ph * 0.04)) * cos(2.0 * PI * (v * 0.68 - ph * 0.03))) * 0.34
                val mag = abs(dune * 0.64 + wave) + (if (inScan) 0.22 else 0.0)
                if (mag < 0.34) continue
                when {
                    mag >= 0.76 -> {
                        val col = if (inScan) cEuvHot else cCrest
                        drawLine(col, Offset(cx - dashPx, cy - eqGapPx), Offset(cx + dashPx, cy - eqGapPx), strokeWidth = strokePx * 1.15f)
                        drawLine(col, Offset(cx - dashPx, cy + eqGapPx), Offset(cx + dashPx, cy + eqGapPx), strokeWidth = strokePx * 1.15f)
                    }
                    mag >= 0.56 -> {
                        drawLine(if (inScan) cEuvHot else cMid, Offset(cx - dashPx, cy), Offset(cx + dashPx, cy), strokeWidth = strokePx)
                    }
                    else -> {
                        drawRect(if (inScan) cEuv else cDot, topLeft = Offset(cx - dotPx * 0.5f, cy - dotPx * 0.5f), size = Size(dotPx, dotPx))
                    }
                }
            }
        }
    }
}

/**
 * Crisp ASCII top header rail (`+-- [ TITLE ] ----- [ TAG ] --+`) mirroring iOS SilicaAsciiHeaderRail.
 */
@Composable
fun SilicaAsciiHeaderRail(
    title: String,
    rightTag: String? = null,
    modifier: Modifier = Modifier
) {
    val colors = LocalSilicaColors.current
    Row(
        modifier = modifier.fillMaxWidth().clearAndSetSemantics {},
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        Text("+--", style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.Bold), color = colors.accentCopper)
        Text(
            text = "[ ${title.uppercase()} ]",
            style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.SemiBold),
            color = colors.accentCopper,
            maxLines = 1,
            overflow = TextOverflow.Clip
        )
        Canvas(modifier = Modifier.weight(1f).height(1.dp)) {
            drawLine(
                color = colors.lineStrong,
                start = Offset(0f, size.height * 0.5f),
                end = Offset(size.width, size.height * 0.5f),
                strokeWidth = 1.dp.toPx(),
                pathEffect = PathEffect.dashPathEffect(floatArrayOf(4.dp.toPx(), 3.dp.toPx()), 0f)
            )
        }
        if (!rightTag.isNullOrEmpty()) {
            Text(
                text = "[ ${rightTag.uppercase()} ]",
                style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.SemiBold),
                color = colors.euvCyan,
                maxLines = 1,
                overflow = TextOverflow.Clip
            )
            Text("--", style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.Bold), color = colors.textMuted)
        }
        Text("+", style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.Bold), color = colors.accentCopper)
    }
}

/**
 * Sharp-cornered ASCII instrument box frame with '+' fiducials at all 4 corners.
 */
fun Modifier.silicaAsciiFrame(
    borderColor: Color,
    cornerColor: Color,
    backgroundColor: Color? = null
): Modifier {
    val base = if (backgroundColor != null) this.background(backgroundColor) else this
    return base.drawWithContent {
        drawContent()
        val strokePx = 1.dp.toPx()
        val half = strokePx * 0.5f
        drawRect(
            color = borderColor,
            topLeft = Offset(half, half),
            size = Size(max(0f, size.width - strokePx), max(0f, size.height - strokePx)),
            style = Stroke(width = strokePx)
        )
        val arm = 4.dp.toPx()
        val cornerStroke = 1.4.dp.toPx()
        val pts = arrayOf(
            Offset(half, half),
            Offset(size.width - half, half),
            Offset(half, size.height - half),
            Offset(size.width - half, size.height - half)
        )
        for (pt in pts) {
            drawLine(cornerColor, Offset(pt.x - arm, pt.y), Offset(pt.x + arm, pt.y), strokeWidth = cornerStroke)
            drawLine(cornerColor, Offset(pt.x, pt.y - arm), Offset(pt.x, pt.y + arm), strokeWidth = cornerStroke)
        }
    }
}
