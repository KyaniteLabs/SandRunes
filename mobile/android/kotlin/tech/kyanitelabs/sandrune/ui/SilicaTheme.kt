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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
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
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Bold,
        fontSize = 44.sp,
        lineHeight = 46.sp,
        letterSpacing = (-1.6).sp,
        fontFeatureSettings = "tnum"
    )

    val bandwidthReading = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.SemiBold,
        fontSize = 38.sp,
        lineHeight = 42.sp,
        letterSpacing = (-1.2).sp,
        fontFeatureSettings = "tnum"
    )

    val screenTitle = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Bold,
        fontSize = 24.sp,
        lineHeight = 30.sp,
        letterSpacing = (-0.4).sp
    )

    val sectionHeading = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.SemiBold,
        fontSize = 17.sp,
        lineHeight = 23.sp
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
            primary = silicaColors.euvCyan,
            onPrimary = silicaColors.onAccent,
            secondary = silicaColors.roofVerified,
            tertiary = silicaColors.duneOchre,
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
            primary = silicaColors.euvCyan,
            onPrimary = silicaColors.onAccent,
            secondary = silicaColors.roofVerified,
            tertiary = silicaColors.duneOchre,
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
 * Calm Kyanite Dichroic Obsidian / Sun-Bleached Silica Gypsum substrate (0% idle CPU, mirrors website & iOS).
 */
@Composable
fun SilicaAsciiBackground(modifier: Modifier = Modifier) {
    val colors = LocalSilicaColors.current
    Canvas(modifier = modifier.clearAndSetSemantics {}.background(colors.background)) {
        val pitch = 96.dp.toPx()
        val cols = max(1, ceil(size.width / pitch).toInt())
        val rows = max(1, ceil(size.height / pitch).toInt())
        val tickCol = colors.borderHairline.copy(alpha = if (colors.isDark) 0.32f else 0.42f)
        val arm = 3.dp.toPx()
        val sw = 0.75.dp.toPx()
        for (r in 1 until rows) {
            val cy = r * pitch
            for (c in 1 until cols) {
                val cx = c * pitch
                drawLine(tickCol, Offset(cx - arm, cy), Offset(cx + arm, cy), strokeWidth = sw)
                drawLine(tickCol, Offset(cx, cy - arm), Offset(cx, cy + arm), strokeWidth = sw)
            }
        }
    }
}

/**
 * Architectural hairline section header (`// TITLE -------- TAG`) mirroring sandrunes-site & iOS.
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
        horizontalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Text(
            text = "// ${title.uppercase()}",
            style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.Bold),
            color = colors.euvCyan,
            maxLines = 1,
            overflow = TextOverflow.Clip
        )
        Canvas(modifier = Modifier.weight(1f).height(1.dp)) {
            drawLine(
                color = colors.borderHairline,
                start = Offset(0f, size.height * 0.5f),
                end = Offset(size.width, size.height * 0.5f),
                strokeWidth = 1.dp.toPx()
            )
        }
        if (!rightTag.isNullOrEmpty()) {
            Text(
                text = rightTag.uppercase(),
                style = SilicaTextStyles.microMono.copy(fontWeight = FontWeight.SemiBold),
                color = colors.roofVerified,
                maxLines = 1,
                overflow = TextOverflow.Clip
            )
        }
    }
}

/**
 * Concentric hairline-ruled container frame (10dp radius) aligned with Pale Silica v6.2 Website.
 */
fun Modifier.silicaAsciiFrame(
    borderColor: Color,
    cornerColor: Color,
    backgroundColor: Color? = null
): Modifier {
    val shape = RoundedCornerShape(10.dp)
    val clipped = this.clip(shape)
    val base = if (backgroundColor != null) clipped.background(backgroundColor, shape) else clipped
    return base.drawWithContent {
        drawContent()
        val strokePx = 1.dp.toPx()
        val half = strokePx * 0.5f
        val rad = CornerRadius(10.dp.toPx(), 10.dp.toPx())
        drawRoundRect(
            color = borderColor,
            topLeft = Offset(half, half),
            size = Size(max(0f, size.width - strokePx), max(0f, size.height - strokePx)),
            cornerRadius = rad,
            style = Stroke(width = strokePx)
        )
        drawRoundRect(
            color = cornerColor.copy(alpha = 0.20f),
            topLeft = Offset(strokePx, strokePx),
            size = Size(max(0f, size.width - strokePx * 2f), max(0f, size.height - strokePx * 2f)),
            cornerRadius = rad,
            style = Stroke(width = 0.5.dp.toPx())
        )
    }
}
