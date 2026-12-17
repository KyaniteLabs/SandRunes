package tech.kyanitelabs.sandrune.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

/**
 * Appearance override for the Silica Reticle v6.0 Android visual system.
 */
enum class SilicaThemeMode(val displayName: String) {
    SYSTEM("System"),
    DARK("Dark"),
    LIGHT("Light")
}

/**
 * Canonical Silica Reticle v6.0 hex tokens mirrored 1:1 with iOS SilicaTheme.swift.
 */
object SilicaHexTokens {
    const val DARK_BACKGROUND = "#07090D"
    const val DARK_SURFACE = "#0C1018"
    const val DARK_SURFACE_HI = "#131926"
    const val DARK_SURFACE_WELL = "#05070B"
    const val DARK_TEXT_PRIMARY = "#F5EFE4"
    const val DARK_TEXT_MUTED = "#B2A695"
    const val DARK_BORDER_HAIRLINE = "#222A3A"
    const val DARK_LINE_STRONG = "#3A465E"
    const val DARK_ACCENT_COPPER = "#E38B48"
    const val DARK_ACCENT_BRIGHT = "#FFB770"
    const val DARK_SAND_GOLD = "#F2CB78"
    const val DARK_EUV_CYAN = "#5FD3D8"
    const val DARK_ROOF_VERIFIED = "#3DD08F"
    const val DARK_CRITICAL_RED = "#F06458"
    const val DARK_ON_ACCENT = "#07090D"
    const val DARK_TEXT_SECONDARY = "#B2A695"
    const val DARK_DIE_BACKGROUND = "#05070B"
    const val DARK_DIE_TEXT_PRIMARY = "#F5EFE4"
    const val DARK_DIE_TEXT_SECONDARY = "#B2A695"
    const val DARK_DIE_TEXT_MUTED = "#B2A695"
    const val DARK_DIE_PANEL_TOP = "#131926"
    const val DARK_DIE_PANEL_BOTTOM = "#05070B"
    const val DARK_DIE_DIVIDER = "#222A3A"
    const val DARK_DIE_TRACK_FILL = "#3A465E"
    const val DARK_SLC_AMBER = "#F2CB78"
    const val DARK_SLC_BADGE_TEXT = "#F2CB78"
    const val DARK_DUNE_CREAM = "#FFF0C4"
    const val DARK_DUNE_OCHRE = "#B8672B"
    const val DARK_DUNE_UMBER = "#4D2A15"
    const val DARK_FOCUS_RING = "#F5EFE4"
    const val DARK_COPPER_SOFT_ALPHA = 0.16f
    const val DARK_EUV_CYAN_SOFT_ALPHA = 0.14f
    const val DARK_ROOF_OK_SOFT_ALPHA = 0.16f
    const val DARK_FAULT_SOFT_ALPHA = 0.16f
    const val DARK_GOLD_SOFT_ALPHA = 0.16f
    const val DARK_LINE_SOFT_ALPHA = 0.16f
    const val LIGHT_BACKGROUND = "#F3ECDF"
    const val LIGHT_SURFACE = "#FCF8F0"
    const val LIGHT_SURFACE_HI = "#EFE6D6"
    const val LIGHT_SURFACE_WELL = "#F7F0E2"
    const val LIGHT_TEXT_PRIMARY = "#191510"
    const val LIGHT_TEXT_MUTED = "#4D4339"
    const val LIGHT_BORDER_HAIRLINE = "#D2C5AE"
    const val LIGHT_LINE_STRONG = "#AA987E"
    const val LIGHT_ACCENT_COPPER = "#9A4617"
    const val LIGHT_ACCENT_BRIGHT = "#7D360E"
    const val LIGHT_SAND_GOLD = "#7A510B"
    const val LIGHT_EUV_CYAN = "#0D5F67"
    const val LIGHT_ROOF_VERIFIED = "#0E6D45"
    const val LIGHT_CRITICAL_RED = "#B3261E"
    const val LIGHT_ON_ACCENT = "#FCF8F0"
    const val LIGHT_TEXT_SECONDARY = "#4D4339"
    const val LIGHT_DIE_BACKGROUND = "#FAF3E4"
    const val LIGHT_DIE_TEXT_PRIMARY = "#191510"
    const val LIGHT_DIE_TEXT_SECONDARY = "#4D4339"
    const val LIGHT_DIE_TEXT_MUTED = "#4D4339"
    const val LIGHT_DIE_PANEL_TOP = "#FCF8F0"
    const val LIGHT_DIE_PANEL_BOTTOM = "#F7F0E2"
    const val LIGHT_DIE_DIVIDER = "#D2C5AE"
    const val LIGHT_DIE_TRACK_FILL = "#AA987E"
    const val LIGHT_SLC_AMBER = "#7A510B"
    const val LIGHT_SLC_BADGE_TEXT = "#7A510B"
    const val LIGHT_DUNE_CREAM = "#FFF0C4"
    const val LIGHT_DUNE_OCHRE = "#9A4E1C"
    const val LIGHT_DUNE_UMBER = "#4D2A15"
    const val LIGHT_FOCUS_RING = "#191510"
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
    val surfaceHi: Color get() = if (isDark) Color(0xFF131926) else Color(0xFFEFE6D6)
    val lineStrong: Color get() = if (isDark) Color(0xFF3A465E) else Color(0xFFAA987E)
    val sandGold: Color get() = if (isDark) Color(0xFFF2CB78) else Color(0xFF7A510B)
    val euvCyan: Color get() = if (isDark) Color(0xFF5FD3D8) else Color(0xFF0D5F67)
    val duneCream: Color get() = if (isDark) Color(0xFFFFF0C4) else Color(0xFFFFF0C4)
    val duneOchre: Color get() = if (isDark) Color(0xFFB8672B) else Color(0xFF9A4E1C)
    val duneUmber: Color get() = if (isDark) Color(0xFF4D2A15) else Color(0xFF4D2A15)
    val focusRing: Color get() = if (isDark) Color(0xFFF5EFE4) else Color(0xFF191510)
    val copperSoft: Color get() = accentCopper.copy(alpha = if (isDark) SilicaHexTokens.DARK_COPPER_SOFT_ALPHA else SilicaHexTokens.LIGHT_COPPER_SOFT_ALPHA)
    val euvCyanSoft: Color get() = euvCyan.copy(alpha = if (isDark) SilicaHexTokens.DARK_EUV_CYAN_SOFT_ALPHA else SilicaHexTokens.LIGHT_EUV_CYAN_SOFT_ALPHA)
    val roofOkSoft: Color get() = roofVerified.copy(alpha = if (isDark) SilicaHexTokens.DARK_ROOF_OK_SOFT_ALPHA else SilicaHexTokens.LIGHT_ROOF_OK_SOFT_ALPHA)
    val faultSoft: Color get() = criticalRed.copy(alpha = if (isDark) SilicaHexTokens.DARK_FAULT_SOFT_ALPHA else SilicaHexTokens.LIGHT_FAULT_SOFT_ALPHA)
    val goldSoft: Color get() = sandGold.copy(alpha = if (isDark) SilicaHexTokens.DARK_GOLD_SOFT_ALPHA else SilicaHexTokens.LIGHT_GOLD_SOFT_ALPHA)
    val lineSoft: Color get() = lineStrong.copy(alpha = if (isDark) SilicaHexTokens.DARK_LINE_SOFT_ALPHA else SilicaHexTokens.LIGHT_LINE_SOFT_ALPHA)
}

val DarkSilicaColors = SilicaColors(
    isDark = true,
    background = Color(0xFF07090D),
    surface = Color(0xFF0C1018),
    surfaceWell = Color(0xFF05070B),
    textPrimary = Color(0xFFF5EFE4),
    textMuted = Color(0xFFB2A695),
    borderHairline = Color(0xFF222A3A),
    accentCopper = Color(0xFFE38B48),
    accentBright = Color(0xFFFFB770),
    roofVerified = Color(0xFF3DD08F),
    criticalRed = Color(0xFFF06458),
    onAccent = Color(0xFF07090D),
    textSecondary = Color(0xFFB2A695),
    dieBackground = Color(0xFF05070B),
    dieTextPrimary = Color(0xFFF5EFE4),
    dieTextSecondary = Color(0xFFB2A695),
    dieTextMuted = Color(0xFFB2A695),
    diePanelTop = Color(0xFF131926),
    diePanelBottom = Color(0xFF05070B),
    dieDivider = Color(0xFF222A3A),
    dieTrackFill = Color(0xFF3A465E),
    slcAmber = Color(0xFFF2CB78),
    slcBadgeText = Color(0xFFF2CB78),
)

val LightSilicaColors = SilicaColors(
    isDark = false,
    background = Color(0xFFF3ECDF),
    surface = Color(0xFFFCF8F0),
    surfaceWell = Color(0xFFF7F0E2),
    textPrimary = Color(0xFF191510),
    textMuted = Color(0xFF4D4339),
    borderHairline = Color(0xFFD2C5AE),
    accentCopper = Color(0xFF9A4617),
    accentBright = Color(0xFF7D360E),
    roofVerified = Color(0xFF0E6D45),
    criticalRed = Color(0xFFB3261E),
    onAccent = Color(0xFFFCF8F0),
    textSecondary = Color(0xFF4D4339),
    dieBackground = Color(0xFFFAF3E4),
    dieTextPrimary = Color(0xFF191510),
    dieTextSecondary = Color(0xFF4D4339),
    dieTextMuted = Color(0xFF4D4339),
    diePanelTop = Color(0xFFFCF8F0),
    diePanelBottom = Color(0xFFF7F0E2),
    dieDivider = Color(0xFFD2C5AE),
    dieTrackFill = Color(0xFFAA987E),
    slcAmber = Color(0xFF7A510B),
    slcBadgeText = Color(0xFF7A510B),
)

val LocalSilicaColors = staticCompositionLocalOf { DarkSilicaColors }

/**
 * Tabular monospace and clean sans typography styles for Silica Reticle v6.0.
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
