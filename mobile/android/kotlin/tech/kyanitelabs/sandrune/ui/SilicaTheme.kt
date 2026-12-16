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
 * Appearance override for the Silica Reticle v4.1 Android visual system.
 */
enum class SilicaThemeMode(val displayName: String) {
    SYSTEM("System"),
    DARK("Dark"),
    LIGHT("Light")
}

/**
 * Canonical Silica Reticle v4.1 hex tokens mirrored 1:1 with iOS SilicaTheme.swift.
 */
object SilicaHexTokens {
    const val DARK_BACKGROUND = "#0E1013"
    const val DARK_SURFACE = "#15181E"
    const val DARK_SURFACE_WELL = "#101112"
    const val DIE_BACKGROUND = "#0E0F10"
    const val DARK_ACCENT_COPPER = "#D48454"
    const val DARK_ACCENT_BRIGHT = "#FF9956"
    const val DARK_ROOF_VERIFIED = "#39B980"
    const val SLC_AMBER = "#E2A441"

    const val LIGHT_BACKGROUND = "#F6F4EF"
    const val LIGHT_SURFACE = "#FFFFFF"
    const val LIGHT_SURFACE_WELL = "#E9E8E4"
    const val LIGHT_ACCENT_COPPER = "#B25E31"
    const val LIGHT_ROOF_VERIFIED = "#167F53"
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
)

val DarkSilicaColors = SilicaColors(
    isDark = true,
    background = Color(0xFF0E1013),
    surface = Color(0xFF15181E),
    surfaceWell = Color(0xFF101112),
    dieBackground = Color(0xFF0E0F10),
    diePanelTop = Color(0xFF1B1B1B),
    diePanelBottom = Color(0xFF121314),
    accentCopper = Color(0xFFD48454),
    accentBright = Color(0xFFFF9956),
    roofVerified = Color(0xFF39B980),
    slcAmber = Color(0xFFE2A441),
    slcBadgeText = Color(0xFFF7C978),
    textPrimary = Color(0xFFF4F2EB),
    textSecondary = Color(0xFFC6C5BF),
    textMuted = Color(0xFFAAA9A3),
    dieTextPrimary = Color(0xFFFFF8EE),
    dieTextSecondary = Color(0xFFE7DED3),
    dieTextMuted = Color(0xFFBCBAB5),
    borderHairline = Color(0x21FFFFFF),
    dieDivider = Color(0x24FFFFFF),
    dieTrackFill = Color(0x42FFFFFF),
    criticalRed = Color(0xFFE2635B),
    onAccent = Color(0xFF201308)
)

val LightSilicaColors = SilicaColors(
    isDark = false,
    background = Color(0xFFF6F4EF),
    surface = Color(0xFFFFFFFF),
    surfaceWell = Color(0xFFE9E8E4),
    dieBackground = Color(0xFF0E0F10),
    diePanelTop = Color(0xFF1B1B1B),
    diePanelBottom = Color(0xFF121314),
    accentCopper = Color(0xFFB25E31),
    accentBright = Color(0xFFD48454),
    roofVerified = Color(0xFF167F53),
    slcAmber = Color(0xFFE2A441),
    slcBadgeText = Color(0xFF7A4C09),
    textPrimary = Color(0xFF201F1C),
    textSecondary = Color(0xFF494841),
    textMuted = Color(0xFF635F58),
    dieTextPrimary = Color(0xFFFFF8EE),
    dieTextSecondary = Color(0xFFE7DED3),
    dieTextMuted = Color(0xFFBCBAB5),
    borderHairline = Color(0x262E281E),
    dieDivider = Color(0x24FFFFFF),
    dieTrackFill = Color(0x42FFFFFF),
    criticalRed = Color(0xFFB52E28),
    onAccent = Color(0xFFFFFAF5)
)

val LocalSilicaColors = staticCompositionLocalOf { DarkSilicaColors }

/**
 * Tabular monospace and clean sans typography styles for Silica Reticle v4.1.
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
