package tech.kyanitelabs.sandrune.ui

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class LocalSpeechDictationTest {
    @Test fun stopAcceptsOnlyItsOwnFinalUntilInterrupted() {
        assertTrue(acceptSpeechResult(1L, 1L, false, false))
        assertFalse(acceptSpeechResult(1L, 1L, true, false))
        assertTrue(acceptSpeechResult(1L, 1L, true, true))
        assertFalse(acceptSpeechResult(1L, null, false, true))
        assertFalse(acceptSpeechResult(1L, 2L, false, true))
        assertEquals("draft  final", mergeDraftAndTranscript("draft  ", listOf("final"), ""))
    }
}
