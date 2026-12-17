package tech.kyanitelabs.sandrune.ui

import java.io.ByteArrayInputStream
import java.io.File
import java.nio.file.Files
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class SandruneModelImportTest {
    @Test
    fun validateGgufMagicAcceptsExactHeaderAndRejectsInvalid() {
        assertTrue(validateGgufMagic(byteArrayOf(0x47, 0x47, 0x55, 0x46, 0x03, 0x00)))
        assertFalse(validateGgufMagic(byteArrayOf(0x47, 0x47, 0x55)))
        assertFalse(validateGgufMagic(byteArrayOf(0x67, 0x67, 0x75, 0x66)))
        assertFalse(validateGgufMagic("NOT_GGUF".toByteArray(Charsets.US_ASCII)))
        assertFalse(validateGgufMagic(ByteArray(0)))
    }

    @Test
    fun sanitizeImportedFilenameRejectsTraversalSeparatorsControlCharsAndBadExt() {
        assertEquals("Qwen3-4B-Q4_K.gguf", sanitizeImportedFilename("Qwen3-4B-Q4_K.GGUF"))
        assertEquals("My_Model_v1.gguf", sanitizeImportedFilename("My Model v1.gguf"))

        val rejected = listOf(
            "../escape.gguf",
            "..hidden.gguf",
            "sub/model.gguf",
            "sub\\model.gguf",
            "bad\u0001model.gguf",
            ".gguf",
            "   ",
            "model.bin"
        )
        for (bad in rejected) {
            try {
                sanitizeImportedFilename(bad)
                fail("Expected IllegalArgumentException for '$bad'")
            } catch (_: IllegalArgumentException) {
                // Expected fail-closed rejection.
            }
        }
    }

    @Test
    fun importModelStreamToDirectoryStagesValidGgufAndUpdatesState() {
        val tempRoot = Files.createTempDirectory("sandrune-android-import-ok-").toFile()
        try {
            val modelsDir = File(tempRoot, "sandrune_models")
            val payload = byteArrayOf(0x47, 0x47, 0x55, 0x46, 0x03, 0x00, 0x00, 0x00, 0x10, 0x20)
            val entry = importModelStreamToDirectory(
                inputStream = ByteArrayInputStream(payload),
                rawDisplayName = "Bonsai-27B-Q1_0.GGUF",
                modelsDir = modelsDir
            )
            assertNotNull(entry.filePath)
            val stagedFile = File(entry.filePath!!)
            assertTrue(stagedFile.isFile)
            assertEquals("Bonsai-27B-Q1_0.gguf", stagedFile.name)
            assertTrue(stagedFile.readBytes().contentEquals(payload))

            val updated = SandruneUiState().withImportedModel(entry)
            assertEquals(entry.id, updated.selectedModelId)
            assertNull(updated.statusError)
            assertEquals(entry.filePath, updated.models.first().filePath)
            // Sample catalog entries remain fail-closed with filePath == null.
            for (sample in ModelCatalogEntry.sampleCatalog) {
                val found = updated.models.firstOrNull { it.id == sample.id }
                assertNotNull(found)
                assertNull(found?.filePath)
            }
        } finally {
            tempRoot.deleteRecursively()
        }
    }

    @Test
    fun importModelStreamToDirectoryRejectsBadMagicAndLeavesNoTempFiles() {
        val tempRoot = Files.createTempDirectory("sandrune-android-import-bad-").toFile()
        try {
            val modelsDir = File(tempRoot, "sandrune_models")
            val badPayload = "NOT_A_GGUF_MODEL".toByteArray(Charsets.US_ASCII)
            try {
                importModelStreamToDirectory(
                    inputStream = ByteArrayInputStream(badPayload),
                    rawDisplayName = "fake.gguf",
                    modelsDir = modelsDir
                )
                fail("Expected IllegalArgumentException for non-GGUF magic")
            } catch (e: IllegalArgumentException) {
                assertTrue((e.message ?: "").lowercase().contains("magic"))
            }
            val leftovers = modelsDir.listFiles()?.toList().orEmpty()
            assertTrue("Expected zero leftover files after failed import", leftovers.isEmpty())
        } finally {
            tempRoot.deleteRecursively()
        }
    }
}
