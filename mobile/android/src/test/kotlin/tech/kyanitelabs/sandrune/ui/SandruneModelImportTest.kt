package tech.kyanitelabs.sandrune.ui

import java.io.ByteArrayInputStream
import java.io.File
import java.nio.file.Files
import kotlinx.coroutines.CancellationException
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

    @Test
    fun importModelStreamToDirectoryRejectsReplacingLoadedModelBeforeTouchingDisk() {
        val tempRoot = Files.createTempDirectory("sandrune-android-import-loaded-").toFile()
        try {
            val modelsDir = File(tempRoot, "sandrune_models")
            val originalPayload = byteArrayOf(0x47, 0x47, 0x55, 0x46, 0x01, 0x01)
            val first = importModelStreamToDirectory(
                inputStream = ByteArrayInputStream(originalPayload),
                rawDisplayName = "Qwen3-4B.gguf",
                modelsDir = modelsDir
            )
            val replacementPayload = byteArrayOf(0x47, 0x47, 0x55, 0x46, 0x09, 0x09)
            try {
                importModelStreamToDirectory(
                    inputStream = ByteArrayInputStream(replacementPayload),
                    rawDisplayName = "Qwen3-4B.GGUF",
                    modelsDir = modelsDir,
                    loadedModelId = first.id
                )
                fail("Expected IllegalStateException when replacing currently loaded model")
            } catch (e: IllegalStateException) {
                assertTrue((e.message ?: "").lowercase().contains("unload"))
            }
            assertTrue(File(first.filePath!!).readBytes().contentEquals(originalPayload))
        } finally {
            tempRoot.deleteRecursively()
        }
    }

    @Test
    fun importModelStreamToDirectoryCancelsCleanlyAndDeletesTempFile() {
        val tempRoot = Files.createTempDirectory("sandrune-android-import-cancel-").toFile()
        try {
            val modelsDir = File(tempRoot, "sandrune_models")
            val payload = ByteArray(131072) { 0x2A }
            payload[0] = 0x47
            payload[1] = 0x47
            payload[2] = 0x55
            payload[3] = 0x46
            var checks = 0
            try {
                importModelStreamToDirectory(
                    inputStream = ByteArrayInputStream(payload),
                    rawDisplayName = "CancelMe.gguf",
                    modelsDir = modelsDir,
                    isActiveCheck = {
                        checks += 1
                        checks < 4
                    }
                )
                fail("Expected CancellationException when isActiveCheck returns false")
            } catch (_: CancellationException) {
                // Expected cooperative cancellation.
            }
            val leftovers = modelsDir.listFiles()?.toList().orEmpty()
            assertTrue("Expected zero leftover temp/dest files after cancellation", leftovers.isEmpty())
        } finally {
            tempRoot.deleteRecursively()
        }
    }

    @Test
    fun discoverImportedModelsFindsValidGgufAndSkipsInvalidOrSymlinks() {
        val tempRoot = Files.createTempDirectory("sandrune-android-discover-").toFile()
        try {
            val modelsDir = File(tempRoot, "sandrune_models")
            val payload = byteArrayOf(0x47, 0x47, 0x55, 0x46, 0x03, 0x00, 0x00, 0x00)
            val imported = importModelStreamToDirectory(
                inputStream = ByteArrayInputStream(payload),
                rawDisplayName = "Persisted-7B.gguf",
                modelsDir = modelsDir
            )
            // Corrupt file, hidden temp file, and non-GGUF file should be ignored.
            File(modelsDir, "corrupt.gguf").writeBytes("BAD!".toByteArray(Charsets.US_ASCII))
            File(modelsDir, ".hidden.gguf").writeBytes(payload)
            File(modelsDir, "notes.txt").writeText("ignore")
            val externalFile = File(tempRoot, "external.gguf")
            externalFile.writeBytes(payload)
            Files.createSymbolicLink(File(modelsDir, "link.gguf").toPath(), externalFile.toPath())

            val discovered = discoverImportedModels(modelsDir)
            assertEquals(1, discovered.size)
            assertEquals(imported.id, discovered.first().id)
            assertEquals(imported.filePath, discovered.first().filePath)

            val restoredState = SandruneUiState().withPersistedModels(discovered)
            assertEquals(imported.id, restoredState.models.first().id)
            assertEquals(ModelCatalogEntry.sampleCatalog.size + 1, restoredState.models.size)

            // Duplicate IDs within the persisted list itself must deduplicate cleanly.
            val dupPersisted = listOf(imported, imported.copy(name = "DuplicateCase"))
            val dedupState = SandruneUiState().withPersistedModels(dupPersisted)
            assertEquals(ModelCatalogEntry.sampleCatalog.size + 1, dedupState.models.size)
        } finally {
            tempRoot.deleteRecursively()
        }
    }
}
