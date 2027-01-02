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
    private val validHeader = byteArrayOf(0x47, 0x47, 0x55, 0x46, 0x03, 0x00, 0x00, 0x00)

    private inline fun withTempModelsDir(prefix: String, block: (tempRoot: File, modelsDir: File) -> Unit) {
        val tempRoot = Files.createTempDirectory("sandrune-android-$prefix-").toFile()
        try {
            block(tempRoot, File(tempRoot, "sandrune_models"))
        } finally {
            tempRoot.deleteRecursively()
        }
    }

    private inline fun <reified T : Throwable> assertThrows(msg: String, block: () -> Unit): T {
        try {
            block()
            fail(msg)
        } catch (t: Throwable) {
            if (t is T) return t
            throw t
        }
        error("unreachable")
    }

    @Test
    fun validateGgufMagicAcceptsExactHeaderAndRejectsInvalid() {
        assertTrue(validateGgufMagic(byteArrayOf(0x47, 0x47, 0x55, 0x46, 0x03, 0x00)))
        val bad = listOf(
            byteArrayOf(0x47, 0x47, 0x55),
            byteArrayOf(0x67, 0x67, 0x75, 0x66),
            "NOT_GGUF".toByteArray(Charsets.US_ASCII),
            ByteArray(0)
        )
        for (sample in bad) assertFalse(validateGgufMagic(sample))
    }

    @Test
    fun sanitizeImportedFilenameRejectsTraversalSeparatorsControlCharsAndBadExt() {
        assertEquals("Qwen3-4B-Q4_K.gguf", sanitizeImportedFilename("Qwen3-4B-Q4_K.GGUF"))
        assertEquals("My_Model_v1.gguf", sanitizeImportedFilename("My Model v1.gguf"))
        val rejected = listOf(
            "../escape.gguf", "..hidden.gguf", "sub/model.gguf", "sub\\model.gguf",
            "bad\u0001model.gguf", ".gguf", "   ", "model.bin"
        )
        for (bad in rejected) {
            assertThrows<IllegalArgumentException>("Expected IllegalArgumentException for '$bad'") {
                sanitizeImportedFilename(bad)
            }
        }
    }

    @Test
    fun importModelStreamToDirectoryStagesValidGgufAndUpdatesState() = withTempModelsDir("import-ok") { _, modelsDir ->
        val payload = validHeader + byteArrayOf(0x10, 0x20)
        val entry = importModelStreamToDirectory(ByteArrayInputStream(payload), "Bonsai-27B-Q1_0.GGUF", modelsDir)
        assertNotNull(entry.filePath)
        val stagedFile = File(entry.filePath!!)
        assertTrue(stagedFile.isFile)
        assertEquals("Bonsai-27B-Q1_0.gguf", stagedFile.name)
        assertTrue(stagedFile.readBytes().contentEquals(payload))

        val updated = SandruneUiState().withImportedModel(entry)
        assertEquals(entry.id, updated.selectedModelId)
        assertNull(updated.statusError)
        assertEquals(entry.filePath, updated.models.first().filePath)
        for (sample in ModelCatalogEntry.sampleCatalog) {
            val found = updated.models.firstOrNull { it.id == sample.id }
            assertNotNull(found)
            assertNull(found?.filePath)
        }
    }

    @Test
    fun importModelStreamToDirectoryRejectsBadMagicAndLeavesNoTempFiles() = withTempModelsDir("import-bad") { _, modelsDir ->
        val badPayload = "NOT_A_GGUF_MODEL".toByteArray(Charsets.US_ASCII)
        val err = assertThrows<IllegalArgumentException>("Expected IllegalArgumentException for non-GGUF magic") {
            importModelStreamToDirectory(ByteArrayInputStream(badPayload), "fake.gguf", modelsDir)
        }
        assertTrue((err.message ?: "").lowercase().contains("magic"))
        assertTrue("Expected zero leftover files after failed import", modelsDir.listFiles()?.toList().orEmpty().isEmpty())
    }

    @Test
    fun importModelStreamToDirectoryRejectsReplacingLoadedModelBeforeTouchingDisk() = withTempModelsDir("import-loaded") { _, modelsDir ->
        val originalPayload = byteArrayOf(0x47, 0x47, 0x55, 0x46, 0x01, 0x01)
        val first = importModelStreamToDirectory(ByteArrayInputStream(originalPayload), "Qwen3-4B.gguf", modelsDir)
        val replacement = byteArrayOf(0x47, 0x47, 0x55, 0x46, 0x09, 0x09)
        val err = assertThrows<IllegalStateException>("Expected IllegalStateException when replacing loaded model") {
            importModelStreamToDirectory(ByteArrayInputStream(replacement), "Qwen3-4B.GGUF", modelsDir, loadedModelId = first.id)
        }
        assertTrue((err.message ?: "").lowercase().contains("unload"))
        assertTrue(File(first.filePath!!).readBytes().contentEquals(originalPayload))
    }

    @Test
    fun importModelStreamToDirectoryCancelsCleanlyAndDeletesTempFile() = withTempModelsDir("import-cancel") { _, modelsDir ->
        val payload = ByteArray(131072) { 0x2A }.also {
            System.arraycopy(validHeader, 0, it, 0, 4)
        }
        var checks = 0
        assertThrows<CancellationException>("Expected CancellationException when isActiveCheck returns false") {
            importModelStreamToDirectory(
                ByteArrayInputStream(payload),
                "CancelMe.gguf",
                modelsDir,
                isActiveCheck = {
                    checks += 1
                    checks < 4
                }
            )
        }
        assertTrue("Expected zero leftover temp/dest files after cancellation", modelsDir.listFiles()?.toList().orEmpty().isEmpty())
    }

    @Test
    fun discoveredModelsNeverInferEngramForSameNameOrSoleSibling() = withTempModelsDir("keng-policy") { _, modelsDir ->
        val a = importModelStreamToDirectory(ByteArrayInputStream(validHeader + byteArrayOf(1)), "A.gguf", modelsDir)
        val b = importModelStreamToDirectory(ByteArrayInputStream(validHeader + byteArrayOf(2)), "B.gguf", modelsDir)
        val sidecar = File(modelsDir, "A.keng").apply { writeBytes(byteArrayOf(0x4b, 0x45, 0x4e, 0x47, 1)) }
        assertTrue(sidecar.isFile)
        val discovered = discoverImportedModels(modelsDir)
        assertEquals(2, discovered.size)
        assertTrue(discovered.all { it.engramPath == null })
        @Suppress("DEPRECATION")
        fun legacyResolve(path: String?) = resolveSiblingEngram(File(requireNotNull(path)))
        assertNull(legacyResolve(a.filePath))
        assertNull(legacyResolve(b.filePath))
    }

    @Test
    fun discoverImportedModelsFindsValidGgufAndSkipsInvalidOrSymlinks() = withTempModelsDir("discover") { tempRoot, modelsDir ->
        val imported = importModelStreamToDirectory(ByteArrayInputStream(validHeader), "Persisted-7B.gguf", modelsDir)
        File(modelsDir, "corrupt.gguf").writeBytes("BAD!".toByteArray(Charsets.US_ASCII))
        File(modelsDir, ".hidden.gguf").writeBytes(validHeader)
        File(modelsDir, "notes.txt").writeText("ignore")
        val externalFile = File(tempRoot, "external.gguf").also { it.writeBytes(validHeader) }
        Files.createSymbolicLink(File(modelsDir, "link.gguf").toPath(), externalFile.toPath())

        val discovered = discoverImportedModels(modelsDir)
        assertEquals(1, discovered.size)
        assertEquals(imported.id, discovered.first().id)
        assertEquals(imported.filePath, discovered.first().filePath)

        val expectedCount = ModelCatalogEntry.sampleCatalog.size + 1
        val restoredState = SandruneUiState().withPersistedModels(discovered)
        assertEquals(imported.id, restoredState.models.first().id)
        assertEquals(expectedCount, restoredState.models.size)

        val dedupState = SandruneUiState().withPersistedModels(listOf(imported, imported.copy(name = "DuplicateCase")))
        assertEquals(expectedCount, dedupState.models.size)

        val refreshed = imported.copy(sizeGiB = 3.25f)
        val refreshedState = restoredState.withPersistedModels(listOf(refreshed))
        assertEquals(3.25f, refreshedState.models.first { it.id == imported.id }.sizeGiB, 0.001f)
    }

    @Test
    fun backendInfoExactKvAndTargetCatalogDefaults() {
        val ids = ModelCatalogEntry.sampleCatalog.map { it.id }.toSet()
        assertTrue(ids.contains("dory2-4b-q4_k_m"))
        assertTrue(ids.contains("lfm3-1.7b-qad-q4_0"))
        assertTrue(ids.contains("qwen35-4b-q4_k_m"))
        assertTrue(ids.contains("gemma4-e2b-q4_k_m"))

        // Host JVM unit tests use Android's stub org.json.JSONObject, so test the blank
        // guard and exact-KV envelope wiring directly here (JSONObject runs on device/ART).
        assertEquals(-1L, AndroidBackendInfo.parse("").estimatedKvMiB)
        assertEquals(-1L, AndroidBackendInfo().estimatedKvMiB)

        val info = AndroidBackendInfo(
            cpuVariant = "libggml-cpu-android_armv8.6_1.so",
            vulkanDevice = "PowerVR",
            gpuLayers = 99,
            isDory2 = true,
            dory2MaxLoops = 4,
            dory2ActiveLoops = 2,
            dory2KvMode = "last_loop",
            kvType = "q8_0",
            nCtx = 8192,
            nThreads = 4,
            estimatedKvMiB = 135L,
            estimatedTotalMiB = 3282L,
            effectiveLimitMiB = 7168L,
            tuneSummary = "ctx=8192"
        )
        assertEquals("libggml-cpu-android_armv8.6_1.so", info.cpuVariant)
        assertTrue(info.isDory2)
        assertEquals(2, info.dory2ActiveLoops)
        assertEquals(135L, info.estimatedKvMiB)
        assertEquals("", info.gpuBackend)
        assertEquals("", info.gpuDevice)

        val openclInfo = AndroidBackendInfo(
            cpuVariant = "libggml-cpu-android_armv8.6_1.so",
            vulkanDevice = "",
            gpuBackend = "opencl",
            gpuDevice = "Adreno 740",
            gpuLayers = 99
        )
        assertEquals("opencl", openclInfo.gpuBackend)
        assertEquals("Adreno 740", openclInfo.gpuDevice)
        assertEquals("", openclInfo.vulkanDevice)

        val entry = ModelCatalogEntry("dory-local", "Dory 2.0", "4B", "Q4_K_M", 2.6f, "/tmp/dory.gguf")
        val state = SandruneUiState(
            models = listOf(entry),
            selectedModelId = entry.id,
            loadedModelId = entry.id,
            contextSize = 8192,
            backendInfo = info
        )
        assertEquals(135f / 1024f, state.zeroSwapEnvelope.kvGiB, 0.001f)
    }
}
