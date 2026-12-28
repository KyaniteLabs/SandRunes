package tech.kyanitelabs.sandrune.ui

import android.system.Os
import android.system.OsConstants
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.io.FileInputStream
import java.nio.file.Files
import java.nio.file.StandardCopyOption

@RunWith(AndroidJUnit4::class)
class ExplicitEngramIdentityTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext

    @Test
    fun testSamePathSameSizeReplacementChangesIdentity() {
        val dir = Files.createTempDirectory(context.cacheDir.toPath(), "keng-identity-").toFile()
        try {
            val model = File(dir, "model.gguf").apply { writeBytes(byteArrayOf(0x47,0x47,0x55,0x46,1)) }
            val captured = LocalFileIdentity.capture(model)
            val replacement = File(dir, "replacement.gguf").apply { writeBytes(byteArrayOf(0x47,0x47,0x55,0x46,2)) }
            Files.move(replacement.toPath(), model.toPath(), StandardCopyOption.REPLACE_EXISTING)
            assertEquals(captured.size, LocalFileIdentity.capture(model).size)
            assertFalse(captured == LocalFileIdentity.capture(model))
        } finally { dir.deleteRecursively() }
    }

    @Test
    fun testKengSnapshotNeverCopiesSubstitutedPathAfterOpen() {
        val dir = Files.createTempDirectory(context.cacheDir.toPath(), "keng-open-").toFile()
        try {
            val original = byteArrayOf(0x4b,0x45,0x4e,0x47,1)
            val source = File(dir, "model.keng").apply { writeBytes(original) }
            val dest = File(dir, "private.keng")
            val fd = Os.open(source.absolutePath, OsConstants.O_RDONLY or OsConstants.O_NOFOLLOW, 0)
            FileInputStream(fd).use { input ->
                val captured = LocalFileIdentity.descriptor(fd)
                val replacement = File(dir, "replacement.keng").apply { writeBytes(byteArrayOf(0x4b,0x45,0x4e,0x47,2)) }
                Files.move(replacement.toPath(), source.toPath(), StandardCopyOption.REPLACE_EXISTING)
                val result = runCatching { copyChecked(input, captured, byteArrayOf(0x4b,0x45,0x4e,0x47), dest) { true } }
                if (result.isSuccess) assertTrue(dest.readBytes().contentEquals(original)) else assertFalse(dest.exists())
            }
        } finally { dir.deleteRecursively() }
    }
}
