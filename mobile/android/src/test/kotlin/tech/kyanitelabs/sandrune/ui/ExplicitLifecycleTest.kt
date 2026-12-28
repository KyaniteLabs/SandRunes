package tech.kyanitelabs.sandrune.ui

import java.io.File
import java.nio.file.Files
import java.util.UUID
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assert.*
import org.junit.Test

class ExplicitLifecycleTest {
    @Test fun cancellationAfterTransferClosesOwnedOnly() = runBlocking {
        val transfer = ExplicitLoadTransfer()
        val published = CompletableDeferred<Unit>(); val held = CompletableDeferred<Unit>()
        var closes = 0; var deletes = 0
        val job = launch { transfer.run(load = { transfer.publish(); published.complete(Unit); held.await() }, closeOwned = { closes++ }, removeUnowned = { deletes++ }) }
        published.await(); job.cancelAndJoin()
        assertEquals(1, closes); assertEquals(0, deletes)
    }

    @Test fun cancellationBeforeTransferRemovesUnownedOnly() = runBlocking {
        val transfer = ExplicitLoadTransfer()
        val entered = CompletableDeferred<Unit>(); val held = CompletableDeferred<Unit>()
        var closes = 0; var deletes = 0
        val job = launch { transfer.run(load = { entered.complete(Unit); held.await() }, closeOwned = { closes++ }, removeUnowned = { deletes++ }) }
        entered.await(); job.cancelAndJoin()
        assertEquals(0, closes); assertEquals(1, deletes)
    }

    @Test fun startupScavengePreservesActiveUnmarkedAndForeignDirectories() {
        val root = Files.createTempDirectory("explicit-lease-test").toFile()
        try {
            val live = ExplicitDirectoryLease.create(root)
            val unknown = File(root,"sandrune-explicit-${UUID.randomUUID()}").apply { mkdir() }
            val foreign = File(root,"foreign").apply { mkdir() }
            val orphan = File(root,"sandrune-explicit-${UUID.randomUUID()}").apply { mkdir(); File(this,"owner").writeText("sandrune-explicit-v1\n"); File(this,"lease").writeBytes(byteArrayOf()); File(this,"selected.gguf").writeText("fixture") }
            ExplicitDirectoryLease.scavenge(root)
            assertTrue(live.directory.exists()); assertTrue(unknown.exists()); assertTrue(foreign.exists()); assertFalse(orphan.exists())
            live.remove()
        } finally { root.deleteRecursively() }
    }
}
