package tech.kyanitelabs.sandrune

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.fail
import org.junit.Test

/**
 * Live conformance test executing tests/mesh_ssrf_vectors.json directly against
 * SandruneMeshValidator with zero external JSON library dependencies.
 */
class SandruneMeshSsrfVectorsTest {
    private class MiniJson(private val src: String) {
        private var pos = 0

        fun parse(): Any? {
            skipWs()
            val v = parseVal()
            skipWs()
            if (pos != src.length) throw IllegalStateException("trailing JSON garbage at $pos")
            return v
        }

        private fun skipWs() {
            while (pos < src.length && src[pos].isWhitespace()) pos++
        }

        private fun literal(lit: String, value: Any?): Any? {
            if (!src.startsWith(lit, pos)) throw IllegalStateException("expected $lit at $pos")
            pos += lit.length
            return value
        }

        private fun parseVal(): Any? {
            skipWs()
            if (pos >= src.length) throw IllegalStateException("unexpected EOF")
            return when (src[pos]) {
                '{' -> parseObj()
                '[' -> parseArr()
                '"' -> parseStr()
                't' -> literal("true", true)
                'f' -> literal("false", false)
                'n' -> literal("null", null)
                else -> parseNum()
            }
        }

        private fun parseStr(): String {
            pos++
            val sb = StringBuilder()
            while (pos < src.length) {
                val c = src[pos++]
                if (c == '"') return sb.toString()
                if (c != '\\') {
                    sb.append(c)
                    continue
                }
                if (pos >= src.length) throw IllegalStateException("truncated escape")
                val e = src[pos++]
                val decoded = when (e) {
                    'b' -> '\b'
                    'f' -> '\u000c'
                    'n' -> '\n'
                    'r' -> '\r'
                    't' -> '\t'
                    'u' -> src.substring(pos, pos + 4).toInt(16).toChar().also { pos += 4 }
                    else -> e
                }
                sb.append(decoded)
            }
            throw IllegalStateException("unterminated string")
        }

        private fun parseNum(): Long {
            val start = pos
            if (src[pos] == '-') pos++
            while (pos < src.length && src[pos].isDigit()) pos++
            return src.substring(start, pos).toLong()
        }

        private inline fun parseSeq(close: Char, onItem: () -> Unit) {
            pos++
            skipWs()
            if (src[pos] == close) {
                pos++
                return
            }
            while (true) {
                onItem()
                skipWs()
                when (src[pos++]) {
                    close -> return
                    ',' -> Unit
                    else -> throw IllegalStateException("expected ',' or '$close'")
                }
            }
        }

        private fun parseArr(): List<Any?> = mutableListOf<Any?>().also { out ->
            parseSeq(']') { out.add(parseVal()) }
        }

        private fun parseObj(): Map<String, Any?> = linkedMapOf<String, Any?>().also { out ->
            parseSeq('}') {
                skipWs()
                val k = parseStr()
                skipWs()
                if (src[pos++] != ':') throw IllegalStateException("expected ':'")
                out[k] = parseVal()
            }
        }
    }

    private fun locateVectorsFile(): File {
        val prefixes = listOf("", "../", "../../", "../../../")
        return prefixes.map { File("${it}tests/mesh_ssrf_vectors.json") }.firstOrNull { it.isFile }
            ?: error("Could not locate tests/mesh_ssrf_vectors.json from ${File(".").absolutePath}")
    }

    @Suppress("UNCHECKED_CAST")
    @Test
    fun sharedMeshSsrfVectorsPassLive() {
        val root = MiniJson(locateVectorsFile().readText(Charsets.UTF_8)).parse() as Map<String, Any?>

        val allowed = root["allowed_hosts"] as List<Map<String, Any?>>
        assertFalse("allowed_hosts must be non-empty", allowed.isEmpty())
        for (entry in allowed) {
            val input = entry["input"] as String
            val (actualCanon, actualTransport) = SandruneMeshValidator.classifyHost(input)
            assertEquals("canonical mismatch for $input", entry["canonical"] as String, actualCanon)
            val transportName = actualTransport.name.lowercase()
            assertEquals("transport mismatch for $input", entry["transport"] as String, transportName)
        }

        val rejected = root["rejected_hosts"] as List<String>
        assertFalse("rejected_hosts must be non-empty", rejected.isEmpty())
        for (bad in rejected) {
            try {
                SandruneMeshValidator.classifyHost(bad)
                fail("Expected IllegalArgumentException for rejected host '$bad'")
            } catch (_: IllegalArgumentException) {
                // Expected fail-closed rejection.
            }
        }

        val peerIds = root["peer_ids"] as List<Map<String, Any?>>
        assertFalse("peer_ids must be non-empty", peerIds.isEmpty())
        for (entry in peerIds) {
            val host = entry["host"] as String
            val port = (entry["port"] as Long).toInt()
            assertEquals("peerId mismatch for $host:$port", entry["expected"] as String, SandruneMeshValidator.peerId(host, port))
        }
    }
}
