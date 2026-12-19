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

        private fun parseVal(): Any? {
            skipWs()
            if (pos >= src.length) throw IllegalStateException("unexpected EOF")
            return when (src[pos]) {
                '{' -> parseObj()
                '[' -> parseArr()
                '"' -> parseStr()
                't' -> { expect("true"); true }
                'f' -> { expect("false"); false }
                'n' -> { expect("null"); null }
                else -> parseNum()
            }
        }

        private fun expect(lit: String) {
            if (!src.startsWith(lit, pos)) throw IllegalStateException("expected $lit at $pos")
            pos += lit.length
        }

        private fun parseStr(): String {
            pos++ // '"'
            val sb = StringBuilder()
            while (pos < src.length) {
                val c = src[pos++]
                if (c == '"') return sb.toString()
                if (c == '\\') {
                    if (pos >= src.length) throw IllegalStateException("truncated escape")
                    when (val e = src[pos++]) {
                        '"', '\\', '/' -> sb.append(e)
                        'b' -> sb.append('\b')
                        'f' -> sb.append('\u000c')
                        'n' -> sb.append('\n')
                        'r' -> sb.append('\r')
                        't' -> sb.append('\t')
                        'u' -> {
                            val hex = src.substring(pos, pos + 4)
                            pos += 4
                            sb.append(hex.toInt(16).toChar())
                        }
                        else -> sb.append(e)
                    }
                } else {
                    sb.append(c)
                }
            }
            throw IllegalStateException("unterminated string")
        }

        private fun parseNum(): Long {
            val start = pos
            if (src[pos] == '-') pos++
            while (pos < src.length && src[pos].isDigit()) pos++
            return src.substring(start, pos).toLong()
        }

        private fun parseArr(): List<Any?> {
            pos++ // '['
            val out = mutableListOf<Any?>()
            skipWs()
            if (src[pos] == ']') { pos++; return out }
            while (true) {
                out.add(parseVal())
                skipWs()
                when (src[pos++]) {
                    ']' -> return out
                    ',' -> Unit
                    else -> throw IllegalStateException("expected ',' or ']'")
                }
            }
        }

        private fun parseObj(): Map<String, Any?> {
            pos++ // '{'
            val out = linkedMapOf<String, Any?>()
            skipWs()
            if (src[pos] == '}') { pos++; return out }
            while (true) {
                skipWs()
                val k = parseStr()
                skipWs()
                if (src[pos++] != ':') throw IllegalStateException("expected ':'")
                out[k] = parseVal()
                skipWs()
                when (src[pos++]) {
                    '}' -> return out
                    ',' -> Unit
                    else -> throw IllegalStateException("expected ',' or '}'")
                }
            }
        }
    }

    private fun locateVectorsFile(): File {
        val candidates = listOf(
            File("tests/mesh_ssrf_vectors.json"),
            File("../tests/mesh_ssrf_vectors.json"),
            File("../../tests/mesh_ssrf_vectors.json"),
            File("../../../tests/mesh_ssrf_vectors.json")
        )
        return candidates.firstOrNull { it.isFile }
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
            val expectedCanon = entry["canonical"] as String
            val expectedTransport = entry["transport"] as String
            val (actualCanon, actualTransport) = SandruneMeshValidator.classifyHost(input)
            assertEquals("canonical mismatch for $input", expectedCanon, actualCanon)
            val transportName = when (actualTransport) {
                MeshTransport.LOOPBACK -> "loopback"
                MeshTransport.LAN -> "lan"
                MeshTransport.TAILNET -> "tailnet"
            }
            assertEquals("transport mismatch for $input", expectedTransport, transportName)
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
            val expected = entry["expected"] as String
            assertEquals("peerId mismatch for $host:$port", expected, SandruneMeshValidator.peerId(host, port))
        }
    }
}
