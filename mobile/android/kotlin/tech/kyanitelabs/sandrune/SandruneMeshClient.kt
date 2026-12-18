package tech.kyanitelabs.sandrune

import android.content.Context
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL
import java.nio.charset.StandardCharsets

/**
 * SandRunes Mesh client for Android: NsdManager LAN (_sandrune._tcp.) discovery,
 * Tailnet (100.64.0.0/10 / *.ts.net) SSRF-safe validation, and streaming SSE
 * chat completions against any shared SandRunes node without loading a local GGUF.
 */
enum class MeshTransport(val badge: String) {
    TAILNET("TAILNET"),
    LAN("LAN"),
    LOOPBACK("LOCAL")
}

data class MeshPeer(
    val id: String,
    val name: String,
    val host: String,
    val port: Int = 8080,
    val scheme: String = "http",
    val transport: MeshTransport,
    val gpu: String = "",
    val activeModel: String = "",
    val authRequired: Boolean = false
) {
    val baseUrl: String
        get() = "$scheme://${if (host.contains(':')) "[$host]" else host}:$port"
}

object SandruneMeshValidator {
    const val SERVICE_TYPE = "_sandrune._tcp."
    private val LABEL_RE = Regex("^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")

    fun peerId(host: String, port: Int): String {
        val raw = "${host.lowercase()}:$port".toByteArray(StandardCharsets.UTF_8)
        var hash = -3750763034362895579L // 0xcbf29ce484222325
        for (b in raw) {
            hash = hash xor (b.toLong() and 0xffL)
            hash *= 1099511628211L
        }
        return "peer-%012x".format(hash and 0x0000ffffffffffffL)
    }

    fun classifyHost(rawHost: String): Pair<String, MeshTransport> {
        val trimmed = rawHost.trim()
        require(trimmed.isNotEmpty()) { "Mesh host must not be empty" }
        require(trimmed.none { it.code < 32 || it.code == 127 }) { "Control characters not permitted" }
        var host = trimmed
        if (host.startsWith("[") && host.endsWith("]")) {
            host = host.substring(1, host.length - 1)
        }
        if (host.endsWith(".")) {
            host = host.dropLast(1)
        }
        host = host.lowercase()
        require(host.isNotEmpty() && host.length <= 253) { "Invalid host length" }
        require(host.none { it in charArrayOf('/', '\\', '@', '?', '#', ' ', '\t') }) {
            "Malformed mesh host: $rawHost"
        }
        if (host == "localhost" || host == "::1") {
            return host to MeshTransport.LOOPBACK
        }
        val ipv4 = parseIpv4(host)
        if (ipv4 != null) {
            val a = ipv4[0]
            val b = ipv4[1]
            require(a != 0 && a < 224) { "Multicast/unspecified host rejected: $host" }
            if (a == 127) return host to MeshTransport.LOOPBACK
            require(!(a == 169 && b == 254)) { "Link-local/metadata host rejected: $host" }
            if (a == 100 && b in 64..127) return host to MeshTransport.TAILNET
            if (a == 10 || (a == 172 && b in 16..31) || (a == 192 && b == 168)) {
                return host to MeshTransport.LAN
            }
            throw IllegalArgumentException("Public IPv4 host rejected: $host")
        }
        if (host.contains(':')) {
            if (host.startsWith("fd7a:115c:a1e0:")) return host to MeshTransport.TAILNET
            if (host.startsWith("fc") || host.startsWith("fd")) return host to MeshTransport.LAN
            throw IllegalArgumentException("Public or link-local IPv6 rejected: $host")
        }
        val labels = host.split(".")
        require(labels.size >= 2 && labels.all { LABEL_RE.matches(it) }) { "Invalid hostname: $rawHost" }
        if (host.endsWith(".ts.net")) return host to MeshTransport.TAILNET
        if (host.endsWith(".local")) return host to MeshTransport.LAN
        throw IllegalArgumentException("Only RFC1918 LAN, Tailnet (100.64/10, *.ts.net), *.local, or localhost allowed")
    }

    private fun parseIpv4(host: String): IntArray? {
        val parts = host.split(".")
        if (parts.size != 4) return null
        val out = IntArray(4)
        for (i in 0..3) {
            val v = parts[i].toIntOrNull() ?: return null
            if (v !in 0..255) return null
            out[i] = v
        }
        return out
    }
}

class SandruneMeshClient(context: Context? = null) {
    private val nsdManager: NsdManager? = context?.getSystemService(Context.NSD_SERVICE) as? NsdManager
    private var activeListener: NsdManager.DiscoveryListener? = null

    fun startLanDiscovery(onPeer: (MeshPeer) -> Unit) {
        val mgr = nsdManager ?: return
        stopLanDiscovery()
        val listener = object : NsdManager.DiscoveryListener {
            override fun onDiscoveryStarted(regType: String) {}
            override fun onServiceFound(serviceInfo: NsdServiceInfo) {
                @Suppress("DEPRECATION")
                mgr.resolveService(serviceInfo, object : NsdManager.ResolveListener {
                    override fun onResolveFailed(info: NsdServiceInfo, errorCode: Int) {}
                    override fun onServiceResolved(info: NsdServiceInfo) {
                        val addr = info.host?.hostAddress ?: return
                        val port = info.port
                        if (port !in 1..65535) return
                        val (canonHost, transport) = runCatching {
                            SandruneMeshValidator.classifyHost(addr)
                        }.getOrNull() ?: return
                        val attrs = info.attributes
                        fun attr(k: String): String =
                            attrs[k]?.toString(StandardCharsets.UTF_8)?.trim().orEmpty()
                        val node = attr("node").ifEmpty { info.serviceName }
                        onPeer(
                            MeshPeer(
                                id = SandruneMeshValidator.peerId(canonHost, port),
                                name = node,
                                host = canonHost,
                                port = port,
                                transport = transport,
                                gpu = attr("gpu"),
                                activeModel = attr("model"),
                                authRequired = attr("auth").equals("bearer", ignoreCase = true)
                            )
                        )
                    }
                })
            }
            override fun onServiceLost(serviceInfo: NsdServiceInfo) {}
            override fun onDiscoveryStopped(serviceType: String) {}
            override fun onStartDiscoveryFailed(serviceType: String, errorCode: Int) { stopLanDiscovery() }
            override fun onStopDiscoveryFailed(serviceType: String, errorCode: Int) { stopLanDiscovery() }
        }
        activeListener = listener
        mgr.discoverServices(SandruneMeshValidator.SERVICE_TYPE, NsdManager.PROTOCOL_DNS_SD, listener)
    }

    fun stopLanDiscovery() {
        val mgr = nsdManager ?: return
        val listener = activeListener ?: return
        activeListener = null
        runCatching { mgr.stopServiceDiscovery(listener) }
    }

    /**
     * Stream a prompt against a validated LAN/Tailnet SandRunes server using
     * OpenAI-compatible `/v1/chat/completions` SSE with redirects disabled.
     */
    fun streamChat(
        peer: MeshPeer,
        prompt: String,
        token: String? = null,
        maxTokens: Int = 512,
        onDelta: (String) -> Unit
    ): String {
        SandruneMeshValidator.classifyHost(peer.host)
        require(peer.port in 1..65535) { "Invalid peer port: ${peer.port}" }
        val conn = (URL("${peer.baseUrl}/v1/chat/completions").openConnection() as HttpURLConnection).apply {
            instanceFollowRedirects = false
            requestMethod = "POST"
            connectTimeout = 5000
            readTimeout = 60000
            doOutput = true
            setRequestProperty("Content-Type", "application/json")
            setRequestProperty("Accept", "text/event-stream")
            if (!token.isNullOrBlank()) {
                setRequestProperty("Authorization", "Bearer ${token.trim()}")
            }
        }
        val escapedPrompt = prompt
            .replace("\\", "\\\\")
            .replace("\"", "\\\"")
            .replace("\n", "\\n")
            .replace("\r", "\\r")
        val model = peer.activeModel.ifEmpty { "local" }.replace("\"", "")
        val payload = """{"model":"$model","messages":[{"role":"user","content":"$escapedPrompt"}],"max_tokens":$maxTokens,"stream":true}"""
        val full = StringBuilder()
        try {
            conn.outputStream.use { it.write(payload.toByteArray(StandardCharsets.UTF_8)) }
            val code = conn.responseCode
            check(code == 200) { "Mesh peer returned HTTP $code" }
            BufferedReader(InputStreamReader(conn.inputStream, StandardCharsets.UTF_8)).use { reader ->
                while (true) {
                    val line = reader.readLine() ?: break
                    if (!line.startsWith("data:")) continue
                    val data = line.substring(5).trim()
                    if (data == "[DONE]") break
                    val marker = "\"content\":\""
                    val idx = data.indexOf(marker)
                    if (idx >= 0) {
                        val sb = StringBuilder()
                        var i = idx + marker.length
                        while (i < data.length) {
                            val ch = data[i]
                            if (ch == '\\' && i + 1 < data.length) {
                                when (val nxt = data[i + 1]) {
                                    'n' -> sb.append('\n')
                                    'r' -> sb.append('\r')
                                    't' -> sb.append('\t')
                                    '"', '\\' -> sb.append(nxt)
                                    else -> sb.append(nxt)
                                }
                                i += 2
                            } else if (ch == '"') {
                                break
                            } else {
                                sb.append(ch)
                                i += 1
                            }
                        }
                        if (sb.isNotEmpty()) {
                            val chunk = sb.toString()
                            full.append(chunk)
                            onDelta(chunk)
                        }
                    }
                }
            }
        } finally {
            conn.disconnect()
        }
        return full.toString()
    }
}
