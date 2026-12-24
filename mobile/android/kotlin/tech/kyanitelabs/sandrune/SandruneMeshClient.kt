package tech.kyanitelabs.sandrune

import android.content.Context
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import org.json.JSONArray
import org.json.JSONObject
import java.io.FilterInputStream
import java.io.InputStream
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.Inet4Address
import java.net.Inet6Address
import java.net.InetAddress
import java.net.Proxy
import java.net.URL
import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import java.util.concurrent.ExecutorService
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import javax.net.ssl.HostnameVerifier
import javax.net.ssl.HttpsURLConnection
import javax.net.ssl.SNIHostName
import javax.net.ssl.SSLSocket
import javax.net.ssl.SSLSocketFactory

/**
 * SandRunes Mesh client for Android: NsdManager LAN (_sandrune._tcp.) discovery,
 * Tailnet (100.64.0.0/10 / *.ts.net) SSRF-safe validation + single-lookup DNS pinning,
 * Proxy.NO_PROXY isolation, and streaming SSE chat completions against any shared
 * SandRunes node without loading a local GGUF.
 */
enum class MeshTransport(val badge: String) {
    TAILNET("TAILNET"),
    LAN("LAN"),
    LOOPBACK("LOCAL")
}

enum class NodeRole(val wire: String) {
    SERVING("serving"),
    STANDBY("standby"),
    RPC_WORKER("rpc-worker"),
    CLIENT_ONLY("client-only"),
    TAILNET_PEER("tailnet-peer")
}

data class NodeServerInfo(
    val port: Int,
    val models: List<String> = emptyList(),
    val activeModel: String = "",
    val authRequired: Boolean = false
)

data class NodeManifest(
    val nodeName: String,
    val role: NodeRole,
    val sandruneVersion: String,
    val gpu: String,
    val thermalC: Double?,
    val rpcActive: Boolean,
    val rdmaCapable: Boolean,
    val servers: List<NodeServerInfo> = emptyList()
) {
    val primaryServerPort: Int
        get() = servers.firstOrNull()?.port ?: SandruneMeshValidator.DEFAULT_INFERENCE_PORT
}

data class MeshPeer(
    val id: String,
    val name: String,
    val host: String,
    val port: Int = SandruneMeshValidator.DEFAULT_INFERENCE_PORT,
    val scheme: String = "http",
    val transport: MeshTransport,
    val gpu: String = "",
    val activeModel: String = "",
    val authRequired: Boolean = false,
    val pinnedIp: String? = null,
    val role: NodeRole = NodeRole.SERVING,
    val linkMode: String = "unknown",
    val sandruneInstalled: Boolean = true,
    val thermalC: Double? = null,
    val slotsBusy: Int = 0,
    val slotsTotal: Int = 0,
    val beaconPort: Int? = null,
    val rpcActive: Boolean = false,
    val rdmaCapable: Boolean = false
) {
    val baseUrl: String
        get() = "$scheme://${if (host.contains(':')) "[$host]" else host}:$port"
}

data class PinnedMeshEndpoint(
    val canonicalHost: String,
    val pinnedIp: String,
    val port: Int,
    val scheme: String,
    val transport: MeshTransport,
    val hostHeader: String
)

object SandruneMeshValidator {
    const val SERVICE_TYPE = "_sandrune._tcp."
    const val NODE_SERVICE_TYPE = "_sandrune-node._tcp."
    const val DEFAULT_BEACON_PORT = 7331
    const val DEFAULT_INFERENCE_PORT = 8080
    val LOCAL_DEVICE_ROLE = NodeRole.CLIENT_ONLY
    const val MAX_TXT_FIELD_LEN = 128
    const val MAX_SSE_TOTAL_BYTES = 4 * 1024 * 1024
    const val MAX_SSE_LINE_CHARS = 65536
    private val LABEL_RE = Regex("^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")

    fun sanitizeTxtField(raw: String?, maxLen: Int = MAX_TXT_FIELD_LEN): String {
        if (raw.isNullOrEmpty()) return ""
        val sb = StringBuilder(minOf(raw.length, maxLen))
        for (ch in raw) {
            if (sb.length >= maxLen) break
            if (ch.code in 32..126) {
                sb.append(ch)
            }
        }
        return sb.toString().trim()
    }

    fun peerId(host: String, port: Int): String {
        val digest = MessageDigest.getInstance("SHA-256")
            .digest("${host.lowercase()}:$port".toByteArray(StandardCharsets.UTF_8))
        val sb = StringBuilder("peer-")
        for (i in 0 until 6) {
            sb.append("%02x".format(digest[i].toInt() and 0xff))
        }
        return sb.toString()
    }

    fun validateScheme(rawScheme: String): String {
        val s = rawScheme.trim().lowercase()
        require(s == "http" || s == "https") { "Invalid mesh scheme: $rawScheme" }
        return s
    }

    fun validateToken(token: String?): String? {
        if (token.isNullOrBlank()) return null
        val t = token.trim()
        require(t.none { it.code < 32 || it.code == 127 }) { "Control characters not permitted in bearer token" }
        return t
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
        require(host.none { it in charArrayOf('/', '\\', '@', '?', '#', ' ', '\t', '%') }) {
            "Malformed mesh host: $rawHost"
        }
        if (host == "localhost") {
            return "localhost" to MeshTransport.LOOPBACK
        }
        val ipv4 = parseIpv4(host)
        if (ipv4 != null) {
            val canon = "${ipv4[0]}.${ipv4[1]}.${ipv4[2]}.${ipv4[3]}"
            return classifyIpv4Bytes(ipv4, canon)
        }
        if (host.contains(':')) {
            return classifyIpv6Literal(host)
        }
        val labels = host.split(".")
        require(labels.size >= 2 && labels.all { LABEL_RE.matches(it) }) { "Invalid hostname: $rawHost" }
        if (host.endsWith(".ts.net")) return host to MeshTransport.TAILNET
        if (host.endsWith(".local")) return host to MeshTransport.LAN
        throw IllegalArgumentException("Only RFC1918 LAN, Tailnet (100.64/10, *.ts.net), *.local, or localhost allowed")
    }

    private fun classifyIpv4Bytes(ipv4: IntArray, canon: String): Pair<String, MeshTransport> {
        val a = ipv4[0]
        val b = ipv4[1]
        require(a != 0 && a < 224) { "Multicast/unspecified host rejected: $canon" }
        if (a == 127) return canon to MeshTransport.LOOPBACK
        require(!(a == 169 && b == 254)) { "Link-local/metadata host rejected: $canon" }
        if (a == 100 && b in 64..127) return canon to MeshTransport.TAILNET
        if (a == 10 || (a == 172 && b in 16..31) || (a == 192 && b == 168)) {
            return canon to MeshTransport.LAN
        }
        throw IllegalArgumentException("Public IPv4 host rejected: $canon")
    }

    private fun classifyIpv6Literal(host: String): Pair<String, MeshTransport> {
        require(!host.contains('%')) { "IPv6 zone IDs rejected: $host" }
        // Only allow hex digits, colons, and dots (for IPv4-mapped IPv6); never trigger DNS lookup.
        require(host.all { it in '0'..'9' || it in 'a'..'f' || it == ':' || it == '.' }) {
            "Malformed IPv6 literal: $host"
        }
        val addr = runCatching { InetAddress.getByName("[$host]") }.getOrNull()
            ?: throw IllegalArgumentException("Invalid IPv6 literal: $host")
        if (addr is Inet4Address) {
            val raw = addr.address
            val v4 = intArrayOf(raw[0].toInt() and 0xff, raw[1].toInt() and 0xff, raw[2].toInt() and 0xff, raw[3].toInt() and 0xff)
            return classifyIpv4Bytes(v4, "${v4[0]}.${v4[1]}.${v4[2]}.${v4[3]}")
        }
        require(addr is Inet6Address) { "Invalid IPv6 literal: $host" }
        val bytes = addr.address
        require(bytes.size == 16) { "Invalid IPv6 byte length" }
        val canon = formatIpv6Rfc5952(bytes)
        // Reject unspecified (::) and multicast (ff00::/8)
        require(!addr.isAnyLocalAddress && !addr.isMulticastAddress) { "Multicast/unspecified IPv6 rejected: $canon" }
        if (addr.isLoopbackAddress) return canon to MeshTransport.LOOPBACK
        // Reject link-local (fe80::/10)
        val b0 = bytes[0].toInt() and 0xff
        val b1 = bytes[1].toInt() and 0xff
        require(!(b0 == 0xfe && (b1 and 0xc0) == 0x80)) { "IPv6 link-local rejected: $canon" }
        // Tailscale IPv6 ULA prefix fd7a:115c:a1e0::/48
        if (b0 == 0xfd && b1 == 0x7a &&
            (bytes[2].toInt() and 0xff) == 0x11 && (bytes[3].toInt() and 0xff) == 0x5c &&
            (bytes[4].toInt() and 0xff) == 0xa1 && (bytes[5].toInt() and 0xff) == 0xe0
        ) {
            return canon to MeshTransport.TAILNET
        }
        // RFC4193 ULA fc00::/7
        if ((b0 and 0xfe) == 0xfc) {
            return canon to MeshTransport.LAN
        }
        throw IllegalArgumentException("Public or non-ULA IPv6 rejected: $canon")
    }

    /**
     * Deduplicate LAN vs (Tailnet) peer entries for the same logical node & port (Closes #285).
     * Prefers active/Tailnet-reachable entries and suppresses offline LAN ghosts.
     */
    fun deduplicatePeers(peers: List<MeshPeer>, onlineIds: Set<String> = emptySet()): List<MeshPeer> {
        fun baseKey(p: MeshPeer): String {
            var n = p.name.trim().lowercase()
            if (n.endsWith(" (tailnet)")) {
                n = n.removeSuffix(" (tailnet)").trim()
            }
            return "$n|${p.port}"
        }
        fun rank(p: MeshPeer): Int {
            var score = 0
            val isOnline = p.id in onlineIds || p.activeModel.isNotEmpty()
            if (isOnline) score += 100
            if (p.transport == MeshTransport.LAN && isOnline) score += 10
            if (p.transport == MeshTransport.TAILNET && isOnline) score += 8
            if (p.gpu.isNotEmpty()) score += 2
            return score
        }
        val best = LinkedHashMap<String, MeshPeer>()
        for (peer in peers) {
            val k = baseKey(peer)
            val prev = best[k]
            if (prev == null || rank(peer) > rank(prev)) {
                best[k] = peer
            }
        }
        return best.values.toList()
    }

    fun isIpLiteral(canonHost: String): Boolean =
        parseIpv4(canonHost) != null || canonHost.contains(':')

    /**
     * Validate host, scheme, and port; resolve DNS once for .local/.ts.net hosts,
     * validate EVERY returned IP via classifyHost(), and return a pinned numeric IP.
     */
    fun resolveAndPinEndpoint(
        host: String,
        port: Int,
        scheme: String = "http",
        expectedPinnedIp: String? = null
    ): PinnedMeshEndpoint {
        val cleanScheme = validateScheme(scheme)
        require(port in 1..65535) { "Invalid peer port: $port" }
        val (canon, transport) = classifyHost(host)
        val pinnedIp = when {
            canon == "localhost" -> "127.0.0.1"
            isIpLiteral(canon) -> canon
            else -> {
                val addrs = InetAddress.getAllByName(canon)
                require(addrs.isNotEmpty()) { "Failed to resolve mesh host: $canon" }
                val validated = mutableListOf<String>()
                for (a in addrs) {
                    val rawIp = (a.hostAddress ?: continue).substringBefore('%')
                    val (vIp, vTransport) = classifyHost(rawIp)
                    require(isIpLiteral(vIp)) { "Mesh host resolved to non-IP: $vIp" }
                    if (canon.endsWith(".ts.net")) {
                        require(vTransport == MeshTransport.TAILNET) {
                            "Tailnet host $canon resolved to non-tailnet IP $vIp ($vTransport)"
                        }
                    } else if (canon.endsWith(".local")) {
                        require(vTransport == MeshTransport.LAN) {
                            "LAN host $canon resolved to non-lan IP $vIp ($vTransport)"
                        }
                    }
                    if (vIp !in validated) validated.add(vIp)
                }
                require(validated.isNotEmpty()) { "Mesh host resolved to no usable addresses: $canon" }
                if (!expectedPinnedIp.isNullOrBlank()) {
                    require(expectedPinnedIp in validated) {
                        "Pinned IP mismatch for $canon (expected $expectedPinnedIp, resolved $validated)"
                    }
                    expectedPinnedIp
                } else {
                    validated.firstOrNull { !it.contains(':') } ?: validated.first()
                }
            }
        }
        if (!expectedPinnedIp.isNullOrBlank() && pinnedIp != expectedPinnedIp) {
            throw IllegalArgumentException("Pinned IP mismatch for $canon (expected $expectedPinnedIp, got $pinnedIp)")
        }
        val defaultPort = if (cleanScheme == "https") 443 else 80
        val hostPart = if (canon.contains(':')) "[$canon]" else canon
        val hostHeader = if (port == defaultPort) hostPart else "$hostPart:$port"
        return PinnedMeshEndpoint(
            canonicalHost = canon,
            pinnedIp = pinnedIp,
            port = port,
            scheme = cleanScheme,
            transport = transport,
            hostHeader = hostHeader
        )
    }

    private fun formatIpv6Rfc5952(bytes: ByteArray): String {
        val h = IntArray(8) { i ->
            ((bytes[i * 2].toInt() and 0xff) shl 8) or (bytes[i * 2 + 1].toInt() and 0xff)
        }
        var bestStart = -1
        var bestLen = 0
        var curStart = -1
        var curLen = 0
        for (i in 0 until 8) {
            if (h[i] == 0) {
                if (curStart == -1) {
                    curStart = i
                    curLen = 1
                } else {
                    curLen++
                }
                if (curLen > bestLen) {
                    bestStart = curStart
                    bestLen = curLen
                }
            } else {
                curStart = -1
                curLen = 0
            }
        }
        if (bestLen < 2) {
            bestStart = -1
            bestLen = 0
        }
        val sb = StringBuilder()
        var i = 0
        while (i < 8) {
            if (i == bestStart) {
                sb.append("::")
                i += bestLen
                if (i >= 8) break
            } else {
                if (sb.isNotEmpty() && sb[sb.length - 1] != ':') {
                    sb.append(':')
                }
                sb.append(h[i].toString(16))
                i++
            }
        }
        return sb.toString()
    }

    private fun parseIpv4(host: String): IntArray? {
        val parts = host.split(".")
        if (parts.size != 4) return null
        val out = IntArray(4)
        for (i in 0..3) {
            val p = parts[i]
            if (p.isEmpty() || p.length > 3) return null
            // Reject octal-ambiguous leading zeros (e.g. 172.016.0.1, 010.0.0.1)
            if (p.length > 1 && p[0] == '0') return null
            if (!p.all { it in '0'..'9' }) return null
            val v = p.toIntOrNull() ?: return null
            if (v !in 0..255) return null
            out[i] = v
        }
        return out
    }
}

private class PinnedSniSSLSocketFactory(
    private val delegate: SSLSocketFactory,
    private val sniHost: String
) : SSLSocketFactory() {
    override fun getDefaultCipherSuites(): Array<String> = delegate.defaultCipherSuites
    override fun getSupportedCipherSuites(): Array<String> = delegate.supportedCipherSuites

    private fun configureSni(sock: java.net.Socket): java.net.Socket {
        if (sock is SSLSocket && !SandruneMeshValidator.isIpLiteral(sniHost)) {
            val params = sock.sslParameters
            params.serverNames = listOf(SNIHostName(sniHost))
            params.endpointIdentificationAlgorithm = "HTTPS"
            sock.sslParameters = params
        }
        return sock
    }

    override fun createSocket(s: java.net.Socket, host: String, port: Int, autoClose: Boolean) =
        configureSni(delegate.createSocket(s, sniHost, port, autoClose))

    override fun createSocket(host: String, port: Int) =
        configureSni(delegate.createSocket(host, port))

    override fun createSocket(host: String, port: Int, localHost: InetAddress, localPort: Int) =
        configureSni(delegate.createSocket(host, port, localHost, localPort))

    override fun createSocket(host: InetAddress, port: Int) =
        configureSni(delegate.createSocket(host, port))

    override fun createSocket(address: InetAddress, port: Int, localAddress: InetAddress, localPort: Int) =
        configureSni(delegate.createSocket(address, port, localAddress, localPort))
}

private class BoundedInputStream(
    input: InputStream,
    private val maxBytes: Long
) : FilterInputStream(input) {
    private var bytesRead: Long = 0L

    override fun read(): Int {
        val b = super.read()
        if (b >= 0) {
            bytesRead += 1L
            if (bytesRead > maxBytes) {
                throw IllegalStateException("SSE stream exceeded safety byte cap")
            }
        }
        return b
    }

    override fun read(b: ByteArray, off: Int, len: Int): Int {
        val n = super.read(b, off, len)
        if (n > 0) {
            bytesRead += n.toLong()
            if (bytesRead > maxBytes) {
                throw IllegalStateException("SSE stream exceeded safety byte cap")
            }
        }
        return n
    }
}

class SandruneMeshClient(context: Context? = null) {
    private val nsdManager: NsdManager? = context?.getSystemService(Context.NSD_SERVICE) as? NsdManager
    private var activeListener: NsdManager.DiscoveryListener? = null
    private var activeNodeListener: NsdManager.DiscoveryListener? = null
    // Monotonic generation fence: bumped on every start/stop so a manifest probe that
    // resolves after discovery was torn down (or restarted) is dropped on completion.
    private val discoveryGeneration = AtomicLong(0L)
    private val probeExecutor: ExecutorService = ThreadPoolExecutor(
        2,
        4,
        30L,
        TimeUnit.SECONDS,
        LinkedBlockingQueue(32),
        ThreadPoolExecutor.DiscardPolicy()
    ).apply {
        allowCoreThreadTimeOut(true)
    }

    private fun readBoundedLine(reader: InputStreamReader, maxChars: Int): String? {
        val sb = StringBuilder()
        var sawAny = false
        while (true) {
            val ch = reader.read()
            if (ch < 0) {
                if (sb.length > maxChars) {
                    throw IllegalStateException("SSE line exceeded safety cap")
                }
                return if (sawAny) sb.toString() else null
            }
            sawAny = true
            if (ch == '\n'.code) {
                if (sb.isNotEmpty() && sb[sb.length - 1] == '\r') {
                    sb.setLength(sb.length - 1)
                }
                if (sb.length > maxChars) {
                    throw IllegalStateException("SSE line exceeded safety cap")
                }
                return sb.toString()
            }
            sb.append(ch.toChar())
            if (sb.length > maxChars + 1 || (sb.length == maxChars + 1 && ch != '\r'.code)) {
                throw IllegalStateException("SSE line exceeded safety cap")
            }
        }
    }

    fun startLanDiscovery(onPeer: (MeshPeer) -> Unit) {
        val mgr = nsdManager ?: return
        stopLanDiscovery()
        val sessionGen = discoveryGeneration.incrementAndGet()
        val listener = object : NsdManager.DiscoveryListener {
            override fun onDiscoveryStarted(regType: String) {}
            override fun onServiceFound(serviceInfo: NsdServiceInfo) {
                if (discoveryGeneration.get() != sessionGen) return
                @Suppress("DEPRECATION")
                mgr.resolveService(serviceInfo, object : NsdManager.ResolveListener {
                    override fun onResolveFailed(info: NsdServiceInfo, errorCode: Int) {}
                    override fun onServiceResolved(info: NsdServiceInfo) {
                        if (discoveryGeneration.get() != sessionGen) return
                        val addr = info.host?.hostAddress?.substringBefore('%') ?: return
                        val port = info.port
                        if (port !in 1..65535) return
                        val (canonHost, transport) = runCatching {
                            SandruneMeshValidator.classifyHost(addr)
                        }.getOrNull() ?: return
                        if (transport != MeshTransport.LAN) return
                        val attrs = info.attributes
                        fun attr(k: String): String =
                            SandruneMeshValidator.sanitizeTxtField(attrs[k]?.toString(StandardCharsets.UTF_8))
                        val node = attr("node").ifEmpty { SandruneMeshValidator.sanitizeTxtField(info.serviceName) }
                        if (discoveryGeneration.get() != sessionGen) return
                        onPeer(
                            MeshPeer(
                                id = SandruneMeshValidator.peerId(canonHost, port),
                                name = node.ifEmpty { canonHost },
                                host = canonHost,
                                port = port,
                                scheme = "http",
                                transport = transport,
                                gpu = attr("gpu"),
                                activeModel = attr("model"),
                                authRequired = attr("auth").equals("bearer", ignoreCase = true),
                                pinnedIp = canonHost
                            )
                        )
                    }
                })
            }
            override fun onServiceLost(serviceInfo: NsdServiceInfo) {}
            override fun onDiscoveryStopped(serviceType: String) {}
            override fun onStartDiscoveryFailed(serviceType: String, errorCode: Int) {
                if (discoveryGeneration.get() == sessionGen) stopLanDiscovery()
            }
            override fun onStopDiscoveryFailed(serviceType: String, errorCode: Int) {
                if (discoveryGeneration.get() == sessionGen) stopLanDiscovery()
            }
        }
        activeListener = listener
        mgr.discoverServices(SandruneMeshValidator.SERVICE_TYPE, NsdManager.PROTOCOL_DNS_SD, listener)
        // Second browser for SandRunes Node Beacons (_sandrune-node._tcp.): resolve -> classifyHost ->
        // /v1/node/manifest, then emit a peer on the default inference port carrying the manifest deck fields.
        val nodeListener = object : NsdManager.DiscoveryListener {
            override fun onDiscoveryStarted(regType: String) {}
            override fun onServiceFound(serviceInfo: NsdServiceInfo) {
                if (discoveryGeneration.get() != sessionGen) return
                @Suppress("DEPRECATION")
                mgr.resolveService(serviceInfo, object : NsdManager.ResolveListener {
                    override fun onResolveFailed(info: NsdServiceInfo, errorCode: Int) {}
                    override fun onServiceResolved(info: NsdServiceInfo) {
                        if (discoveryGeneration.get() != sessionGen) return
                        val addr = info.host?.hostAddress?.substringBefore('%') ?: return
                        val beaconPort = info.port
                        if (beaconPort !in 1..65535) return
                        val (canonHost, transport) = runCatching {
                            SandruneMeshValidator.classifyHost(addr)
                        }.getOrNull() ?: return
                        if (transport != MeshTransport.LAN) return
                        val attrs = info.attributes
                        val model = SandruneMeshValidator.sanitizeTxtField(attrs["model"]?.toString(StandardCharsets.UTF_8))
                        val fallbackName = SandruneMeshValidator.sanitizeTxtField(info.serviceName)
                        probeExecutor.execute {
                            if (discoveryGeneration.get() != sessionGen) return@execute
                            val manifest = probeNodeManifest(host = canonHost, port = beaconPort) ?: return@execute
                            if (discoveryGeneration.get() != sessionGen) return@execute
                            val baseName = manifest.nodeName.ifEmpty { fallbackName }.ifEmpty { canonHost }
                            val targetServers = manifest.servers.ifEmpty {
                                listOf(NodeServerInfo(port = SandruneMeshValidator.DEFAULT_INFERENCE_PORT, activeModel = model))
                            }
                            for (srv in targetServers) {
                                if (discoveryGeneration.get() != sessionGen) return@execute
                                val resolvedModel = srv.activeModel.ifEmpty { srv.models.firstOrNull() ?: model }
                                val displayName = if (targetServers.size > 1) "$baseName (:${srv.port})" else baseName
                                onPeer(
                                    MeshPeer(
                                        id = SandruneMeshValidator.peerId(canonHost, srv.port),
                                        name = displayName,
                                        host = canonHost,
                                        port = srv.port,
                                        scheme = "http",
                                        transport = transport,
                                        gpu = manifest.gpu,
                                        activeModel = resolvedModel,
                                        authRequired = srv.authRequired,
                                        pinnedIp = canonHost,
                                        role = manifest.role,
                                        sandruneInstalled = true,
                                        thermalC = manifest.thermalC,
                                        beaconPort = beaconPort,
                                        rpcActive = manifest.rpcActive,
                                        rdmaCapable = manifest.rdmaCapable
                                    )
                                )
                            }
                        }
                    }
                })
            }
            override fun onServiceLost(serviceInfo: NsdServiceInfo) {}
            override fun onDiscoveryStopped(serviceType: String) {}
            override fun onStartDiscoveryFailed(serviceType: String, errorCode: Int) {
                if (discoveryGeneration.get() == sessionGen) stopLanDiscovery()
            }
            override fun onStopDiscoveryFailed(serviceType: String, errorCode: Int) {
                if (discoveryGeneration.get() == sessionGen) stopLanDiscovery()
            }
        }
        activeNodeListener = nodeListener
        mgr.discoverServices(SandruneMeshValidator.NODE_SERVICE_TYPE, NsdManager.PROTOCOL_DNS_SD, nodeListener)
    }

    fun stopLanDiscovery() {
        discoveryGeneration.incrementAndGet()
        val mgr = nsdManager ?: return
        val listener = activeListener
        val nodeListener = activeNodeListener
        activeListener = null
        activeNodeListener = null
        listener?.let { runCatching { mgr.stopServiceDiscovery(it) } }
        nodeListener?.let { runCatching { mgr.stopServiceDiscovery(it) } }
    }

    /**
     * Probe a SandRunes Node Beacon (/v1/node/manifest) using single-lookup
     * DNS pinning, Proxy.NO_PROXY isolation, and redirects disabled.
     */
    fun probeNodeManifest(
        host: String,
        port: Int = SandruneMeshValidator.DEFAULT_BEACON_PORT,
        scheme: String = "http",
        timeoutMs: Int = 2000
    ): NodeManifest? {
        val pinned = runCatching {
            SandruneMeshValidator.resolveAndPinEndpoint(host = host, port = port, scheme = scheme)
        }.onFailure { err ->
            System.err.println("[SandRunes] probeNodeManifest resolve failed ($host:$port): ${err.javaClass.simpleName}")
        }.getOrNull() ?: return null
        val ipUrlHost = if (pinned.pinnedIp.contains(':')) "[${pinned.pinnedIp}]" else pinned.pinnedIp
        val targetUrl = URL("${pinned.scheme}://$ipUrlHost:${pinned.port}/v1/node/manifest")
        val conn = (targetUrl.openConnection(Proxy.NO_PROXY) as HttpURLConnection).apply {
            instanceFollowRedirects = false
            requestMethod = "GET"
            connectTimeout = timeoutMs
            readTimeout = timeoutMs
            setRequestProperty("Accept", "application/json")
            if (pinned.pinnedIp != pinned.canonicalHost) {
                setRequestProperty("Host", pinned.hostHeader)
            }
            if (this is HttpsURLConnection && pinned.pinnedIp != pinned.canonicalHost) {
                val baseFactory = sslSocketFactory ?: (SSLSocketFactory.getDefault() as SSLSocketFactory)
                sslSocketFactory = PinnedSniSSLSocketFactory(baseFactory, pinned.canonicalHost)
                val defaultVerifier = HttpsURLConnection.getDefaultHostnameVerifier()
                hostnameVerifier = HostnameVerifier { _, session ->
                    defaultVerifier.verify(pinned.canonicalHost, session)
                }
            }
        }
        return try {
            if (conn.responseCode != 200) return null
            val rawBytes = conn.inputStream.use { stream ->
                val out = java.io.ByteArrayOutputStream()
                val buf = ByteArray(4096)
                var total = 0
                while (true) {
                    val n = stream.read(buf)
                    if (n < 0) break
                    total += n
                    if (total > 262144) return null
                    out.write(buf, 0, n)
                }
                out.toByteArray()
            }
            val raw = String(rawBytes, StandardCharsets.UTF_8)
            val obj = JSONObject(raw)
            if (obj.optString("service") != "sandrune-node") return null
            val wireRole = obj.optString("role", "standby")
            val role = NodeRole.values().firstOrNull { it.wire == wireRole } ?: NodeRole.STANDBY
            val hw = obj.optJSONObject("hardware")
            val rpc = obj.optJSONObject("rpc")
            val thermalVal = if (hw != null && hw.has("thermal_c") && !hw.isNull("thermal_c")) {
                // optDouble returns NaN for non-numeric JSON; never surface Double.NaN as a temperature.
                hw.optDouble("thermal_c").takeIf { it.isFinite() }
            } else {
                null
            }
            val parsedServers = mutableListOf<NodeServerInfo>()
            val rawServers = obj.optJSONArray("servers")
            if (rawServers != null) {
                for (i in 0 until minOf(rawServers.length(), 8)) {
                    val srvObj = rawServers.optJSONObject(i) ?: continue
                    val sp = srvObj.optInt("port", -1)
                    if (sp !in 1..65535) continue
                    val srvModels = mutableListOf<String>()
                    val rawModels = srvObj.optJSONArray("models")
                    if (rawModels != null) {
                        for (j in 0 until minOf(rawModels.length(), 16)) {
                            val m = SandruneMeshValidator.sanitizeTxtField(rawModels.optString(j, ""))
                            if (m.isNotEmpty()) srvModels.add(m)
                        }
                    }
                    val activeM = SandruneMeshValidator.sanitizeTxtField(
                        srvObj.optString("active_model", srvObj.optString("model", ""))
                    ).ifEmpty { srvModels.firstOrNull() ?: "" }
                    parsedServers.add(
                        NodeServerInfo(
                            port = sp,
                            models = srvModels,
                            activeModel = activeM,
                            authRequired = srvObj.optBoolean("auth_required", false)
                        )
                    )
                }
            }
            NodeManifest(
                nodeName = SandruneMeshValidator.sanitizeTxtField(obj.optString("node_name", pinned.canonicalHost)),
                role = role,
                sandruneVersion = SandruneMeshValidator.sanitizeTxtField(obj.optString("sandrune_version", "")),
                gpu = SandruneMeshValidator.sanitizeTxtField(hw?.optString("gpu", "")),
                thermalC = thermalVal,
                rpcActive = rpc?.optBoolean("active", false) ?: false,
                rdmaCapable = rpc?.optBoolean("rdma", false) ?: false,
                servers = parsedServers
            )
        } catch (_: Exception) {
            null
        } finally {
            conn.disconnect()
        }
    }

    /**
     * Hydrate reachable Tailnet/LAN fleet peers from a SandRunes router hub
     * (/v1/sandrune/topology or /v1/mesh/topology). Every returned host is re-validated
     * via classifyHost() (fail closed against SSRF/public/metadata endpoints).
     */
    fun fetchTopologyPeers(
        host: String,
        port: Int,
        scheme: String = "http",
        token: String? = null,
        timeoutMs: Int = 3000
    ): List<MeshPeer> {
        val cleanToken = runCatching { SandruneMeshValidator.validateToken(token) }
            .onFailure { System.err.println("[SandRunes] mesh token validation failed ($host:$port)") }
            .getOrNull()
        val pinned = runCatching {
            SandruneMeshValidator.resolveAndPinEndpoint(host = host, port = port, scheme = scheme)
        }.onFailure {
            System.err.println("[SandRunes] topology resolve failed ($host:$port): ${it.message}")
        }.getOrNull() ?: return emptyList()
        val ipUrlHost = if (pinned.pinnedIp.contains(':')) "[${pinned.pinnedIp}]" else pinned.pinnedIp
        var rawJson: String? = null
        for (topoPath in listOf("/v1/sandrune/topology", "/v1/mesh/topology")) {
            val targetUrl = URL("${pinned.scheme}://$ipUrlHost:${pinned.port}$topoPath")
            val conn = (targetUrl.openConnection(Proxy.NO_PROXY) as HttpURLConnection).apply {
                instanceFollowRedirects = false
                requestMethod = "GET"
                connectTimeout = timeoutMs
                readTimeout = timeoutMs
                setRequestProperty("Accept", "application/json")
                if (cleanToken != null) setRequestProperty("Authorization", "Bearer $cleanToken")
                if (pinned.pinnedIp != pinned.canonicalHost) setRequestProperty("Host", pinned.hostHeader)
            }
            try {
                if (conn.responseCode == 200) {
                    val out = java.io.ByteArrayOutputStream()
                    val buf = ByteArray(4096)
                    var total = 0
                    var ok = true
                    conn.inputStream.use { stream ->
                        while (true) {
                            val n = stream.read(buf)
                            if (n < 0) break
                            total += n
                            if (total > 262144) {
                                ok = false
                                break
                            }
                            out.write(buf, 0, n)
                        }
                    }
                    if (ok) {
                        rawJson = String(out.toByteArray(), StandardCharsets.UTF_8)
                        break
                    }
                }
            } catch (_: Exception) {
                // try fallback path
            } finally {
                conn.disconnect()
            }
        }
        val body = rawJson ?: return emptyList()
        val obj = runCatching { JSONObject(body) }
            .onFailure { System.err.println("[SandRunes] topology JSON parse failed: ${it.message}") }
            .getOrNull() ?: return emptyList()
        val nodes = obj.optJSONArray("nodes") ?: return emptyList()
        val result = mutableListOf<MeshPeer>()
        for (i in 0 until minOf(nodes.length(), 64)) {
            val n = nodes.optJSONObject(i) ?: continue
            val rawHost = SandruneMeshValidator.sanitizeTxtField(
                n.optString("ip", n.optString("host", ""))
            )
            if (rawHost.isEmpty()) continue
            val (canonHost, transport) = runCatching { SandruneMeshValidator.classifyHost(rawHost) }.getOrNull() ?: continue
            if (transport == MeshTransport.LOOPBACK) continue
            val nodePort = n.optInt("port", n.optInt("serve_port", SandruneMeshValidator.DEFAULT_INFERENCE_PORT))
            if (nodePort !in 1..65535) continue
            val wireRole = SandruneMeshValidator.sanitizeTxtField(n.optString("role", "serving"))
            val role = NodeRole.values().firstOrNull { it.wire == wireRole } ?: NodeRole.SERVING
            val modelsArr = n.optJSONArray("models")
            val firstModel = if (modelsArr != null && modelsArr.length() > 0) {
                SandruneMeshValidator.sanitizeTxtField(modelsArr.optString(0, ""))
            } else {
                ""
            }
            val activeModel = SandruneMeshValidator.sanitizeTxtField(n.optString("active_model", "")).ifEmpty { firstModel }
            val thermalVal = if (n.has("thermal_c") && !n.isNull("thermal_c")) {
                n.optDouble("thermal_c").takeIf { it.isFinite() }
            } else {
                null
            }
            result.add(
                MeshPeer(
                    id = SandruneMeshValidator.peerId(canonHost, nodePort),
                    name = SandruneMeshValidator.sanitizeTxtField(n.optString("name", "")).ifEmpty { canonHost },
                    host = canonHost,
                    port = nodePort,
                    scheme = "http",
                    transport = transport,
                    gpu = SandruneMeshValidator.sanitizeTxtField(n.optString("gpu", "")),
                    activeModel = activeModel,
                    authRequired = n.optBoolean("auth_required", false),
                    pinnedIp = canonHost,
                    role = role,
                    linkMode = SandruneMeshValidator.sanitizeTxtField(n.optString("link_mode", "hub-hydrated")),
                    sandruneInstalled = n.optBoolean("sandrune_installed", true),
                    thermalC = thermalVal,
                    slotsBusy = n.optInt("slots_busy", 0),
                    slotsTotal = n.optInt("slots_total", 0),
                    beaconPort = if (n.has("beacon_port") && !n.isNull("beacon_port")) n.optInt("beacon_port") else null,
                    rpcActive = n.optBoolean("rpc_active", false),
                    rdmaCapable = n.optBoolean("rdma_capable", false)
                )
            )
        }
        return result
    }

    data class MeshChatMessage(
        val role: String,
        val content: String,
        val reasoningContent: String? = null
    )

    data class MeshChatReply(
        val displayContent: String,
        val visibleContent: String,
        val reasoningContent: String,
        val finishReason: String
    )

    /**
     * Stream a multi-turn conversation against a validated LAN/Tailnet SandRunes server using
     * OpenAI-compatible `/v1/chat/completions` SSE with single-lookup IP pinning,
     * Proxy.NO_PROXY isolation, safe JSONObject serialization, redirects disabled,
     * verbatim `reasoning_content` replay for Turn 2+ hybrid prefix cache, and omitted
     * default sampling so server-side model profiles govern unless overridden.
     */
    fun streamChatMessages(
        peer: MeshPeer,
        messages: List<MeshChatMessage>,
        token: String? = null,
        maxTokens: Int = 2048,
        temperature: Float? = null,
        topP: Float? = null,
        onDelta: (String) -> Unit
    ): MeshChatReply {
        // Fail closed: a client-only node has no inference server, so never open a chat stream to it.
        require(peer.role != NodeRole.CLIENT_ONLY) { "Cannot send chat to client-only node: ${peer.name}" }
        require(messages.isNotEmpty()) { "messages must not be empty" }
        require(maxTokens in 1..32768) { "Invalid maxTokens: $maxTokens" }
        val cleanToken = SandruneMeshValidator.validateToken(token)
        val pinned = SandruneMeshValidator.resolveAndPinEndpoint(
            host = peer.host,
            port = peer.port,
            scheme = peer.scheme,
            expectedPinnedIp = peer.pinnedIp
        )
        val ipUrlHost = if (pinned.pinnedIp.contains(':')) "[${pinned.pinnedIp}]" else pinned.pinnedIp
        val targetUrl = URL("${pinned.scheme}://$ipUrlHost:${pinned.port}/v1/chat/completions")
        val conn = (targetUrl.openConnection(Proxy.NO_PROXY) as HttpURLConnection).apply {
            instanceFollowRedirects = false
            requestMethod = "POST"
            connectTimeout = 5000
            readTimeout = 300000
            doOutput = true
            setRequestProperty("Content-Type", "application/json")
            setRequestProperty("Accept", "text/event-stream")
            if (pinned.pinnedIp != pinned.canonicalHost) {
                setRequestProperty("Host", pinned.hostHeader)
            }
            if (this is HttpsURLConnection && pinned.pinnedIp != pinned.canonicalHost) {
                val baseFactory = sslSocketFactory ?: (SSLSocketFactory.getDefault() as SSLSocketFactory)
                sslSocketFactory = PinnedSniSSLSocketFactory(baseFactory, pinned.canonicalHost)
                val defaultVerifier = HttpsURLConnection.getDefaultHostnameVerifier()
                hostnameVerifier = HostnameVerifier { _, session ->
                    defaultVerifier.verify(pinned.canonicalHost, session)
                }
            }
            if (cleanToken != null) {
                setRequestProperty("Authorization", "Bearer $cleanToken")
            }
        }
        val safeModel = SandruneMeshValidator.sanitizeTxtField(peer.activeModel).ifEmpty { "local" }
        val msgsArr = JSONArray()
        for (m in messages) {
            require(m.role in setOf("system", "user", "assistant")) { "Unsupported chat role: ${m.role}" }
            val msgObj = JSONObject().apply {
                put("role", m.role)
                put("content", m.content)
                if (m.role == "assistant" && !m.reasoningContent.isNullOrEmpty()) {
                    put("reasoning_content", m.reasoningContent)
                }
            }
            msgsArr.put(msgObj)
        }
        val bodyObj = JSONObject().apply {
            put("model", safeModel)
            put("messages", msgsArr)
            put("max_tokens", maxTokens)
            put("stream", true)
            put("stream_options", JSONObject().put("include_usage", true))
            if (temperature != null) put("temperature", temperature.toDouble())
            if (topP != null) put("top_p", topP.toDouble())
        }
        val payload = bodyObj.toString()
        val visible = StringBuilder()
        val fullReasoning = StringBuilder()
        var finishReason = "stop"
        var hitLengthLimit = false
        try {
            conn.outputStream.use { it.write(payload.toByteArray(StandardCharsets.UTF_8)) }
            val code = conn.responseCode
            check(code == 200) { "Mesh peer returned HTTP $code" }
            val bounded = BoundedInputStream(
                conn.inputStream,
                SandruneMeshValidator.MAX_SSE_TOTAL_BYTES.toLong()
            )
            InputStreamReader(bounded, StandardCharsets.UTF_8).use { reader ->
                while (true) {
                    val line = readBoundedLine(reader, SandruneMeshValidator.MAX_SSE_LINE_CHARS) ?: break
                    if (!line.startsWith("data:")) continue
                    val data = line.substring(5).trim()
                    if (data == "[DONE]") break
                    val obj = runCatching { JSONObject(data) }
                        .onFailure { System.err.println("[SandRunes] stream line JSON parse failed: ${it.message}") }
                        .getOrNull() ?: continue
                    val choices = obj.optJSONArray("choices") ?: continue
                    if (choices.length() == 0) continue
                    val choice = choices.optJSONObject(0) ?: continue
                    val fr = choice.optString("finish_reason", "")
                    if (fr.isNotEmpty() && fr != "null") {
                        finishReason = fr
                        if (fr == "length") hitLengthLimit = true
                    }
                    val delta = choice.optJSONObject("delta") ?: continue
                    val reasoningChunk = delta.optString("reasoning_content", "")
                    if (reasoningChunk.isNotEmpty()) {
                        fullReasoning.append(reasoningChunk)
                    }
                    val chunk = delta.optString("content", "")
                    if (chunk.isNotEmpty()) {
                        visible.append(chunk)
                        onDelta(chunk)
                    }
                }
            }
        } finally {
            conn.disconnect()
        }
        val visStr = visible.toString()
        val reasonStr = fullReasoning.toString()
        val displayStr = when {
            reasonStr.trim().isEmpty() -> visStr
            visStr.trim().isNotEmpty() -> "<think>\n$reasonStr\n</think>\n$visStr"
            hitLengthLimit -> "<think>\n$reasonStr\n</think>\n[Reached max token limit while thinking - raise Max Tokens in Settings]"
            else -> "<think>\n$reasonStr\n</think>"
        }
        if (visStr.isEmpty() && displayStr.isNotEmpty()) {
            onDelta(displayStr)
        }
        return MeshChatReply(
            displayContent = displayStr,
            visibleContent = visStr,
            reasoningContent = reasonStr,
            finishReason = finishReason
        )
    }

    /**
     * Single-turn convenience wrapper over [streamChatMessages].
     */
    fun streamChat(
        peer: MeshPeer,
        prompt: String,
        token: String? = null,
        maxTokens: Int = 2048,
        onDelta: (String) -> Unit
    ): String {
        val reply = streamChatMessages(
            peer = peer,
            messages = listOf(MeshChatMessage(role = "user", content = prompt)),
            token = token,
            maxTokens = maxTokens,
            onDelta = onDelta
        )
        return if (reply.visibleContent.isNotEmpty()) reply.visibleContent else reply.displayContent
    }
}
