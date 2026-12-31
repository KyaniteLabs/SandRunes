package tech.kyanitelabs.sandrune

import android.content.Context
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.FilterInputStream
import java.io.InputStream
import java.io.InputStreamReader
import java.net.*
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

enum class MeshTransport(val badge: String) { TAILNET("TAILNET"), LAN("LAN"), LOOPBACK("LOCAL") }

enum class NodeRole(val wire: String) {
    SERVING("serving"), STANDBY("standby"), RPC_WORKER("rpc-worker"), CLIENT_ONLY("client-only"), TAILNET_PEER("tailnet-peer")
}

data class NodeServerInfo(val port: Int, val models: List<String> = emptyList(), val activeModel: String = "", val authRequired: Boolean = false)

data class NodeManifest(val nodeName: String, val role: NodeRole, val sandruneVersion: String, val gpu: String, val thermalC: Double?, val rpcActive: Boolean, val rdmaCapable: Boolean, val servers: List<NodeServerInfo> = emptyList()) {
    val primaryServerPort: Int get() = servers.firstOrNull()?.port ?: SandruneMeshValidator.DEFAULT_INFERENCE_PORT
}

data class MeshPeer(
    val id: String, val name: String, val host: String, val port: Int = SandruneMeshValidator.DEFAULT_INFERENCE_PORT,
    val scheme: String = "http", val transport: MeshTransport, val gpu: String = "", val activeModel: String = "",
    val authRequired: Boolean = false, val pinnedIp: String? = null, val role: NodeRole = NodeRole.SERVING,
    val linkMode: String = "unknown", val sandruneInstalled: Boolean = true, val thermalC: Double? = null,
    val slotsBusy: Int = 0, val slotsTotal: Int = 0, val beaconPort: Int? = null, val rpcActive: Boolean = false, val rdmaCapable: Boolean = false
) {
    val baseUrl: String get() = "$scheme://${if (host.contains(':')) "[$host]" else host}:$port"
}

data class PinnedMeshEndpoint(val canonicalHost: String, val pinnedIp: String, val port: Int, val scheme: String, val transport: MeshTransport, val hostHeader: String)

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
            if (ch.code in 32..126) sb.append(ch)
        }
        return sb.toString().trim()
    }

    fun peerId(host: String, port: Int): String {
        val digest = MessageDigest.getInstance("SHA-256").digest("${host.lowercase()}:$port".toByteArray(StandardCharsets.UTF_8))
        return "peer-" + (0 until 6).joinToString("") { "%02x".format(digest[it].toInt() and 0xff) }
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
        if (host.startsWith("[") && host.endsWith("]")) host = host.substring(1, host.length - 1)
        if (host.endsWith(".")) host = host.dropLast(1)
        host = host.lowercase()
        require(host.isNotEmpty() && host.length <= 253) { "Invalid host length" }
        require(host.none { it in charArrayOf('/', '\\', '@', '?', '#', ' ', '\t', '%') }) { "Malformed mesh host: $rawHost" }
        if (host == "localhost") return "localhost" to MeshTransport.LOOPBACK
        parseIpv4(host)?.let { return classifyIpv4Bytes(it, it.joinToString(".")) }
        if (host.contains(':')) return classifyIpv6Literal(host)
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
        if (a == 10 || (a == 172 && b in 16..31) || (a == 192 && b == 168)) return canon to MeshTransport.LAN
        throw IllegalArgumentException("Public IPv4 host rejected: $canon")
    }

    private fun classifyIpv6Literal(host: String): Pair<String, MeshTransport> {
        require(!host.contains('%')) { "IPv6 zone IDs rejected: $host" }
        require(host.all { it in '0'..'9' || it in 'a'..'f' || it == ':' || it == '.' }) { "Malformed IPv6 literal: $host" }
        val addr = runCatching { InetAddress.getByName("[$host]") }.getOrNull() ?: throw IllegalArgumentException("Invalid IPv6 literal: $host")
        if (addr is Inet4Address) {
            val v4 = IntArray(4) { addr.address[it].toInt() and 0xff }
            return classifyIpv4Bytes(v4, v4.joinToString("."))
        }
        require(addr is Inet6Address && addr.address.size == 16) { "Invalid IPv6 literal: $host" }
        val bytes = addr.address
        val canon = formatIpv6Rfc5952(bytes)
        require(!addr.isAnyLocalAddress && !addr.isMulticastAddress) { "Multicast/unspecified IPv6 rejected: $canon" }
        if (addr.isLoopbackAddress) return canon to MeshTransport.LOOPBACK
        val b0 = bytes[0].toInt() and 0xff
        val b1 = bytes[1].toInt() and 0xff
        require(!(b0 == 0xfe && (b1 and 0xc0) == 0x80)) { "IPv6 link-local rejected: $canon" }
        val isTailscale = b0 == 0xfd && b1 == 0x7a && (bytes[2].toInt() and 0xff) == 0x11 &&
            (bytes[3].toInt() and 0xff) == 0x5c && (bytes[4].toInt() and 0xff) == 0xa1 && (bytes[5].toInt() and 0xff) == 0xe0
        if (isTailscale) return canon to MeshTransport.TAILNET
        if ((b0 and 0xfe) == 0xfc) return canon to MeshTransport.LAN
        throw IllegalArgumentException("Public or non-ULA IPv6 rejected: $canon")
    }

    fun deduplicatePeers(peers: List<MeshPeer>, onlineIds: Set<String> = emptySet()): List<MeshPeer> {
        fun baseKey(p: MeshPeer): String {
            var n = p.name.trim().lowercase()
            if (n.endsWith(" (tailnet)")) n = n.removeSuffix(" (tailnet)").trim()
            return "$n|${p.port}"
        }
        fun rank(p: MeshPeer): Int {
            val online = p.id in onlineIds || p.activeModel.isNotEmpty()
            return (if (online) 100 else 0) +
                (if (p.transport == MeshTransport.LAN && online) 10 else 0) +
                (if (p.transport == MeshTransport.TAILNET && online) 8 else 0) +
                (if (p.gpu.isNotEmpty()) 2 else 0)
        }
        val best = LinkedHashMap<String, MeshPeer>()
        for (peer in peers) {
            val k = baseKey(peer)
            val prev = best[k]
            if (prev == null || rank(peer) > rank(prev)) best[k] = peer
        }
        return best.values.toList()
    }

    fun isIpLiteral(canonHost: String): Boolean = parseIpv4(canonHost) != null || canonHost.contains(':')

    fun resolveAndPinEndpoint(host: String, port: Int, scheme: String = "http", expectedPinnedIp: String? = null): PinnedMeshEndpoint {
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
                    if (canon.endsWith(".ts.net")) require(vTransport == MeshTransport.TAILNET) { "Tailnet host $canon resolved to non-tailnet IP $vIp ($vTransport)" }
                    else if (canon.endsWith(".local")) require(vTransport == MeshTransport.LAN) { "LAN host $canon resolved to non-lan IP $vIp ($vTransport)" }
                    if (vIp !in validated) validated.add(vIp)
                }
                require(validated.isNotEmpty()) { "Mesh host resolved to no usable addresses: $canon" }
                if (!expectedPinnedIp.isNullOrBlank()) {
                    require(expectedPinnedIp in validated) { "Pinned IP mismatch for $canon (expected $expectedPinnedIp, resolved $validated)" }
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
        return PinnedMeshEndpoint(canon, pinnedIp, port, cleanScheme, transport, if (port == defaultPort) hostPart else "$hostPart:$port")
    }

    private fun formatIpv6Rfc5952(bytes: ByteArray): String {
        val h = IntArray(8) { i -> ((bytes[i * 2].toInt() and 0xff) shl 8) or (bytes[i * 2 + 1].toInt() and 0xff) }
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
                if (sb.isNotEmpty() && sb[sb.length - 1] != ':') sb.append(':')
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
            if (p.isEmpty() || p.length > 3 || (p.length > 1 && p[0] == '0') || !p.all { it in '0'..'9' }) return null
            out[i] = p.toIntOrNull()?.takeIf { it in 0..255 } ?: return null
        }
        return out
    }
}

private class PinnedSniSSLSocketFactory(private val delegate: SSLSocketFactory, private val sniHost: String) : SSLSocketFactory() {
    override fun getDefaultCipherSuites(): Array<String> = delegate.defaultCipherSuites
    override fun getSupportedCipherSuites(): Array<String> = delegate.supportedCipherSuites
    private fun configureSni(sock: Socket): Socket {
        if (sock is SSLSocket && !SandruneMeshValidator.isIpLiteral(sniHost)) {
            sock.sslParameters = sock.sslParameters.apply {
                serverNames = listOf(SNIHostName(sniHost))
                endpointIdentificationAlgorithm = "HTTPS"
            }
        }
        return sock
    }
    override fun createSocket(s: Socket, host: String, port: Int, autoClose: Boolean) = configureSni(delegate.createSocket(s, sniHost, port, autoClose))
    override fun createSocket(host: String, port: Int) = configureSni(delegate.createSocket(host, port))
    override fun createSocket(host: String, port: Int, localHost: InetAddress, localPort: Int) = configureSni(delegate.createSocket(host, port, localHost, localPort))
    override fun createSocket(host: InetAddress, port: Int) = configureSni(delegate.createSocket(host, port))
    override fun createSocket(address: InetAddress, port: Int, localAddress: InetAddress, localPort: Int) = configureSni(delegate.createSocket(address, port, localAddress, localPort))
}

private class BoundedInputStream(input: InputStream, private val maxBytes: Long) : FilterInputStream(input) {
    private var bytesRead = 0L
    override fun read(): Int = super.read().also { if (it >= 0 && ++bytesRead > maxBytes) throw IllegalStateException("SSE stream exceeded safety byte cap") }
    override fun read(b: ByteArray, off: Int, len: Int): Int = super.read(b, off, len).also {
        if (it > 0) {
            bytesRead += it.toLong()
            if (bytesRead > maxBytes) throw IllegalStateException("SSE stream exceeded safety byte cap")
        }
    }
}

private fun parseNodeRole(wire: String, fallback: NodeRole): NodeRole =
    NodeRole.values().firstOrNull { it.wire == wire } ?: fallback

class SandruneMeshClient(context: Context? = null) {
    private val nsdManager: NsdManager? = context?.getSystemService(Context.NSD_SERVICE) as? NsdManager
    private var activeListener: NsdManager.DiscoveryListener? = null
    private var activeNodeListener: NsdManager.DiscoveryListener? = null
    private val discoveryGeneration = AtomicLong(0L)
    private val probeExecutor: ExecutorService = ThreadPoolExecutor(2, 4, 30L, TimeUnit.SECONDS, LinkedBlockingQueue(32), ThreadPoolExecutor.DiscardPolicy()).apply {
        allowCoreThreadTimeOut(true)
    }

    fun shutdown() {
        runCatching { stopLanDiscovery() }
        probeExecutor.shutdownNow()
    }

    private fun openPinnedConnection(pinned: PinnedMeshEndpoint, path: String, method: String, accept: String, connectTimeoutMs: Int, readTimeoutMs: Int, token: String? = null, doOutput: Boolean = false): HttpURLConnection {
        val ipUrlHost = if (pinned.pinnedIp.contains(':')) "[${pinned.pinnedIp}]" else pinned.pinnedIp
        val url = URL("${pinned.scheme}://$ipUrlHost:${pinned.port}$path")
        return (url.openConnection(Proxy.NO_PROXY) as HttpURLConnection).apply {
            instanceFollowRedirects = false
            requestMethod = method
            connectTimeout = connectTimeoutMs
            readTimeout = readTimeoutMs
            this.doOutput = doOutput
            setRequestProperty("Accept", accept)
            if (doOutput) setRequestProperty("Content-Type", "application/json")
            if (token != null) setRequestProperty("Authorization", "Bearer $token")
            if (pinned.pinnedIp != pinned.canonicalHost) setRequestProperty("Host", pinned.hostHeader)
            if (this is HttpsURLConnection && pinned.pinnedIp != pinned.canonicalHost) {
                val baseFactory = sslSocketFactory ?: (SSLSocketFactory.getDefault() as SSLSocketFactory)
                sslSocketFactory = PinnedSniSSLSocketFactory(baseFactory, pinned.canonicalHost)
                val defaultVerifier = HttpsURLConnection.getDefaultHostnameVerifier()
                hostnameVerifier = HostnameVerifier { _, session -> defaultVerifier.verify(pinned.canonicalHost, session) }
            }
        }
    }

    private fun readBoundedBody(conn: HttpURLConnection, maxBytes: Int = 262144): String? = conn.inputStream.use { stream ->
        val out = ByteArrayOutputStream()
        val buf = ByteArray(4096)
        var total = 0
        while (true) {
            val n = stream.read(buf)
            if (n < 0) break
            total += n
            if (total > maxBytes) return null
            out.write(buf, 0, n)
        }
        String(out.toByteArray(), StandardCharsets.UTF_8)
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
                if (sb.isNotEmpty() && sb[sb.length - 1] == '\r') sb.setLength(sb.length - 1)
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
        fun resolveAndEmit(serviceInfo: NsdServiceInfo, onValid: (NsdServiceInfo, String, MeshTransport, Int) -> Unit) {
            @Suppress("DEPRECATION")
            mgr.resolveService(serviceInfo, object : NsdManager.ResolveListener {
                override fun onResolveFailed(info: NsdServiceInfo, errorCode: Int) {}
                override fun onServiceResolved(info: NsdServiceInfo) {
                    if (discoveryGeneration.get() != sessionGen) return
                    val addr = info.host?.hostAddress?.substringBefore('%') ?: return
                    val port = info.port
                    if (port !in 1..65535) return
                    val (canonHost, transport) = runCatching { SandruneMeshValidator.classifyHost(addr) }.getOrNull() ?: return
                    if (transport != MeshTransport.LAN) return
                    onValid(info, canonHost, transport, port)
                }
            })
        }
        val listener = object : NsdManager.DiscoveryListener {
            override fun onDiscoveryStarted(regType: String) {}
            override fun onServiceFound(serviceInfo: NsdServiceInfo) {
                if (discoveryGeneration.get() != sessionGen) return
                resolveAndEmit(serviceInfo) { info, canonHost, transport, port ->
                    if (discoveryGeneration.get() != sessionGen) return@resolveAndEmit
                    fun attr(k: String) = SandruneMeshValidator.sanitizeTxtField(info.attributes[k]?.toString(StandardCharsets.UTF_8))
                    val node = attr("node").ifEmpty { SandruneMeshValidator.sanitizeTxtField(info.serviceName) }
                    onPeer(MeshPeer(SandruneMeshValidator.peerId(canonHost, port), node.ifEmpty { canonHost }, canonHost, port, "http", transport, attr("gpu"), attr("model"), attr("auth").equals("bearer", true), canonHost))
                }
            }
            override fun onServiceLost(serviceInfo: NsdServiceInfo) {}
            override fun onDiscoveryStopped(serviceType: String) {}
            override fun onStartDiscoveryFailed(serviceType: String, errorCode: Int) { if (discoveryGeneration.get() == sessionGen) stopLanDiscovery() }
            override fun onStopDiscoveryFailed(serviceType: String, errorCode: Int) { if (discoveryGeneration.get() == sessionGen) stopLanDiscovery() }
        }
        activeListener = listener
        mgr.discoverServices(SandruneMeshValidator.SERVICE_TYPE, NsdManager.PROTOCOL_DNS_SD, listener)

        val nodeListener = object : NsdManager.DiscoveryListener {
            override fun onDiscoveryStarted(regType: String) {}
            override fun onServiceFound(serviceInfo: NsdServiceInfo) {
                if (discoveryGeneration.get() != sessionGen) return
                resolveAndEmit(serviceInfo) { info, canonHost, transport, beaconPort ->
                    if (discoveryGeneration.get() != sessionGen) return@resolveAndEmit
                    val model = SandruneMeshValidator.sanitizeTxtField(info.attributes["model"]?.toString(StandardCharsets.UTF_8))
                    val fallbackName = SandruneMeshValidator.sanitizeTxtField(info.serviceName)
                    probeExecutor.execute {
                        if (discoveryGeneration.get() != sessionGen) return@execute
                        val manifest = probeNodeManifest(host = canonHost, port = beaconPort) ?: return@execute
                        if (discoveryGeneration.get() != sessionGen) return@execute
                        val baseName = manifest.nodeName.ifEmpty { fallbackName }.ifEmpty { canonHost }
        val targetServers = manifest.servers.ifEmpty { listOf(NodeServerInfo(SandruneMeshValidator.DEFAULT_INFERENCE_PORT, activeModel = model)) }
        for (srv in targetServers) {
            if (discoveryGeneration.get() != sessionGen) return@execute
            val resolvedModel = srv.activeModel.ifEmpty { srv.models.firstOrNull() ?: model }
            onPeer(MeshPeer(SandruneMeshValidator.peerId(canonHost, srv.port), if (targetServers.size > 1) "$baseName (:${srv.port})" else baseName, canonHost, srv.port, "http", transport, manifest.gpu, resolvedModel, srv.authRequired, canonHost, manifest.role, sandruneInstalled = true, thermalC = manifest.thermalC, beaconPort = beaconPort, rpcActive = manifest.rpcActive, rdmaCapable = manifest.rdmaCapable))
        }
                    }
                }
            }
            override fun onServiceLost(serviceInfo: NsdServiceInfo) {}
            override fun onDiscoveryStopped(serviceType: String) {}
            override fun onStartDiscoveryFailed(serviceType: String, errorCode: Int) { if (discoveryGeneration.get() == sessionGen) stopLanDiscovery() }
            override fun onStopDiscoveryFailed(serviceType: String, errorCode: Int) { if (discoveryGeneration.get() == sessionGen) stopLanDiscovery() }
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

    fun probeNodeManifest(host: String, port: Int = SandruneMeshValidator.DEFAULT_BEACON_PORT, scheme: String = "http", timeoutMs: Int = 2000): NodeManifest? {
        val pinned = runCatching { SandruneMeshValidator.resolveAndPinEndpoint(host = host, port = port, scheme = scheme) }
            .onFailure {
                System.err.println("[SandRunes] probeNodeManifest resolve failed: ${it.javaClass.simpleName}")
            }
            .getOrNull() ?: return null
        val conn = openPinnedConnection(pinned, "/v1/node/manifest", "GET", "application/json", timeoutMs, timeoutMs)
        return try {
            if (conn.responseCode != 200) return null
            val obj = JSONObject(readBoundedBody(conn) ?: return null)
            if (obj.optString("service") != "sandrune-node") return null
            val hw = obj.optJSONObject("hardware")
            val rpc = obj.optJSONObject("rpc")
            val rawServers = obj.optJSONArray("servers")
            val parsedServers = mutableListOf<NodeServerInfo>()
            if (rawServers != null) {
                for (i in 0 until minOf(rawServers.length(), 8)) {
                    val srvObj = rawServers.optJSONObject(i) ?: continue
                    val sp = srvObj.optInt("port", -1).takeIf { it in 1..65535 } ?: continue
                    val rawModels = srvObj.optJSONArray("models")
                    val srvModels = if (rawModels != null) (0 until minOf(rawModels.length(), 16)).mapNotNull { SandruneMeshValidator.sanitizeTxtField(rawModels.optString(it, "")).ifEmpty { null } } else emptyList()
                    val activeM = SandruneMeshValidator.sanitizeTxtField(srvObj.optString("active_model", srvObj.optString("model", ""))).ifEmpty { srvModels.firstOrNull() ?: "" }
                    parsedServers.add(NodeServerInfo(sp, srvModels, activeM, srvObj.optBoolean("auth_required", false)))
                }
            }
            NodeManifest(
                nodeName = SandruneMeshValidator.sanitizeTxtField(obj.optString("node_name", pinned.canonicalHost)),
                role = parseNodeRole(obj.optString("role", "standby"), NodeRole.STANDBY),
                sandruneVersion = SandruneMeshValidator.sanitizeTxtField(obj.optString("sandrune_version", "")),
                gpu = SandruneMeshValidator.sanitizeTxtField(hw?.optString("gpu", "")),
                thermalC = if (hw != null && !hw.isNull("thermal_c")) hw.optDouble("thermal_c").takeIf { it.isFinite() } else null,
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

    fun fetchTopologyPeers(host: String, port: Int, scheme: String = "http", token: String? = null, timeoutMs: Int = 3000): List<MeshPeer> {
        val cleanToken = runCatching { SandruneMeshValidator.validateToken(token) }
            .onFailure { System.err.println("[SandRunes] mesh token validation failed") }
            .getOrNull()
        val pinned = runCatching { SandruneMeshValidator.resolveAndPinEndpoint(host = host, port = port, scheme = scheme) }
            .onFailure { System.err.println("[SandRunes] topology resolve failed: ${it.javaClass.simpleName}") }
            .getOrNull() ?: return emptyList()
        var rawJson: String? = null
        for (topoPath in listOf("/v1/sandrune/topology", "/v1/mesh/topology")) {
            val conn = openPinnedConnection(pinned, topoPath, "GET", "application/json", timeoutMs, timeoutMs, cleanToken)
            try {
                if (conn.responseCode == 200) {
                    val body = readBoundedBody(conn)
                    if (body != null) {
                        rawJson = body
                        break
                    }
                }
            } catch (_: Exception) {
                // try fallback path
            } finally {
                conn.disconnect()
            }
        }
        val obj = runCatching { JSONObject(rawJson ?: return emptyList()) }
            .onFailure { System.err.println("[SandRunes] topology JSON parse failed: ${it.javaClass.simpleName}") }
            .getOrNull() ?: return emptyList()
        val nodes = obj.optJSONArray("nodes") ?: return emptyList()
        val result = mutableListOf<MeshPeer>()
        for (i in 0 until minOf(nodes.length(), 64)) {
            val n = nodes.optJSONObject(i) ?: continue
            val rawHost = SandruneMeshValidator.sanitizeTxtField(n.optString("ip", n.optString("host", ""))).ifEmpty { continue }
            val (canonHost, transport) = runCatching { SandruneMeshValidator.classifyHost(rawHost) }.getOrNull() ?: continue
            if (transport == MeshTransport.LOOPBACK) continue
            val nodePort = n.optInt("port", n.optInt("serve_port", SandruneMeshValidator.DEFAULT_INFERENCE_PORT)).takeIf { it in 1..65535 } ?: continue
            val firstModel = n.optJSONArray("models")?.takeIf { it.length() > 0 }?.let { SandruneMeshValidator.sanitizeTxtField(it.optString(0, "")) } ?: ""
            result.add(MeshPeer(
                id = SandruneMeshValidator.peerId(canonHost, nodePort),
                name = SandruneMeshValidator.sanitizeTxtField(n.optString("name", "")).ifEmpty { canonHost },
                host = canonHost, port = nodePort, scheme = "http", transport = transport,
                gpu = SandruneMeshValidator.sanitizeTxtField(n.optString("gpu", "")),
                activeModel = SandruneMeshValidator.sanitizeTxtField(n.optString("active_model", "")).ifEmpty { firstModel },
                authRequired = n.optBoolean("auth_required", false), pinnedIp = canonHost,
                role = parseNodeRole(SandruneMeshValidator.sanitizeTxtField(n.optString("role", "serving")), NodeRole.SERVING),
                linkMode = SandruneMeshValidator.sanitizeTxtField(n.optString("link_mode", "hub-hydrated")),
                sandruneInstalled = n.optBoolean("sandrune_installed", true),
                thermalC = if (!n.isNull("thermal_c")) n.optDouble("thermal_c", Double.NaN).takeIf { it.isFinite() } else null,
                slotsBusy = n.optInt("slots_busy", 0), slotsTotal = n.optInt("slots_total", 0),
                beaconPort = if (n.has("beacon_port") && !n.isNull("beacon_port")) n.optInt("beacon_port") else null,
                rpcActive = n.optBoolean("rpc_active", false), rdmaCapable = n.optBoolean("rdma_capable", false)
            ))
        }
        return result
    }

    data class MeshChatMessage(val role: String, val content: String, val reasoningContent: String? = null)
    data class MeshChatReply(val displayContent: String, val visibleContent: String, val reasoningContent: String, val finishReason: String)

    fun streamChatMessages(peer: MeshPeer, messages: List<MeshChatMessage>, token: String? = null, maxTokens: Int = 2048, temperature: Float? = null, topP: Float? = null, onDelta: (String) -> Unit): MeshChatReply {
        require(peer.role != NodeRole.CLIENT_ONLY) { "Cannot send chat to client-only node: ${peer.name}" }
        require(messages.isNotEmpty()) { "messages must not be empty" }
        require(maxTokens in 1..32768) { "Invalid maxTokens: $maxTokens" }
        val cleanToken = SandruneMeshValidator.validateToken(token)
        val pinned = SandruneMeshValidator.resolveAndPinEndpoint(peer.host, peer.port, peer.scheme, peer.pinnedIp)
        val conn = openPinnedConnection(pinned, "/v1/chat/completions", "POST", "text/event-stream", 5000, 300000, cleanToken, doOutput = true)
        val msgsArr = JSONArray()
        for (m in messages) {
            require(m.role in setOf("system", "user", "assistant")) { "Unsupported chat role: ${m.role}" }
            msgsArr.put(JSONObject().apply {
                put("role", m.role)
                put("content", m.content)
                if (m.role == "assistant" && !m.reasoningContent.isNullOrEmpty()) put("reasoning_content", m.reasoningContent)
            })
        }
        val payload = JSONObject().apply {
            put("model", SandruneMeshValidator.sanitizeTxtField(peer.activeModel).ifEmpty { "local" })
            put("messages", msgsArr)
            put("max_tokens", maxTokens)
            put("stream", true)
            put("stream_options", JSONObject().put("include_usage", true))
            if (temperature != null) put("temperature", temperature.toDouble())
            if (topP != null) put("top_p", topP.toDouble())
        }.toString()
        val visible = StringBuilder()
        val fullReasoning = StringBuilder()
        var finishReason = "stop"
        var hitLengthLimit = false
        try {
            conn.outputStream.use { it.write(payload.toByteArray(StandardCharsets.UTF_8)) }
            val code = conn.responseCode
            check(code == 200) { "Mesh peer returned HTTP $code" }
            val bounded = BoundedInputStream(conn.inputStream, SandruneMeshValidator.MAX_SSE_TOTAL_BYTES.toLong())
            InputStreamReader(BufferedInputStream(bounded, 8192), StandardCharsets.UTF_8).use { reader ->
                while (!Thread.currentThread().isInterrupted) {
                    val line = readBoundedLine(reader, SandruneMeshValidator.MAX_SSE_LINE_CHARS) ?: break
                    if (!line.startsWith("data:")) continue
                    val data = line.substring(5).trim()
                    if (data == "[DONE]") break
                    val obj = runCatching { JSONObject(data) }
                        .onFailure { System.err.println("[SandRunes] stream line JSON parse failed: ${it.javaClass.simpleName}") }
                        .getOrNull() ?: continue
                    val choice = obj.optJSONArray("choices")?.optJSONObject(0) ?: continue
                    val fr = choice.optString("finish_reason", "")
                    if (fr.isNotEmpty() && fr != "null") {
                        finishReason = fr
                        if (fr == "length") hitLengthLimit = true
                    }
                    val delta = choice.optJSONObject("delta") ?: continue
                    delta.optString("reasoning_content", "").takeIf { it.isNotEmpty() }?.let { fullReasoning.append(it) }
                    delta.optString("content", "").takeIf { it.isNotEmpty() }?.let {
                        visible.append(it)
                        onDelta(visible.toString())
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
        if (visStr.isEmpty() && displayStr.isNotEmpty()) onDelta(displayStr)
        return MeshChatReply(displayStr, visStr, reasonStr, finishReason)
    }

    fun streamChat(peer: MeshPeer, prompt: String, token: String? = null, maxTokens: Int = 2048, onDelta: (String) -> Unit): String {
        val reply = streamChatMessages(peer, listOf(MeshChatMessage("user", prompt)), token, maxTokens, onDelta = onDelta)
        return if (reply.visibleContent.isNotEmpty()) reply.visibleContent else reply.displayContent
    }
}
