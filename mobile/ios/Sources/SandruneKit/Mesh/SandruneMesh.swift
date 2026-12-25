import Foundation
#if canImport(CryptoKit)
import CryptoKit
#endif
#if canImport(Security)
import Security
#endif
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif
#if canImport(Network)
import Network
#endif
#if canImport(Combine)
import Combine
#endif

/// Network transport category for a SandRunes Mesh inference peer.
public enum SandruneMeshTransport: String, Codable, Equatable, Sendable {
    case lan, tailnet, loopback
    public var badgeText: String {
        switch self {
        case .tailnet: return "TAILNET"
        case .lan: return "LAN"
        case .loopback: return "LOCAL"
        }
    }
}

/// Authoritative mesh node role reported by a SandRunes Node Beacon.
public enum SandruneNodeRole: String, Codable, Equatable, Sendable {
    case serving, standby
    case rpcWorker = "rpc-worker"
    case clientOnly = "client-only"
    case tailnetPeer = "tailnet-peer"
}

/// Single inference server reported inside a Node Beacon manifest's `servers[]` array.
public struct SandruneNodeServerInfo: Equatable, Sendable {
    public let port: Int
    public let models: [String]
    public let activeModel: String
    public let authRequired: Bool

    public init(port: Int, models: [String] = [], activeModel: String = "", authRequired: Bool = false) {
        self.port = port
        self.models = models
        self.activeModel = activeModel
        self.authRequired = authRequired
    }
}

/// Lightweight manifest parsed from a remote SandRunes Node Beacon (/v1/node/manifest).
public struct SandruneNodeManifest: Equatable, Sendable {
    public let nodeName: String
    public let role: SandruneNodeRole
    public let sandruneVersion: String
    public let gpu: String
    public let thermalC: Double?
    public let rpcActive: Bool
    public let rdmaCapable: Bool
    public let servers: [SandruneNodeServerInfo]

    public var primaryServerPort: Int { servers.first?.port ?? SandruneMeshValidator.defaultPort }

    public init(nodeName: String, role: SandruneNodeRole, sandruneVersion: String, gpu: String, thermalC: Double?, rpcActive: Bool, rdmaCapable: Bool, servers: [SandruneNodeServerInfo] = []) {
        self.nodeName = nodeName
        self.role = role
        self.sandruneVersion = sandruneVersion
        self.gpu = gpu
        self.thermalC = thermalC
        self.rpcActive = rpcActive
        self.rdmaCapable = rdmaCapable
        self.servers = servers
    }
}

public typealias ResolvedMeshEndpoint = (url: URL, hostHeader: String?, pinnedIP: String, canonicalHost: String, scheme: String)

private func cleanWireString(_ raw: String?) -> String {
    guard let raw = raw else { return "" }
    let filtered = raw.unicodeScalars.filter { $0.value >= 32 && $0.value != 127 }
    return String(String.UnicodeScalarView(filtered)).trimmingCharacters(in: .whitespacesAndNewlines).prefix(128).description
}

private func formatHostForURL(_ host: String) -> String { host.contains(":") ? "[\(host)]" : host }
private func hasControlChars(_ text: String) -> Bool { text.unicodeScalars.contains { $0.value < 0x20 || $0.value == 0x7F } }

private func extractSockaddrIP(from sa: UnsafePointer<sockaddr>, family: Int32) -> String? {
    if family == AF_INET {
        var sin = sockaddr_in()
        memcpy(&sin, sa, MemoryLayout<sockaddr_in>.size)
        var buf = [CChar](repeating: 0, count: Int(INET_ADDRSTRLEN))
        return inet_ntop(AF_INET, &sin.sin_addr, &buf, socklen_t(INET_ADDRSTRLEN)).map { _ in String(cString: buf) }
    }
    if family == AF_INET6 {
        var sin6 = sockaddr_in6()
        memcpy(&sin6, sa, MemoryLayout<sockaddr_in6>.size)
        var buf = [CChar](repeating: 0, count: Int(INET6_ADDRSTRLEN))
        return inet_ntop(AF_INET6, &sin6.sin6_addr, &buf, socklen_t(INET6_ADDRSTRLEN)).map { _ in String(cString: buf) }
    }
    return nil
}

private func makeEphemeralSession(delegate: URLSessionTaskDelegate, requestTimeout: TimeInterval? = nil, resourceTimeout: TimeInterval? = nil) -> URLSession {
    let cfg = URLSessionConfiguration.ephemeral
    cfg.httpShouldSetCookies = false
    cfg.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
    cfg.urlCache = nil
    if let rt = requestTimeout { cfg.timeoutIntervalForRequest = rt }
    if let res = resourceTimeout { cfg.timeoutIntervalForResource = res }
    if requestTimeout != nil { cfg.waitsForConnectivity = false }
    #if os(iOS) || os(macOS) || os(tvOS) || os(watchOS)
    cfg.connectionProxyDictionary = [:]
    #endif
    return URLSession(configuration: cfg, delegate: delegate, delegateQueue: nil)
}

private final class SandruneChunkStreamDelegate: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private var responseContinuation: CheckedContinuation<(HTTPURLResponse, AsyncThrowingStream<Data, Error>), Error>?
    private var streamContinuation: AsyncThrowingStream<Data, Error>.Continuation?
    private var responseResumed = false
    private var finished = false
    private var task: URLSessionTask?

    func start(session: URLSession, request: URLRequest) async throws -> (HTTPURLResponse, AsyncThrowingStream<Data, Error>, URLSessionDataTask) {
        let dataTask = session.dataTask(with: request)
        dataTask.delegate = self
        let (http, stream) = try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (cont: CheckedContinuation<(HTTPURLResponse, AsyncThrowingStream<Data, Error>), Error>) in
                var cancelledEarly = false
                lock.lock()
                if finished {
                    cancelledEarly = true
                } else {
                    responseContinuation = cont
                    task = dataTask
                }
                lock.unlock()
                if cancelledEarly {
                    cont.resume(throwing: CancellationError())
                    return
                }
                dataTask.resume()
            }
        } onCancel: {
            self.cancel()
        }
        return (http, stream, dataTask)
    }

    func cancel() {
        lock.lock()
        guard !finished else {
            lock.unlock()
            return
        }
        finished = true
        let rCont = responseContinuation
        responseContinuation = nil
        let sCont = streamContinuation
        streamContinuation = nil
        let activeTask = task
        task = nil
        lock.unlock()
        activeTask?.cancel()
        rCont?.resume(throwing: CancellationError())
        sCont?.finish(throwing: CancellationError())
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse, completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        guard let http = response as? HTTPURLResponse else {
            lock.lock()
            let rCont = responseContinuation
            responseContinuation = nil
            responseResumed = true
            finished = true
            task = nil
            lock.unlock()
            rCont?.resume(throwing: SandruneMeshError.invalidResponse("non-HTTP response"))
            completionHandler(.cancel)
            return
        }
        var captured: AsyncThrowingStream<Data, Error>.Continuation!
        let stream = AsyncThrowingStream<Data, Error> { captured = $0 }
        lock.lock()
        if finished || responseResumed {
            lock.unlock()
            completionHandler(.cancel)
            return
        }
        responseResumed = true
        streamContinuation = captured
        let rCont = responseContinuation
        responseContinuation = nil
        lock.unlock()
        captured.onTermination = { [weak self] termination in
            if case .cancelled = termination {
                self?.cancel()
            }
        }
        rCont?.resume(returning: (http, stream))
        completionHandler(.allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        lock.lock()
        let sCont = finished ? nil : streamContinuation
        lock.unlock()
        sCont?.yield(data)
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        lock.lock()
        guard !finished else {
            lock.unlock()
            return
        }
        finished = true
        let rCont = responseContinuation
        responseContinuation = nil
        let sCont = streamContinuation
        streamContinuation = nil
        self.task = nil
        lock.unlock()
        if let rCont {
            rCont.resume(throwing: error ?? SandruneMeshError.invalidResponse("stream closed before HTTP headers"))
        }
        if let sCont {
            if let error {
                sCont.finish(throwing: error)
            } else {
                sCont.finish()
            }
        }
    }
}

private func streamBoundedBytes(session: URLSession, request: URLRequest, maxBytes: Int) async throws -> (Data, HTTPURLResponse) {
    let delegate = SandruneChunkStreamDelegate()
    let (http, chunks, task) = try await delegate.start(session: session, request: request)
    defer { task.cancel() }
    var buffered = Data()
    buffered.reserveCapacity(min(maxBytes, 16_384))
    for try await chunk in chunks {
        if buffered.count + chunk.count > maxBytes {
            task.cancel()
            throw SandruneMeshError.invalidResponse("response exceeded \(maxBytes) byte cap")
        }
        buffered.append(chunk)
    }
    return (buffered, http)
}

private func cleanStringList(_ raw: Any?) -> [String] {
    (raw as? [String])?.map { cleanWireString($0) }.filter { !$0.isEmpty } ?? []
}

private func validatedScheme(_ scheme: String) -> String? {
    let s = scheme.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    return (s == "http" || s == "https") ? s : nil
}

private final class SandruneNoRedirectDelegate: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }
}

public extension SandruneMeshValidator {
    fileprivate static func fetchPinnedOrStreamed(resolved: ResolvedMeshEndpoint, port: Int, path: String, headers: [String: String], timeoutSeconds: TimeInterval, maxBytes: Int = 262_144) async throws -> (Int, Data) {
        if resolved.scheme == "https" && resolved.pinnedIP != resolved.canonicalHost {
            #if canImport(Network) && canImport(Security)
            let pair = try await SandruneRemoteChatClient.sendPinnedHTTPSRequest(
                pinnedIP: resolved.pinnedIP, port: port, sniHost: resolved.canonicalHost,
                method: "GET", path: path, hostHeader: resolved.hostHeader ?? resolved.canonicalHost,
                headers: headers, body: nil, timeoutSeconds: timeoutSeconds
            )
            guard pair.body.count <= maxBytes else {
                NSLog("[SandRunes] pinned HTTPS response exceeded cap")
                throw SandruneMeshError.invalidResponse("response exceeded \(maxBytes) byte cap")
            }
            return pair
            #else
            throw SandruneMeshError.invalidAddress("pinned HTTPS requires Network framework")
            #endif
        }
        guard let url = URL(string: "\(resolved.scheme)://\(formatHostForURL(resolved.pinnedIP)):\(port)\(path)") else {
            throw SandruneMeshError.invalidAddress("cannot construct request URL")
        }
        var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalAndRemoteCacheData, timeoutInterval: timeoutSeconds)
        req.httpMethod = "GET"
        for (k, v) in headers { req.setValue(v, forHTTPHeaderField: k) }
        if let hh = resolved.hostHeader { req.setValue(hh, forHTTPHeaderField: "Host") }
        let session = makeEphemeralSession(delegate: SandruneNoRedirectDelegate())
        defer { session.invalidateAndCancel() }
        let (body, http) = try await streamBoundedBytes(session: session, request: req, maxBytes: maxBytes)
        return (http.statusCode, body)
    }

    /// Probe /v1/node/manifest over a validated, IP-pinned LAN/Tailnet/loopback endpoint.
    static func probeNodeManifest(host: String, port: Int = defaultBeaconPort, scheme: String = "http", timeoutSeconds: TimeInterval = 2.0) async -> SandruneNodeManifest? {
        guard (1...65535).contains(port), let cleanScheme = validatedScheme(scheme) else { return nil }
        let resolved: ResolvedMeshEndpoint
        do {
            resolved = try await resolveAndPinEndpointAsync(scheme: cleanScheme, host: host, port: port)
        } catch {
            NSLog("[SandRunes] probeNodeManifest resolve failed (code=%ld)", (error as NSError).code)
            return nil
        }
        let code: Int
        let data: Data
        do {
            if resolved.scheme == "https" && resolved.pinnedIP != resolved.canonicalHost {
                #if canImport(Network) && canImport(Security)
                (code, data) = try await SandruneRemoteChatClient.sendPinnedHTTPSRequest(
                    pinnedIP: resolved.pinnedIP, port: port, sniHost: resolved.canonicalHost,
                    method: "GET", path: "/v1/node/manifest",
                    hostHeader: resolved.hostHeader ?? resolved.canonicalHost,
                    headers: ["Accept": "application/json"], body: nil, timeoutSeconds: timeoutSeconds
                )
                #else
                return nil
                #endif
            } else {
                guard let url = URL(string: "\(cleanScheme)://\(formatHostForURL(resolved.pinnedIP)):\(port)/v1/node/manifest") else { return nil }
                var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalAndRemoteCacheData, timeoutInterval: timeoutSeconds)
                req.httpMethod = "GET"
                req.setValue("application/json", forHTTPHeaderField: "Accept")
                if let hh = resolved.hostHeader { req.setValue(hh, forHTTPHeaderField: "Host") }
                let session = makeEphemeralSession(delegate: SandruneNoRedirectDelegate())
                defer { session.invalidateAndCancel() }
                let (buf, http) = try await streamBoundedBytes(session: session, request: req, maxBytes: 262_144)
                code = http.statusCode
                data = buf
            }
        } catch {
            NSLog("[SandRunes] probeNodeManifest fetch failed (code=%ld)", (error as NSError).code)
            return nil
        }
        guard code == 200, data.count <= 262_144 else { return nil }
        let obj: [String: Any]
        do {
            obj = (try JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:]
        } catch {
            NSLog("[SandRunes] node manifest JSON parse failed (code=%ld)", (error as NSError).code)
            return nil
        }
        guard (obj["service"] as? String) == "sandrune-node" else { return nil }
        let rawRole = cleanWireString(obj["role"] as? String)
        let role = SandruneNodeRole(rawValue: rawRole.isEmpty ? "standby" : rawRole) ?? .standby
        let hw = obj["hardware"] as? [String: Any]
        let rpc = obj["rpc"] as? [String: Any]
        let parsedServers: [SandruneNodeServerInfo] = (obj["servers"] as? [[String: Any]] ?? []).prefix(8).compactMap { srv in
            guard let sp = srv["port"] as? Int, (1...65535).contains(sp) else { return nil }
            let srvModels = cleanStringList(srv["models"])
            let activeM = cleanWireString((srv["active_model"] as? String) ?? (srv["model"] as? String) ?? srvModels.first)
            return SandruneNodeServerInfo(port: sp, models: srvModels, activeModel: activeM, authRequired: (srv["auth_required"] as? Bool) ?? false)
        }
        return SandruneNodeManifest(
            nodeName: cleanWireString((obj["node_name"] as? String) ?? resolved.canonicalHost),
            role: role, sandruneVersion: cleanWireString(obj["sandrune_version"] as? String),
            gpu: cleanWireString(hw?["gpu"] as? String), thermalC: hw?["thermal_c"] as? Double,
            rpcActive: (rpc?["active"] as? Bool) ?? false, rdmaCapable: (rpc?["rdma"] as? Bool) ?? false,
            servers: parsedServers
        )
    }

    /// Parse a validated `/v1/sandrune/topology` or `/v1/mesh/topology` JSON payload into mesh peers.
    static func parseTopologyPeersJSON(_ body: Data) throws -> [SandruneMeshPeer] {
        let obj: [String: Any]
        do {
            guard let parsed = try JSONSerialization.jsonObject(with: body) as? [String: Any] else {
                throw SandruneMeshError.invalidResponse("topology payload is not a JSON object")
            }
            obj = parsed
        } catch let err as SandruneMeshError {
            throw err
        } catch {
            NSLog("[SandRunes] topology JSON parse failed (code=%ld)", (error as NSError).code)
            throw SandruneMeshError.invalidResponse("topology JSON parse failed")
        }
        guard let rawNodes = obj["nodes"] as? [[String: Any]] else {
            throw SandruneMeshError.invalidResponse("topology payload missing nodes array")
        }
        return rawNodes.prefix(64).compactMap { n in
            let rawHost = cleanWireString((n["ip"] as? String) ?? (n["host"] as? String))
            guard !rawHost.isEmpty, let classified = try? classifyHost(rawHost), classified.transport != .loopback else { return nil }
            let nodePort = (n["port"] as? Int) ?? (n["serve_port"] as? Int) ?? defaultPort
            guard (1...65535).contains(nodePort) else { return nil }
            let rawRole = cleanWireString(n["role"] as? String)
            let models = cleanStringList(n["models"])
            let name = cleanWireString(n["name"] as? String)
            let linkMode = cleanWireString(n["link_mode"] as? String)
            return SandruneMeshPeer(
                name: name.isEmpty ? classified.host : name, host: classified.host, port: nodePort,
                transport: classified.transport, gpu: cleanWireString(n["gpu"] as? String),
                models: models, activeModel: cleanWireString((n["active_model"] as? String) ?? models.first),
                isOnline: (n["online"] as? Bool) ?? false, authRequired: (n["auth_required"] as? Bool) ?? false,
                isSaved: false, pinnedIP: classified.host,
                role: SandruneNodeRole(rawValue: rawRole.isEmpty ? "serving" : rawRole) ?? .serving,
                linkMode: linkMode.isEmpty ? "hub-hydrated" : linkMode,
                sandruneInstalled: (n["sandrune_installed"] as? Bool) ?? true,
                thermalC: n["thermal_c"] as? Double, slotsBusy: (n["slots_busy"] as? Int) ?? 0,
                slotsTotal: (n["slots_total"] as? Int) ?? 0, beaconPort: n["beacon_port"] as? Int,
                rpcActive: (n["rpc_active"] as? Bool) ?? false, rdmaCapable: (n["rdma_capable"] as? Bool) ?? false
            )
        }
    }

    /// Hydrate all reachable Tailnet/LAN fleet peers from a Smart Fleet Router hub.
    static func fetchTopologyPeersOrThrow(host: String, port: Int, scheme: String = "http", token: String? = nil, timeoutSeconds: TimeInterval = 3.0) async throws -> [SandruneMeshPeer] {
        guard (1...65535).contains(port) else { throw SandruneMeshError.invalidAddress("port out of range") }
        guard let cleanScheme = validatedScheme(scheme) else { throw SandruneMeshError.invalidAddress("unsupported scheme") }
        let resolved: ResolvedMeshEndpoint
        do {
            resolved = try await resolveAndPinEndpointAsync(scheme: cleanScheme, host: host, port: port)
        } catch let err as SandruneMeshError {
            NSLog("[SandRunes] topology resolve failed (code=%ld)", (err as NSError).code)
            throw err
        } catch {
            NSLog("[SandRunes] topology resolve failed (code=%ld)", (error as NSError).code)
            throw SandruneMeshError.peerUnavailable("topology endpoint resolve failed")
        }
        let cleanToken: String?
        do {
            cleanToken = try SandruneRemoteChatClient.sanitizeBearerToken(token)
        } catch {
            NSLog("[SandRunes] topology token sanitization failed")
            cleanToken = nil
        }
        var reqHeaders: [String: String] = ["Accept": "application/json"]
        if let tok = cleanToken { reqHeaders["Authorization"] = "Bearer \(tok)" }
        var data: Data?
        var lastHTTPStatus: Int?
        for topoPath in ["/v1/sandrune/topology", "/v1/mesh/topology"] {
            do {
                let (code, body) = try await fetchPinnedOrStreamed(resolved: resolved, port: port, path: topoPath, headers: reqHeaders, timeoutSeconds: timeoutSeconds)
                lastHTTPStatus = code
                if code == 200 {
                    data = body
                    break
                }
            } catch {
                NSLog("[SandRunes] topology fetch failed (code=%ld)", (error as NSError).code)
            }
        }
        guard let body = data else {
            if let status = lastHTTPStatus {
                if status == 401 || status == 403 { throw SandruneMeshError.unauthorized }
                throw SandruneMeshError.httpStatus(status, "topology request failed")
            }
            throw SandruneMeshError.peerUnavailable("topology endpoint unreachable")
        }
        return try parseTopologyPeersJSON(body)
    }

    static func fetchTopologyResult(host: String, port: Int, scheme: String = "http", token: String? = nil, timeoutSeconds: TimeInterval = 3.0) async -> Result<[SandruneMeshPeer], SandruneMeshError> {
        do {
            return .success(try await fetchTopologyPeersOrThrow(host: host, port: port, scheme: scheme, token: token, timeoutSeconds: timeoutSeconds))
        } catch let err as SandruneMeshError {
            return .failure(err)
        } catch {
            return .failure(.peerUnavailable("topology fetch failed"))
        }
    }

    static func fetchTopologyPeers(host: String, port: Int, scheme: String = "http", token: String? = nil, timeoutSeconds: TimeInterval = 3.0) async -> [SandruneMeshPeer] {
        if case .success(let peers) = await fetchTopologyResult(host: host, port: port, scheme: scheme, token: token, timeoutSeconds: timeoutSeconds) {
            return peers
        }
        return []
    }

    /// Deduplicate LAN vs (Tailnet) entries for the same logical node and port (Closes #285).
    static func deduplicatePeers(_ peers: [SandruneMeshPeer]) -> [SandruneMeshPeer] {
        func baseNodeKey(_ p: SandruneMeshPeer) -> String {
            var n = p.name.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if n.hasSuffix(" (tailnet)") { n = String(n.dropLast(10)).trimmingCharacters(in: .whitespacesAndNewlines) }
            return "\(n)|\(p.port)"
        }
        func rank(_ p: SandruneMeshPeer) -> Int {
            (p.isOnline ? 100 : 0) + (p.isSaved ? 20 : 0)
                + (p.transport == .lan && p.isOnline ? 10 : 0)
                + (p.transport == .tailnet && p.isOnline ? 8 : 0)
                + (p.models.isEmpty ? 0 : 4)
        }
        var bestByKey: [String: SandruneMeshPeer] = [:]
        var keyOrder: [String] = []
        for peer in peers {
            let key = baseNodeKey(peer)
            guard let existing = bestByKey[key] else {
                bestByKey[key] = peer
                keyOrder.append(key)
                continue
            }
            var winner = rank(peer) > rank(existing) ? peer : existing
            let loser = rank(peer) > rank(existing) ? existing : peer
            if loser.isSaved { winner.isSaved = true }
            if winner.models.isEmpty && !loser.models.isEmpty {
                winner.models = loser.models
                if winner.activeModel.isEmpty { winner.activeModel = loser.activeModel }
                winner.modelProbeError = nil
            } else if winner.models.isEmpty && winner.modelProbeError == nil {
                winner.modelProbeError = loser.modelProbeError
            }
            bestByKey[key] = winner
        }
        return keyOrder.compactMap { bestByKey[$0] }
    }
}

/// Discovered or saved SandRunes inference server on the local network or Tailnet.
public struct SandruneMeshPeer: Identifiable, Equatable, Codable, Sendable {
    public let id: String
    public var name: String
    public let host: String
    public let port: Int
    public let scheme: String
    public let transport: SandruneMeshTransport
    public var gpu: String
    public var models: [String]
    public var activeModel: String
    public var latencyMs: Double?
    public var isOnline: Bool
    public var authRequired: Bool
    public var isSaved: Bool
    public var pinnedIP: String?
    public var role: SandruneNodeRole
    public var linkMode: String
    public var sandruneInstalled: Bool
    public var thermalC: Double?
    public var slotsBusy: Int
    public var slotsTotal: Int
    public var beaconPort: Int?
    public var rpcActive: Bool
    public var rdmaCapable: Bool
    public var modelProbeError: String?

    public init(
        id: String? = nil, name: String, host: String, port: Int = 8080, scheme: String = "http",
        transport: SandruneMeshTransport, gpu: String = "", models: [String] = [], activeModel: String = "",
        latencyMs: Double? = nil, isOnline: Bool = false, authRequired: Bool = false, isSaved: Bool = false,
        pinnedIP: String? = nil, role: SandruneNodeRole = .serving, linkMode: String = "unknown",
        sandruneInstalled: Bool = true, thermalC: Double? = nil, slotsBusy: Int = 0, slotsTotal: Int = 0,
        beaconPort: Int? = nil, rpcActive: Bool = false, rdmaCapable: Bool = false, modelProbeError: String? = nil
    ) {
        let canonHost = host.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        self.id = id ?? SandruneMeshValidator.peerID(host: canonHost, port: port)
        self.name = name
        self.host = canonHost
        self.port = port
        self.scheme = scheme
        self.transport = transport
        self.gpu = gpu
        self.models = models
        self.activeModel = activeModel.isEmpty ? (models.first ?? "") : activeModel
        self.latencyMs = latencyMs
        self.isOnline = isOnline
        self.authRequired = authRequired
        self.isSaved = isSaved
        self.pinnedIP = pinnedIP
        self.role = role
        self.linkMode = linkMode
        self.sandruneInstalled = sandruneInstalled
        self.thermalC = thermalC
        self.slotsBusy = slotsBusy
        self.slotsTotal = slotsTotal
        self.beaconPort = beaconPort
        self.rpcActive = rpcActive
        self.rdmaCapable = rdmaCapable
        self.modelProbeError = modelProbeError
    }

    private enum CodingKeys: String, CodingKey {
        case id, name, host, port, scheme, transport, gpu, models, activeModel, latencyMs
        case isOnline, authRequired, isSaved, pinnedIP, role, linkMode, sandruneInstalled
        case thermalC, slotsBusy, slotsTotal, beaconPort, rpcActive, rdmaCapable, modelProbeError
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let host = try c.decode(String.self, forKey: .host).trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let port = try c.decode(Int.self, forKey: .port)
        let role: SandruneNodeRole
        if let roleWire = try c.decodeIfPresent(String.self, forKey: .role) {
            guard let parsedRole = SandruneNodeRole(rawValue: roleWire) else {
                throw DecodingError.dataCorruptedError(forKey: .role, in: c, debugDescription: "Unrecognized SandruneNodeRole: \(roleWire)")
            }
            role = parsedRole
        } else {
            role = .serving
        }
        self.init(
            id: try c.decodeIfPresent(String.self, forKey: .id) ?? SandruneMeshValidator.peerID(host: host, port: port),
            name: try c.decode(String.self, forKey: .name), host: host, port: port,
            scheme: try c.decode(String.self, forKey: .scheme), transport: try c.decode(SandruneMeshTransport.self, forKey: .transport),
            gpu: try c.decodeIfPresent(String.self, forKey: .gpu) ?? "",
            models: try c.decodeIfPresent([String].self, forKey: .models) ?? [],
            activeModel: try c.decodeIfPresent(String.self, forKey: .activeModel) ?? "",
            latencyMs: try c.decodeIfPresent(Double.self, forKey: .latencyMs),
            isOnline: try c.decodeIfPresent(Bool.self, forKey: .isOnline) ?? false,
            authRequired: try c.decodeIfPresent(Bool.self, forKey: .authRequired) ?? false,
            isSaved: try c.decodeIfPresent(Bool.self, forKey: .isSaved) ?? false,
            pinnedIP: try c.decodeIfPresent(String.self, forKey: .pinnedIP), role: role,
            linkMode: try c.decodeIfPresent(String.self, forKey: .linkMode) ?? "unknown",
            sandruneInstalled: try c.decodeIfPresent(Bool.self, forKey: .sandruneInstalled) ?? true,
            thermalC: try c.decodeIfPresent(Double.self, forKey: .thermalC),
            slotsBusy: try c.decodeIfPresent(Int.self, forKey: .slotsBusy) ?? 0,
            slotsTotal: try c.decodeIfPresent(Int.self, forKey: .slotsTotal) ?? 0,
            beaconPort: try c.decodeIfPresent(Int.self, forKey: .beaconPort),
            rpcActive: try c.decodeIfPresent(Bool.self, forKey: .rpcActive) ?? false,
            rdmaCapable: try c.decodeIfPresent(Bool.self, forKey: .rdmaCapable) ?? false,
            modelProbeError: try c.decodeIfPresent(String.self, forKey: .modelProbeError)
        )
    }

    public var baseURL: URL? { URL(string: "\(scheme)://\(formatHostForURL(host)):\(port)") }

    public var displaySubtitle: String {
        var parts = [transport.badgeText]
        if !activeModel.isEmpty {
            parts.append(activeModel)
        } else if isOnline, let probeErr = modelProbeError, !probeErr.isEmpty {
            parts.append(probeErr)
        } else if !gpu.isEmpty {
            parts.append(gpu)
        }
        if let ms = latencyMs { parts.append(String(format: "%.0f ms", ms)) }
        return parts.joined(separator: " \u{00B7} ")
    }
}

/// Fail-closed validation errors for SandRunes Mesh endpoints and remote chat.
public enum SandruneMeshError: LocalizedError, Equatable, Sendable {
    case invalidAddress(String), forbiddenHost(String), unauthorized
    case httpStatus(Int, String), invalidResponse(String), peerUnavailable(String)

    public var errorDescription: String? {
        switch self {
        case .invalidAddress(let d): return "Invalid mesh peer address: \(d)"
        case .forbiddenHost(let h): return "Rejected host '\(h)'. Only LAN (RFC1918 / .local), Tailnet (100.64.0.0/10 / .ts.net), or loopback peers are allowed."
        case .unauthorized: return "Mesh peer requires a bearer token. Add the shared token for this peer and retry."
        case .httpStatus(let code, let d): return "Mesh peer returned HTTP \(code): \(d)"
        case .invalidResponse(let d): return "Invalid response from mesh peer: \(d)"
        case .peerUnavailable(let name): return "Mesh peer '\(name)' is unreachable."
        }
    }
}

/// Strict private-network and Tailnet SSRF validator matching `tools/sandrune/mesh.py`.
public enum SandruneMeshValidator {
    public static let bonjourServiceType = "_sandrune._tcp"
    public static let nodeServiceType = "_sandrune-node._tcp"
    public static let defaultPort = 8080
    public static let defaultBeaconPort = 7331
    public static let localDeviceRole = SandruneNodeRole.clientOnly

    private static func sha256Bytes(_ input: [UInt8]) -> [UInt8] {
        let k: [UInt32] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
        ]
        var state: [UInt32] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]
        let bitLen = UInt64(input.count) &* 8
        var msg = input + [0x80]
        while (msg.count % 64) != 56 { msg.append(0) }
        for shift in stride(from: 56, through: 0, by: -8) { msg.append(UInt8((bitLen >> UInt64(shift)) & 0xff)) }
        func rotr(_ x: UInt32, _ n: UInt32) -> UInt32 { (x >> n) | (x << (32 - n)) }
        var w = [UInt32](repeating: 0, count: 64)
        for offset in stride(from: 0, to: msg.count, by: 64) {
            for i in 0..<16 {
                let b = offset + i * 4
                w[i] = (UInt32(msg[b]) << 24) | (UInt32(msg[b + 1]) << 16) | (UInt32(msg[b + 2]) << 8) | UInt32(msg[b + 3])
            }
            for i in 16..<64 {
                w[i] = w[i - 16] &+ (rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)) &+ w[i - 7] &+ (rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10))
            }
            var a = state[0], b = state[1], c = state[2], d = state[3]
            var e = state[4], f = state[5], g = state[6], h = state[7]
            for i in 0..<64 {
                let t1 = h &+ (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) &+ ((e & f) ^ (~e & g)) &+ k[i] &+ w[i]
                let t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) &+ ((a & b) ^ (a & c) ^ (b & c))
                h = g
                g = f
                f = e
                e = d &+ t1
                d = c
                c = b
                b = a
                a = t1 &+ t2
            }
            for (idx, val) in [a, b, c, d, e, f, g, h].enumerated() { state[idx] = state[idx] &+ val }
        }
        return state.flatMap { word in stride(from: 24, through: 0, by: -8).map { UInt8((word >> UInt32($0)) & 0xff) } }
    }

    public static func validateHTTPRequestFraming(method: String, path: String, hostHeader: String, headers: [String: String]) throws {
        if method.isEmpty || hasControlChars(method) || method.contains(" ") { throw SandruneMeshError.invalidAddress("invalid HTTP method") }
        if path.isEmpty || !path.hasPrefix("/") || hasControlChars(path) || path.contains(" ") { throw SandruneMeshError.invalidAddress("invalid HTTP path") }
        if hostHeader.isEmpty || hasControlChars(hostHeader) || hostHeader.contains(" ") { throw SandruneMeshError.invalidAddress("invalid HTTP Host header") }
        for (k, v) in headers {
            if k.isEmpty || hasControlChars(k) || k.contains(":") || k.contains(" ") { throw SandruneMeshError.invalidAddress("invalid HTTP header name") }
            if hasControlChars(v) { throw SandruneMeshError.invalidAddress("control characters in HTTP header value") }
        }
    }

    public static func peerID(host: String, port: Int) -> String {
        let normalized = Array("\(host.lowercased()):\(port)".utf8)
        #if canImport(CryptoKit)
        let bytes = Array(SHA256.hash(data: Data(normalized)))
        #else
        let bytes = sha256Bytes(normalized)
        #endif
        return "peer-" + bytes.prefix(6).map { String(format: "%02x", $0) }.joined()
    }

    public static func classifyHost(_ rawHost: String) throws -> (host: String, transport: SandruneMeshTransport) {
        let trimmed = rawHost.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw SandruneMeshError.invalidAddress("host must not be empty") }
        guard !hasControlChars(trimmed) else { throw SandruneMeshError.invalidAddress("control characters are not allowed") }
        var host = trimmed
        if host.hasPrefix("[") && host.hasSuffix("]") { host = String(host.dropFirst().dropLast()) }
        if host.hasSuffix(".") { host = String(host.dropLast()) }
        host = host.lowercased()
        let forbiddenChars: [Character] = ["/", "\\", "@", "?", "#", " ", "\t", "%"]
        if host.isEmpty || host.count > 253 || host.contains(where: { forbiddenChars.contains($0) }) {
            throw SandruneMeshError.invalidAddress("malformed host '\(rawHost)'")
        }
        if host == "localhost" || host == "::1" { return (host, .loopback) }
        if let octets = parseIPv4(host) {
            let canon = octets.map(String.init).joined(separator: ".")
            let a = octets[0], b = octets[1]
            if a == 0 || a >= 224 || (a == 169 && b == 254) { throw SandruneMeshError.forbiddenHost(canon) }
            if a == 127 { return (canon, .loopback) }
            if a == 100 && (64...127).contains(b) { return (canon, .tailnet) }
            if a == 10 || (a == 172 && (16...31).contains(b)) || (a == 192 && b == 168) { return (canon, .lan) }
            throw SandruneMeshError.forbiddenHost(canon)
        }
        if host.contains(":") {
            var addr6 = in6_addr()
            guard host.withCString({ inet_pton(AF_INET6, $0, &addr6) }) == 1 else { throw SandruneMeshError.forbiddenHost(host) }
            let bytes = withUnsafeBytes(of: &addr6) { Array($0) }
            guard bytes.count == 16 else { throw SandruneMeshError.forbiddenHost(host) }
            if bytes[0..<15].allSatisfy({ $0 == 0 }) && bytes[15] == 1 { return ("::1", .loopback) }
            if bytes.allSatisfy({ $0 == 0 }) || bytes[0] == 0xff || (bytes[0] == 0xfe && (bytes[1] & 0xc0) == 0x80) {
                throw SandruneMeshError.forbiddenHost(host)
            }
            if bytes[0..<10].allSatisfy({ $0 == 0 }) && bytes[10] == 0xff && bytes[11] == 0xff {
                return try classifyHost("\(bytes[12]).\(bytes[13]).\(bytes[14]).\(bytes[15])")
            }
            if bytes[0...5] == [0xfd, 0x7a, 0x11, 0x5c, 0xa1, 0xe0][...] { return (host, .tailnet) }
            if (bytes[0] & 0xfe) == 0xfc { return (host, .lan) }
            throw SandruneMeshError.forbiddenHost(host)
        }
        if host.hasSuffix(".ts.net") && isValidHostname(host) { return (host, .tailnet) }
        if host.hasSuffix(".local") && isValidHostname(host) { return (host, .lan) }
        throw SandruneMeshError.forbiddenHost(host)
    }

    public static func parseEndpoint(_ raw: String, defaultPort: Int = defaultPort) throws -> (scheme: String, host: String, port: Int, transport: SandruneMeshTransport) {
        let text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { throw SandruneMeshError.invalidAddress("peer address is empty") }
        guard !hasControlChars(text) else { throw SandruneMeshError.invalidAddress("control characters are not allowed") }
        if text.contains("://") {
            guard let comps = URLComponents(string: text),
                  let rawScheme = comps.scheme.flatMap(validatedScheme),
                  comps.user == nil, comps.password == nil, comps.query == nil, comps.fragment == nil,
                  (comps.path.isEmpty || comps.path == "/"),
                  let rawHost = comps.host, !rawHost.isEmpty else {
                throw SandruneMeshError.invalidAddress("invalid URL '\(raw)'")
            }
            let port = comps.port ?? (rawScheme == "https" ? 443 : defaultPort)
            guard (1...65535).contains(port) else { throw SandruneMeshError.invalidAddress("port out of range: \(port)") }
            let c = try classifyHost(rawHost)
            return (rawScheme, c.host, port, c.transport)
        }
        var hostPart = text
        var port = defaultPort
        if text.hasPrefix("["), let closeIdx = text.firstIndex(of: "]") {
            hostPart = String(text[text.index(after: text.startIndex)..<closeIdx])
            let rest = text[text.index(after: closeIdx)...]
            if rest.hasPrefix(":") {
                guard let p = Int(rest.dropFirst()), (1...65535).contains(p) else { throw SandruneMeshError.invalidAddress("invalid port in '\(raw)'") }
                port = p
            } else if !rest.isEmpty {
                throw SandruneMeshError.invalidAddress("malformed IPv6 endpoint '\(raw)'")
            }
        } else if let colonIdx = text.lastIndex(of: ":"), text.firstIndex(of: ":") == colonIdx {
            hostPart = String(text[..<colonIdx])
            let portStr = String(text[text.index(after: colonIdx)...])
            guard let p = Int(portStr), (1...65535).contains(p) else { throw SandruneMeshError.invalidAddress("invalid port '\(portStr)'") }
            port = p
        }
        let c = try classifyHost(hostPart)
        return ("http", c.host, port, c.transport)
    }

    public static func resolveAndPinEndpoint(scheme: String, host: String, port: Int, expectedPinnedIP: String? = nil) throws -> ResolvedMeshEndpoint {
        guard let cleanScheme = validatedScheme(scheme) else { throw SandruneMeshError.invalidAddress("unsupported scheme '\(scheme)'") }
        guard (1...65535).contains(port) else { throw SandruneMeshError.invalidAddress("port out of range: \(port)") }
        let canon = try classifyHost(host).host
        let pinnedIP: String
        if canon == "localhost" {
            pinnedIP = "127.0.0.1"
        } else if parseIPv4(canon) != nil || canon.contains(":") {
            pinnedIP = canon
        } else {
            var hints = addrinfo()
            hints.ai_family = AF_UNSPEC
            hints.ai_socktype = SOCK_STREAM
            var resPtr: UnsafeMutablePointer<addrinfo>?
            guard getaddrinfo(canon, String(port), &hints, &resPtr) == 0, let first = resPtr else { throw SandruneMeshError.peerUnavailable(canon) }
            defer { freeaddrinfo(first) }
            var validatedIPs: [String] = []
            var cur: UnsafeMutablePointer<addrinfo>? = first
            while let ptr = cur {
                let info = ptr.pointee
                if let sa = info.ai_addr, let ipStr = extractSockaddrIP(from: sa, family: info.ai_family) {
                    let checked = try classifyHost(ipStr)
                    if canon.hasSuffix(".ts.net") && checked.transport != .tailnet {
                        throw SandruneMeshError.forbiddenHost("\(canon) resolved to non-tailnet IP \(checked.host)")
                    }
                    if canon.hasSuffix(".local") && checked.transport != .lan {
                        throw SandruneMeshError.forbiddenHost("\(canon) resolved to non-lan IP \(checked.host)")
                    }
                    if !validatedIPs.contains(checked.host) { validatedIPs.append(checked.host) }
                }
                cur = info.ai_next
            }
            guard !validatedIPs.isEmpty else { throw SandruneMeshError.peerUnavailable(canon) }
            if let expected = expectedPinnedIP, !expected.isEmpty {
                guard validatedIPs.contains(expected) else { throw SandruneMeshError.forbiddenHost("\(canon) pinned IP mismatch (expected \(expected))") }
                pinnedIP = expected
            } else {
                pinnedIP = validatedIPs.first(where: { !$0.contains(":") }) ?? validatedIPs[0]
            }
        }
        if let expected = expectedPinnedIP, !expected.isEmpty, pinnedIP != expected {
            throw SandruneMeshError.forbiddenHost("\(canon) pinned IP mismatch (expected \(expected), got \(pinnedIP))")
        }
        let defaultPort = cleanScheme == "https" ? 443 : 80
        let canonURLHost = formatHostForURL(canon)
        guard let url = URL(string: "\(cleanScheme)://\(formatHostForURL(pinnedIP)):\(port)") else {
            throw SandruneMeshError.invalidAddress("cannot construct URL for '\(canon):\(port)'")
        }
        let hostHeader = (pinnedIP != canon) ? (port == defaultPort ? canonURLHost : "\(canonURLHost):\(port)") : nil
        return (url, hostHeader, pinnedIP, canon, cleanScheme)
    }

    public static func resolveAndPinEndpointAsync(scheme: String, host: String, port: Int, expectedPinnedIP: String? = nil) async throws -> ResolvedMeshEndpoint {
        try await withCheckedThrowingContinuation { cont in
            DispatchQueue.global(qos: .userInitiated).async {
                do { cont.resume(returning: try resolveAndPinEndpoint(scheme: scheme, host: host, port: port, expectedPinnedIP: expectedPinnedIP)) }
                catch { cont.resume(throwing: error) }
            }
        }
    }

    public static func parseTXTDictionary(_ raw: [String: String]) -> (node: String, gpu: String, model: String, authRequired: Bool, tailnetIP: String) {
        (cleanWireString(raw["node"]), cleanWireString(raw["gpu"]), cleanWireString(raw["model"]), cleanWireString(raw["auth"]).lowercased() == "bearer", cleanWireString(raw["ts"]))
    }

    private static func parseIPv4(_ host: String) -> [Int]? {
        let parts = host.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 4 else { return nil }
        var octets: [Int] = []
        for p in parts {
            guard !p.isEmpty, p.count <= 3, !(p.count > 1 && p.first == "0"),
                  p.allSatisfy({ $0.isASCII && $0.isNumber }), let v = Int(p), (0...255).contains(v) else { return nil }
            octets.append(v)
        }
        return octets
    }

    private static func isValidHostname(_ host: String) -> Bool {
        let labels = host.split(separator: ".", omittingEmptySubsequences: false)
        return labels.count >= 2 && labels.allSatisfy { lbl in
            guard !lbl.isEmpty, lbl.count <= 63, let first = lbl.first, let last = lbl.last else { return false }
            return first.isASCII && (first.isLetter || first.isNumber)
                && last.isASCII && (last.isLetter || last.isNumber)
                && lbl.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-") }
        }
    }
}

/// Parsed OpenAI SSE chat completion delta from a SandRunes Mesh peer.
public struct SandruneSSEDelta: Equatable, Sendable {
    public let content: String
    public let reasoningContent: String
    public let completionTokens: Int?
    public let isDone: Bool
    public let predictedTokens: Int?
    public let predictedMs: Double?
    public let cacheTokens: Int?
    public let finishReason: String?

    public init(content: String, reasoningContent: String, completionTokens: Int?, isDone: Bool, predictedTokens: Int? = nil, predictedMs: Double? = nil, cacheTokens: Int? = nil, finishReason: String? = nil) {
        self.content = content
        self.reasoningContent = reasoningContent
        self.completionTokens = completionTokens
        self.isDone = isDone
        self.predictedTokens = predictedTokens
        self.predictedMs = predictedMs
        self.cacheTokens = cacheTokens
        self.finishReason = finishReason
    }

    public static func parse(line: String) -> SandruneSSEDelta? {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("data:") else { return nil }
        let payload = String(trimmed.dropFirst(5)).trimmingCharacters(in: .whitespaces)
        guard !payload.isEmpty else { return nil }
        if payload == "[DONE]" { return SandruneSSEDelta(content: "", reasoningContent: "", completionTokens: nil, isDone: true) }
        guard let data = payload.data(using: .utf8) else { return nil }
        let parsed: Any
        do {
            parsed = try JSONSerialization.jsonObject(with: data)
        } catch {
            NSLog("[SandRunes] SSE delta JSON parse failed (code=%ld)", (error as NSError).code)
            return nil
        }
        guard let obj = parsed as? [String: Any] else { return nil }
        let firstChoice = (obj["choices"] as? [[String: Any]])?.first
        let delta = firstChoice?["delta"] as? [String: Any]
        let usage = obj["usage"] as? [String: Any]
        let timings = obj["timings"] as? [String: Any]
        return SandruneSSEDelta(
            content: delta?["content"] as? String ?? "",
            reasoningContent: delta?["reasoning_content"] as? String ?? "",
            completionTokens: usage?["completion_tokens"] as? Int, isDone: false,
            predictedTokens: (timings?["predicted_n"] as? NSNumber)?.intValue,
            predictedMs: (timings?["predicted_ms"] as? NSNumber)?.doubleValue,
            cacheTokens: (timings?["cache_n"] as? NSNumber)?.intValue,
            finishReason: firstChoice?["finish_reason"] as? String
        )
    }
}

private struct SSEAccumulator {
    var accumulated = ""
    var accumulatedReasoning = ""
    var chunkCount = 0
    var reportedCompletionTokens: Int?
    var serverPredictedTokens: Int?
    var serverPredictedMs: Double?
    var serverCacheTokens = 0
    var hitLengthLimit = false
    var ttftSec: Double?

    mutating func apply(_ delta: SandruneSSEDelta, t0: Date, onToken: (@MainActor @Sendable (String) -> Void)?) async {
        if let ct = delta.completionTokens { reportedCompletionTokens = ct }
        if let pn = delta.predictedTokens { serverPredictedTokens = pn }
        if let pm = delta.predictedMs { serverPredictedMs = pm }
        if let cn = delta.cacheTokens { serverCacheTokens = cn }
        if delta.finishReason == "length" { hitLengthLimit = true }
        guard !delta.reasoningContent.isEmpty || !delta.content.isEmpty else { return }
        if ttftSec == nil { ttftSec = max(0.001, Date().timeIntervalSince(t0)) }
        accumulatedReasoning += delta.reasoningContent
        accumulated += delta.content
        chunkCount += 1
        if let onToken = onToken {
            await onToken(SandruneRemoteChatClient.composeAssistantContent(reasoning: accumulatedReasoning, content: accumulated, hitLengthLimit: false))
        }
    }

    func finalize(t0: Date, useElapsedForFallbackDecode: Bool) -> (output: String, timing: SandruneReplyTiming) {
        let elapsedSec = max(0.001, Date().timeIntervalSince(t0))
        let totalTokens = serverPredictedTokens ?? reportedCompletionTokens ?? max(1, chunkCount)
        let decodeSec = (serverPredictedMs.flatMap { $0.isFinite && $0 > 0 ? $0 / 1000.0 : nil })
            ?? (useElapsedForFallbackDecode ? elapsedSec : max(0.001, elapsedSec - (ttftSec ?? 0.0)))
        let timing = SandruneReplyTiming(generatedTokens: totalTokens, reusedTokens: serverCacheTokens, timeToFirstToken: useElapsedForFallbackDecode ? elapsedSec : (ttftSec ?? elapsedSec), decodeDuration: decodeSec)
        return (SandruneRemoteChatClient.composeAssistantContent(reasoning: accumulatedReasoning, content: accumulated, hitLengthLimit: hitLengthLimit), timing)
    }
}

/// Ephemeral no-redirect URLSession client for probing and streaming chat from LAN/Tailnet peers.
public final class SandruneRemoteChatClient: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    private static let maxProbeBytes = 262_144
    private static let maxSSELineBytes = 65_536
    private static let maxSSETotalBytes = 4 * 1024 * 1024
    private static let thinkingBlockRegex = try! NSRegularExpression(pattern: #"(?is)<(think|thinking)>.*?(?:</\1>|$)"#)
    private static let thinkingOpenRegex = try! NSRegularExpression(pattern: #"(?i)<(think|thinking)>"#)
    private static let thinkingCaptureRegex = try! NSRegularExpression(pattern: #"(?is)<(think|thinking)>(.*?)(?:</\1>|$)"#)
    public static let lengthLimitNotice = "[Reached max token limit while thinking - raise Max Tokens in Settings]"

    private static func stripLengthLimitNotice(_ text: String) -> String {
        let nlSuffix = "\n" + lengthLimitNotice
        if text.hasSuffix(nlSuffix) { return String(text.dropLast(nlSuffix.count)) }
        return text == lengthLimitNotice ? "" : text
    }

    private static func unwrapComposeNewlines(_ raw: String) -> String {
        var bytes = Array(raw.utf8)
        if bytes.first == 0x0A { bytes.removeFirst() }
        if bytes.last == 0x0A { bytes.removeLast() }
        return String(decoding: bytes, as: UTF8.self)
    }

    public static func stripThinkingBlocks(_ text: String) -> String { splitThinkingContent(text).content }

    public static func splitThinkingContent(_ text: String) -> (reasoning: String?, content: String) {
        let cleaned = stripLengthLimitNotice(text)
        let nsText = cleaned as NSString
        let fullRange = NSRange(location: 0, length: nsText.length)
        let openMatches = thinkingOpenRegex.matches(in: cleaned, range: fullRange)
        if openMatches.isEmpty { return (nil, cleaned.trimmingCharacters(in: .whitespacesAndNewlines)) }
        if openMatches.count == 1, let firstOpen = openMatches.first {
            let tag = nsText.substring(with: firstOpen.range(at: 1))
            let prefixVisible = nsText.substring(to: firstOpen.range.location)
            let bodyStart = firstOpen.range.location + firstOpen.range.length
            let closeRange = nsText.range(of: "</\(tag)>", options: [.caseInsensitive, .backwards], range: NSRange(location: bodyStart, length: nsText.length - bodyStart))
            let rawInner = closeRange.location != NSNotFound ? nsText.substring(with: NSRange(location: bodyStart, length: closeRange.location - bodyStart)) : nsText.substring(from: bodyStart)
            let suffixVisible = closeRange.location != NSNotFound ? nsText.substring(from: closeRange.location + closeRange.length) : ""
            let unwrapped = unwrapComposeNewlines(rawInner)
            return (unwrapped.isEmpty ? nil : unwrapped, (prefixVisible + suffixVisible).trimmingCharacters(in: .whitespacesAndNewlines))
        }
        let reasoningParts = thinkingCaptureRegex.matches(in: cleaned, range: fullRange).compactMap { match -> String? in
            guard match.numberOfRanges >= 3, match.range(at: 2).location != NSNotFound else { return nil }
            let piece = unwrapComposeNewlines(nsText.substring(with: match.range(at: 2)))
            return piece.isEmpty ? nil : piece
        }
        let visible = thinkingBlockRegex.stringByReplacingMatches(in: cleaned, range: fullRange, withTemplate: "").trimmingCharacters(in: .whitespacesAndNewlines)
        let joined = reasoningParts.joined(separator: "\n")
        return (joined.isEmpty ? nil : joined, visible)
    }

    public static func buildChatPayload(model: String, draft: String, history: [SandruneChatMessage], maxTokens: Int32, temperature: Float? = nil, topP: Float? = nil) -> [String: Any] {
        var apiMessages: [[String: String]] = []
        for msg in history where msg.role == .user || msg.role == .assistant {
            if msg.role == .assistant {
                let split = splitThinkingContent(msg.content)
                var entry: [String: String] = ["role": msg.role.rawValue]
                if !split.content.isEmpty { entry["content"] = split.content }
                else if split.reasoning != nil { entry["content"] = "" }
                if let r = split.reasoning, !r.isEmpty { entry["reasoning_content"] = r }
                if entry["content"] != nil { apiMessages.append(entry) }
            } else if !msg.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                apiMessages.append(["role": msg.role.rawValue, "content": msg.content])
            }
        }
        apiMessages.append(["role": "user", "content": draft])
        var payloadObj: [String: Any] = ["model": model.isEmpty ? "local" : model, "messages": apiMessages, "max_tokens": Int(max(1, maxTokens)), "stream": true, "stream_options": ["include_usage": true]]
        if let temp = temperature { payloadObj["temperature"] = Double(temp) }
        if let tp = topP { payloadObj["top_p"] = Double(tp) }
        return payloadObj
    }

    public static func composeAssistantContent(reasoning: String, content: String, hitLengthLimit: Bool) -> String {
        if reasoning.isEmpty { return content }
        if !content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { return "<think>\n\(reasoning)\n</think>\n\(content)" }
        return hitLengthLimit ? "<think>\n\(reasoning)\n</think>\n\(lengthLimitNotice)" : "<think>\n\(reasoning)\n</think>"
    }

    private lazy var session: URLSession = makeEphemeralSession(delegate: self, requestTimeout: 180, resourceTimeout: 600)

    static func sanitizeBearerToken(_ token: String?) throws -> String? {
        guard let raw = token?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else { return nil }
        guard !hasControlChars(raw) else { throw SandruneMeshError.invalidAddress("control characters in bearer token") }
        return raw
    }

    public override init() { super.init() }

    public func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }

    public static func parseModelsJSON(_ data: Data) throws -> [String] {
        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any], let list = obj["data"] as? [[String: Any]] else {
            throw SandruneMeshError.invalidResponse("missing models data list")
        }
        return list.compactMap { $0["id"] as? String }.filter { !$0.isEmpty }
    }

    private func applyModelsProbeResult(_ status: Int, data: Data, to updated: inout SandruneMeshPeer) {
        if status == 200 {
            do {
                let ids = try Self.parseModelsJSON(data)
                if !ids.isEmpty {
                    updated.models = ids
                    updated.activeModel = ids[0]
                }
                updated.modelProbeError = nil
            } catch {
                NSLog("[SandRunes] peer /v1/models JSON parse failed (code=%ld)", (error as NSError).code)
                updated.modelProbeError = "Model list parse failed"
            }
        } else if status == 401 || status == 403 {
            NSLog("[SandRunes] peer /v1/models unauthorized (status=%d)", Int(status))
            updated.authRequired = true
            updated.modelProbeError = "Model list requires token (HTTP \(status))"
        } else {
            NSLog("[SandRunes] peer /v1/models HTTP error (status=%d)", Int(status))
            updated.modelProbeError = "Model list failed (HTTP \(status))"
        }
    }

    public func probe(peer: SandruneMeshPeer, token: String? = nil) async -> SandruneMeshPeer {
        var updated = peer
        let resolved: ResolvedMeshEndpoint
        do {
            resolved = try await SandruneMeshValidator.resolveAndPinEndpointAsync(scheme: peer.scheme, host: peer.host, port: peer.port, expectedPinnedIP: peer.pinnedIP)
        } catch {
            NSLog("[SandRunes] peer probe resolve failed (code=%ld)", (error as NSError).code)
            updated.isOnline = false
            updated.modelProbeError = nil
            return updated
        }
        let start = Date()
        let hCode: Int
        do {
            (hCode, _) = try await SandruneMeshValidator.fetchPinnedOrStreamed(resolved: resolved, port: peer.port, path: "/health", headers: [:], timeoutSeconds: 2.5, maxBytes: Self.maxProbeBytes)
        } catch {
            NSLog("[SandRunes] peer /health probe failed (code=%ld)", (error as NSError).code)
            updated.isOnline = false
            updated.latencyMs = nil
            updated.modelProbeError = nil
            return updated
        }
        updated.latencyMs = max(0.1, Date().timeIntervalSince(start) * 1000.0)
        if updated.pinnedIP == nil { updated.pinnedIP = resolved.pinnedIP }
        if hCode == 401 || hCode == 403 {
            updated.isOnline = false
            updated.authRequired = true
            updated.modelProbeError = nil
            return updated
        }
        guard hCode == 200 else {
            updated.isOnline = false
            updated.modelProbeError = nil
            return updated
        }
        updated.isOnline = true
        let isPinnedHostname = (resolved.scheme == "https" && resolved.pinnedIP != resolved.canonicalHost)
        let pinVerified = isPinnedHostname
            ? (peer.pinnedIP == resolved.pinnedIP)
            : ((peer.pinnedIP == nil && resolved.pinnedIP == resolved.canonicalHost) || peer.pinnedIP == resolved.pinnedIP)
        var mHeaders: [String: String] = ["Accept": "application/json"]
        do {
            if pinVerified, let tok = try Self.sanitizeBearerToken(token) { mHeaders["Authorization"] = "Bearer \(tok)" }
        } catch {
            NSLog("[SandRunes] peer token sanitization failed")
        }
        do {
            let (mCode, mData) = try await SandruneMeshValidator.fetchPinnedOrStreamed(resolved: resolved, port: peer.port, path: "/v1/models", headers: mHeaders, timeoutSeconds: 2.5, maxBytes: Self.maxProbeBytes)
            applyModelsProbeResult(mCode, data: mData, to: &updated)
        } catch {
            NSLog("[SandRunes] peer /v1/models probe failed (code=%ld)", (error as NSError).code)
            updated.modelProbeError = "Model list probe failed"
        }
        return updated
    }

    #if canImport(Network) && canImport(Security)
    private final class PinnedHTTPSRequestController: @unchecked Sendable {
        private let queue: DispatchQueue
        private let conn: NWConnection
        private var continuation: CheckedContinuation<(statusCode: Int, body: Data), Error>?
        private var responseData = Data()
        private var timeoutWork: DispatchWorkItem?
        private var resumed = false

        init(conn: NWConnection, queue: DispatchQueue) {
            self.conn = conn
            self.queue = queue
        }

        private func finishLocked(_ result: Result<(statusCode: Int, body: Data), Error>) {
            guard !resumed else { return }
            resumed = true
            timeoutWork?.cancel()
            timeoutWork = nil
            conn.stateUpdateHandler = nil
            conn.cancel()
            let cont = continuation
            continuation = nil
            cont?.resume(with: result)
        }

        func cancel() {
            queue.async { [self] in self.finishLocked(.failure(SandruneMeshError.peerUnavailable("pinned HTTPS request cancelled"))) }
        }

        func start(continuation: CheckedContinuation<(statusCode: Int, body: Data), Error>, request: Data, timeoutSeconds: TimeInterval) {
            queue.async { [self] in
                if self.resumed {
                    continuation.resume(throwing: SandruneMeshError.peerUnavailable("pinned HTTPS request cancelled"))
                    return
                }
                self.continuation = continuation
                let work = DispatchWorkItem { [self] in self.finishLocked(.failure(SandruneMeshError.peerUnavailable("pinned HTTPS request timed out"))) }
                self.timeoutWork = work
                self.queue.asyncAfter(deadline: .now() + max(0.5, timeoutSeconds), execute: work)
                self.conn.stateUpdateHandler = { [self] state in
                    switch state {
                    case .ready:
                        self.conn.send(content: request, completion: .contentProcessed { err in
                            if let err = err { self.finishLocked(.failure(err)) } else { self.receiveMoreLocked() }
                        })
                    case .waiting(let err): self.finishLocked(.failure(err))
                    case .failed(let err): self.finishLocked(.failure(err))
                    case .cancelled: self.finishLocked(.failure(SandruneMeshError.peerUnavailable("pinned HTTPS connection cancelled")))
                    default: break
                    }
                }
                self.conn.start(queue: self.queue)
            }
        }

        private func receiveMoreLocked() {
            conn.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [self] data, _, isComplete, err in
                if let data = data {
                    self.responseData.append(data)
                    if self.responseData.count > 4 * 1024 * 1024 {
                        self.finishLocked(.failure(SandruneMeshError.invalidResponse("response exceeded 4 MiB cap")))
                        return
                    }
                }
                if let err = err {
                    self.finishLocked(.failure(err))
                    return
                }
                guard isComplete else {
                    self.receiveMoreLocked()
                    return
                }
                let sep = Data("\r\n\r\n".utf8)
                guard let range = self.responseData.range(of: sep),
                      let hdrStr = String(data: self.responseData[..<range.lowerBound], encoding: .utf8),
                      let firstLine = hdrStr.split(separator: "\r\n").first,
                      let code = firstLine.split(separator: " ").dropFirst().first.flatMap({ Int($0) }) else {
                    self.finishLocked(.failure(SandruneMeshError.invalidResponse("malformed HTTP response")))
                    return
                }
                self.finishLocked(.success((statusCode: code, body: Data(self.responseData[range.upperBound...]))))
            }
        }
    }

    static func sendPinnedHTTPSRequest(pinnedIP: String, port: Int, sniHost: String, method: String, path: String, hostHeader: String, headers: [String: String], body: Data?, timeoutSeconds: TimeInterval = 30.0) async throws -> (statusCode: Int, body: Data) {
        guard let nwPort = NWEndpoint.Port(rawValue: UInt16(port)) else { throw SandruneMeshError.invalidAddress("invalid port \(port)") }
        let tlsOpts = NWProtocolTLS.Options()
        sniHost.withCString { sec_protocol_options_set_tls_server_name(tlsOpts.securityProtocolOptions, $0) }
        let params = NWParameters(tls: tlsOpts, tcp: NWProtocolTCP.Options())
        params.includePeerToPeer = false
        let conn = NWConnection(host: NWEndpoint.Host(pinnedIP), port: nwPort, using: params)
        let queue = DispatchQueue(label: "com.kyanitelabs.sandrune.pinned-tls")
        try SandruneMeshValidator.validateHTTPRequestFraming(method: method, path: path, hostHeader: hostHeader, headers: headers)
        var reqText = "\(method) \(path) HTTP/1.1\r\nHost: \(hostHeader)\r\nConnection: close\r\n"
        for (k, v) in headers { reqText += "\(k): \(v)\r\n" }
        if let body = body { reqText += "Content-Length: \(body.count)\r\n" }
        var reqBuf = Data((reqText + "\r\n").utf8)
        if let body = body { reqBuf.append(body) }
        let reqData = reqBuf
        let controller = PinnedHTTPSRequestController(conn: conn, queue: queue)
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { cont in
                controller.start(continuation: cont, request: reqData, timeoutSeconds: timeoutSeconds)
            }
        } onCancel: {
            controller.cancel()
        }
    }
    #endif

    public func generate(peer: SandruneMeshPeer, token: String? = nil, draft: String, history: [SandruneChatMessage], maxTokens: Int32, temperature: Float? = nil, topP: Float? = nil, onToken: (@MainActor @Sendable (String) -> Void)? = nil) async throws -> (output: String, timing: SandruneReplyTiming) {
        guard peer.role != .clientOnly else { throw SandruneMeshError.peerUnavailable("client-only node: \(peer.name)") }
        let resolved = try await SandruneMeshValidator.resolveAndPinEndpointAsync(scheme: peer.scheme, host: peer.host, port: peer.port, expectedPinnedIP: peer.pinnedIP)
        let bodyData = try JSONSerialization.data(withJSONObject: Self.buildChatPayload(model: peer.activeModel, draft: draft, history: history, maxTokens: maxTokens, temperature: temperature, topP: topP))
        let cleanToken = try Self.sanitizeBearerToken(token)

        if resolved.scheme == "https" && resolved.pinnedIP != resolved.canonicalHost {
            #if canImport(Network) && canImport(Security)
            let t0 = Date()
            var hdrs = ["Content-Type": "application/json", "Accept": "text/event-stream"]
            if let tok = cleanToken { hdrs["Authorization"] = "Bearer \(tok)" }
            let (code, respBody) = try await SandruneRemoteChatClient.sendPinnedHTTPSRequest(
                pinnedIP: resolved.pinnedIP, port: peer.port, sniHost: resolved.canonicalHost,
                method: "POST", path: "/v1/chat/completions", hostHeader: resolved.hostHeader ?? resolved.canonicalHost,
                headers: hdrs, body: bodyData, timeoutSeconds: 300.0
            )
            if code == 401 || code == 403 {
                let status = code
                NSLog("[SandRunes] pinned chat unauthorized (status=%d)", Int(status))
                throw SandruneMeshError.unauthorized
            }
            guard code == 200 else {
                let status = code
                NSLog("[SandRunes] pinned chat HTTP error (status=%d)", Int(status))
                throw SandruneMeshError.httpStatus(code, HTTPURLResponse.localizedString(forStatusCode: code))
            }
            var acc = SSEAccumulator()
            var sseLine = Data()
            var totalSSEBytes = 0
            var sawDone = false
            for byte in respBody {
                totalSSEBytes += 1
                if totalSSEBytes > Self.maxSSETotalBytes { throw SandruneMeshError.invalidResponse("SSE stream exceeded 4 MiB safety cap") }
                if byte == 0x0A {
                    let trimmed: Data = (sseLine.last == 0x0D) ? sseLine.dropLast() : sseLine
                    sseLine.removeAll(keepingCapacity: true)
                    if let line = String(data: trimmed, encoding: .utf8), let delta = SandruneSSEDelta.parse(line: line) {
                        if delta.isDone {
                            sawDone = true
                            break
                        }
                        await acc.apply(delta, t0: t0, onToken: onToken)
                    }
                } else {
                    sseLine.append(byte)
                    if ((sseLine.last == 0x0D) ? sseLine.count - 1 : sseLine.count) > Self.maxSSELineBytes {
                        throw SandruneMeshError.invalidResponse("SSE line exceeded 64 KiB safety cap")
                    }
                }
            }
            if !sawDone && !sseLine.isEmpty {
                let trimmed: Data = (sseLine.last == 0x0D) ? sseLine.dropLast() : sseLine
                if let line = String(data: trimmed, encoding: .utf8), let delta = SandruneSSEDelta.parse(line: line), !delta.isDone {
                    await acc.apply(delta, t0: t0, onToken: nil)
                }
            }
            return acc.finalize(t0: t0, useElapsedForFallbackDecode: true)
            #else
            throw SandruneMeshError.invalidAddress("pinned HTTPS requires Network framework")
            #endif
        }

        var req = URLRequest(url: resolved.url.appendingPathComponent("v1/chat/completions"), timeoutInterval: 300)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        if let hh = resolved.hostHeader { req.setValue(hh, forHTTPHeaderField: "Host") }
        if let tok = cleanToken { req.setValue("Bearer \(tok)", forHTTPHeaderField: "Authorization") }
        req.httpBody = bodyData

        let t0 = Date()
        let streamDelegate = SandruneChunkStreamDelegate()
        let (http, chunks, streamTask) = try await streamDelegate.start(session: session, request: req)
        defer { streamTask.cancel() }
        if http.statusCode == 401 || http.statusCode == 403 {
            let status = http.statusCode
            NSLog("[SandRunes] chat stream unauthorized (status=%d)", Int(status))
            throw SandruneMeshError.unauthorized
        }
        guard http.statusCode == 200 else {
            let status = http.statusCode
            NSLog("[SandRunes] chat stream HTTP error (status=%d)", Int(status))
            throw SandruneMeshError.httpStatus(http.statusCode, HTTPURLResponse.localizedString(forStatusCode: http.statusCode))
        }
        var acc = SSEAccumulator()
        var lineBuffer = Data()
        lineBuffer.reserveCapacity(4096)
        var totalBytes = 0
        var done = false
        for try await chunk in chunks {
            totalBytes += chunk.count
            if totalBytes > Self.maxSSETotalBytes {
                streamTask.cancel()
                throw SandruneMeshError.invalidResponse("SSE stream exceeded 4 MiB safety cap")
            }
            var cursor = chunk.startIndex
            while cursor < chunk.endIndex {
                if let nl = chunk[cursor...].firstIndex(of: 0x0A) {
                    let segment = chunk[cursor..<nl]
                    let pendingLen = lineBuffer.count + segment.count
                    if pendingLen > Self.maxSSELineBytes {
                        let hasTrailingCR = segment.isEmpty ? (lineBuffer.last == 0x0D) : (segment.last == 0x0D)
                        if (hasTrailingCR ? pendingLen - 1 : pendingLen) > Self.maxSSELineBytes {
                            streamTask.cancel()
                            throw SandruneMeshError.invalidResponse("SSE line exceeded 64 KiB safety cap")
                        }
                    }
                    let lineData: Data
                    if lineBuffer.isEmpty {
                        lineData = (segment.last == 0x0D) ? Data(segment.dropLast()) : Data(segment)
                    } else {
                        lineBuffer.append(segment)
                        lineData = (lineBuffer.last == 0x0D) ? lineBuffer.dropLast() : lineBuffer
                    }
                    lineBuffer.removeAll(keepingCapacity: true)
                    if let line = String(data: lineData, encoding: .utf8), let delta = SandruneSSEDelta.parse(line: line) {
                        if delta.isDone {
                            done = true
                            break
                        }
                        await acc.apply(delta, t0: t0, onToken: onToken)
                    }
                    cursor = chunk.index(after: nl)
                } else {
                    lineBuffer.append(chunk[cursor...])
                    if ((lineBuffer.last == 0x0D) ? lineBuffer.count - 1 : lineBuffer.count) > Self.maxSSELineBytes {
                        streamTask.cancel()
                        throw SandruneMeshError.invalidResponse("SSE line exceeded 64 KiB safety cap")
                    }
                    break
                }
            }
            if done {
                streamTask.cancel()
                break
            }
        }
        if !done && lineBuffer.count > Self.maxSSELineBytes {
            throw SandruneMeshError.invalidResponse("SSE line exceeded 64 KiB safety cap")
        }
        if !done && !lineBuffer.isEmpty {
            let trimmed: Data = (lineBuffer.last == 0x0D) ? lineBuffer.dropLast() : lineBuffer
            if let line = String(data: trimmed, encoding: .utf8), let delta = SandruneSSEDelta.parse(line: line), !delta.isDone {
                await acc.apply(delta, t0: t0, onToken: nil)
            }
        }
        return acc.finalize(t0: t0, useElapsedForFallbackDecode: false)
    }
}

#if canImport(Network)
@MainActor
public final class SandruneBonjourBrowser {
    private var browser: NWBrowser?
    private var nodeBrowser: NWBrowser?
    private var activeResolvers: [String: BonjourServiceResolver] = [:]
    private let onPeerDiscovered: @MainActor (SandruneMeshPeer) -> Void

    public init(onPeerDiscovered: @escaping @MainActor (SandruneMeshPeer) -> Void) {
        self.onPeerDiscovered = onPeerDiscovered
    }

    public func start() {
        stop()
        browser = makeBrowser(serviceType: SandruneMeshValidator.bonjourServiceType, isNodeService: false)
        nodeBrowser = makeBrowser(serviceType: SandruneMeshValidator.nodeServiceType, isNodeService: true)
    }

    private func makeBrowser(serviceType: String, isNodeService: Bool) -> NWBrowser {
        let params = NWParameters.tcp
        params.includePeerToPeer = false
        let b = NWBrowser(for: .bonjourWithTXTRecord(type: serviceType, domain: nil), using: params)
        b.browseResultsChangedHandler = { [weak self] results, _ in
            Task { @MainActor in self?.handleResults(results, isNodeService: isNodeService) }
        }
        b.start(queue: .global(qos: .utility))
        return b
    }

    public func stop() {
        browser?.cancel()
        browser = nil
        nodeBrowser?.cancel()
        nodeBrowser = nil
        activeResolvers.values.forEach { $0.stop() }
        activeResolvers.removeAll()
    }

    private func handleResults(_ results: Set<NWBrowser.Result>, isNodeService: Bool) {
        for result in results {
            var txtDict: [String: String] = [:]
            if case let .bonjour(record) = result.metadata { txtDict = record.dictionary }
            let parsed = SandruneMeshValidator.parseTXTDictionary(txtDict)
            guard case let .service(name, type, domain, _) = result.endpoint else { continue }
            let key = "\(name).\(type).\(domain)"
            if activeResolvers[key] != nil { continue }
            let resolver = BonjourServiceResolver(
                name: name, type: type, domain: domain,
                displayName: parsed.node.isEmpty ? name : parsed.node,
                isNodeService: isNodeService, parsedTXT: parsed
            ) { [weak self] peers in
                Task { @MainActor in
                    self?.activeResolvers.removeValue(forKey: key)
                    peers.forEach { self?.onPeerDiscovered($0) }
                }
            }
            activeResolvers[key] = resolver
            resolver.start()
        }
    }
}

private final class BonjourServiceResolver: NSObject, NetServiceDelegate, @unchecked Sendable {
    private let service: NetService
    private let displayName: String
    private let isNodeService: Bool
    private let parsedTXT: (node: String, gpu: String, model: String, authRequired: Bool, tailnetIP: String)
    private let onComplete: ([SandruneMeshPeer]) -> Void
    private var finished = false

    init(name: String, type: String, domain: String, displayName: String, isNodeService: Bool, parsedTXT: (node: String, gpu: String, model: String, authRequired: Bool, tailnetIP: String), onComplete: @escaping ([SandruneMeshPeer]) -> Void) {
        self.service = NetService(domain: domain, type: type, name: name)
        self.displayName = displayName
        self.isNodeService = isNodeService
        self.parsedTXT = parsedTXT
        self.onComplete = onComplete
        super.init()
        self.service.delegate = self
    }

    func start() { service.resolve(withTimeout: 3.0) }

    func stop() {
        finished = true
        service.stop()
        service.delegate = nil
    }

    private func emitWithOptionalTailnet(
        name: String, host: String, port: Int, transport: SandruneMeshTransport,
        gpu: String, models: [String], activeModel: String, isOnline: Bool, authRequired: Bool,
        role: SandruneNodeRole = .serving, thermalC: Double? = nil, beaconPort: Int? = nil,
        rpcActive: Bool = false, rdmaCapable: Bool = false
    ) -> [SandruneMeshPeer] {
        func make(_ peerName: String, _ peerHost: String, _ peerTransport: SandruneMeshTransport) -> SandruneMeshPeer {
            SandruneMeshPeer(name: peerName, host: peerHost, port: port, transport: peerTransport, gpu: gpu, models: models, activeModel: activeModel, isOnline: isOnline, authRequired: authRequired, isSaved: false, pinnedIP: peerHost, role: role, sandruneInstalled: true, thermalC: thermalC, beaconPort: beaconPort, rpcActive: rpcActive, rdmaCapable: rdmaCapable)
        }
        var out = [make(name, host, transport)]
        if !parsedTXT.tailnetIP.isEmpty, let tsClass = try? SandruneMeshValidator.classifyHost(parsedTXT.tailnetIP), tsClass.transport == .tailnet {
            out.append(make("\(name) (Tailnet)", tsClass.host, .tailnet))
        }
        return out
    }

    func netServiceDidResolveAddress(_ sender: NetService) {
        guard !finished else { return }
        finished = true
        let portNum = sender.port
        var validatedIPs: [(String, SandruneMeshTransport)] = []
        if (1...65535).contains(portNum), let addrs = sender.addresses {
            for addrData in addrs {
                if let rawIP = Self.extractIP(from: addrData), let classified = try? SandruneMeshValidator.classifyHost(rawIP), classified.transport == .lan, !validatedIPs.contains(where: { $0.0 == classified.host }) {
                    validatedIPs.append((classified.host, classified.transport))
                }
            }
        }
        sender.stop()
        guard let primary = validatedIPs.first(where: { !$0.0.contains(":") }) ?? validatedIPs.first else {
            onComplete([])
            return
        }
        if isNodeService {
            probeNodeBeacon(primary: primary, beaconPort: portNum)
            return
        }
        onComplete(emitWithOptionalTailnet(name: displayName, host: primary.0, port: portNum, transport: primary.1, gpu: parsedTXT.gpu, models: parsedTXT.model.isEmpty ? [] : [parsedTXT.model], activeModel: parsedTXT.model, isOnline: false, authRequired: parsedTXT.authRequired))
    }

    private func probeNodeBeacon(primary: (String, SandruneMeshTransport), beaconPort: Int) {
        Task {
            guard let manifest = await SandruneMeshValidator.probeNodeManifest(host: primary.0, port: beaconPort) else {
                self.onComplete([])
                return
            }
            let baseName = manifest.nodeName.isEmpty ? self.displayName : manifest.nodeName
            let fallbackModels = self.parsedTXT.model.isEmpty ? [] : [self.parsedTXT.model]
            let targetServers = manifest.servers.isEmpty
                ? [SandruneNodeServerInfo(port: SandruneMeshValidator.defaultPort, models: fallbackModels, activeModel: self.parsedTXT.model, authRequired: self.parsedTXT.authRequired)]
                : manifest.servers
            var emitted: [SandruneMeshPeer] = []
            for srv in targetServers {
                let models = srv.models.isEmpty ? fallbackModels : srv.models
                let activeM = srv.activeModel.isEmpty ? (models.first ?? self.parsedTXT.model) : srv.activeModel
                emitted.append(contentsOf: self.emitWithOptionalTailnet(
                    name: targetServers.count > 1 ? "\(baseName) (:\(srv.port))" : baseName,
                    host: primary.0, port: srv.port, transport: primary.1, gpu: manifest.gpu,
                    models: models, activeModel: activeM, isOnline: !manifest.servers.isEmpty,
                    authRequired: srv.authRequired, role: manifest.role, thermalC: manifest.thermalC,
                    beaconPort: beaconPort, rpcActive: manifest.rpcActive, rdmaCapable: manifest.rdmaCapable
                ))
            }
            self.onComplete(emitted)
        }
    }

    func netService(_ sender: NetService, didNotResolve errorDict: [String: NSNumber]) {
        guard !finished else { return }
        finished = true
        sender.stop()
        onComplete([])
    }

    private static func extractIP(from data: Data) -> String? {
        data.withUnsafeBytes { rawBuf -> String? in
            guard let base = rawBuf.baseAddress else { return nil }
            let sa = base.assumingMemoryBound(to: sockaddr.self)
            let family = Int32(sa.pointee.sa_family)
            let minSize = family == AF_INET ? MemoryLayout<sockaddr_in>.size : MemoryLayout<sockaddr_in6>.size
            guard (family == AF_INET || family == AF_INET6), data.count >= minSize else { return nil }
            return extractSockaddrIP(from: sa, family: family)
        }
    }
}
#endif
