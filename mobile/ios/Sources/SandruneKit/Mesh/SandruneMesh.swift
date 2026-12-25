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
    case lan
    case tailnet
    case loopback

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
    case serving
    case standby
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

    public var primaryServerPort: Int {
        servers.first?.port ?? SandruneMeshValidator.defaultPort
    }

    public init(
        nodeName: String,
        role: SandruneNodeRole,
        sandruneVersion: String,
        gpu: String,
        thermalC: Double?,
        rpcActive: Bool,
        rdmaCapable: Bool,
        servers: [SandruneNodeServerInfo] = []
    ) {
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

private final class SandruneNoRedirectDelegate: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void
    ) {
        completionHandler(nil)
    }
}

public extension SandruneMeshValidator {
    /// Probe /v1/node/manifest over a validated, IP-pinned LAN/Tailnet/loopback endpoint
    /// with redirects denied, response size capped at 256 KiB, and text fields sanitized.
    static func probeNodeManifest(
        host: String,
        port: Int = defaultBeaconPort,
        scheme: String = "http",
        timeoutSeconds: TimeInterval = 2.0
    ) async -> SandruneNodeManifest? {
        guard port >= 1 && port <= 65535 else { return nil }
        let cleanScheme = scheme.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard cleanScheme == "http" || cleanScheme == "https" else { return nil }
        let resolved: (url: URL, hostHeader: String?, pinnedIP: String, canonicalHost: String, scheme: String)
        do {
            resolved = try await resolveAndPinEndpointAsync(scheme: cleanScheme, host: host, port: port)
        } catch {
            NSLog("[SandRunes] probeNodeManifest resolve failed (code=%ld)", (error as NSError).code)
            return nil
        }
        let data: Data
        if cleanScheme == "https" && resolved.pinnedIP != resolved.canonicalHost {
            // Hostname HTTPS: URLSession cannot pair a pinned numeric IP with a distinct SNI, so connect
            // via NWConnection + TLS SNI pinned strictly to resolved.pinnedIP (zero DNS rebinding).
            #if canImport(Network) && canImport(Security)
            let code: Int
            let body: Data
            do {
                (code, body) = try await SandruneRemoteChatClient.sendPinnedHTTPSRequest(
                    pinnedIP: resolved.pinnedIP,
                    port: port,
                    sniHost: resolved.canonicalHost,
                    method: "GET",
                    path: "/v1/node/manifest",
                    hostHeader: resolved.hostHeader ?? resolved.canonicalHost,
                    headers: ["Accept": "application/json"],
                    body: nil,
                    timeoutSeconds: timeoutSeconds
                )
            } catch {
                NSLog("[SandRunes] probeNodeManifest HTTPS failed (code=%ld)", (error as NSError).code)
                return nil
            }
            guard code == 200, body.count <= 262_144 else {
                return nil
            }
            data = body
            #else
            return nil
            #endif
        } else {
            // Plain HTTP or literal-IP/loopback HTTPS: stream bytes incrementally and bail out the moment the
            // 256 KiB cap is exceeded (never buffer an unbounded body via session.data(for:)).
            let urlHost = resolved.pinnedIP.contains(":") ? "[\(resolved.pinnedIP)]" : resolved.pinnedIP
            guard let url = URL(string: "\(cleanScheme)://\(urlHost):\(port)/v1/node/manifest") else { return nil }
            var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: timeoutSeconds)
            req.httpMethod = "GET"
            req.setValue("application/json", forHTTPHeaderField: "Accept")
            if let hh = resolved.hostHeader {
                req.setValue(hh, forHTTPHeaderField: "Host")
            }
            let cfg = URLSessionConfiguration.ephemeral
            cfg.connectionProxyDictionary = [:]
            cfg.httpShouldSetCookies = false
            let delegate = SandruneNoRedirectDelegate()
            let session = URLSession(configuration: cfg, delegate: delegate, delegateQueue: nil)
            defer { session.invalidateAndCancel() }
            let streamPair: (URLSession.AsyncBytes, URLResponse)
            do {
                streamPair = try await session.bytes(for: req)
            } catch {
                NSLog("[SandRunes] node manifest stream failed (code=%ld)", (error as NSError).code)
                return nil
            }
            guard let httpResp = streamPair.1 as? HTTPURLResponse, httpResp.statusCode == 200 else {
                return nil
            }
            var buffered = Data()
            buffered.reserveCapacity(16384)
            do {
                for try await byte in streamPair.0 {
                    buffered.append(byte)
                    if buffered.count > 262_144 {
                        return nil
                    }
                }
            } catch {
                NSLog("[SandRunes] node manifest stream read failed (code=%ld)", (error as NSError).code)
                return nil
            }
            data = buffered
        }
        guard data.count <= 262_144 else {
            return nil
        }
        let obj: [String: Any]
        do {
            obj = (try JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:]
        } catch {
            NSLog("[SandRunes] node manifest JSON parse failed (code=%ld)", (error as NSError).code)
            return nil
        }
        guard (obj["service"] as? String) == "sandrune-node" else {
            return nil
        }
        func clean(_ raw: String?) -> String {
            let s = (raw ?? "").unicodeScalars.filter { $0.value >= 32 && $0.value != 127 }
            return String(String.UnicodeScalarView(s)).trimmingCharacters(in: .whitespacesAndNewlines).prefix(128).description
        }
        let rawRole = clean(obj["role"] as? String)
        let role = SandruneNodeRole(rawValue: rawRole.isEmpty ? "standby" : rawRole) ?? .standby
        let hw = obj["hardware"] as? [String: Any]
        let rpc = obj["rpc"] as? [String: Any]
        var parsedServers: [SandruneNodeServerInfo] = []
        if let rawServers = obj["servers"] as? [[String: Any]] {
            for srv in rawServers.prefix(8) {
                guard let sp = srv["port"] as? Int, (1...65535).contains(sp) else { continue }
                let srvModels = (srv["models"] as? [String])?.map { clean($0) }.filter { !$0.isEmpty } ?? []
                let activeM = clean((srv["active_model"] as? String) ?? (srv["model"] as? String) ?? srvModels.first)
                let authReq = (srv["auth_required"] as? Bool) ?? false
                parsedServers.append(SandruneNodeServerInfo(
                    port: sp,
                    models: srvModels,
                    activeModel: activeM,
                    authRequired: authReq
                ))
            }
        }
        return SandruneNodeManifest(
            nodeName: clean((obj["node_name"] as? String) ?? resolved.canonicalHost),
            role: role,
            sandruneVersion: clean(obj["sandrune_version"] as? String),
            gpu: clean(hw?["gpu"] as? String),
            thermalC: hw?["thermal_c"] as? Double,
            rpcActive: (rpc?["active"] as? Bool) ?? false,
            rdmaCapable: (rpc?["rdma"] as? Bool) ?? false,
            servers: parsedServers
        )
    }

    /// Parse a validated `/v1/sandrune/topology` or `/v1/mesh/topology` JSON payload into mesh peers.
    /// Throws `SandruneMeshError.invalidResponse` on malformed JSON or missing `nodes` array.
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
        func clean(_ raw: String?) -> String {
            let s = (raw ?? "").unicodeScalars.filter { $0.value >= 32 && $0.value != 127 }
            return String(String.UnicodeScalarView(s)).trimmingCharacters(in: .whitespacesAndNewlines).prefix(128).description
        }
        var peers: [SandruneMeshPeer] = []
        for n in rawNodes.prefix(64) {
            let rawHost = clean((n["ip"] as? String) ?? (n["host"] as? String))
            guard !rawHost.isEmpty,
                  let classified = try? classifyHost(rawHost),
                  classified.transport != .loopback else {
                continue
            }
            let nodePort = (n["port"] as? Int) ?? (n["serve_port"] as? Int) ?? defaultPort
            guard (1...65535).contains(nodePort) else { continue }
            let rawRole = clean(n["role"] as? String)
            let role = SandruneNodeRole(rawValue: rawRole.isEmpty ? "serving" : rawRole) ?? .serving
            let models = (n["models"] as? [String])?.map { clean($0) }.filter { !$0.isEmpty } ?? []
            let activeModel = clean((n["active_model"] as? String) ?? models.first)
            let name = clean(n["name"] as? String)
            peers.append(SandruneMeshPeer(
                name: name.isEmpty ? classified.host : name,
                host: classified.host,
                port: nodePort,
                transport: classified.transport,
                gpu: clean(n["gpu"] as? String),
                models: models,
                activeModel: activeModel,
                isOnline: (n["online"] as? Bool) ?? false,
                authRequired: (n["auth_required"] as? Bool) ?? false,
                isSaved: false,
                pinnedIP: classified.host,
                role: role,
                linkMode: clean(n["link_mode"] as? String).isEmpty ? "hub-hydrated" : clean(n["link_mode"] as? String),
                sandruneInstalled: (n["sandrune_installed"] as? Bool) ?? true,
                thermalC: n["thermal_c"] as? Double,
                slotsBusy: (n["slots_busy"] as? Int) ?? 0,
                slotsTotal: (n["slots_total"] as? Int) ?? 0,
                beaconPort: n["beacon_port"] as? Int,
                rpcActive: (n["rpc_active"] as? Bool) ?? false,
                rdmaCapable: (n["rdma_capable"] as? Bool) ?? false
            ))
        }
        return peers
    }

    /// Hydrate all reachable Tailnet/LAN fleet peers from a SandRunes Smart Fleet Router hub
    /// (`/v1/sandrune/topology` or `/v1/mesh/topology`) over a validated, IP-pinned, redirect-free,
    /// 256 KiB-capped connection, throwing a typed `SandruneMeshError` instead of hiding failures
    /// behind an empty array. Every peer host is re-validated via classifyHost() (fail closed).
    static func fetchTopologyPeersOrThrow(
        host: String,
        port: Int,
        scheme: String = "http",
        token: String? = nil,
        timeoutSeconds: TimeInterval = 3.0
    ) async throws -> [SandruneMeshPeer] {
        guard (1...65535).contains(port) else {
            throw SandruneMeshError.invalidAddress("port out of range")
        }
        let cleanScheme = scheme.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard cleanScheme == "http" || cleanScheme == "https" else {
            throw SandruneMeshError.invalidAddress("unsupported scheme")
        }
        let resolved: (url: URL, hostHeader: String?, pinnedIP: String, canonicalHost: String, scheme: String)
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
        if let tok = cleanToken {
            reqHeaders["Authorization"] = "Bearer \(tok)"
        }
        var data: Data?
        var lastHTTPStatus: Int?
        for topoPath in ["/v1/sandrune/topology", "/v1/mesh/topology"] {
            if cleanScheme == "https" && resolved.pinnedIP != resolved.canonicalHost {
                #if canImport(Network) && canImport(Security)
                let pinnedPair: (statusCode: Int, body: Data)?
                do {
                    pinnedPair = try await SandruneRemoteChatClient.sendPinnedHTTPSRequest(
                        pinnedIP: resolved.pinnedIP,
                        port: port,
                        sniHost: resolved.canonicalHost,
                        method: "GET",
                        path: topoPath,
                        hostHeader: resolved.hostHeader ?? resolved.canonicalHost,
                        headers: reqHeaders,
                        body: nil,
                        timeoutSeconds: timeoutSeconds
                    )
                } catch {
                    NSLog("[SandRunes] topology HTTPS fetch failed (code=%ld)", (error as NSError).code)
                    pinnedPair = nil
                }
                if let (code, body) = pinnedPair {
                    lastHTTPStatus = code
                    if code == 200, body.count <= 262_144 {
                        data = body
                        break
                    }
                }
                #endif
            } else {
                let urlHost = resolved.pinnedIP.contains(":") ? "[\(resolved.pinnedIP)]" : resolved.pinnedIP
                guard let url = URL(string: "\(cleanScheme)://\(urlHost):\(port)\(topoPath)") else { continue }
                var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: timeoutSeconds)
                req.httpMethod = "GET"
                for (k, v) in reqHeaders { req.setValue(v, forHTTPHeaderField: k) }
                if let hh = resolved.hostHeader { req.setValue(hh, forHTTPHeaderField: "Host") }
                let cfg = URLSessionConfiguration.ephemeral
                cfg.connectionProxyDictionary = [:]
                cfg.httpShouldSetCookies = false
                let delegate = SandruneNoRedirectDelegate()
                let session = URLSession(configuration: cfg, delegate: delegate, delegateQueue: nil)
                defer { session.invalidateAndCancel() }
                let streamPair: (URLSession.AsyncBytes, URLResponse)?
                do {
                    streamPair = try await session.bytes(for: req)
                } catch {
                    NSLog("[SandRunes] topology stream failed (code=%ld)", (error as NSError).code)
                    streamPair = nil
                }
                if let (bytes, resp) = streamPair,
                   let httpResp = resp as? HTTPURLResponse {
                    lastHTTPStatus = httpResp.statusCode
                    if httpResp.statusCode == 200 {
                        var buffered = Data()
                        buffered.reserveCapacity(16384)
                        var exceeded = false
                        do {
                            for try await byte in bytes {
                                buffered.append(byte)
                                if buffered.count > 262_144 {
                                    exceeded = true
                                    break
                                }
                            }
                        } catch {
                            NSLog("[SandRunes] topology stream read failed (code=%ld)", (error as NSError).code)
                            exceeded = true
                        }
                        if !exceeded {
                            data = buffered
                            break
                        }
                    }
                }
            }
        }
        guard let body = data else {
            if let status = lastHTTPStatus {
                if status == 401 || status == 403 {
                    throw SandruneMeshError.unauthorized
                }
                throw SandruneMeshError.httpStatus(status, "topology request failed")
            }
            throw SandruneMeshError.peerUnavailable("topology endpoint unreachable")
        }
        return try parseTopologyPeersJSON(body)
    }

    /// Result-returning wrapper around `fetchTopologyPeersOrThrow` so callers can surface
    /// topology resolution, transport, or JSON errors directly to users.
    static func fetchTopologyResult(
        host: String,
        port: Int,
        scheme: String = "http",
        token: String? = nil,
        timeoutSeconds: TimeInterval = 3.0
    ) async -> Result<[SandruneMeshPeer], SandruneMeshError> {
        do {
            let peers = try await fetchTopologyPeersOrThrow(
                host: host,
                port: port,
                scheme: scheme,
                token: token,
                timeoutSeconds: timeoutSeconds
            )
            return .success(peers)
        } catch let err as SandruneMeshError {
            return .failure(err)
        } catch {
            return .failure(.peerUnavailable("topology fetch failed"))
        }
    }

    /// Backward-compatible convenience wrapper that returns `[]` on error; prefer
    /// `fetchTopologyPeersOrThrow` or `fetchTopologyResult` to surface failures.
    static func fetchTopologyPeers(
        host: String,
        port: Int,
        scheme: String = "http",
        token: String? = nil,
        timeoutSeconds: TimeInterval = 3.0
    ) async -> [SandruneMeshPeer] {
        switch await fetchTopologyResult(
            host: host,
            port: port,
            scheme: scheme,
            token: token,
            timeoutSeconds: timeoutSeconds
        ) {
        case .success(let peers):
            return peers
        case .failure:
            return []
        }
    }

    /// Deduplicate LAN vs (Tailnet) entries for the same logical node and port (Closes #285).
    /// Prefers live online transport, suppresses offline LAN ghosts when Tailnet is online,
    /// and preserves saved flags across merged records.
    static func deduplicatePeers(_ peers: [SandruneMeshPeer]) -> [SandruneMeshPeer] {
        func baseNodeKey(_ p: SandruneMeshPeer) -> String {
            var n = p.name.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if n.hasSuffix(" (tailnet)") {
                n = String(n.dropLast(" (tailnet)".count)).trimmingCharacters(in: .whitespacesAndNewlines)
            }
            return "\(n)|\(p.port)"
        }
        func rank(_ p: SandruneMeshPeer) -> Int {
            var score = 0
            if p.isOnline { score += 100 }
            if p.isSaved { score += 20 }
            if p.transport == .lan && p.isOnline { score += 10 }
            if p.transport == .tailnet && p.isOnline { score += 8 }
            if !p.models.isEmpty { score += 4 }
            return score
        }
        var bestByKey: [String: SandruneMeshPeer] = [:]
        var keyOrder: [String] = []
        for peer in peers {
            let key = baseNodeKey(peer)
            if let existing = bestByKey[key] {
                var winner = rank(peer) > rank(existing) ? peer : existing
                let loser = rank(peer) > rank(existing) ? existing : peer
                if loser.isSaved && !winner.isSaved {
                    winner.isSaved = true
                }
                if winner.models.isEmpty && !loser.models.isEmpty {
                    winner.models = loser.models
                    if winner.activeModel.isEmpty {
                        winner.activeModel = loser.activeModel
                    }
                    winner.modelProbeError = nil
                } else if winner.models.isEmpty && winner.modelProbeError == nil && loser.modelProbeError != nil {
                    winner.modelProbeError = loser.modelProbeError
                }
                bestByKey[key] = winner
            } else {
                bestByKey[key] = peer
                keyOrder.append(key)
            }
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
        id: String? = nil,
        name: String,
        host: String,
        port: Int = 8080,
        scheme: String = "http",
        transport: SandruneMeshTransport,
        gpu: String = "",
        models: [String] = [],
        activeModel: String = "",
        latencyMs: Double? = nil,
        isOnline: Bool = false,
        authRequired: Bool = false,
        isSaved: Bool = false,
        pinnedIP: String? = nil,
        role: SandruneNodeRole = .serving,
        linkMode: String = "unknown",
        sandruneInstalled: Bool = true,
        thermalC: Double? = nil,
        slotsBusy: Int = 0,
        slotsTotal: Int = 0,
        beaconPort: Int? = nil,
        rpcActive: Bool = false,
        rdmaCapable: Bool = false,
        modelProbeError: String? = nil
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
        case isOnline, authRequired, isSaved, pinnedIP
        case role, linkMode, sandruneInstalled, thermalC, slotsBusy, slotsTotal, beaconPort, rpcActive, rdmaCapable
        case modelProbeError
    }

    /// Tolerant decode: pre-upgrade saved peer arrays lack the 9 mesh-deck fields, so every one of them
    /// falls back to its init default instead of throwing (which would wipe the user's saved peers).
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let host = try c.decode(String.self, forKey: .host).trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let port = try c.decode(Int.self, forKey: .port)
        let role: SandruneNodeRole
        if let roleWire = try c.decodeIfPresent(String.self, forKey: .role) {
            guard let parsedRole = SandruneNodeRole(rawValue: roleWire) else {
                throw DecodingError.dataCorruptedError(
                    forKey: .role,
                    in: c,
                    debugDescription: "Unrecognized SandruneNodeRole: \(roleWire)"
                )
            }
            role = parsedRole
        } else {
            role = .serving
        }
        self.init(
            id: try c.decodeIfPresent(String.self, forKey: .id) ?? SandruneMeshValidator.peerID(host: host, port: port),
            name: try c.decode(String.self, forKey: .name),
            host: host,
            port: port,
            scheme: try c.decode(String.self, forKey: .scheme),
            transport: try c.decode(SandruneMeshTransport.self, forKey: .transport),
            gpu: try c.decodeIfPresent(String.self, forKey: .gpu) ?? "",
            models: try c.decodeIfPresent([String].self, forKey: .models) ?? [],
            activeModel: try c.decodeIfPresent(String.self, forKey: .activeModel) ?? "",
            latencyMs: try c.decodeIfPresent(Double.self, forKey: .latencyMs),
            isOnline: try c.decodeIfPresent(Bool.self, forKey: .isOnline) ?? false,
            authRequired: try c.decodeIfPresent(Bool.self, forKey: .authRequired) ?? false,
            isSaved: try c.decodeIfPresent(Bool.self, forKey: .isSaved) ?? false,
            pinnedIP: try c.decodeIfPresent(String.self, forKey: .pinnedIP),
            role: role,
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

    public var baseURL: URL? {
        let formattedHost = host.contains(":") ? "[\(host)]" : host
        return URL(string: "\(scheme)://\(formattedHost):\(port)")
    }

    public var displaySubtitle: String {
        var parts: [String] = [transport.badgeText]
        if !activeModel.isEmpty {
            parts.append(activeModel)
        } else if isOnline, let probeErr = modelProbeError, !probeErr.isEmpty {
            parts.append(probeErr)
        } else if !gpu.isEmpty {
            parts.append(gpu)
        }
        if let ms = latencyMs {
            parts.append(String(format: "%.0f ms", ms))
        }
        return parts.joined(separator: " \u{00B7} ")
    }
}

/// Fail-closed validation errors for SandRunes Mesh endpoints and remote chat.
public enum SandruneMeshError: LocalizedError, Equatable, Sendable {
    case invalidAddress(String)
    case forbiddenHost(String)
    case unauthorized
    case httpStatus(Int, String)
    case invalidResponse(String)
    case peerUnavailable(String)

    public var errorDescription: String? {
        switch self {
        case .invalidAddress(let detail):
            return "Invalid mesh peer address: \(detail)"
        case .forbiddenHost(let host):
            return "Rejected host '\(host)'. Only LAN (RFC1918 / .local), Tailnet (100.64.0.0/10 / .ts.net), or loopback peers are allowed."
        case .unauthorized:
            return "Mesh peer requires a bearer token. Add the shared token for this peer and retry."
        case .httpStatus(let code, let detail):
            return "Mesh peer returned HTTP \(code): \(detail)"
        case .invalidResponse(let detail):
            return "Invalid response from mesh peer: \(detail)"
        case .peerUnavailable(let name):
            return "Mesh peer '\(name)' is unreachable."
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
        // Pure-Swift FIPS 180-4 SHA-256 fallback so peerID matches Python/Kotlin
        // on platforms without CryptoKit (e.g. non-Apple Swift toolchains).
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
        var h0: UInt32 = 0x6a09e667
        var h1: UInt32 = 0xbb67ae85
        var h2: UInt32 = 0x3c6ef372
        var h3: UInt32 = 0xa54ff53a
        var h4: UInt32 = 0x510e527f
        var h5: UInt32 = 0x9b05688c
        var h6: UInt32 = 0x1f83d9ab
        var h7: UInt32 = 0x5be0cd19

        let bitLen = UInt64(input.count) &* 8
        var msg = input
        msg.append(0x80)
        while (msg.count % 64) != 56 {
            msg.append(0x00)
        }
        for shift in stride(from: 56, through: 0, by: -8) {
            msg.append(UInt8((bitLen >> UInt64(shift)) & 0xff))
        }

        func rotr(_ x: UInt32, _ n: UInt32) -> UInt32 {
            (x >> n) | (x << (32 - n))
        }

        var w = [UInt32](repeating: 0, count: 64)
        var offset = 0
        while offset < msg.count {
            for i in 0..<16 {
                let base = offset + i * 4
                w[i] = (UInt32(msg[base]) << 24)
                    | (UInt32(msg[base + 1]) << 16)
                    | (UInt32(msg[base + 2]) << 8)
                    | UInt32(msg[base + 3])
            }
            for i in 16..<64 {
                let s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)
                let s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10)
                w[i] = w[i - 16] &+ s0 &+ w[i - 7] &+ s1
            }
            var a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g = h6, h = h7
            for i in 0..<64 {
                let s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
                let ch = (e & f) ^ (~e & g)
                let temp1 = h &+ s1 &+ ch &+ k[i] &+ w[i]
                let s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)
                let maj = (a & b) ^ (a & c) ^ (b & c)
                let temp2 = s0 &+ maj
                h = g; g = f; f = e; e = d &+ temp1
                d = c; c = b; b = a; a = temp1 &+ temp2
            }
            h0 = h0 &+ a; h1 = h1 &+ b; h2 = h2 &+ c; h3 = h3 &+ d
            h4 = h4 &+ e; h5 = h5 &+ f; h6 = h6 &+ g; h7 = h7 &+ h
            offset += 64
        }

        var digest: [UInt8] = []
        digest.reserveCapacity(32)
        for word in [h0, h1, h2, h3, h4, h5, h6, h7] {
            digest.append(UInt8((word >> 24) & 0xff))
            digest.append(UInt8((word >> 16) & 0xff))
            digest.append(UInt8((word >> 8) & 0xff))
            digest.append(UInt8(word & 0xff))
        }
        return digest
    }

    public static func validateHTTPRequestFraming(
        method: String,
        path: String,
        hostHeader: String,
        headers: [String: String]
    ) throws {
        func hasCtrl(_ s: String) -> Bool {
            s.unicodeScalars.contains { $0.value < 0x20 || $0.value == 0x7F }
        }
        if method.isEmpty || hasCtrl(method) || method.contains(" ") {
            throw SandruneMeshError.invalidAddress("invalid HTTP method")
        }
        if path.isEmpty || !path.hasPrefix("/") || hasCtrl(path) || path.contains(" ") {
            throw SandruneMeshError.invalidAddress("invalid HTTP path")
        }
        if hostHeader.isEmpty || hasCtrl(hostHeader) || hostHeader.contains(" ") {
            throw SandruneMeshError.invalidAddress("invalid HTTP Host header")
        }
        for (k, v) in headers {
            if k.isEmpty || hasCtrl(k) || k.contains(":") || k.contains(" ") {
                throw SandruneMeshError.invalidAddress("invalid HTTP header name")
            }
            if hasCtrl(v) {
                throw SandruneMeshError.invalidAddress("control characters in HTTP header value")
            }
        }
    }

    public static func peerID(host: String, port: Int) -> String {
        let normalized = "\(host.lowercased()):\(port)"
        #if canImport(CryptoKit)
        let digest = SHA256.hash(data: Data(normalized.utf8))
        let prefix = digest.prefix(6).map { String(format: "%02x", $0) }.joined()
        return "peer-\(prefix)"
        #else
        let digest = sha256Bytes(Array(normalized.utf8))
        let prefix = digest.prefix(6).map { String(format: "%02x", $0) }.joined()
        return "peer-\(prefix)"
        #endif
    }

    public static func classifyHost(_ rawHost: String) throws -> (host: String, transport: SandruneMeshTransport) {
        let trimmed = rawHost.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            throw SandruneMeshError.invalidAddress("host must not be empty")
        }
        if trimmed.unicodeScalars.contains(where: { $0.value < 0x20 || $0.value == 0x7F }) {
            throw SandruneMeshError.invalidAddress("control characters are not allowed")
        }
        var host = trimmed
        if host.hasPrefix("[") && host.hasSuffix("]") {
            host = String(host.dropFirst().dropLast())
        }
        if host.hasSuffix(".") {
            host = String(host.dropLast())
        }
        host = host.lowercased()
        let forbiddenChars: [Character] = ["/", "\\", "@", "?", "#", " ", "\t", "%"]
        if host.isEmpty || host.count > 253 || host.contains(where: { forbiddenChars.contains($0) }) {
            throw SandruneMeshError.invalidAddress("malformed host '\(rawHost)'")
        }
        if host == "localhost" || host == "::1" {
            return (host, .loopback)
        }
        if let octets = parseIPv4(host) {
            let canon = "\(octets[0]).\(octets[1]).\(octets[2]).\(octets[3])"
            let a = octets[0], b = octets[1]
            if a == 0 || a >= 224 {
                throw SandruneMeshError.forbiddenHost(canon)
            }
            if a == 127 {
                return (canon, .loopback)
            }
            if a == 169 && b == 254 {
                // Cloud metadata & IPv4 link-local unconditionally blocked
                throw SandruneMeshError.forbiddenHost(canon)
            }
            if a == 100 && (b >= 64 && b <= 127) {
                return (canon, .tailnet)
            }
            if a == 10 || (a == 172 && (b >= 16 && b <= 31)) || (a == 192 && b == 168) {
                return (canon, .lan)
            }
            throw SandruneMeshError.forbiddenHost(canon)
        }
        if host.contains(":") {
            // Exact 16-byte IPv6 validation via inet_pton (rejects malformed prefixes like "fd:1::1" or zone IDs).
            var addr6 = in6_addr()
            guard host.withCString({ inet_pton(AF_INET6, $0, &addr6) }) == 1 else {
                throw SandruneMeshError.forbiddenHost(host)
            }
            let bytes = withUnsafeBytes(of: &addr6) { Array($0) }
            guard bytes.count == 16 else {
                throw SandruneMeshError.forbiddenHost(host)
            }
            // Loopback ::1
            if bytes[0..<15].allSatisfy({ $0 == 0 }) && bytes[15] == 1 {
                return ("::1", .loopback)
            }
            // Unspecified :: or multicast ff00::/8 or link-local fe80::/10
            if bytes.allSatisfy({ $0 == 0 }) || bytes[0] == 0xff || (bytes[0] == 0xfe && (bytes[1] & 0xc0) == 0x80) {
                throw SandruneMeshError.forbiddenHost(host)
            }
            // IPv4-mapped IPv6 ::ffff:a.b.c.d -> unwrap and apply IPv4 SSRF guard
            if bytes[0..<10].allSatisfy({ $0 == 0 }) && bytes[10] == 0xff && bytes[11] == 0xff {
                let mappedV4 = "\(bytes[12]).\(bytes[13]).\(bytes[14]).\(bytes[15])"
                return try classifyHost(mappedV4)
            }
            // Tailscale ULA fd7a:115c:a1e0::/48
            if bytes[0] == 0xfd && bytes[1] == 0x7a && bytes[2] == 0x11 && bytes[3] == 0x5c && bytes[4] == 0xa1 && bytes[5] == 0xe0 {
                return (host, .tailnet)
            }
            // RFC4193 ULA fc00::/7
            if (bytes[0] & 0xfe) == 0xfc {
                return (host, .lan)
            }
            throw SandruneMeshError.forbiddenHost(host)
        }
        if host.hasSuffix(".ts.net") && isValidHostname(host) {
            return (host, .tailnet)
        }
        if host.hasSuffix(".local") && isValidHostname(host) {
            return (host, .lan)
        }
        throw SandruneMeshError.forbiddenHost(host)
    }

    public static func parseEndpoint(
        _ raw: String,
        defaultPort: Int = defaultPort
    ) throws -> (scheme: String, host: String, port: Int, transport: SandruneMeshTransport) {
        let text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.isEmpty {
            throw SandruneMeshError.invalidAddress("peer address is empty")
        }
        if text.unicodeScalars.contains(where: { $0.value < 0x20 || $0.value == 0x7F }) {
            throw SandruneMeshError.invalidAddress("control characters are not allowed")
        }

        if text.contains("://") {
            guard let comps = URLComponents(string: text),
                  let rawScheme = comps.scheme?.lowercased(),
                  (rawScheme == "http" || rawScheme == "https"),
                  comps.user == nil, comps.password == nil,
                  comps.query == nil, comps.fragment == nil,
                  (comps.path.isEmpty || comps.path == "/"),
                  let rawHost = comps.host, !rawHost.isEmpty
            else {
                throw SandruneMeshError.invalidAddress("invalid URL '\(raw)'")
            }
            let port = comps.port ?? (rawScheme == "https" ? 443 : defaultPort)
            guard (1...65535).contains(port) else {
                throw SandruneMeshError.invalidAddress("port out of range: \(port)")
            }
            let classified = try classifyHost(rawHost)
            return (rawScheme, classified.host, port, classified.transport)
        }

        var hostPart = text
        var port = defaultPort
        if text.hasPrefix("["), let closeIdx = text.firstIndex(of: "]") {
            hostPart = String(text[text.index(after: text.startIndex)..<closeIdx])
            let rest = text[text.index(after: closeIdx)...]
            if rest.hasPrefix(":") {
                guard let parsedPort = Int(rest.dropFirst()), (1...65535).contains(parsedPort) else {
                    throw SandruneMeshError.invalidAddress("invalid port in '\(raw)'")
                }
                port = parsedPort
            } else if !rest.isEmpty {
                throw SandruneMeshError.invalidAddress("malformed IPv6 endpoint '\(raw)'")
            }
        } else if let colonIdx = text.lastIndex(of: ":"), text.firstIndex(of: ":") == colonIdx {
            hostPart = String(text[..<colonIdx])
            let portStr = String(text[text.index(after: colonIdx)...])
            guard let parsedPort = Int(portStr), (1...65535).contains(parsedPort) else {
                throw SandruneMeshError.invalidAddress("invalid port '\(portStr)'")
            }
            port = parsedPort
        }

        let classified = try classifyHost(hostPart)
        return ("http", classified.host, port, classified.transport)
    }

    public static func resolveAndPinEndpoint(
        scheme: String,
        host: String,
        port: Int,
        expectedPinnedIP: String? = nil
    ) throws -> (url: URL, hostHeader: String?, pinnedIP: String, canonicalHost: String, scheme: String) {
        let cleanScheme = scheme.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard cleanScheme == "http" || cleanScheme == "https" else {
            throw SandruneMeshError.invalidAddress("unsupported scheme '\(scheme)'")
        }
        guard (1...65535).contains(port) else {
            throw SandruneMeshError.invalidAddress("port out of range: \(port)")
        }
        let classified = try classifyHost(host)
        let canon = classified.host
        let pinnedIP: String
        if canon == "localhost" {
            pinnedIP = "127.0.0.1"
        } else if parseIPv4(canon) != nil || canon.contains(":") {
            pinnedIP = canon
        } else {
            // Resolve .local / .ts.net via getaddrinfo and validate EVERY returned IP (anti-SSRF / anti-rebinding).
            var hints = addrinfo()
            hints.ai_family = AF_UNSPEC
            hints.ai_socktype = SOCK_STREAM
            var resPtr: UnsafeMutablePointer<addrinfo>?
            let rc = getaddrinfo(canon, String(port), &hints, &resPtr)
            guard rc == 0, let first = resPtr else {
                throw SandruneMeshError.peerUnavailable(canon)
            }
            defer { freeaddrinfo(first) }
            var validatedIPs: [String] = []
            var cur: UnsafeMutablePointer<addrinfo>? = first
            while let ptr = cur {
                let info = ptr.pointee
                if let sa = info.ai_addr {
                    if info.ai_family == AF_INET {
                        var sin = sockaddr_in()
                        memcpy(&sin, sa, MemoryLayout<sockaddr_in>.size)
                        var buf = [CChar](repeating: 0, count: Int(INET_ADDRSTRLEN))
                        if inet_ntop(AF_INET, &sin.sin_addr, &buf, socklen_t(INET_ADDRSTRLEN)) != nil {
                            let ipStr = String(cString: buf)
                            let checked = try classifyHost(ipStr)
                            if canon.hasSuffix(".ts.net") && checked.transport != .tailnet {
                                throw SandruneMeshError.forbiddenHost("\(canon) resolved to non-tailnet IP \(checked.host)")
                            }
                            if canon.hasSuffix(".local") && checked.transport != .lan {
                                throw SandruneMeshError.forbiddenHost("\(canon) resolved to non-lan IP \(checked.host)")
                            }
                            if !validatedIPs.contains(checked.host) {
                                validatedIPs.append(checked.host)
                            }
                        }
                    } else if info.ai_family == AF_INET6 {
                        var sin6 = sockaddr_in6()
                        memcpy(&sin6, sa, MemoryLayout<sockaddr_in6>.size)
                        var buf = [CChar](repeating: 0, count: Int(INET6_ADDRSTRLEN))
                        if inet_ntop(AF_INET6, &sin6.sin6_addr, &buf, socklen_t(INET6_ADDRSTRLEN)) != nil {
                            let ipStr = String(cString: buf)
                            let checked = try classifyHost(ipStr)
                            if canon.hasSuffix(".ts.net") && checked.transport != .tailnet {
                                throw SandruneMeshError.forbiddenHost("\(canon) resolved to non-tailnet IP \(checked.host)")
                            }
                            if canon.hasSuffix(".local") && checked.transport != .lan {
                                throw SandruneMeshError.forbiddenHost("\(canon) resolved to non-lan IP \(checked.host)")
                            }
                            if !validatedIPs.contains(checked.host) {
                                validatedIPs.append(checked.host)
                            }
                        }
                    }
                }
                cur = info.ai_next
            }
            guard !validatedIPs.isEmpty else {
                throw SandruneMeshError.peerUnavailable(canon)
            }
            if let expected = expectedPinnedIP, !expected.isEmpty {
                guard validatedIPs.contains(expected) else {
                    throw SandruneMeshError.forbiddenHost("\(canon) pinned IP mismatch (expected \(expected))")
                }
                pinnedIP = expected
            } else {
                pinnedIP = validatedIPs.first(where: { !$0.contains(":") }) ?? validatedIPs[0]
            }
        }
        if let expected = expectedPinnedIP, !expected.isEmpty, pinnedIP != expected {
            throw SandruneMeshError.forbiddenHost("\(canon) pinned IP mismatch (expected \(expected), got \(pinnedIP))")
        }

        let defaultPort = cleanScheme == "https" ? 443 : 80
        let canonURLHost = canon.contains(":") ? "[\(canon)]" : canon
        let pinnedURLHost = pinnedIP.contains(":") ? "[\(pinnedIP)]" : pinnedIP
        guard let url = URL(string: "\(cleanScheme)://\(pinnedURLHost):\(port)") else {
            throw SandruneMeshError.invalidAddress("cannot construct URL for '\(canon):\(port)'")
        }
        let hostHeader: String? = (pinnedIP != canon)
            ? (port == defaultPort ? canonURLHost : "\(canonURLHost):\(port)")
            : nil
        return (url, hostHeader, pinnedIP, canon, cleanScheme)
    }

    public static func resolveAndPinEndpointAsync(
        scheme: String,
        host: String,
        port: Int,
        expectedPinnedIP: String? = nil
    ) async throws -> (url: URL, hostHeader: String?, pinnedIP: String, canonicalHost: String, scheme: String) {
        try await withCheckedThrowingContinuation { cont in
            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    let res = try resolveAndPinEndpoint(
                        scheme: scheme,
                        host: host,
                        port: port,
                        expectedPinnedIP: expectedPinnedIP
                    )
                    cont.resume(returning: res)
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    public static func parseTXTDictionary(_ raw: [String: String]) -> (node: String, gpu: String, model: String, authRequired: Bool, tailnetIP: String) {
        let clean: (String?) -> String = { val in
            guard let s = val else { return "" }
            let filtered = s.unicodeScalars.filter { $0.value >= 32 && $0.value != 127 }
            return String(String.UnicodeScalarView(filtered))
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .prefix(128)
                .description
        }
        return (
            node: clean(raw["node"]),
            gpu: clean(raw["gpu"]),
            model: clean(raw["model"]),
            authRequired: clean(raw["auth"]).lowercased() == "bearer",
            tailnetIP: clean(raw["ts"])
        )
    }

    private static func parseIPv4(_ host: String) -> [Int]? {
        let parts = host.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 4 else { return nil }
        var octets: [Int] = []
        for p in parts {
            guard !p.isEmpty, p.count <= 3,
                  !(p.count > 1 && p.first == "0"),
                  p.allSatisfy({ $0.isASCII && $0.isNumber }),
                  let v = Int(p), (0...255).contains(v) else { return nil }
            octets.append(v)
        }
        return octets
    }

    private static func isValidHostname(_ host: String) -> Bool {
        let labels = host.split(separator: ".", omittingEmptySubsequences: false)
        guard labels.count >= 2 else { return false }
        for lbl in labels {
            guard !lbl.isEmpty, lbl.count <= 63 else { return false }
            guard let first = lbl.first, let last = lbl.last,
                  first.isASCII && (first.isLetter || first.isNumber),
                  last.isASCII && (last.isLetter || last.isNumber) else { return false }
            if !lbl.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-") }) {
                return false
            }
        }
        return true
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

    public init(
        content: String,
        reasoningContent: String,
        completionTokens: Int?,
        isDone: Bool,
        predictedTokens: Int? = nil,
        predictedMs: Double? = nil,
        cacheTokens: Int? = nil,
        finishReason: String? = nil
    ) {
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
        if payload.isEmpty { return nil }
        if payload == "[DONE]" {
            return SandruneSSEDelta(content: "", reasoningContent: "", completionTokens: nil, isDone: true)
        }
        guard let data = payload.data(using: .utf8) else { return nil }
        let parsed: Any
        do {
            parsed = try JSONSerialization.jsonObject(with: data)
        } catch {
            NSLog("[SandRunes] SSE delta JSON parse failed (code=%ld)", (error as NSError).code)
            return nil
        }
        guard let obj = parsed as? [String: Any] else { return nil }
        let choices = obj["choices"] as? [[String: Any]]
        let firstChoice = choices?.first
        let delta = firstChoice?["delta"] as? [String: Any]
        let content = delta?["content"] as? String ?? ""
        let reasoning = delta?["reasoning_content"] as? String ?? ""
        let finishReason = firstChoice?["finish_reason"] as? String
        let usage = obj["usage"] as? [String: Any]
        let tokens = usage?["completion_tokens"] as? Int
        let timings = obj["timings"] as? [String: Any]
        let predictedN = (timings?["predicted_n"] as? NSNumber)?.intValue
        let predictedMs = (timings?["predicted_ms"] as? NSNumber)?.doubleValue
        let cacheN = (timings?["cache_n"] as? NSNumber)?.intValue
        return SandruneSSEDelta(
            content: content,
            reasoningContent: reasoning,
            completionTokens: tokens,
            isDone: false,
            predictedTokens: predictedN,
            predictedMs: predictedMs,
            cacheTokens: cacheN,
            finishReason: finishReason
        )
    }
}

/// Ephemeral no-redirect URLSession client for probing and streaming chat from LAN/Tailnet peers.
public final class SandruneRemoteChatClient: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    private static let maxProbeBytes = 262_144
    private static let maxSSELineBytes = 65_536
    private static let maxSSETotalBytes = 4 * 1024 * 1024

    private static let thinkingBlockRegex = try! NSRegularExpression(
        pattern: #"(?is)<(think|thinking)>.*?(?:</\1>|$)"#
    )

    private static let thinkingOpenRegex = try! NSRegularExpression(
        pattern: #"(?i)<(think|thinking)>"#
    )

    private static let thinkingCaptureRegex = try! NSRegularExpression(
        pattern: #"(?is)<(think|thinking)>(.*?)(?:</\1>|$)"#
    )

    public static let lengthLimitNotice = "[Reached max token limit while thinking - raise Max Tokens in Settings]"

    private static func stripLengthLimitNotice(_ text: String) -> String {
        let nlSuffix = "\n" + lengthLimitNotice
        if text.hasSuffix(nlSuffix) {
            return String(text.dropLast(nlSuffix.count))
        }
        if text == lengthLimitNotice {
            return ""
        }
        return text
    }

    private static func unwrapComposeNewlines(_ raw: String) -> String {
        var bytes = Array(raw.utf8)
        if bytes.first == 0x0A { bytes.removeFirst() }
        if bytes.last == 0x0A { bytes.removeLast() }
        return String(decoding: bytes, as: UTF8.self)
    }

    /// Strips `<think>...</think>` blocks and UI-only truncation notices from text for display or non-reasoning consumers.
    public static func stripThinkingBlocks(_ text: String) -> String {
        return splitThinkingContent(text).content
    }

    /// Splits a stored assistant message into `(reasoning, visibleContent)` so multi-turn
    /// requests replay `reasoning_content` without injecting UI truncation banners, breaking on
    /// literal `</think>` mentions inside single-block traces, or mutating CRLF / inner whitespace.
    public static func splitThinkingContent(_ text: String) -> (reasoning: String?, content: String) {
        let cleaned = stripLengthLimitNotice(text)
        let nsText = cleaned as NSString
        let fullRange = NSRange(location: 0, length: nsText.length)
        let openMatches = thinkingOpenRegex.matches(in: cleaned, range: fullRange)
        if openMatches.isEmpty {
            return (nil, cleaned.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        if openMatches.count == 1, let firstOpen = openMatches.first {
            let tag = nsText.substring(with: firstOpen.range(at: 1))
            let closeLiteral = "</\(tag)>"
            let prefixVisible = nsText.substring(to: firstOpen.range.location)
            let bodyStart = firstOpen.range.location + firstOpen.range.length
            let closeRange = nsText.range(
                of: closeLiteral,
                options: [.caseInsensitive, .backwards],
                range: NSRange(location: bodyStart, length: nsText.length - bodyStart)
            )
            if closeRange.location != NSNotFound {
                let rawInner = nsText.substring(with: NSRange(location: bodyStart, length: closeRange.location - bodyStart))
                let suffixVisible = nsText.substring(from: closeRange.location + closeRange.length)
                let unwrapped = unwrapComposeNewlines(rawInner)
                let visible = (prefixVisible + suffixVisible).trimmingCharacters(in: .whitespacesAndNewlines)
                return (unwrapped.isEmpty ? nil : unwrapped, visible)
            } else {
                let rawInner = nsText.substring(from: bodyStart)
                let unwrapped = unwrapComposeNewlines(rawInner)
                let visible = prefixVisible.trimmingCharacters(in: .whitespacesAndNewlines)
                return (unwrapped.isEmpty ? nil : unwrapped, visible)
            }
        }
        var reasoningParts: [String] = []
        for match in thinkingCaptureRegex.matches(in: cleaned, range: fullRange) {
            if match.numberOfRanges >= 3 {
                let r = match.range(at: 2)
                if r.location != NSNotFound {
                    let piece = unwrapComposeNewlines(nsText.substring(with: r))
                    if !piece.isEmpty {
                        reasoningParts.append(piece)
                    }
                }
            }
        }
        let visible = thinkingBlockRegex
            .stringByReplacingMatches(in: cleaned, range: fullRange, withTemplate: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let joined = reasoningParts.joined(separator: "\n")
        return (joined.isEmpty ? nil : joined, visible)
    }

    /// Builds the OpenAI-compatible `/v1/chat/completions` JSON dictionary.
    /// Sampling fields (`temperature`, `top_p`) are omitted when `nil` so the server's
    /// model-calibrated profile governs instead of being overridden by generic mobile defaults.
    public static func buildChatPayload(
        model: String,
        draft: String,
        history: [SandruneChatMessage],
        maxTokens: Int32,
        temperature: Float? = nil,
        topP: Float? = nil
    ) -> [String: Any] {
        var apiMessages: [[String: String]] = []
        for msg in history where msg.role == .user || msg.role == .assistant {
            if msg.role == .assistant {
                let split = splitThinkingContent(msg.content)
                var entry: [String: String] = ["role": msg.role.rawValue]
                if !split.content.isEmpty {
                    entry["content"] = split.content
                } else if split.reasoning != nil {
                    entry["content"] = ""
                }
                if let r = split.reasoning, !r.isEmpty {
                    entry["reasoning_content"] = r
                }
                if entry["content"] != nil {
                    apiMessages.append(entry)
                }
            } else {
                if !msg.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    apiMessages.append(["role": msg.role.rawValue, "content": msg.content])
                }
            }
        }
        apiMessages.append(["role": "user", "content": draft])

        var payloadObj: [String: Any] = [
            "model": model.isEmpty ? "local" : model,
            "messages": apiMessages,
            "max_tokens": Int(max(1, maxTokens)),
            "stream": true,
            "stream_options": ["include_usage": true],
        ]
        if let temp = temperature {
            payloadObj["temperature"] = Double(temp)
        }
        if let tp = topP {
            payloadObj["top_p"] = Double(tp)
        }
        return payloadObj
    }

    /// Combines streamed `reasoning_content` and visible `content` so the mobile UI can render
    /// an expandable `<THINKING TRACE>` drawer immediately and never leave a blank bubble if
    /// `max_tokens` is exhausted inside `<think>`, while preserving exact untrimmed reasoning bytes.
    public static func composeAssistantContent(
        reasoning: String,
        content: String,
        hitLengthLimit: Bool
    ) -> String {
        if reasoning.isEmpty {
            return content
        }
        if !content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return "<think>\n\(reasoning)\n</think>\n\(content)"
        }
        if hitLengthLimit {
            return "<think>\n\(reasoning)\n</think>\n\(lengthLimitNotice)"
        }
        return "<think>\n\(reasoning)\n</think>"
    }

    private lazy var session: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 180
        cfg.timeoutIntervalForResource = 600
        cfg.waitsForConnectivity = false
        cfg.httpShouldSetCookies = false
        cfg.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        cfg.urlCache = nil
        #if os(iOS) || os(macOS) || os(tvOS) || os(watchOS)
        cfg.connectionProxyDictionary = [:]
        #endif
        return URLSession(configuration: cfg, delegate: self, delegateQueue: nil)
    }()

    static func sanitizeBearerToken(_ token: String?) throws -> String? {
        guard let raw = token?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
            return nil
        }
        if raw.unicodeScalars.contains(where: { $0.value < 32 || $0.value == 127 }) {
            throw SandruneMeshError.invalidAddress("control characters in bearer token")
        }
        return raw
    }

    private func fetchBoundedData(for request: URLRequest, maxBytes: Int) async throws -> (Data, HTTPURLResponse) {
        let (bytes, response) = try await session.bytes(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw SandruneMeshError.invalidResponse("non-HTTP response")
        }
        var buffered = Data()
        buffered.reserveCapacity(min(maxBytes, 16_384))
        for try await byte in bytes {
            buffered.append(byte)
            if buffered.count > maxBytes {
                throw SandruneMeshError.invalidResponse("response exceeded \(maxBytes) byte cap")
            }
        }
        return (buffered, http)
    }

    public override init() {
        super.init()
    }

    public func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void
    ) {
        // Never follow redirects (SSRF defense-in-depth).
        completionHandler(nil)
    }

    /// Parse an OpenAI-compatible `/v1/models` JSON response into non-empty model identifiers.
    /// Throws `SandruneMeshError.invalidResponse` on malformed JSON or missing `data` array.
    public static func parseModelsJSON(_ data: Data) throws -> [String] {
        let rawObj = try JSONSerialization.jsonObject(with: data)
        guard let obj = rawObj as? [String: Any],
              let list = obj["data"] as? [[String: Any]] else {
            throw SandruneMeshError.invalidResponse("missing models data list")
        }
        return list.compactMap { $0["id"] as? String }.filter { !$0.isEmpty }
    }

    public func probe(peer: SandruneMeshPeer, token: String? = nil) async -> SandruneMeshPeer {
        var updated = peer
        let resolved: (url: URL, hostHeader: String?, pinnedIP: String, canonicalHost: String, scheme: String)
        do {
            resolved = try await SandruneMeshValidator.resolveAndPinEndpointAsync(
                scheme: peer.scheme,
                host: peer.host,
                port: peer.port,
                expectedPinnedIP: peer.pinnedIP
            )
        } catch {
            NSLog("[SandRunes] peer probe resolve failed (code=%ld)", (error as NSError).code)
            updated.isOnline = false
            updated.modelProbeError = nil
            return updated
        }
        // For HTTPS hostnames where URLSession cannot connect to a pinned numeric IP with distinct SNI,
        // connect via NWConnection + TLS SNI pinned strictly to resolved.pinnedIP (zero DNS rebinding).
        if resolved.scheme == "https" && resolved.pinnedIP != resolved.canonicalHost {
            return await probePinnedHTTPS(peer: peer, resolved: resolved, token: token)
        }
        let baseURL = resolved.url
        let start = Date()
        // Never send Authorization bearer tokens on unauthenticated /health discovery probes.
        var healthReq = URLRequest(url: baseURL.appendingPathComponent("health"), timeoutInterval: 2.5)
        if let hostHeader = resolved.hostHeader {
            healthReq.setValue(hostHeader, forHTTPHeaderField: "Host")
        }
        do {
            let (_, http) = try await fetchBoundedData(for: healthReq, maxBytes: Self.maxProbeBytes)
            updated.latencyMs = max(0.1, Date().timeIntervalSince(start) * 1000.0)
            if updated.pinnedIP == nil {
                updated.pinnedIP = resolved.pinnedIP
            }
            if http.statusCode == 401 || http.statusCode == 403 {
                updated.isOnline = false
                updated.authRequired = true
                updated.modelProbeError = nil
                return updated
            }
            guard http.statusCode == 200 else {
                updated.isOnline = false
                updated.modelProbeError = nil
                return updated
            }
            updated.isOnline = true
            var modelsReq = URLRequest(url: baseURL.appendingPathComponent("v1/models"), timeoutInterval: 2.5)
            if let hostHeader = resolved.hostHeader {
                modelsReq.setValue(hostHeader, forHTTPHeaderField: "Host")
            }
            // Attach saved token only when peer is pinned to the verified IP (or literal IP/loopback).
            let pinVerified = (peer.pinnedIP == nil && resolved.pinnedIP == resolved.canonicalHost)
                || (peer.pinnedIP == resolved.pinnedIP)
            let modelsToken: String?
            do {
                modelsToken = try Self.sanitizeBearerToken(token)
            } catch {
                NSLog("[SandRunes] peer token sanitization failed")
                modelsToken = nil
            }
            if pinVerified, let tok = modelsToken {
                modelsReq.setValue("Bearer \(tok)", forHTTPHeaderField: "Authorization")
            }
            do {
                let (mData, mHttp) = try await fetchBoundedData(for: modelsReq, maxBytes: Self.maxProbeBytes)
                if mHttp.statusCode == 200 {
                    let ids = try Self.parseModelsJSON(mData)
                    if !ids.isEmpty {
                        updated.models = ids
                        updated.activeModel = ids[0]
                    }
                    updated.modelProbeError = nil
                } else if mHttp.statusCode == 401 || mHttp.statusCode == 403 {
                    let status = mHttp.statusCode
                    NSLog("[SandRunes] peer /v1/models unauthorized (status=%d)", Int(status))
                    updated.authRequired = true
                    updated.modelProbeError = "Model list requires token (HTTP \(status))"
                } else {
                    let status = mHttp.statusCode
                    NSLog("[SandRunes] peer /v1/models HTTP error (status=%d)", Int(status))
                    updated.modelProbeError = "Model list failed (HTTP \(status))"
                }
            } catch {
                NSLog("[SandRunes] peer /v1/models probe failed (code=%ld)", (error as NSError).code)
                updated.modelProbeError = "Model list probe failed"
            }
        } catch {
            updated.isOnline = false
            updated.latencyMs = nil
            updated.modelProbeError = nil
        }
        return updated
    }

    private func probePinnedHTTPS(
        peer: SandruneMeshPeer,
        resolved: (url: URL, hostHeader: String?, pinnedIP: String, canonicalHost: String, scheme: String),
        token: String?
    ) async -> SandruneMeshPeer {
        var updated = peer
        #if canImport(Network) && canImport(Security)
        let start = Date()
        let hostHdr = resolved.hostHeader ?? resolved.canonicalHost
        let hCode: Int
        do {
            (hCode, _) = try await SandruneRemoteChatClient.sendPinnedHTTPSRequest(
                pinnedIP: resolved.pinnedIP,
                port: peer.port,
                sniHost: resolved.canonicalHost,
                method: "GET",
                path: "/health",
                hostHeader: hostHdr,
                headers: [:],
                body: nil,
                timeoutSeconds: 2.5
            )
        } catch {
            NSLog("[SandRunes] peer HTTPS /health probe failed (code=%ld)", (error as NSError).code)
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
        var mHeaders: [String: String] = ["Accept": "application/json"]
        let mTok: String?
        do {
            mTok = try Self.sanitizeBearerToken(token)
        } catch {
            NSLog("[SandRunes] peer token sanitization failed")
            mTok = nil
        }
        if peer.pinnedIP == resolved.pinnedIP, let tok = mTok {
            mHeaders["Authorization"] = "Bearer \(tok)"
        }
        let pinnedModels: (statusCode: Int, body: Data)?
        do {
            pinnedModels = try await SandruneRemoteChatClient.sendPinnedHTTPSRequest(
                pinnedIP: resolved.pinnedIP,
                port: peer.port,
                sniHost: resolved.canonicalHost,
                method: "GET",
                path: "/v1/models",
                hostHeader: hostHdr,
                headers: mHeaders,
                body: nil,
                timeoutSeconds: 2.5
            )
        } catch {
            NSLog("[SandRunes] peer pinned /v1/models probe failed (code=%ld)", (error as NSError).code)
            updated.modelProbeError = "Model list request failed"
            pinnedModels = nil
        }
        if let (mCode, modelsBody) = pinnedModels {
            if mCode == 200 {
                do {
                    let ids = try Self.parseModelsJSON(modelsBody)
                    if !ids.isEmpty {
                        updated.models = ids
                        updated.activeModel = ids[0]
                    }
                    updated.modelProbeError = nil
                } catch {
                    NSLog("[SandRunes] peer pinned /v1/models JSON parse failed (code=%ld)", (error as NSError).code)
                    updated.modelProbeError = "Model list parse failed"
                }
            } else if mCode == 401 || mCode == 403 {
                let status = mCode
                NSLog("[SandRunes] peer pinned /v1/models unauthorized (status=%d)", Int(status))
                updated.authRequired = true
                updated.modelProbeError = "Model list requires token (HTTP \(status))"
            } else {
                let status = mCode
                NSLog("[SandRunes] peer pinned /v1/models HTTP error (status=%d)", Int(status))
                updated.modelProbeError = "Model list failed (HTTP \(status))"
            }
        }
        #else
        updated.isOnline = false
        updated.modelProbeError = nil
        #endif
        return updated
    }

    #if canImport(Network) && canImport(Security)
    /// Serialises one pinned-TLS HTTP exchange onto a single serial queue so that
    /// connection callbacks, the timeout work item, and external task cancellation
    /// all share one resume guard. Marked @unchecked Sendable because every mutation
    /// is confined to the queue.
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

        /// Always invoked on `queue`; the single idempotent resume point.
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

        /// Cancels the exchange from any thread by hopping onto the serial queue.
        func cancel() {
            queue.async { [self] in
                self.finishLocked(.failure(SandruneMeshError.peerUnavailable("pinned HTTPS request cancelled")))
            }
        }

        func start(
            continuation: CheckedContinuation<(statusCode: Int, body: Data), Error>,
            request: Data,
            timeoutSeconds: TimeInterval
        ) {
            queue.async { [self] in
                if self.resumed {
                    continuation.resume(throwing: SandruneMeshError.peerUnavailable("pinned HTTPS request cancelled"))
                    return
                }
                self.continuation = continuation
                let work = DispatchWorkItem { [self] in
                    self.finishLocked(.failure(SandruneMeshError.peerUnavailable("pinned HTTPS request timed out")))
                }
                self.timeoutWork = work
                self.queue.asyncAfter(deadline: .now() + max(0.5, timeoutSeconds), execute: work)
                self.conn.stateUpdateHandler = { [self] state in
                    switch state {
                    case .ready:
                        self.conn.send(content: request, completion: .contentProcessed { err in
                            if let err = err {
                                self.finishLocked(.failure(err))
                            } else {
                                self.receiveMoreLocked()
                            }
                        })
                    case .waiting(let err):
                        self.finishLocked(.failure(err))
                    case .failed(let err):
                        self.finishLocked(.failure(err))
                    case .cancelled:
                        self.finishLocked(.failure(SandruneMeshError.peerUnavailable("pinned HTTPS connection cancelled")))
                    default:
                        break
                    }
                }
                self.conn.start(queue: self.queue)
            }
        }

        /// Always invoked on `queue` (NWConnection receive callbacks run on the connection queue).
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
                if isComplete {
                    let sep = Data("\r\n\r\n".utf8)
                    guard let range = self.responseData.range(of: sep),
                          let hdrStr = String(data: self.responseData[..<range.lowerBound], encoding: .utf8),
                          let firstLine = hdrStr.split(separator: "\r\n").first
                    else {
                        self.finishLocked(.failure(SandruneMeshError.invalidResponse("malformed HTTP response")))
                        return
                    }
                    let parts = firstLine.split(separator: " ")
                    guard parts.count >= 2, let code = Int(parts[1]) else {
                        self.finishLocked(.failure(SandruneMeshError.invalidResponse("missing HTTP status")))
                        return
                    }
                    self.finishLocked(.success((statusCode: code, body: Data(self.responseData[range.upperBound...]))))
                } else {
                    self.receiveMoreLocked()
                }
            }
        }
    }

    static func sendPinnedHTTPSRequest(
        pinnedIP: String,
        port: Int,
        sniHost: String,
        method: String,
        path: String,
        hostHeader: String,
        headers: [String: String],
        body: Data?,
        timeoutSeconds: TimeInterval = 30.0
    ) async throws -> (statusCode: Int, body: Data) {
        guard let nwPort = NWEndpoint.Port(rawValue: UInt16(port)) else {
            throw SandruneMeshError.invalidAddress("invalid port \(port)")
        }
        let tlsOpts = NWProtocolTLS.Options()
        sniHost.withCString { cstr in
            sec_protocol_options_set_tls_server_name(tlsOpts.securityProtocolOptions, cstr)
        }
        let params = NWParameters(tls: tlsOpts, tcp: NWProtocolTCP.Options())
        params.includePeerToPeer = false
        let conn = NWConnection(host: NWEndpoint.Host(pinnedIP), port: nwPort, using: params)
        let queue = DispatchQueue(label: "com.kyanitelabs.sandrune.pinned-tls")

        try SandruneMeshValidator.validateHTTPRequestFraming(
            method: method,
            path: path,
            hostHeader: hostHeader,
            headers: headers
        )
        var reqText = "\(method) \(path) HTTP/1.1\r\nHost: \(hostHeader)\r\nConnection: close\r\n"
        for (k, v) in headers {
            reqText += "\(k): \(v)\r\n"
        }
        if let body = body {
            reqText += "Content-Length: \(body.count)\r\n"
        }
        reqText += "\r\n"
        var reqBuf = Data(reqText.utf8)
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

    public func generate(
        peer: SandruneMeshPeer,
        token: String? = nil,
        draft: String,
        history: [SandruneChatMessage],
        maxTokens: Int32,
        temperature: Float? = nil,
        topP: Float? = nil,
        onToken: (@MainActor @Sendable (String) -> Void)? = nil
    ) async throws -> (output: String, timing: SandruneReplyTiming) {
        // Fail closed: a client-only node has no inference server, so never open a chat stream to it.
        guard peer.role != .clientOnly else {
            throw SandruneMeshError.peerUnavailable("client-only node: \(peer.name)")
        }
        // Re-validate and DNS-pin endpoint off the cooperative pool immediately before opening network socket.
        let resolved = try await SandruneMeshValidator.resolveAndPinEndpointAsync(
            scheme: peer.scheme,
            host: peer.host,
            port: peer.port,
            expectedPinnedIP: peer.pinnedIP
        )
        let baseURL = resolved.url
        let payloadObj = Self.buildChatPayload(
            model: peer.activeModel,
            draft: draft,
            history: history,
            maxTokens: maxTokens,
            temperature: temperature,
            topP: topP
        )
        let cleanToken = try Self.sanitizeBearerToken(token)
        let bodyData = try JSONSerialization.data(withJSONObject: payloadObj)

        if resolved.scheme == "https" && resolved.pinnedIP != resolved.canonicalHost {
            #if canImport(Network) && canImport(Security)
            let t0 = Date()
            var hdrs: [String: String] = [
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            ]
            if let tok = cleanToken {
                hdrs["Authorization"] = "Bearer \(tok)"
            }
            let (code, respBody) = try await SandruneRemoteChatClient.sendPinnedHTTPSRequest(
                pinnedIP: resolved.pinnedIP,
                port: peer.port,
                sniHost: resolved.canonicalHost,
                method: "POST",
                path: "/v1/chat/completions",
                hostHeader: resolved.hostHeader ?? resolved.canonicalHost,
                headers: hdrs,
                body: bodyData,
                timeoutSeconds: 300.0
            )
            if code == 401 || code == 403 { throw SandruneMeshError.unauthorized }
            guard code == 200 else {
                throw SandruneMeshError.httpStatus(code, HTTPURLResponse.localizedString(forStatusCode: code))
            }
            // Split the buffered body on raw UTF-8 bytes (0x0A), never on the Unicode "\n"
            // grapheme: Swift String treats "\r\n" as one Character, so splitting the decoded
            // text would merge CRLF-framed SSE events. A trailing 0x0D is stripped per line and
            // excluded from the 64 KiB line cap; the whole body is capped at 4 MiB.
            var accumulated = ""
            var accumulatedReasoning = ""
            var chunkCount = 0
            var reportedCompletionTokens: Int?
            var serverPredictedTokens: Int?
            var serverPredictedMs: Double?
            var serverCacheTokens: Int = 0
            var hitLengthLimit = false
            var sseLine = Data()
            var totalSSEBytes = 0
            var sawDone = false
            for byte in respBody {
                totalSSEBytes += 1
                if totalSSEBytes > Self.maxSSETotalBytes {
                    throw SandruneMeshError.invalidResponse("SSE stream exceeded 4 MiB safety cap")
                }
                if byte == 0x0A {
                    let trimmed: Data = (sseLine.last == 0x0D) ? sseLine.dropLast() : sseLine
                    if let line = String(data: trimmed, encoding: .utf8),
                       let delta = SandruneSSEDelta.parse(line: line) {
                        if delta.isDone { sawDone = true; break }
                        if let ct = delta.completionTokens { reportedCompletionTokens = ct }
                        if let pn = delta.predictedTokens { serverPredictedTokens = pn }
                        if let pm = delta.predictedMs { serverPredictedMs = pm }
                        if let cn = delta.cacheTokens { serverCacheTokens = cn }
                        if delta.finishReason == "length" { hitLengthLimit = true }
                        if !delta.reasoningContent.isEmpty || !delta.content.isEmpty {
                            if !delta.reasoningContent.isEmpty { accumulatedReasoning += delta.reasoningContent }
                            if !delta.content.isEmpty { accumulated += delta.content }
                            chunkCount += 1
                            if let onToken = onToken {
                                await onToken(Self.composeAssistantContent(
                                    reasoning: accumulatedReasoning,
                                    content: accumulated,
                                    hitLengthLimit: false
                                ))
                            }
                        }
                    }
                    sseLine.removeAll(keepingCapacity: true)
                } else {
                    sseLine.append(byte)
                    let effectiveLen = (sseLine.last == 0x0D) ? sseLine.count - 1 : sseLine.count
                    if effectiveLen > Self.maxSSELineBytes {
                        throw SandruneMeshError.invalidResponse("SSE line exceeded 64 KiB safety cap")
                    }
                }
            }
            if !sawDone && !sseLine.isEmpty {
                let trimmed: Data = (sseLine.last == 0x0D) ? sseLine.dropLast() : sseLine
                if let line = String(data: trimmed, encoding: .utf8),
                   let delta = SandruneSSEDelta.parse(line: line), !delta.isDone {
                    if let ct = delta.completionTokens { reportedCompletionTokens = ct }
                    if let pn = delta.predictedTokens { serverPredictedTokens = pn }
                    if let pm = delta.predictedMs { serverPredictedMs = pm }
                    if let cn = delta.cacheTokens { serverCacheTokens = cn }
                    if delta.finishReason == "length" { hitLengthLimit = true }
                    if !delta.reasoningContent.isEmpty { accumulatedReasoning += delta.reasoningContent }
                    if !delta.content.isEmpty { accumulated += delta.content }
                    if !delta.reasoningContent.isEmpty || !delta.content.isEmpty { chunkCount += 1 }
                }
            }
            let elapsedSec = max(0.001, Date().timeIntervalSince(t0))
            let totalTokens = serverPredictedTokens ?? reportedCompletionTokens ?? max(1, chunkCount)
            let decodeSec: Double
            if let pm = serverPredictedMs, pm.isFinite, pm > 0 {
                decodeSec = pm / 1000.0
            } else {
                decodeSec = elapsedSec
            }
            let timing = SandruneReplyTiming(
                generatedTokens: totalTokens,
                reusedTokens: serverCacheTokens,
                timeToFirstToken: elapsedSec,
                decodeDuration: decodeSec
            )
            let finalText = Self.composeAssistantContent(
                reasoning: accumulatedReasoning,
                content: accumulated,
                hitLengthLimit: hitLengthLimit
            )
            return (finalText, timing)
            #else
            throw SandruneMeshError.invalidAddress("pinned HTTPS requires Network framework")
            #endif
        }

        var req = URLRequest(url: baseURL.appendingPathComponent("v1/chat/completions"), timeoutInterval: 300)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        if let hostHeader = resolved.hostHeader {
            req.setValue(hostHeader, forHTTPHeaderField: "Host")
        }
        if let tok = cleanToken {
            req.setValue("Bearer \(tok)", forHTTPHeaderField: "Authorization")
        }
        req.httpBody = bodyData

        let t0 = Date()
        var ttftSec: Double?
        var accumulated = ""
        var accumulatedReasoning = ""
        var chunkCount = 0
        var reportedCompletionTokens: Int?
        var serverPredictedTokens: Int?
        var serverPredictedMs: Double?
        var serverCacheTokens: Int = 0
        var hitLengthLimit = false

        let (bytes, response) = try await session.bytes(for: req)
        guard let http = response as? HTTPURLResponse else {
            throw SandruneMeshError.invalidResponse("non-HTTP response")
        }
        if http.statusCode == 401 || http.statusCode == 403 {
            throw SandruneMeshError.unauthorized
        }
        guard http.statusCode == 200 else {
            throw SandruneMeshError.httpStatus(http.statusCode, HTTPURLResponse.localizedString(forStatusCode: http.statusCode))
        }

        var lineBuffer = Data()
        lineBuffer.reserveCapacity(4096)
        var totalBytes = 0
        var done = false

        func parseLineBuffer(_ rawLineData: Data) -> SandruneSSEDelta? {
            let trimmed: Data = (rawLineData.last == 0x0D) ? rawLineData.dropLast() : rawLineData
            guard let line = String(data: trimmed, encoding: .utf8) else { return nil }
            return SandruneSSEDelta.parse(line: line)
        }

        for try await byte in bytes {
            totalBytes += 1
            if totalBytes > Self.maxSSETotalBytes {
                throw SandruneMeshError.invalidResponse("SSE stream exceeded 4 MiB safety cap")
            }
            if byte == 0x0A {
                if let delta = parseLineBuffer(lineBuffer) {
                    lineBuffer.removeAll(keepingCapacity: true)
                    if delta.isDone {
                        done = true
                        break
                    }
                    if let ct = delta.completionTokens {
                        reportedCompletionTokens = ct
                    }
                    if let pn = delta.predictedTokens { serverPredictedTokens = pn }
                    if let pm = delta.predictedMs { serverPredictedMs = pm }
                    if let cn = delta.cacheTokens { serverCacheTokens = cn }
                    if delta.finishReason == "length" { hitLengthLimit = true }
                    if !delta.reasoningContent.isEmpty || !delta.content.isEmpty {
                        if ttftSec == nil {
                            ttftSec = max(0.001, Date().timeIntervalSince(t0))
                        }
                        if !delta.reasoningContent.isEmpty {
                            accumulatedReasoning += delta.reasoningContent
                        }
                        if !delta.content.isEmpty {
                            accumulated += delta.content
                        }
                        chunkCount += 1
                        if let onToken = onToken {
                            await onToken(Self.composeAssistantContent(
                                reasoning: accumulatedReasoning,
                                content: accumulated,
                                hitLengthLimit: false
                            ))
                        }
                    }
                } else {
                    lineBuffer.removeAll(keepingCapacity: true)
                }
            } else {
                lineBuffer.append(byte)
                // Exclude a trailing 0x0D from the cap so an exact-at-limit line passes under
                // both LF and CRLF framing.
                let effectiveLen = (lineBuffer.last == 0x0D) ? lineBuffer.count - 1 : lineBuffer.count
                if effectiveLen > Self.maxSSELineBytes {
                    throw SandruneMeshError.invalidResponse("SSE line exceeded 64 KiB safety cap")
                }
            }
        }
        if !done && lineBuffer.count > Self.maxSSELineBytes {
            throw SandruneMeshError.invalidResponse("SSE line exceeded 64 KiB safety cap")
        }
        if !done && !lineBuffer.isEmpty, let delta = parseLineBuffer(lineBuffer), !delta.isDone {
            if let ct = delta.completionTokens {
                reportedCompletionTokens = ct
            }
            if let pn = delta.predictedTokens { serverPredictedTokens = pn }
            if let pm = delta.predictedMs { serverPredictedMs = pm }
            if let cn = delta.cacheTokens { serverCacheTokens = cn }
            if delta.finishReason == "length" { hitLengthLimit = true }
            if !delta.reasoningContent.isEmpty || !delta.content.isEmpty {
                if ttftSec == nil {
                    ttftSec = max(0.001, Date().timeIntervalSince(t0))
                }
                if !delta.reasoningContent.isEmpty {
                    accumulatedReasoning += delta.reasoningContent
                }
                if !delta.content.isEmpty {
                    accumulated += delta.content
                }
                chunkCount += 1
                if let onToken = onToken {
                    await onToken(Self.composeAssistantContent(
                        reasoning: accumulatedReasoning,
                        content: accumulated,
                        hitLengthLimit: false
                    ))
                }
            }
        }

        let elapsedSec = max(0.001, Date().timeIntervalSince(t0))
        let totalTokens = serverPredictedTokens ?? reportedCompletionTokens ?? max(1, chunkCount)
        let firstTokenSec = ttftSec ?? elapsedSec
        let decodeSec: Double
        if let pm = serverPredictedMs, pm.isFinite, pm > 0 {
            decodeSec = pm / 1000.0
        } else {
            decodeSec = max(0.001, elapsedSec - (ttftSec ?? 0.0))
        }
        let timing = SandruneReplyTiming(
            generatedTokens: totalTokens,
            reusedTokens: serverCacheTokens,
            timeToFirstToken: firstTokenSec,
            decodeDuration: decodeSec
        )
        let finalText = Self.composeAssistantContent(
            reasoning: accumulatedReasoning,
            content: accumulated,
            hitLengthLimit: hitLengthLimit
        )
        return (finalText, timing)
    }
}

#if canImport(Network)
/// Apple native Bonjour LAN browser using Network.framework `NWBrowser`. It browses BOTH
/// `_sandrune._tcp` (inference servers advertising gpu/model TXT) and `_sandrune-node._tcp`
/// (SandRunes Node Beacons, resolved then probed via /v1/node/manifest for role/thermal/RPC state).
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
        let descriptor = NWBrowser.Descriptor.bonjourWithTXTRecord(
            type: serviceType,
            domain: nil
        )
        let b = NWBrowser(for: descriptor, using: params)
        b.browseResultsChangedHandler = { [weak self] results, _ in
            Task { @MainActor in
                self?.handleResults(results, isNodeService: isNodeService)
            }
        }
        b.start(queue: .global(qos: .utility))
        return b
    }

    public func stop() {
        browser?.cancel()
        browser = nil
        nodeBrowser?.cancel()
        nodeBrowser = nil
        for resolver in activeResolvers.values {
            resolver.stop()
        }
        activeResolvers.removeAll()
    }

    private func handleResults(_ results: Set<NWBrowser.Result>, isNodeService: Bool) {
        for result in results {
            var txtDict: [String: String] = [:]
            if case let .bonjour(record) = result.metadata {
                txtDict = record.dictionary
            }
            let parsed = SandruneMeshValidator.parseTXTDictionary(txtDict)
            if case let .service(name, type, domain, _) = result.endpoint {
                let displayName = parsed.node.isEmpty ? name : parsed.node
                let key = "\(name).\(type).\(domain)"
                if activeResolvers[key] != nil { continue }
                let resolver = BonjourServiceResolver(
                    name: name,
                    type: type,
                    domain: domain,
                    displayName: displayName,
                    isNodeService: isNodeService,
                    parsedTXT: parsed
                ) { [weak self] peers in
                    Task { @MainActor in
                        self?.activeResolvers.removeValue(forKey: key)
                        for p in peers {
                            self?.onPeerDiscovered(p)
                        }
                    }
                }
                activeResolvers[key] = resolver
                resolver.start()
            }
        }
    }
}

/// Resolves Bonjour SRV/A/AAAA records via NetService WITHOUT opening a TCP socket before classifyHost().
/// For `_sandrune-node._tcp` beacons it additionally probes /v1/node/manifest over the validated IP and
/// emits a single peer carrying the authoritative role/gpu/thermal/RPC state (nothing on probe failure).
private final class BonjourServiceResolver: NSObject, NetServiceDelegate, @unchecked Sendable {
    private let service: NetService
    private let displayName: String
    private let isNodeService: Bool
    private let parsedTXT: (node: String, gpu: String, model: String, authRequired: Bool, tailnetIP: String)
    private let onComplete: ([SandruneMeshPeer]) -> Void
    private var finished = false

    init(
        name: String,
        type: String,
        domain: String,
        displayName: String,
        isNodeService: Bool,
        parsedTXT: (node: String, gpu: String, model: String, authRequired: Bool, tailnetIP: String),
        onComplete: @escaping ([SandruneMeshPeer]) -> Void
    ) {
        self.service = NetService(domain: domain, type: type, name: name)
        self.displayName = displayName
        self.isNodeService = isNodeService
        self.parsedTXT = parsedTXT
        self.onComplete = onComplete
        super.init()
        self.service.delegate = self
    }

    func start() {
        service.resolve(withTimeout: 3.0)
    }

    func stop() {
        finished = true
        service.stop()
        service.delegate = nil
    }

    func netServiceDidResolveAddress(_ sender: NetService) {
        guard !finished else { return }
        finished = true
        let portNum = sender.port
        var validatedIPs: [(String, SandruneMeshTransport)] = []
        if (1...65535).contains(portNum), let addrs = sender.addresses {
            for addrData in addrs {
                if let rawIP = Self.extractIP(from: addrData),
                   let classified = try? SandruneMeshValidator.classifyHost(rawIP),
                   classified.transport == .lan {
                    if !validatedIPs.contains(where: { $0.0 == classified.host }) {
                        validatedIPs.append((classified.host, classified.transport))
                    }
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
        var discovered: [SandruneMeshPeer] = []
        discovered.append(SandruneMeshPeer(
            name: displayName,
            host: primary.0,
            port: portNum,
            transport: primary.1,
            gpu: parsedTXT.gpu,
            models: parsedTXT.model.isEmpty ? [] : [parsedTXT.model],
            activeModel: parsedTXT.model,
            isOnline: false,
            authRequired: parsedTXT.authRequired,
            isSaved: false,
            pinnedIP: primary.0
        ))
        // Register advertised Tailnet IP fallback as UNSAVED (never auto-persisted to UserDefaults).
        if !parsedTXT.tailnetIP.isEmpty,
           let tsClass = try? SandruneMeshValidator.classifyHost(parsedTXT.tailnetIP),
           tsClass.transport == .tailnet {
            discovered.append(SandruneMeshPeer(
                name: "\(displayName) (Tailnet)",
                host: tsClass.host,
                port: portNum,
                transport: .tailnet,
                gpu: parsedTXT.gpu,
                models: parsedTXT.model.isEmpty ? [] : [parsedTXT.model],
                activeModel: parsedTXT.model,
                isOnline: false,
                authRequired: parsedTXT.authRequired,
                isSaved: false,
                pinnedIP: tsClass.host
            ))
        }
        onComplete(discovered)
    }

    /// Node beacon path: fetch /v1/node/manifest over the validated IP (pinned, redirect-free, size-capped)
    /// and emit UNSAVED peer(s) using each server's actual manifest.servers[].port (falling back to defaultPort
    /// only when no active server is reported), plus an optional Tailnet peer if ts= TXT is advertised.
    /// Nothing is emitted when the probe fails (fail closed: no manifest, no node in the inventory).
    private func probeNodeBeacon(primary: (String, SandruneMeshTransport), beaconPort: Int) {
        Task {
            guard let manifest = await SandruneMeshValidator.probeNodeManifest(host: primary.0, port: beaconPort) else {
                self.onComplete([])
                return
            }
            let baseName = manifest.nodeName.isEmpty ? self.displayName : manifest.nodeName
            let targetServers: [SandruneNodeServerInfo] = manifest.servers.isEmpty
                ? [SandruneNodeServerInfo(
                    port: SandruneMeshValidator.defaultPort,
                    models: self.parsedTXT.model.isEmpty ? [] : [self.parsedTXT.model],
                    activeModel: self.parsedTXT.model,
                    authRequired: self.parsedTXT.authRequired
                )]
                : manifest.servers

            var emitted: [SandruneMeshPeer] = []
            for srv in targetServers {
                let models = srv.models.isEmpty
                    ? (self.parsedTXT.model.isEmpty ? [] : [self.parsedTXT.model])
                    : srv.models
                let activeM = srv.activeModel.isEmpty ? (models.first ?? self.parsedTXT.model) : srv.activeModel
                emitted.append(SandruneMeshPeer(
                    name: targetServers.count > 1 ? "\(baseName) (:\(srv.port))" : baseName,
                    host: primary.0,
                    port: srv.port,
                    transport: primary.1,
                    gpu: manifest.gpu,
                    models: models,
                    activeModel: activeM,
                    isOnline: !manifest.servers.isEmpty,
                    authRequired: srv.authRequired,
                    isSaved: false,
                    pinnedIP: primary.0,
                    role: manifest.role,
                    sandruneInstalled: true,
                    thermalC: manifest.thermalC,
                    beaconPort: beaconPort,
                    rpcActive: manifest.rpcActive,
                    rdmaCapable: manifest.rdmaCapable
                ))
                if !self.parsedTXT.tailnetIP.isEmpty,
                   let tsClass = try? SandruneMeshValidator.classifyHost(self.parsedTXT.tailnetIP),
                   tsClass.transport == .tailnet {
                    emitted.append(SandruneMeshPeer(
                        name: "\(baseName) (Tailnet)",
                        host: tsClass.host,
                        port: srv.port,
                        transport: .tailnet,
                        gpu: manifest.gpu,
                        models: models,
                        activeModel: activeM,
                        isOnline: !manifest.servers.isEmpty,
                        authRequired: srv.authRequired,
                        isSaved: false,
                        pinnedIP: tsClass.host,
                        role: manifest.role,
                        sandruneInstalled: true,
                        thermalC: manifest.thermalC,
                        beaconPort: beaconPort,
                        rpcActive: manifest.rpcActive,
                        rdmaCapable: manifest.rdmaCapable
                    ))
                }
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
        return data.withUnsafeBytes { rawBuf -> String? in
            guard let base = rawBuf.baseAddress else { return nil }
            let sa = base.assumingMemoryBound(to: sockaddr.self)
            if sa.pointee.sa_family == sa_family_t(AF_INET), data.count >= MemoryLayout<sockaddr_in>.size {
                var sin = base.assumingMemoryBound(to: sockaddr_in.self).pointee
                var buf = [CChar](repeating: 0, count: Int(INET_ADDRSTRLEN))
                if inet_ntop(AF_INET, &sin.sin_addr, &buf, socklen_t(INET_ADDRSTRLEN)) != nil {
                    return String(cString: buf)
                }
            } else if sa.pointee.sa_family == sa_family_t(AF_INET6), data.count >= MemoryLayout<sockaddr_in6>.size {
                var sin6 = base.assumingMemoryBound(to: sockaddr_in6.self).pointee
                var buf = [CChar](repeating: 0, count: Int(INET6_ADDRSTRLEN))
                if inet_ntop(AF_INET6, &sin6.sin6_addr, &buf, socklen_t(INET6_ADDRSTRLEN)) != nil {
                    return String(cString: buf)
                }
            }
            return nil
        }
    }
}
#endif
