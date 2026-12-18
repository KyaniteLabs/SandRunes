import Foundation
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
        isSaved: Bool = false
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
    }

    public var baseURL: URL? {
        let formattedHost = host.contains(":") ? "[\(host)]" : host
        return URL(string: "\(scheme)://\(formattedHost):\(port)")
    }

    public var displaySubtitle: String {
        var parts: [String] = [transport.badgeText]
        if !activeModel.isEmpty {
            parts.append(activeModel)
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
    public static let defaultPort = 8080

    public static func peerID(host: String, port: Int) -> String {
        let normalized = "\(host.lowercased()):\(port)"
        // Deterministic FNV-1a 64-bit hex ID (no CryptoKit dependency required across Apple/Linux builds)
        var hash: UInt64 = 0xcbf29ce484222325
        for byte in normalized.utf8 {
            hash ^= UInt64(byte)
            hash = hash &* 0x100000001b3
        }
        return String(format: "peer-%012llx", hash & 0x0000FFFFFFFFFFFF)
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
        let forbiddenChars: [Character] = ["/", "\\", "@", "?", "#", " ", "\t"]
        if host.isEmpty || host.count > 253 || host.contains(where: { forbiddenChars.contains($0) }) {
            throw SandruneMeshError.invalidAddress("malformed host '\(rawHost)'")
        }
        if host == "localhost" || host == "::1" {
            return (host, .loopback)
        }
        if let octets = parseIPv4(host) {
            let a = octets[0], b = octets[1]
            if a == 0 || a >= 224 {
                throw SandruneMeshError.forbiddenHost(host)
            }
            if a == 127 {
                return (host, .loopback)
            }
            if a == 169 && b == 254 {
                // Cloud metadata & IPv4 link-local unconditionally blocked
                throw SandruneMeshError.forbiddenHost(host)
            }
            if a == 100 && (b >= 64 && b <= 127) {
                return (host, .tailnet)
            }
            if a == 10 || (a == 172 && (b >= 16 && b <= 31)) || (a == 192 && b == 168) {
                return (host, .lan)
            }
            throw SandruneMeshError.forbiddenHost(host)
        }
        if host.contains(":") {
            // IPv6 literal checks: reject link-local fe80::/10, allow Tailscale ULA fd7a:115c:a1e0::/48 and fc00::/7
            if host.hasPrefix("fd7a:115c:a1e0:") {
                return (host, .tailnet)
            }
            if host.hasPrefix("fc") || host.hasPrefix("fd") {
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

    public static func parseTXTDictionary(_ raw: [String: String]) -> (node: String, gpu: String, model: String, authRequired: Bool, tailnetIP: String) {
        let clean: (String?) -> String = { val in
            guard let s = val else { return "" }
            return s.trimmingCharacters(in: .whitespacesAndNewlines)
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
            guard !p.isEmpty, p.allSatisfy({ $0.isASCII && $0.isNumber }),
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

    public static func parse(line: String) -> SandruneSSEDelta? {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("data:") else { return nil }
        let payload = String(trimmed.dropFirst(5)).trimmingCharacters(in: .whitespaces)
        if payload.isEmpty { return nil }
        if payload == "[DONE]" {
            return SandruneSSEDelta(content: "", reasoningContent: "", completionTokens: nil, isDone: true)
        }
        guard let data = payload.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return nil }
        let choices = obj["choices"] as? [[String: Any]]
        let delta = choices?.first?["delta"] as? [String: Any]
        let content = delta?["content"] as? String ?? ""
        let reasoning = delta?["reasoning_content"] as? String ?? ""
        let usage = obj["usage"] as? [String: Any]
        let tokens = usage?["completion_tokens"] as? Int
        return SandruneSSEDelta(
            content: content,
            reasoningContent: reasoning,
            completionTokens: tokens,
            isDone: false
        )
    }
}

/// Ephemeral no-redirect URLSession client for probing and streaming chat from LAN/Tailnet peers.
public final class SandruneRemoteChatClient: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    private lazy var session: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 30
        cfg.timeoutIntervalForResource = 120
        cfg.waitsForConnectivity = false
        cfg.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        cfg.urlCache = nil
        return URLSession(configuration: cfg, delegate: self, delegateQueue: nil)
    }()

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

    public func probe(peer: SandruneMeshPeer, token: String? = nil) async -> SandruneMeshPeer {
        var updated = peer
        guard let baseURL = peer.baseURL else {
            updated.isOnline = false
            return updated
        }
        let start = Date()
        var healthReq = URLRequest(url: baseURL.appendingPathComponent("health"), timeoutInterval: 2.5)
        if let tok = token, !tok.isEmpty {
            healthReq.setValue("Bearer \(tok)", forHTTPHeaderField: "Authorization")
        }
        do {
            let (_, resp) = try await session.data(for: healthReq)
            guard let http = resp as? HTTPURLResponse else {
                updated.isOnline = false
                return updated
            }
            updated.latencyMs = max(0.1, Date().timeIntervalSince(start) * 1000.0)
            if http.statusCode == 401 || http.statusCode == 403 {
                updated.isOnline = false
                updated.authRequired = true
                return updated
            }
            guard http.statusCode == 200 else {
                updated.isOnline = false
                return updated
            }
            updated.isOnline = true
            var modelsReq = URLRequest(url: baseURL.appendingPathComponent("v1/models"), timeoutInterval: 2.5)
            if let tok = token, !tok.isEmpty {
                modelsReq.setValue("Bearer \(tok)", forHTTPHeaderField: "Authorization")
            }
            if let (mData, mResp) = try? await session.data(for: modelsReq),
               let mHttp = mResp as? HTTPURLResponse,
               mHttp.statusCode == 200,
               let obj = try? JSONSerialization.jsonObject(with: mData) as? [String: Any],
               let list = obj["data"] as? [[String: Any]] {
                let ids = list.compactMap { $0["id"] as? String }.filter { !$0.isEmpty }
                if !ids.isEmpty {
                    updated.models = ids
                    updated.activeModel = ids[0]
                }
            }
        } catch {
            updated.isOnline = false
            updated.latencyMs = nil
        }
        return updated
    }

    public func generate(
        peer: SandruneMeshPeer,
        token: String? = nil,
        draft: String,
        history: [SandruneChatMessage],
        maxTokens: Int32,
        temperature: Float,
        topP: Float,
        onToken: (@MainActor @Sendable (String) -> Void)? = nil
    ) async throws -> (output: String, timing: SandruneReplyTiming) {
        // Re-validate endpoint immediately before opening outbound network socket.
        _ = try SandruneMeshValidator.classifyHost(peer.host)
        guard let baseURL = peer.baseURL else {
            throw SandruneMeshError.peerUnavailable(peer.name)
        }
        var apiMessages: [[String: String]] = []
        for msg in history where msg.role == .user || msg.role == .assistant {
            apiMessages.append(["role": msg.role.rawValue, "content": msg.content])
        }
        apiMessages.append(["role": "user", "content": draft])

        let payloadObj: [String: Any] = [
            "model": peer.activeModel.isEmpty ? "local" : peer.activeModel,
            "messages": apiMessages,
            "max_tokens": Int(max(1, maxTokens)),
            "temperature": Double(temperature),
            "top_p": Double(topP),
            "stream": true,
            "stream_options": ["include_usage": true],
        ]
        let bodyData = try JSONSerialization.data(withJSONObject: payloadObj)

        var req = URLRequest(url: baseURL.appendingPathComponent("v1/chat/completions"), timeoutInterval: 60)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        if let tok = token, !tok.isEmpty {
            req.setValue("Bearer \(tok)", forHTTPHeaderField: "Authorization")
        }
        req.httpBody = bodyData

        let t0 = Date()
        var ttftSec: Double?
        var accumulated = ""
        var chunkCount = 0
        var reportedCompletionTokens: Int?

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

        for try await line in bytes.lines {
            guard let delta = SandruneSSEDelta.parse(line: line) else { continue }
            if delta.isDone { break }
            if let ct = delta.completionTokens {
                reportedCompletionTokens = ct
            }
            if !delta.content.isEmpty {
                if ttftSec == nil {
                    ttftSec = max(0.001, Date().timeIntervalSince(t0))
                }
                accumulated += delta.content
                chunkCount += 1
                if let onToken = onToken {
                    await onToken(accumulated)
                }
            }
        }

        let elapsedSec = max(0.001, Date().timeIntervalSince(t0))
        let totalTokens = reportedCompletionTokens ?? max(1, chunkCount)
        let firstTokenSec = ttftSec ?? elapsedSec
        let decodeSec = max(0.001, elapsedSec - (ttftSec ?? 0.0))
        let timing = SandruneReplyTiming(
            generatedTokens: totalTokens,
            reusedTokens: 0,
            timeToFirstToken: firstTokenSec,
            decodeDuration: decodeSec
        )
        return (accumulated.trimmingCharacters(in: .whitespacesAndNewlines), timing)
    }
}

#if canImport(Network)
/// Apple native Bonjour (`_sandrune._tcp`) LAN peer browser using Network.framework `NWBrowser`.
@MainActor
public final class SandruneBonjourBrowser {
    private var browser: NWBrowser?
    private let onPeerDiscovered: @MainActor (SandruneMeshPeer) -> Void

    public init(onPeerDiscovered: @escaping @MainActor (SandruneMeshPeer) -> Void) {
        self.onPeerDiscovered = onPeerDiscovered
    }

    public func start() {
        stop()
        let params = NWParameters.tcp
        params.includePeerToPeer = true
        let descriptor = NWBrowser.Descriptor.bonjourWithTXTRecord(
            type: SandruneMeshValidator.bonjourServiceType,
            domain: nil
        )
        let b = NWBrowser(for: descriptor, using: params)
        b.browseResultsChangedHandler = { [weak self] results, _ in
            Task { @MainActor in
                self?.handleResults(results)
            }
        }
        b.start(queue: .global(qos: .utility))
        browser = b
    }

    public func stop() {
        browser?.cancel()
        browser = nil
    }

    private func handleResults(_ results: Set<NWBrowser.Result>) {
        for result in results {
            var txtDict: [String: String] = [:]
            if case let .bonjour(record) = result.metadata {
                txtDict = record.dictionary
            }
            let parsed = SandruneMeshValidator.parseTXTDictionary(txtDict)
            let serviceName: String
            if case let .service(name, _, _, _) = result.endpoint {
                serviceName = parsed.node.isEmpty ? name : parsed.node
            } else {
                serviceName = parsed.node.isEmpty ? "SandRunes Peer" : parsed.node
            }
            resolveEndpoint(result.endpoint, serviceName: serviceName, parsedTXT: parsed)
        }
    }

    private func resolveEndpoint(
        _ endpoint: NWEndpoint,
        serviceName: String,
        parsedTXT: (node: String, gpu: String, model: String, authRequired: Bool, tailnetIP: String)
    ) {
        let conn = NWConnection(to: endpoint, using: .tcp)
        conn.stateUpdateHandler = { [weak self] state in
            if case .ready = state {
                if let remote = conn.currentPath?.remoteEndpoint,
                   case let .hostPort(host, port) = remote {
                    let rawHost = Self.cleanHostString(host)
                    let portNum = Int(port.rawValue)
                    if let classified = try? SandruneMeshValidator.classifyHost(rawHost) {
                        let peer = SandruneMeshPeer(
                            name: serviceName,
                            host: classified.host,
                            port: portNum,
                            transport: classified.transport,
                            gpu: parsedTXT.gpu,
                            models: parsedTXT.model.isEmpty ? [] : [parsedTXT.model],
                            activeModel: parsedTXT.model,
                            isOnline: true,
                            authRequired: parsedTXT.authRequired
                        )
                        Task { @MainActor in
                            self?.onPeerDiscovered(peer)
                        }
                    }
                    // Also register advertised Tailnet IP fallback when present in Bonjour TXT
                    if !parsedTXT.tailnetIP.isEmpty,
                       let tsClass = try? SandruneMeshValidator.classifyHost(parsedTXT.tailnetIP),
                       tsClass.transport == .tailnet {
                        let tsPeer = SandruneMeshPeer(
                            name: "\(serviceName) (Tailnet)",
                            host: tsClass.host,
                            port: portNum,
                            transport: .tailnet,
                            gpu: parsedTXT.gpu,
                            models: parsedTXT.model.isEmpty ? [] : [parsedTXT.model],
                            activeModel: parsedTXT.model,
                            isOnline: false,
                            authRequired: parsedTXT.authRequired,
                            isSaved: true
                        )
                        Task { @MainActor in
                            self?.onPeerDiscovered(tsPeer)
                        }
                    }
                }
                conn.cancel()
            } else if case .failed = state {
                conn.cancel()
            }
        }
        conn.start(queue: .global(qos: .utility))
    }

    private nonisolated static func cleanHostString(_ host: NWEndpoint.Host) -> String {
        switch host {
        case .ipv4(let addr):
            return "\(addr)".split(separator: "%").first.map(String.init) ?? ""
        case .ipv6(let addr):
            return "\(addr)".split(separator: "%").first.map(String.init) ?? ""
        case .name(let name, _):
            return name
        @unknown default:
            return ""
        }
    }
}
#endif
