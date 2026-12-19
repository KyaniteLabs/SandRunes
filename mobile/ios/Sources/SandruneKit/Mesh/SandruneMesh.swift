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
        pinnedIP: String? = nil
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
        #if canImport(CryptoKit)
        let digest = SHA256.hash(data: Data(normalized.utf8))
        let prefix = digest.prefix(6).map { String(format: "%02x", $0) }.joined()
        return "peer-\(prefix)"
        #else
        var hash: UInt64 = 0xcbf29ce484222325
        for byte in normalized.utf8 {
            hash ^= UInt64(byte)
            hash = hash &* 0x100000001b3
        }
        return String(format: "peer-%012llx", hash & 0x0000FFFFFFFFFFFF)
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
        let forbiddenChars: [Character] = ["/", "\\", "@", "?", "#", " ", "\t"]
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
        #if os(iOS) || os(macOS) || os(tvOS) || os(watchOS)
        cfg.connectionProxyDictionary = [:]
        #endif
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
        guard let resolved = try? await SandruneMeshValidator.resolveAndPinEndpointAsync(
            scheme: peer.scheme,
            host: peer.host,
            port: peer.port,
            expectedPinnedIP: peer.pinnedIP
        ) else {
            updated.isOnline = false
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
            let (_, resp) = try await session.data(for: healthReq)
            guard let http = resp as? HTTPURLResponse else {
                updated.isOnline = false
                return updated
            }
            updated.latencyMs = max(0.1, Date().timeIntervalSince(start) * 1000.0)
            if updated.pinnedIP == nil {
                updated.pinnedIP = resolved.pinnedIP
            }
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
            if let hostHeader = resolved.hostHeader {
                modelsReq.setValue(hostHeader, forHTTPHeaderField: "Host")
            }
            // Attach saved token only when peer is pinned to the verified IP (or literal IP/loopback).
            let pinVerified = (peer.pinnedIP == nil && resolved.pinnedIP == resolved.canonicalHost)
                || (peer.pinnedIP == resolved.pinnedIP)
            if pinVerified, let tok = token, !tok.isEmpty {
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

    private func probePinnedHTTPS(
        peer: SandruneMeshPeer,
        resolved: (url: URL, hostHeader: String?, pinnedIP: String, canonicalHost: String, scheme: String),
        token: String?
    ) async -> SandruneMeshPeer {
        var updated = peer
        #if canImport(Network) && canImport(Security)
        let start = Date()
        let hostHdr = resolved.hostHeader ?? resolved.canonicalHost
        guard let (hCode, _) = try? await sendPinnedHTTPSRequest(
            pinnedIP: resolved.pinnedIP,
            port: peer.port,
            sniHost: resolved.canonicalHost,
            method: "GET",
            path: "/health",
            hostHeader: hostHdr,
            headers: [:],
            body: nil
        ) else {
            updated.isOnline = false
            updated.latencyMs = nil
            return updated
        }
        updated.latencyMs = max(0.1, Date().timeIntervalSince(start) * 1000.0)
        if updated.pinnedIP == nil { updated.pinnedIP = resolved.pinnedIP }
        if hCode == 401 || hCode == 403 {
            updated.isOnline = false
            updated.authRequired = true
            return updated
        }
        guard hCode == 200 else {
            updated.isOnline = false
            return updated
        }
        updated.isOnline = true
        var mHeaders: [String: String] = ["Accept": "application/json"]
        if peer.pinnedIP == resolved.pinnedIP, let tok = token, !tok.isEmpty {
            mHeaders["Authorization"] = "Bearer \(tok)"
        }
        if let (mCode, mData) = try? await sendPinnedHTTPSRequest(
            pinnedIP: resolved.pinnedIP,
            port: peer.port,
            sniHost: resolved.canonicalHost,
            method: "GET",
            path: "/v1/models",
            hostHeader: hostHdr,
            headers: mHeaders,
            body: nil
        ), mCode == 200,
           let obj = try? JSONSerialization.jsonObject(with: mData) as? [String: Any],
           let list = obj["data"] as? [[String: Any]] {
            let ids = list.compactMap { $0["id"] as? String }.filter { !$0.isEmpty }
            if !ids.isEmpty {
                updated.models = ids
                updated.activeModel = ids[0]
            }
        }
        #else
        updated.isOnline = false
        #endif
        return updated
    }

    #if canImport(Network) && canImport(Security)
    private func sendPinnedHTTPSRequest(
        pinnedIP: String,
        port: Int,
        sniHost: String,
        method: String,
        path: String,
        hostHeader: String,
        headers: [String: String],
        body: Data?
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

        return try await withCheckedThrowingContinuation { cont in
            var resumed = false
            var responseData = Data()
            func finish(_ result: Result<(statusCode: Int, body: Data), Error>) {
                guard !resumed else { return }
                resumed = true
                conn.cancel()
                cont.resume(with: result)
            }
            func receiveMore() {
                conn.receive(minimumIncompleteLength: 1, maximumLength: 65536) { data, _, isComplete, err in
                    if let data = data {
                        responseData.append(data)
                        if responseData.count > 4 * 1024 * 1024 {
                            finish(.failure(SandruneMeshError.invalidResponse("response exceeded 4 MiB cap")))
                            return
                        }
                    }
                    if let err = err {
                        finish(.failure(err))
                        return
                    }
                    if isComplete {
                        let sep = Data("\r\n\r\n".utf8)
                        guard let range = responseData.range(of: sep),
                              let hdrStr = String(data: responseData[..<range.lowerBound], encoding: .utf8),
                              let firstLine = hdrStr.split(separator: "\r\n").first
                        else {
                            finish(.failure(SandruneMeshError.invalidResponse("malformed HTTP response")))
                            return
                        }
                        let parts = firstLine.split(separator: " ")
                        guard parts.count >= 2, let code = Int(parts[1]) else {
                            finish(.failure(SandruneMeshError.invalidResponse("missing HTTP status")))
                            return
                        }
                        finish(.success((statusCode: code, body: Data(responseData[range.upperBound...]))))
                    } else {
                        receiveMore()
                    }
                }
            }
            conn.stateUpdateHandler = { state in
                switch state {
                case .ready:
                    conn.send(content: reqData, completion: .contentProcessed { err in
                        if let err = err {
                            finish(.failure(err))
                        } else {
                            receiveMore()
                        }
                    })
                case .failed(let err):
                    finish(.failure(err))
                default:
                    break
                }
            }
            conn.start(queue: queue)
        }
    }
    #endif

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
        // Re-validate and DNS-pin endpoint off the cooperative pool immediately before opening network socket.
        let resolved = try await SandruneMeshValidator.resolveAndPinEndpointAsync(
            scheme: peer.scheme,
            host: peer.host,
            port: peer.port,
            expectedPinnedIP: peer.pinnedIP
        )
        let baseURL = resolved.url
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

        if resolved.scheme == "https" && resolved.pinnedIP != resolved.canonicalHost {
            #if canImport(Network) && canImport(Security)
            let t0 = Date()
            var hdrs: [String: String] = [
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            ]
            if let tok = token, !tok.isEmpty {
                hdrs["Authorization"] = "Bearer \(tok)"
            }
            let (code, respBody) = try await sendPinnedHTTPSRequest(
                pinnedIP: resolved.pinnedIP,
                port: peer.port,
                sniHost: resolved.canonicalHost,
                method: "POST",
                path: "/v1/chat/completions",
                hostHeader: resolved.hostHeader ?? resolved.canonicalHost,
                headers: hdrs,
                body: bodyData
            )
            if code == 401 || code == 403 { throw SandruneMeshError.unauthorized }
            guard code == 200 else {
                throw SandruneMeshError.httpStatus(code, HTTPURLResponse.localizedString(forStatusCode: code))
            }
            let text = String(data: respBody, encoding: .utf8) ?? ""
            var accumulated = ""
            var chunkCount = 0
            var reportedCompletionTokens: Int?
            for rawLine in text.split(separator: "\n", omittingEmptySubsequences: false) {
                guard let delta = SandruneSSEDelta.parse(line: String(rawLine)) else { continue }
                if delta.isDone { break }
                if let ct = delta.completionTokens { reportedCompletionTokens = ct }
                if !delta.content.isEmpty {
                    accumulated += delta.content
                    chunkCount += 1
                    if let onToken = onToken { await onToken(accumulated) }
                }
            }
            let elapsedSec = max(0.001, Date().timeIntervalSince(t0))
            let timing = SandruneReplyTiming(
                generatedTokens: reportedCompletionTokens ?? max(1, chunkCount),
                reusedTokens: 0,
                timeToFirstToken: elapsedSec,
                decodeDuration: elapsedSec
            )
            return (accumulated.trimmingCharacters(in: .whitespacesAndNewlines), timing)
            #else
            throw SandruneMeshError.invalidAddress("pinned HTTPS requires Network framework")
            #endif
        }

        var req = URLRequest(url: baseURL.appendingPathComponent("v1/chat/completions"), timeoutInterval: 60)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        if let hostHeader = resolved.hostHeader {
            req.setValue(hostHeader, forHTTPHeaderField: "Host")
        }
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
    private var activeResolvers: [String: BonjourServiceResolver] = [:]
    private let onPeerDiscovered: @MainActor (SandruneMeshPeer) -> Void

    public init(onPeerDiscovered: @escaping @MainActor (SandruneMeshPeer) -> Void) {
        self.onPeerDiscovered = onPeerDiscovered
    }

    public func start() {
        stop()
        let params = NWParameters.tcp
        params.includePeerToPeer = false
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
        for resolver in activeResolvers.values {
            resolver.stop()
        }
        activeResolvers.removeAll()
    }

    private func handleResults(_ results: Set<NWBrowser.Result>) {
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
private final class BonjourServiceResolver: NSObject, NetServiceDelegate, @unchecked Sendable {
    private let service: NetService
    private let displayName: String
    private let parsedTXT: (node: String, gpu: String, model: String, authRequired: Bool, tailnetIP: String)
    private let onComplete: ([SandruneMeshPeer]) -> Void
    private var finished = false

    init(
        name: String,
        type: String,
        domain: String,
        displayName: String,
        parsedTXT: (node: String, gpu: String, model: String, authRequired: Bool, tailnetIP: String),
        onComplete: @escaping ([SandruneMeshPeer]) -> Void
    ) {
        self.service = NetService(domain: domain, type: type, name: name)
        self.displayName = displayName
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
        var discovered: [SandruneMeshPeer] = []
        if (1...65535).contains(portNum), let addrs = sender.addresses {
            var validatedIPs: [(String, SandruneMeshTransport)] = []
            for addrData in addrs {
                if let rawIP = Self.extractIP(from: addrData),
                   let classified = try? SandruneMeshValidator.classifyHost(rawIP) {
                    if !validatedIPs.contains(where: { $0.0 == classified.host }) {
                        validatedIPs.append((classified.host, classified.transport))
                    }
                }
            }
            if let primary = validatedIPs.first(where: { !$0.0.contains(":") }) ?? validatedIPs.first {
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
            }
        }
        sender.stop()
        onComplete(discovered)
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
