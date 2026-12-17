import Foundation

struct DictationDraft {
    let original: String
    private(set) var words = ""
    init(_ original: String) { self.original = original }

    mutating func replace(_ text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty { words = trimmed }
    }

    var text: String {
        guard !words.isEmpty else { return original }
        let needsSpace = original.last.map { !$0.isWhitespace } ?? false
        return original + (needsSpace ? " " : "") + words
    }
}
