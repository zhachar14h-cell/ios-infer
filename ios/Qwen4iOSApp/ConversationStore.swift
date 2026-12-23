import Foundation

enum Effort: String, CaseIterable, Identifiable, Codable, Sendable {
    case off, low, high, xhigh

    var id: Self { self }
    var label: String {
        switch self {
        case .off: "Off"
        case .low: "Low"
        case .high: "High"
        case .xhigh: "XHigh"
        }
    }
}

struct ReplyMetrics: Codable, Equatable, Sendable {
    var decodeTokPerSec: Double
    var accepted: UInt64
    var depth: UInt32
    var reusedTokens: UInt64
}

struct Exchange: Identifiable, Codable, Equatable, Sendable {
    var id = UUID()
    var prompt: String
    var effort: Effort = .off
    var isThinking = false
    var thinking = ""
    var answer = ""
    var stopped = false
    var hitLimit = false
    var inProgress = false
    var createdAt = Date()
    var attachmentIDs: [UUID] = []
    var metrics: ReplyMetrics?

    var hasAnswer: Bool { answer.contains { !$0.isWhitespace } }
}

struct Conversation: Identifiable, Codable, Equatable, Sendable {
    var id = UUID()
    var title = "New Chat"
    var isTitleCustom = false
    var createdAt = Date()
    var updatedAt = Date()
    var isPinned = false
    var systemPrompt = ""
    var effort: Effort = .off
    var exchanges: [Exchange] = []

    fileprivate var attachments: Set<UUID> { Set(exchanges.flatMap(\.attachmentIDs)) }
}

enum HistoryGroupKind: String, CaseIterable, Identifiable, Codable, Sendable {
    case pinned, today, previous7Days, older

    var id: Self { self }
    var title: String {
        switch self {
        case .pinned: "Pinned"
        case .today: "Today"
        case .previous7Days: "Previous 7 Days"
        case .older: "Older"
        }
    }
}

struct HistorySection: Identifiable, Codable, Equatable, Sendable {
    var id: HistoryGroupKind { kind }
    let kind: HistoryGroupKind
    let conversations: [Conversation]
}

enum SearchMatchSource: String, Codable, Sendable {
    case title, prompt, answer, thinking
}

struct ConversationSearchResult: Identifiable, Codable, Equatable, Sendable {
    var id: UUID { conversation.id }
    let conversation: Conversation
    let matchSource: SearchMatchSource
    let snippet: String
}

// All mutable state and disk mutations are serialized by lock. Only immutable
// value snapshots escape. Thumbnail reads can safely race an atomic replacement.
final class ConversationStore: @unchecked Sendable {
    private struct Index: Codable, Equatable {
        struct Entry: Codable, Equatable {
            let id: UUID
            let title: String
            let updatedAt: Date
            let isPinned: Bool
        }

        let schemaVersion: Int
        let activeConversationID: UUID?
        let entries: [Entry]
    }

    private let lock = NSLock()
    private let root: URL
    private var records: [UUID: Conversation] = [:]
    private var selection: UUID?
    private var failure: String?
    private var hasUnreadableFiles = false

    private var indexURL: URL { root.appendingPathComponent("index.json") }
    private var chats: URL { root.appendingPathComponent("conversations", isDirectory: true) }
    private var blobs: URL { root.appendingPathComponent("attachments", isDirectory: true) }

    init(rootDirectory: URL = URL.applicationSupportDirectory
        .appendingPathComponent("Qwen4Conversations", isDirectory: true)) {
        root = rootDirectory
        perform { try restore() }
    }

    var lastError: String? { lock.withLock { failure } }
    var isEmpty: Bool { lock.withLock { records.isEmpty } }

    var activeConversationID: UUID? {
        get { lock.withLock { selection } }
        set {
            perform {
                guard newValue == nil || newValue.flatMap({ records[$0] }) != nil else { return }
                selection = newValue
                try writeIndex()
            }
        }
    }

    // Keep the last good chat and its images until the replacement JSON commits.
    private func perform(_ operation: () throws -> Void) {
        lock.withLock {
            failure = nil
            do { try operation() }
            catch { failure = error.localizedDescription }
        }
    }

    private func chatURL(_ id: UUID) -> URL { chats.appendingPathComponent("\(id.uuidString).json") }
    private func blobURL(_ id: UUID) -> URL { blobs.appendingPathComponent("\(id.uuidString).bin") }

    private func write(_ data: Data, to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
    }

    private func files(in directory: URL, extension suffix: String) throws -> [URL] {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil,
                                                          options: .skipsHiddenFiles)
            .filter { $0.pathExtension == suffix }
    }

    private var index: Index {
        let entries = records.values.map {
            Index.Entry(id: $0.id, title: $0.title, updatedAt: $0.updatedAt, isPinned: $0.isPinned)
        }.sorted { $0.id.uuidString < $1.id.uuidString }
        return Index(schemaVersion: 1, activeConversationID: selection, entries: entries)
    }

    private func writeIndex() throws {
        try write(JSONEncoder().encode(index), to: indexURL)
    }

    private func restore() throws {
        let decoder = JSONDecoder()
        let saved = try? decoder.decode(Index.self, from: Data(contentsOf: indexURL))
        // Conversation files are authoritative even if a crash happened between
        // the two atomic writes and the index is valid but out of date.
        for url in try files(in: chats, extension: "json") {
            guard let id = UUID(uuidString: url.deletingPathExtension().lastPathComponent) else { continue }
            guard var chat = try? decoder.decode(Conversation.self, from: Data(contentsOf: url)), chat.id == id else {
                hasUnreadableFiles = true
                continue
            }
            let interrupted = chat.exchanges.indices.filter { chat.exchanges[$0].inProgress }
            for i in interrupted {
                chat.exchanges[i].inProgress = false
                chat.exchanges[i].stopped = true
            }
            records[chat.id] = chat
            if !interrupted.isEmpty {
                do { try write(JSONEncoder().encode(chat), to: url) }
                catch { failure = error.localizedDescription }
            }
        }
        if saved?.schemaVersion == 1 {
            selection = saved?.activeConversationID.flatMap { records[$0]?.id }
        }
        if saved != index { try writeIndex() }
        try prune()
    }

    static func autoTitle(from prompt: String, hasAttachments: Bool) -> String {
        let title = prompt.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        if title.isEmpty { return hasAttachments ? "Image chat" : "New Chat" }
        if title.count <= 48 { return title }
        return title.prefix(47).trimmingCharacters(in: .whitespaces) + "…"
    }

    func autoTitle(from prompt: String, hasAttachments: Bool) -> String {
        Self.autoTitle(from: prompt, hasAttachments: hasAttachments)
    }

    func allConversations() -> [Conversation] {
        lock.withLock { records.values.sorted(by: Self.ordered) }
    }

    private static func ordered(_ a: Conversation, _ b: Conversation) -> Bool {
        if a.isPinned != b.isPinned { return a.isPinned }
        if a.updatedAt != b.updatedAt { return a.updatedAt > b.updatedAt }
        return a.id.uuidString < b.id.uuidString
    }

    func conversation(id: UUID) -> Conversation? { lock.withLock { records[id] } }

    @discardableResult
    func createConversation(systemPrompt: String = "", effort: Effort = .off) -> Conversation {
        let chat = Conversation(systemPrompt: systemPrompt, effort: effort)
        perform { try save(chat, touch: false, activate: true) }
        return chat
    }

    func saveConversation(_ conversation: Conversation, touchUpdatedAt: Bool = true) {
        perform { try save(conversation, touch: touchUpdatedAt) }
    }

    // The first turn of a new draft and its selection need just one index write.
    func saveActiveConversation(_ chat: Conversation, touchUpdatedAt: Bool) -> Conversation? {
        var saved: Conversation?
        perform {
            try save(chat, touch: touchUpdatedAt, activate: true)
            saved = records[chat.id]
        }
        return saved
    }

    private func save(_ value: Conversation, touch: Bool, activate: Bool = false) throws {
        var chat = value
        if !chat.isTitleCustom {
            let first = chat.exchanges.first
            chat.title = autoTitle(from: first?.prompt ?? "", hasAttachments: first?.attachmentIDs.isEmpty == false)
        }
        if touch { chat.updatedAt = Date() }
        try write(JSONEncoder().encode(chat), to: chatURL(chat.id))
        let old = records.updateValue(chat, forKey: chat.id)
        if activate { selection = chat.id }
        // Once the chat commits, a failure in the recoverable index or cleanup
        // must not make the caller retry a turn or roll back its attachments.
        do {
            try writeIndex()
            if let old { try removeUnreferenced(old.attachments.subtracting(chat.attachments)) }
        } catch {
            failure = error.localizedDescription
        }
    }

    private func update(_ id: UUID, _ change: (inout Conversation) -> Void) {
        perform {
            guard var chat = records[id] else { return }
            change(&chat)
            try save(chat, touch: false)
        }
    }

    func renameConversation(id: UUID, title: String) {
        update(id) {
            $0.title = title.trimmingCharacters(in: .whitespacesAndNewlines)
            $0.isTitleCustom = !$0.title.isEmpty
        }
    }

    func setPinned(id: UUID, isPinned: Bool) {
        update(id) { $0.isPinned = isPinned }
    }

    func togglePin(id: UUID) {
        update(id) { $0.isPinned.toggle() }
    }

    func updateSystemPrompt(id: UUID, systemPrompt: String) {
        update(id) { $0.systemPrompt = systemPrompt }
    }

    func updateEffort(id: UUID, effort: Effort) {
        update(id) { $0.effort = effort }
    }

    func deleteConversation(id: UUID) {
        perform {
            guard let chat = records[id] else { return }
            try FileManager.default.removeItem(at: chatURL(id))
            records[id] = nil
            if selection == id { selection = nil }
            try writeIndex()
            try removeUnreferenced(chat.attachments)
        }
    }

    func deleteAllConversations() {
        perform {
            for url in try files(in: chats, extension: "json") {
                try FileManager.default.removeItem(at: url)
                if let id = UUID(uuidString: url.deletingPathExtension().lastPathComponent) {
                    records[id] = nil
                    if selection == id { selection = nil }
                }
            }
            records.removeAll()
            selection = nil
            hasUnreadableFiles = false
            try writeIndex()
            for url in try files(in: blobs, extension: "bin") {
                try FileManager.default.removeItem(at: url)
            }
        }
    }

    @discardableResult
    func branchConversation(from id: UUID, upToExchangeID: UUID? = nil) -> Conversation? {
        var result: Conversation?
        perform {
            guard let source = records[id] else { return }
            var branch = Conversation(title: source.title + " (Branch)", isTitleCustom: true,
                                      systemPrompt: source.systemPrompt, effort: source.effort)
            var turns = source.exchanges[...]
            if let end = upToExchangeID {
                guard let i = turns.firstIndex(where: { $0.id == end }) else { return }
                turns = turns[...i]
            }
            var copies: [UUID: UUID] = [:]
            do {
                for var turn in turns {
                    turn.id = UUID()
                    turn.attachmentIDs = try turn.attachmentIDs.map { original in
                        if let copy = copies[original] { return copy }
                        let copy = UUID()
                        try write(Data(contentsOf: blobURL(original)), to: blobURL(copy))
                        copies[original] = copy
                        return copy
                    }
                    branch.exchanges.append(turn)
                }
                try save(branch, touch: false, activate: true)
                result = branch
            } catch {
                for copy in copies.values { try? FileManager.default.removeItem(at: blobURL(copy)) }
                throw error
            }
        }
        return result
    }

    @discardableResult
    func truncateConversation(id: UUID, keepingExchangesBefore exchangeID: UUID) -> Conversation? {
        var result: Conversation?
        perform {
            guard var chat = records[id], let i = chat.exchanges.firstIndex(where: { $0.id == exchangeID })
            else { return }
            chat.exchanges.removeSubrange(i...)
            try save(chat, touch: true)
            result = records[id]
        }
        return result
    }

    @discardableResult
    func saveAttachment(_ data: Data, id: UUID = UUID()) throws -> UUID {
        try lock.withLock { try write(data, to: blobURL(id)) }
        return id
    }

    func loadAttachment(id: UUID) -> Data? { try? Data(contentsOf: blobURL(id)) }

    func deleteAttachment(id: UUID) {
        perform { try removeBlob(id) }
    }

    private func removeBlob(_ id: UUID) throws {
        let url = blobURL(id)
        if FileManager.default.fileExists(atPath: url.path) { try FileManager.default.removeItem(at: url) }
    }

    private var referenced: Set<UUID> {
        records.values.reduce(into: Set<UUID>()) { $0.formUnion($1.attachments) }
    }

    private func removeUnreferenced(_ candidates: Set<UUID>) throws {
        guard !candidates.isEmpty, !hasUnreadableFiles else { return }
        for id in candidates.subtracting(referenced) { try removeBlob(id) }
    }

    private func prune() throws {
        // An unreadable file might still own an image. Keep it for recovery.
        guard !hasUnreadableFiles else { return }
        let used = referenced
        for url in try files(in: blobs, extension: "bin") {
            if let id = UUID(uuidString: url.deletingPathExtension().lastPathComponent), !used.contains(id) {
                try FileManager.default.removeItem(at: url)
            }
        }
    }

    func pruneOrphanAttachments() { perform { try prune() } }

    func search(query: String) -> [ConversationSearchResult] {
        let needle = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !needle.isEmpty else { return [] }
        return allConversations().compactMap { chat in
            func match(_ text: String, _ source: SearchMatchSource) -> ConversationSearchResult? {
                guard let range = text.range(of: needle, options: [.caseInsensitive, .diacriticInsensitive])
                else { return nil }
                let start = text.index(range.lowerBound, offsetBy: -36, limitedBy: text.startIndex) ?? text.startIndex
                let end = text.index(start, offsetBy: 120, limitedBy: text.endIndex) ?? text.endIndex
                let excerpt = text[start..<end].split(whereSeparator: \.isWhitespace).joined(separator: " ")
                let snippet = (start == text.startIndex ? "" : "…") + excerpt + (end == text.endIndex ? "" : "…")
                return ConversationSearchResult(conversation: chat, matchSource: source, snippet: snippet)
            }
            if let title = match(chat.title, .title) { return title }
            for turn in chat.exchanges.reversed() {
                if let hit = match(turn.prompt, .prompt) ?? match(turn.answer, .answer) ?? match(turn.thinking, .thinking) {
                    return hit
                }
            }
            return nil
        }
    }

    static func groupConversations(_ conversations: [Conversation], now: Date = Date(),
                                   calendar: Calendar = .current) -> [HistorySection] {
        let today = calendar.startOfDay(for: now)
        let week = calendar.date(byAdding: .day, value: -7, to: today) ?? today
        let groups = Dictionary(grouping: conversations.sorted(by: ordered)) { chat -> HistoryGroupKind in
            if chat.isPinned { return .pinned }
            if chat.updatedAt >= today { return .today }
            return chat.updatedAt >= week ? .previous7Days : .older
        }
        return HistoryGroupKind.allCases.compactMap { kind in
            groups[kind].map { HistorySection(kind: kind, conversations: $0) }
        }
    }

    static func exportMarkdown(for conversation: Conversation, includeThinking: Bool = true) -> String {
        var parts = ["# \(conversation.title)"]
        if !conversation.systemPrompt.isEmpty {
            parts += ["## System Prompt", conversation.systemPrompt]
        }
        for turn in conversation.exchanges {
            parts.append("## User")
            if !turn.prompt.isEmpty { parts.append(turn.prompt) }
            if !turn.attachmentIDs.isEmpty {
                let count = turn.attachmentIDs.count
                parts.append(count == 1 ? "_1 image attached_" : "_\(count) images attached_")
            }
            parts.append("## Assistant")
            if includeThinking && !turn.thinking.isEmpty {
                parts.append("<details>\n<summary>Thinking · \(turn.effort.label)</summary>\n\n\(turn.thinking)\n\n</details>")
            }
            if turn.hasAnswer { parts.append(turn.answer) }
            if turn.stopped { parts.append("_Stopped_") }
            else if turn.hitLimit { parts.append("_Reply limit reached_") }
        }
        return parts.joined(separator: "\n\n") + "\n"
    }
}

// MARK: - Streaming Markdown

struct MarkdownNumberedItem: Equatable, Sendable {
    let number: Int
    let text: String
}

enum MarkdownBlock: Equatable, Sendable {
    case paragraph(String)
    case heading(level: Int, text: String)
    case bulletList([String])
    case numberedList([MarkdownNumberedItem])
    case codeBlock(language: String?, code: String)
}

struct MarkdownParser: Sendable {
    struct IncrementalState: Equatable, Sendable {
        fileprivate var previous = ""
        fileprivate var lineStart = 0
        fileprivate var scanner = Scanner()
    }

    static func parse(_ text: String) -> [MarkdownBlock] {
        var state = IncrementalState()
        return parseIncremental(state: &state, fullText: text)
    }

    static func parseIncremental(state: inout IncrementalState, fullText: String) -> [MarkdownBlock] {
        // Compare bytes: a combining mark can change the last grapheme, and
        // canonically equivalent Swift strings can have different byte offsets.
        if !fullText.utf8.starts(with: state.previous.utf8) { state = IncrementalState() }
        var start = fullText.utf8.index(fullText.startIndex, offsetBy: state.lineStart)
        var i = start
        while i < fullText.endIndex {
            let c = fullText[i]
            let next = fullText.index(after: i)
            if c.isNewline {
                // A trailing CR may still become the first half of CRLF.
                if c == "\r" && next == fullText.endIndex { break }
                state.scanner.consume(fullText[start..<i])
                start = next
            }
            i = next
        }
        state.previous = fullText
        state.lineStart = fullText.utf8.distance(from: fullText.startIndex, to: start)

        // Only newline-terminated lines are committed. A partial marker such as
        // "1" or "``" can still change the block before it as more tokens arrive.
        var preview = state.scanner
        if start < fullText.endIndex { preview.consume(fullText[start..<i]) }
        preview.flush()
        return preview.blocks
    }

    fileprivate struct Scanner: Equatable, Sendable {
        var blocks: [MarkdownBlock] = []
        private var lines: [String] = []
        private var items: [String] = []
        private var numbers: [Int] = []
        private var fence: Character?
        private var width = 0
        private var language: String?

        mutating func flush() {
            if fence != nil {
                blocks.append(.codeBlock(language: language, code: lines.joined(separator: "\n")))
                fence = nil
                language = nil
            } else if !lines.isEmpty {
                blocks.append(.paragraph(lines.joined(separator: "\n")))
            } else if !numbers.isEmpty {
                blocks.append(.numberedList(zip(numbers, items).map(MarkdownNumberedItem.init)))
            } else if !items.isEmpty {
                blocks.append(.bulletList(items))
            }
            lines.removeAll()
            items.removeAll()
            numbers.removeAll()
        }

        mutating func consume(_ raw: Substring) {
            let line = raw.drop(while: \.isWhitespace)
            if let fence {
                let run = line.prefix(while: { $0 == fence })
                if run.count >= width && line[run.endIndex...].allSatisfy(\.isWhitespace) {
                    flush()
                } else {
                    lines.append(String(raw))
                }
                return
            }
            guard let first = line.first else { flush(); return }
            if first == "`" || first == "~" {
                let run = line.prefix(while: { $0 == first })
                if run.count >= 3 {
                    flush()
                    fence = first
                    width = run.count
                    let info = line[run.endIndex...].drop(while: \.isWhitespace).prefix(while: { !$0.isWhitespace })
                    language = info.isEmpty ? nil : String(info)
                    return
                }
            }
            if first == "#" {
                let markers = line.prefix(while: { $0 == "#" })
                let rest = line[markers.endIndex...]
                if markers.count <= 6 && (rest.isEmpty || rest.first?.isWhitespace == true) {
                    flush()
                    var title = rest.drop(while: \.isWhitespace)
                    while title.last?.isWhitespace == true { title.removeLast() }
                    // Closing ATX markers need a separating space. Keep "C#".
                    var body = title
                    while body.last == "#" { body.removeLast() }
                    if body.isEmpty || body.last?.isWhitespace == true {
                        while body.last?.isWhitespace == true { body.removeLast() }
                        title = body
                    }
                    blocks.append(.heading(level: markers.count, text: String(title)))
                    return
                }
            }
            if first == "-" || first == "+" || first == "*" {
                let rest = line.dropFirst()
                if rest.first?.isWhitespace == true || rest.isEmpty {
                    if items.isEmpty || !numbers.isEmpty { flush() }
                    items.append(String(rest.drop(while: \.isWhitespace)))
                    return
                }
            }
            if first.isNumber {
                let digits = line.prefix(while: \.isNumber)
                let rest = line[digits.endIndex...]
                if let marker = rest.first, marker == "." || marker == ")",
                   rest.dropFirst().first?.isWhitespace ?? true, let number = Int(digits) {
                    if numbers.isEmpty { flush() }
                    let body = rest.dropFirst().drop(while: \.isWhitespace)
                    numbers.append(number)
                    items.append(String(body))
                    return
                }
            }
            if !items.isEmpty {
                items[items.count - 1].append("\n" + line)
            } else {
                lines.append(String(raw))
            }
        }
    }
}
