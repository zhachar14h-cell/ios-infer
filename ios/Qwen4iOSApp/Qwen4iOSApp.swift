import Combine
import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

@main
struct Qwen4iOSApp: App {
    @StateObject private var session = Session()
    @Environment(\.scenePhase) private var phase

    var body: some Scene {
        WindowGroup {
            TabView(selection: $session.tab) {
                ChatView().tabItem { Label("Chat", systemImage: "bubble.left.and.bubble.right") }.tag(0)
                TelemetryView().tabItem { Label("Telemetry", systemImage: "waveform.path.ecg") }.tag(1)
                ModelsView().tabItem { Label("Models", systemImage: "externaldrive") }.tag(2)
            }
            .environmentObject(session)
            .tint(.indigo)
            .alert("Qwen4", isPresented: Binding(get: { session.problem != nil },
                                                set: { if !$0 { session.problem = nil } })) {
                Button("OK") { session.problem = nil }
            } message: {
                Text(session.problem ?? "")
            }
            .onChange(of: phase) { _, phase in
                if phase == .inactive { session.saveSnapshot() }
                else if phase == .background { session.suspend() }
            }
            .task(id: phase) {
                guard phase == .active else { return }
                session.inspect()
                while !Task.isCancelled {
                    session.refreshVitals()
                    do { try await Task.sleep(for: .seconds(2)) } catch { break }
                }
            }
        }
    }
}

// MARK: - Stage C input adapters
@MainActor
protocol MultimodalBridgeAdapter {
    func visionReady(for inspection: Q4ModelInspection?) -> Bool
    func generate(engine: Q4EngineBridge, turns: [Q4ChatTurn], turnAttachments: [[Data]],
                  prompt: String, promptImages: [Data], systemPrompt: String, options: Q4GenerationOptions,
                  progress: @escaping Q4TurnProgress, completion: @escaping Q4Completion)
}

struct StageCMultimodalBridgeAdapter: MultimodalBridgeAdapter {
    func visionReady(for inspection: Q4ModelInspection?) -> Bool { inspection?.visionReady == true }

    func generate(engine: Q4EngineBridge, turns: [Q4ChatTurn], turnAttachments: [[Data]],
                  prompt: String, promptImages: [Data], systemPrompt: String, options: Q4GenerationOptions,
                  progress: @escaping Q4TurnProgress, completion: @escaping Q4Completion) {
        options.systemPrompt = systemPrompt.isEmpty ? nil : systemPrompt
        func text(_ user: String, images: [Data]) -> String {
            user.isEmpty && images.isEmpty ? "[Image unavailable in text-only mode]" : user
        }
        let history = turns.enumerated().map { index, turn in
            let imgs = index < turnAttachments.count ? turnAttachments[index] : []
            return Q4ChatTurn(user: text(turn.user, images: imgs), assistant: turn.assistant,
                              reasoning: turn.reasoning, images: imgs)
        }
        let currentPrompt = text(prompt, images: promptImages)
        engine.generate(turns: history, prompt: currentPrompt, images: promptImages,
                        options: options, progress: progress, completion: completion)
    }
}

private extension ReplyMetrics {
    init(_ stats: Q4TelemetrySnapshot) {
        self.init(decodeTokPerSec: stats.decodeTokPerSec.isFinite ? stats.decodeTokPerSec : 0,
                  accepted: stats.accepted, depth: stats.depth, reusedTokens: stats.reusedTokens)
    }
}

private struct PendingImage: Identifiable, Sendable {
    let id = UUID()
    let data: Data

    static func jpeg(from data: Data) async -> PendingImage? {
        await Task.detached(priority: .userInitiated) {
            guard let image = UIImage(data: data) else { return nil }
            let resized: UIImage
            if max(image.size.width * image.scale, image.size.height * image.scale) > 2048 {
                resized = image.preparingThumbnail(of: CGSize(width: 2048, height: 2048)) ?? image
            } else {
                resized = image
            }
            return resized.jpegData(compressionQuality: 0.82).map(PendingImage.init(data:))
        }.value
    }
}

private enum ContextWindow: UInt32, CaseIterable {
    case k8 = 8192, k32 = 32768, k64 = 65536, k128 = 131072
}

private enum BenchmarkMode: String, CaseIterable {
    case realisticChat = "Realistic Chat"
    case syntheticRoofline = "Synthetic Roofline"
}

private struct TurnSummary: Decodable, Identifiable, Sendable {
    struct Telemetry: Decodable, Sendable {
        struct Phase: Decodable, Sendable {
            let tokS: Double
        }
        let prefill, decode: Phase
    }

    let id, label: String
    let ttftMs: Double
    let reusedTokens: UInt64
    let telemetry: Telemetry
}

private struct ChatBenchmarkReport: Decodable, Sendable {
    let wallSeconds: Double
    let turns: [TurnSummary]

    static func read(_ url: URL) throws -> Self {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(Self.self, from: Data(contentsOf: url))
    }
}

private struct Settings {
    var context = ContextWindow.k32
    var reusePrefix = true
    var depth = 2
    var prefetch = true
    var limit = 512
    var effort = Effort.off {
        didSet {
            if oldValue == .off && effort != .off && limit < 1024 { limit = 1024 }
        }
    }
    var preserveThinking = true

    func options() -> Q4GenerationOptions {
        let value = Q4GenerationOptions()
        let thinking = effort != .off
        value.contextLength = context.rawValue
        value.reusePrefix = reusePrefix
        value.depth = UInt32(depth)
        value.prefetch = prefetch
        value.greedy = false
        // Official Qwen4 presets (min_p=0.0 and repetition_penalty=1.0 are engine defaults/no-ops).
        value.temperature = thinking ? 1.0 : 0.7
        value.topP = thinking ? 0.95 : 0.80
        value.topK = 20
        value.presencePenalty = thinking ? 0.0 : 1.5
        value.maxTokens = UInt32(limit)
        value.reasoningEffort = effort.rawValue
        value.preserveThinking = preserveThinking
        value.seed = .random(in: .min ... .max)
        return value
    }
}

@MainActor
private final class Session: ObservableObject {
    enum Activity { case idle, loading, unloading, clearing, replying, benchmarking }
    private let engine = Q4EngineBridge()
    static let defaultFolder = "qwen4-35b-a3b-ios"
    @Published var tab = 0
    private let store: ConversationStore
    private let multimodal: any MultimodalBridgeAdapter
    private let thumbnails = NSCache<NSUUID, UIImage>()
    private var promptChanged = false
    @Published var settings = Settings() {
        didSet {
            if settings.effort != chat.effort {
                chat.effort = settings.effort
                saveSnapshot()
            }
        }
    }
    @Published private(set) var chat: Conversation
    @Published private(set) var historyRevision = 0
    @Published var draft = ""
    @Published var pendingImages: [PendingImage] = []
    @Published var problem: String?
    @Published private(set) var activity = Activity.idle
    @Published private(set) var stopping = false
    @Published private(set) var loaded = false
    @Published private(set) var folder = UserDefaults.standard.string(forKey: "modelFolder") ?? defaultFolder
    @Published private(set) var inspection: Q4ModelInspection?
    @Published private(set) var stats: Q4TelemetrySnapshot?
    @Published var benchmarkMode = BenchmarkMode.realisticChat
    @Published private(set) var benchmarkStage = ""
    @Published private(set) var chatBenchmarkReport: ChatBenchmarkReport?
    @Published private(set) var report: URL?
    var idle: Bool { activity == .idle }
    var running: Bool { activity == .replying || activity == .benchmarking }
    var ready: Bool { inspection?.ready == true }
    var directory: URL { URL.documentsDirectory.appendingPathComponent(folder, isDirectory: true) }

    var history: [Exchange] { chat.exchanges }
    var visionReady: Bool { multimodal.visionReady(for: inspection) }
    var canReply: Bool { idle && loaded }
    var canSend: Bool {
        canReply && (!draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !pendingImages.isEmpty)
    }

    private static var defaultPrompt: String {
        UserDefaults.standard.string(forKey: "defaultSystemPrompt") ?? ""
    }

    init(store: ConversationStore = ConversationStore(),
         multimodal: any MultimodalBridgeAdapter = StageCMultimodalBridgeAdapter()) {
        self.store = store
        self.multimodal = multimodal
        let restored = store.activeConversationID.flatMap { store.conversation(id: $0) }
        chat = restored ?? Conversation(systemPrompt: Self.defaultPrompt)
        settings.effort = chat.effort
        thumbnails.countLimit = 60
        problem = store.lastError
    }

    func inspect() {
        guard idle else { return }
        let url = directory
        engine.inspect(folder: url) { [weak self] result in
            guard let self, self.directory == url else { return }
            self.inspection = result
        }
    }

    func switchFolder(_ name: String) {
        let name = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard idle, !loaded else { return }
        guard !name.isEmpty, !name.hasPrefix("."), !name.contains("/"), !name.contains("\0") else {
            problem = "Enter a single folder name inside Documents."
            return
        }
        folder = name
        UserDefaults.standard.set(name, forKey: "modelFolder")
        inspection = nil
        clearBenchmark()
        inspect()
    }

    func refreshVitals() {
        guard idle else { return }
        engine.readTelemetry { [weak self] value in
            guard let self, self.idle else { return }
            self.stats = value
        }
    }

    func load() {
        guard idle, !loaded, ready else { return }
        activity = .loading
        engine.load(folder: directory) { [weak self] error in
            guard let self else { return }
            self.loaded = error == nil
            self.activity = .idle
            if error == nil { self.inspect() }
            self.problem = (error as? CocoaError)?.code == .userCancelled ? nil : error?.localizedDescription
            self.refreshVitals()
        }
    }

    func unload() {
        guard idle, loaded else { return }
        clearBenchmark()
        activity = .unloading
        engine.unload { [weak self] in
            guard let self else { return }
            self.loaded = false
            self.activity = .idle
            self.stats = nil
            self.refreshVitals()
            self.inspect()
        }
    }

    // MARK: - Conversation lifecycle

    private func checkStore() {
        historyRevision += 1
        if let message = store.lastError {
            problem = "Couldn’t update chat history. \(message)"
        }
    }

    @discardableResult
    private func persist(_ value: Conversation, touch: Bool = true) -> Bool {
        let saved = store.saveActiveConversation(value, touchUpdatedAt: touch)
        checkStore()
        guard let saved else { return false }
        chat = saved
        return true
    }

    var hasSavedChats: Bool { !store.isEmpty }

    func historySections(matching query: String) async -> ([HistorySection], [UUID: ConversationSearchResult]) {
        let store = store
        return await Task.detached(priority: .userInitiated) {
            if query.isEmpty {
                return (ConversationStore.groupConversations(store.allConversations()), [:])
            }
            let results = store.search(query: query)
            let matches = Dictionary(uniqueKeysWithValues: results.map { ($0.id, $0) })
            return (ConversationStore.groupConversations(results.map(\.conversation)), matches)
        }.value
    }

    func saveSystemPrompt(_ prompt: String) {
        guard idle, prompt != chat.systemPrompt else { return }
        var updated = chat
        updated.systemPrompt = prompt
        // Save on every edit, but reset the KV cache only once before the next reply.
        if persist(updated, touch: false) { promptChanged = true }
    }

    func saveDefaultPrompt() {
        UserDefaults.standard.set(chat.systemPrompt, forKey: "defaultSystemPrompt")
    }

    func rename(_ id: UUID, to title: String) {
        guard idle else { return }
        store.renameConversation(id: id, title: title)
        checkStore()
        if chat.id == id, let saved = store.conversation(id: id) { chat = saved }
    }

    func togglePin(_ id: UUID) {
        guard idle else { return }
        store.togglePin(id: id)
        checkStore()
        if chat.id == id, let saved = store.conversation(id: id) { chat = saved }
    }

    func select(_ id: UUID) {
        guard idle, let selected = store.conversation(id: id) else { return }
        activate(selected)
    }

    func newChat() {
        guard idle else { return }
        activate(nil)
    }

    func branch(_ id: UUID, through turnID: UUID? = nil) {
        guard idle else { return }
        let copy = store.branchConversation(from: id, upToExchangeID: turnID)
        checkStore()
        if let copy { activate(copy) }
    }

    func delete(_ id: UUID) {
        guard idle else { return }
        store.deleteConversation(id: id)
        checkStore()
        if id == chat.id, store.conversation(id: id) == nil { activate(nil) }
    }

    func deleteAll() {
        guard idle else { return }
        store.deleteAllConversations()
        checkStore()
        guard store.conversation(id: chat.id) == nil else { return }
        thumbnails.removeAllObjects()
        activate(nil)
    }

    private func activate(_ selected: Conversation?) {
        guard idle else { return }
        draft = ""
        pendingImages = []
        chat = selected ?? Conversation(systemPrompt: Self.defaultPrompt, effort: settings.effort)
        settings.effort = chat.effort
        if store.activeConversationID != selected?.id {
            store.activeConversationID = selected?.id
            checkStore()
        }
        clearContext()
    }

    private func clearContext() {
        promptChanged = false
        activity = .clearing
        engine.clearContext { [weak self] in
            guard let self else { return }
            self.activity = .idle
            self.refreshVitals()
        }
    }

    func saveSnapshot() {
        if store.conversation(id: chat.id) != nil { persist(chat, touch: false) }
    }

    func suspend() {
        stop()
        saveSnapshot()
    }

    func stop() {
        guard running, !stopping else { return }
        stopping = true
        engine.cancel()
        if activity == .replying, let i = history.indices.last {
            chat.exchanges[i].stopped = true
            chat.exchanges[i].inProgress = false
            persist(chat)
        }
    }

    // MARK: - Images

    func thumbnail(id: UUID, pending: Data?) async -> UIImage? {
        if let cached = thumbnails.object(forKey: id as NSUUID) { return cached }
        let store = store
        let image = await Task.detached(priority: .utility) { () -> UIImage? in
            guard let bytes = pending ?? store.loadAttachment(id: id) else { return nil }
            return UIImage(data: bytes)?.preparingThumbnail(of: CGSize(width: 480, height: 480))
        }.value
        if let image { thumbnails.setObject(image, forKey: id as NSUUID) }
        return image
    }

    // MARK: - Reply generation

    func send() {
        guard canSend else { return }
        let prompt = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        do {
            for image in pendingImages { try store.saveAttachment(image.data, id: image.id) }
        } catch {
            store.pruneOrphanAttachments()
            problem = "Couldn’t save the images. \(error.localizedDescription)"
            return
        }
        if submit(prompt, images: pendingImages.map(\.id), replacing: nil) {
            draft = ""
            pendingImages = []
        } else {
            store.pruneOrphanAttachments()
        }
    }

    func resend(_ turnID: UUID, editedPrompt: String? = nil) {
        guard canReply, let i = history.firstIndex(where: { $0.id == turnID }) else { return }
        let turn = history[i]
        let prompt = editedPrompt?.trimmingCharacters(in: .whitespacesAndNewlines) ?? turn.prompt
        guard !prompt.isEmpty || !turn.attachmentIDs.isEmpty else { return }
        let regenerate = i == history.count - 1 && editedPrompt == nil
        _ = submit(prompt, images: turn.attachmentIDs, replacing: i, regeneratingLast: regenerate)
    }

    private func submit(_ prompt: String, images: [UUID], replacing index: Int?,
                        regeneratingLast: Bool = false) -> Bool {
        guard canReply else { return false }
        let turn = Exchange(prompt: prompt, effort: settings.effort, isThinking: settings.effort != .off,
                            inProgress: true, attachmentIDs: images)
        var next = chat
        // Truncate and replace in one write. Images on the edited turn remain
        // referenced throughout, while the removed suffix is garbage collected.
        if let index { next.exchanges.removeSubrange(index...) }
        next.exchanges.append(turn)
        guard persist(next) else { return false }
        activity = .replying
        if (index != nil && !regeneratingLast) || promptChanged {
            promptChanged = false
            engine.clearContext { [weak self] in self?.prepareReply(to: turn) }
        } else {
            prepareReply(to: turn)
        }
        return true
    }

    private func prepareReply(to turn: Exchange) {
        guard !stopping else {
            finish(nil)
            return
        }
        let prior = history.dropLast().filter(\.hasAnswer)
        let ids = prior.map(\.attachmentIDs) + [turn.attachmentIDs]
        guard visionReady && ids.contains(where: { !$0.isEmpty }) else {
            generate(turn, prior: prior, attachments: Array(repeating: [], count: ids.count))
            return
        }
        let store = store
        Task {
            let images = await Task.detached(priority: .userInitiated) {
                ids.map { $0.compactMap { store.loadAttachment(id: $0) } }
            }.value
            guard !stopping else {
                finish(nil)
                return
            }
            generate(turn, prior: prior, attachments: images)
        }
    }

    private func generate(_ turn: Exchange, prior: [Exchange], attachments: [[Data]]) {
        let turns = prior.map { Q4ChatTurn(user: $0.prompt, assistant: $0.answer, reasoning: $0.thinking) }
        let limit = UInt64(settings.limit)
        multimodal.generate(engine: engine, turns: turns, turnAttachments: Array(attachments.dropLast()),
                            prompt: turn.prompt, promptImages: attachments.last ?? [], systemPrompt: chat.systemPrompt,
                            options: settings.options()) { [weak self] token, delta, thinking, snapshot in
            guard let self, !self.stopping, let i = self.history.indices.last, self.history[i].id == turn.id else { return }
            self.stats = snapshot
            var reply = self.history[i]
            reply.metrics = ReplyMetrics(snapshot)
            if token != nil {
                reply.isThinking = thinking
                if thinking { reply.thinking.append(delta) }
                else { reply.answer.append(delta) }
            }
            self.chat.exchanges[i] = reply
        } completion: { [weak self] snapshot, _, cancelled, error in
            guard let self else { return }
            if let i = self.history.indices.last, self.history[i].id == turn.id {
                if let snapshot {
                    self.stats = snapshot
                    self.chat.exchanges[i].metrics = ReplyMetrics(snapshot)
                }
                self.chat.exchanges[i].stopped = self.stopping || cancelled || error != nil
                self.chat.exchanges[i].hitLimit = snapshot?.emitted == limit
                self.chat.exchanges[i].inProgress = false
                self.persist(self.chat)
            } else if let snapshot {
                self.stats = snapshot
            }
            self.finish(error)
        }
    }

    private func clearBenchmark() {
        report = nil
        chatBenchmarkReport = nil
        benchmarkStage = ""
    }

    private func readChatReport(_ url: URL) {
        Task {
            let result = await Task.detached(priority: .userInitiated) {
                Result { try ChatBenchmarkReport.read(url) }
            }.value
            guard report == url else { return }
            do { chatBenchmarkReport = try result.get() }
            catch { problem = "Couldn’t read the chat benchmark. \(error.localizedDescription)" }
        }
    }

    func benchmark() {
        guard idle, loaded else { return }
        clearBenchmark()
        activity = .benchmarking
        let mode = benchmarkMode
        let progress: Q4Progress = { [weak self] _, stage, value in
            guard let self, !self.stopping else { return }
            self.stats = value
            if self.benchmarkStage != stage { self.benchmarkStage = stage }
        }
        let completion: Q4Completion = { [weak self] snapshot, url, cancelled, error in
            guard let self else { return }
            self.benchmarkStage = ""
            if let snapshot { self.stats = snapshot }
            if !cancelled, let url {
                self.report = url
                if mode == .realisticChat { self.readChatReport(url) }
            }
            self.finish(error)
        }
        switch mode {
        case .realisticChat:
            engine.chatBenchmark(documents: .documentsDirectory, progress: progress, completion: completion)
        case .syntheticRoofline:
            engine.benchmark(documents: .documentsDirectory, progress: progress, completion: completion)
        }
    }

    private func finish(_ error: Error?) {
        activity = .idle
        stopping = false
        if let error { problem = error.localizedDescription }
    }
}

private func number(_ value: Double?, digits: Int = 1) -> String {
    guard let value, value.isFinite else { return "—" }
    return value.formatted(.number.precision(.fractionLength(digits)))
}

private struct StopButton: View {
    @EnvironmentObject var session: Session
    var body: some View {
        Button(role: .destructive, action: session.stop) {
            Label(session.stopping ? "Stopping…" : "Stop", systemImage: "stop.fill")
        }
        .buttonStyle(.bordered)
        .disabled(session.stopping)
    }
}

private struct EffortPicker: View {
    @Binding var effort: Effort

    var body: some View {
        Picker("Reasoning effort", selection: $effort) {
            ForEach(Effort.allCases) { level in Text(level.label).tag(level) }
        }
    }
}

// MARK: - Markdown sharing and rendering

private enum MarkdownExport: Transferable {
    case chat(Conversation)
    case reply(Exchange)

    private var filename: String {
        switch self {
        case .chat(let chat): "Qwen4-\(chat.id.uuidString.prefix(8)).md"
        case .reply(let turn): "Reply-\(turn.id.uuidString.prefix(8)).md"
        }
    }

    static var transferRepresentation: some TransferRepresentation {
        DataRepresentation(exportedContentType: UTType(filenameExtension: "md") ?? .plainText) { file in
            switch file {
            case .chat(let chat): Data(ConversationStore.exportMarkdown(for: chat).utf8)
            case .reply(let turn): Data(turn.answer.utf8)
            }
        }
        .suggestedFileName { $0.filename }
    }
}

private struct ChatExportLink: View {
    let chat: Conversation

    var body: some View {
        ShareLink(item: MarkdownExport.chat(chat), preview: SharePreview(chat.title)) {
            Label("Export Markdown", systemImage: "square.and.arrow.up")
        }
    }
}

private struct CopyButton: View {
    let text: String
    var label = "Copy"
    @State private var copied = false

    var body: some View {
        Button {
            UIPasteboard.general.string = text
            copied = true
        } label: {
            Label(copied ? "Copied" : label, systemImage: copied ? "checkmark" : "doc.on.doc")
                .contentTransition(.symbolEffect(.replace))
        }
        .disabled(text.isEmpty)
        .task(id: copied) {
            guard copied else { return }
            do { try await Task.sleep(for: .seconds(1.4)) } catch { return }
            copied = false
        }
    }
}

private struct MarkdownView: View {
    let text: String
    @State private var parser = MarkdownParser.IncrementalState()
    @State private var blocks: [MarkdownBlock] = []

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            ForEach(blocks.indices, id: \.self) { i in
                MarkdownBlockView(block: blocks[i]).equatable()
            }
        }
        .onChange(of: text, initial: true) { _, value in
            blocks = MarkdownParser.parseIncremental(state: &parser, fullText: value)
        }
    }
}

private struct MarkdownBlockView: View, Equatable {
    let block: MarkdownBlock

    var body: some View {
        switch block {
        case .paragraph(let text):
            inline(text)
        case .heading(let level, let text):
            inline(text)
                .font(level == 1 ? .title2 : level == 2 ? .title3 : .headline)
                .fontWeight(.semibold).padding(.top, 4)
        case .bulletList(let items):
            VStack(alignment: .leading, spacing: 6) {
                ForEach(items.indices, id: \.self) { i in listRow("•", items[i]) }
            }
        case .numberedList(let items):
            VStack(alignment: .leading, spacing: 6) {
                ForEach(items.indices, id: \.self) { i in listRow("\(items[i].number).", items[i].text) }
            }
        case .codeBlock(let language, let code):
            VStack(spacing: 0) {
                HStack {
                    Text(language ?? "Code").font(.caption.monospaced().weight(.medium))
                    Spacer()
                    CopyButton(text: code, label: "Copy code").font(.caption.weight(.medium))
                }
                .padding(.horizontal, 12).padding(.vertical, 10)
                .background(.quaternary)
                ScrollView(.horizontal) {
                    Text(verbatim: code)
                        .font(.callout.monospaced()).lineSpacing(3)
                        .fixedSize(horizontal: true, vertical: true)
                        .textSelection(.enabled).padding(12)
                }
            }
            .background(Color(uiColor: .secondarySystemBackground))
            .clipShape(RoundedRectangle(cornerRadius: 14))
        }
    }

    private func listRow(_ marker: String, _ text: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 9) {
            Text(marker).fontWeight(.medium).foregroundStyle(.secondary)
            inline(text)
        }
    }

    private func inline(_ source: String) -> some View {
        let value = try? AttributedString(markdown: source, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace))
        return Text(value ?? AttributedString(source)).lineSpacing(3).textSelection(.enabled)
    }
}

// MARK: - Messages

private struct AttachmentThumbnail: View {
    let id: UUID
    var pending: Data?
    var size: CGFloat = 104
    var cornerRadius: CGFloat = 12
    @EnvironmentObject private var session: Session
    @State private var image: UIImage?

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
        Color.clear
            .frame(width: size, height: size)
            .overlay {
                if let image {
                    Image(uiImage: image).resizable().scaledToFill()
                } else {
                    Image(systemName: "photo").foregroundStyle(.secondary)
                }
            }
            .clipped()
            .background(.quaternary)
            .clipShape(shape)
            .contentShape(shape)
            .accessibilityLabel("Attached image")
            .task(id: id) { image = await session.thumbnail(id: id, pending: pending) }
    }
}

private struct UserAttachmentGrid: View {
    let ids: [UUID]

    var body: some View {
        switch ids.count {
        case 0:
            EmptyView()
        case 1:
            AttachmentThumbnail(id: ids[0], size: 160, cornerRadius: 16)
        case 2:
            HStack(spacing: 8) {
                ForEach(ids, id: \.self) { id in
                    AttachmentThumbnail(id: id, size: 112, cornerRadius: 14)
                }
            }
        case 3:
            HStack(spacing: 8) {
                ForEach(ids, id: \.self) { id in
                    AttachmentThumbnail(id: id, size: 92, cornerRadius: 12)
                }
            }
        default:
            let rows = stride(from: 0, to: ids.count, by: 2).map {
                Array(ids[$0..<min($0 + 2, ids.count)])
            }
            VStack(alignment: .trailing, spacing: 8) {
                ForEach(rows.indices, id: \.self) { row in
                    HStack(spacing: 8) {
                        ForEach(rows[row], id: \.self) { id in
                            AttachmentThumbnail(id: id, size: 112, cornerRadius: 14)
                        }
                    }
                }
            }
        }
    }
}

private struct UserMessage: View {
    let turn: Exchange
    @EnvironmentObject private var session: Session
    @State private var editing = false

    var body: some View {
        VStack(alignment: .trailing, spacing: 5) {
            VStack(alignment: .trailing, spacing: 8) {
                if !turn.attachmentIDs.isEmpty {
                    UserAttachmentGrid(ids: turn.attachmentIDs)
                }
                if !turn.prompt.isEmpty {
                    Text(verbatim: turn.prompt)
                        .textSelection(.enabled).padding(.horizontal, 15).padding(.vertical, 11)
                        .background(.indigo.opacity(0.13), in: RoundedRectangle(cornerRadius: 19))
                }
            }
            .contextMenu { actions }
            HStack(spacing: 18) { actions }
                .labelStyle(.iconOnly).font(.subheadline).foregroundStyle(.secondary)
                .buttonStyle(.borderless).padding(.horizontal, 4).padding(.vertical, 5)
        }
        .frame(maxWidth: .infinity, alignment: .trailing)
        .padding(.leading, 36)
        .sheet(isPresented: $editing) { EditPromptView(turn: turn) }
    }

    @ViewBuilder private var actions: some View {
        CopyButton(text: turn.prompt)
        Button("Edit & Resend", systemImage: "pencil") { editing = true }
            .disabled(!session.canReply)
    }
}

private struct EditPromptView: View {
    let turn: Exchange
    @State private var prompt: String
    @EnvironmentObject private var session: Session
    @Environment(\.dismiss) private var dismiss

    init(turn: Exchange) {
        self.turn = turn
        _prompt = State(initialValue: turn.prompt)
    }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextEditor(text: $prompt).frame(minHeight: 140)
                    if !turn.attachmentIDs.isEmpty {
                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 8) {
                                ForEach(turn.attachmentIDs, id: \.self) { id in AttachmentThumbnail(id: id, size: 72) }
                            }
                            .padding(.vertical, 2)
                        }
                        .frame(height: 76)
                    }
                } footer: {
                    Text("Resending replaces this reply and removes any later messages. Attached images stay with this message.")
                }
            }
            .navigationTitle("Edit message")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Resend") {
                        session.resend(turn.id, editedPrompt: prompt)
                        dismiss()
                    }
                    .disabled(!session.canReply ||
                              (prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && turn.attachmentIDs.isEmpty))
                }
            }
        }
    }
}

private struct ReplyView: View {
    let turn: Exchange
    let replying: Bool
    @EnvironmentObject private var session: Session
    @State private var expanded = false
    @State private var confirmingRegeneration = false

    private var thinking: Bool { replying && turn.isThinking }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("Qwen4", systemImage: "cpu").font(.caption.bold()).foregroundStyle(.secondary)
            if !turn.thinking.isEmpty || thinking { reasoning }
            if turn.hasAnswer {
                MarkdownView(text: turn.answer)
            } else if replying {
                if !thinking { ProgressView().controlSize(.small) }
            } else {
                Text(emptyReply).font(.caption).foregroundStyle(.secondary)
            }
            if let stats = turn.metrics {
                let cached = stats.reusedTokens > 0 ? " · \(stats.reusedTokens.formatted()) cached" : ""
                Text("\(number(stats.decodeTokPerSec)) tok/s · \(stats.accepted) drafts accepted · B=\(stats.depth + 1)\(cached)")
                    .monospacedDigit().font(.caption)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 10).padding(.vertical, 5)
                    .background(.quaternary, in: Capsule())
            }
            if turn.stopped && turn.hasAnswer {
                Text("Stopped").font(.caption).foregroundStyle(.secondary)
            }
            if !replying { actions }
        }
    }

    private var reasoning: some View {
        HStack(alignment: .top, spacing: 12) {
            DisclosureGroup(isExpanded: $expanded) {
                Text(verbatim: turn.thinking)
                    .font(.callout).foregroundStyle(.secondary).lineSpacing(3)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.top, 6)
            } label: {
                HStack(spacing: 8) {
                    if thinking { ProgressView().controlSize(.mini) }
                    else { Image(systemName: "brain").foregroundStyle(.indigo) }
                    Text(thinking ? "Thinking…" : "Thinking").font(.subheadline.weight(.medium))
                    Text(turn.effort.label).font(.caption.weight(.medium)).foregroundStyle(.indigo)
                        .padding(.horizontal, 7).padding(.vertical, 2).background(.indigo.opacity(0.1), in: Capsule())
                }
            }
            CopyButton(text: turn.thinking, label: "Copy thinking").labelStyle(.iconOnly)
        }
        .padding(12)
        .background(.indigo.opacity(0.07), in: RoundedRectangle(cornerRadius: 14))
    }

    private var actions: some View {
        HStack(spacing: 22) {
            CopyButton(text: turn.answer)
            Button("Regenerate", systemImage: "arrow.triangle.2.circlepath") {
                if turn.id == session.history.last?.id { session.resend(turn.id) }
                else { confirmingRegeneration = true }
            }
            .disabled(!session.canReply)
            .confirmationDialog("Replace this reply and remove later messages?",
                                isPresented: $confirmingRegeneration, titleVisibility: .visible) {
                Button("Regenerate", role: .destructive) { session.resend(turn.id) }
            }
            Button("Branch from here", systemImage: "arrow.triangle.branch") {
                session.branch(session.chat.id, through: turn.id)
            }
            .disabled(!session.idle)
            ShareLink(item: MarkdownExport.reply(turn), preview: SharePreview("Qwen4 reply")) {
                Label("Share Markdown", systemImage: "square.and.arrow.up")
            }
            .disabled(!turn.hasAnswer)
        }
        .labelStyle(.iconOnly).font(.subheadline)
        .foregroundStyle(.secondary).buttonStyle(.borderless)
        .padding(.vertical, 7)
    }

    private var emptyReply: String {
        if turn.stopped {
            return turn.isThinking ? "Stopped while thinking. Send the message again to retry." : "Stopped before the answer."
        }
        if turn.hitLimit && turn.effort != .off {
            return "The reply limit was reached before the answer. Increase the limit or lower the reasoning effort."
        }
        return turn.isThinking ? "Thinking ended without an answer. Try a lower reasoning effort." : "No text generated."
    }
}

// MARK: - History

private struct HistorySheet: View {
    private struct Request: Equatable {
        let query: String
        let revision: Int
    }

    @EnvironmentObject private var session: Session
    @Environment(\.dismiss) private var dismiss
    @State private var query = ""
    @State private var sections: [HistorySection] = []
    @State private var matches: [UUID: ConversationSearchResult] = [:]
    @State private var target: Conversation?
    @State private var title = ""
    @State private var renaming = false
    @State private var deleting = false
    @State private var clearing = false

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                if !session.idle {
                    Label("Wait for the current task to finish before switching or changing chats.", systemImage: "clock")
                        .font(.footnote).foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding().background(.thinMaterial)
                }
                List {
                    ForEach(sections) { section in
                        Section(section.kind.title) {
                            ForEach(section.conversations) { chat in row(chat) }
                        }
                    }
                }
                .overlay {
                    if sections.isEmpty {
                        if query.isEmpty {
                            ContentUnavailableView("No saved chats", systemImage: "bubble.left.and.bubble.right",
                                                   description: Text("Your conversations will appear here."))
                        } else {
                            ContentUnavailableView.search(text: query)
                        }
                    }
                }
            }
            .navigationTitle("History")
            .searchable(text: $query, prompt: "Titles, messages and thinking")
            .task(id: Request(query: query, revision: session.historyRevision)) {
                let needle = query.trimmingCharacters(in: .whitespacesAndNewlines)
                if !needle.isEmpty {
                    do { try await Task.sleep(for: .milliseconds(100)) } catch { return }
                }
                let results = await session.historySections(matching: needle)
                guard !Task.isCancelled else { return }
                (sections, matches) = results
            }
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Done") { dismiss() } }
                ToolbarItem(placement: .primaryAction) {
                    Button("New Chat", systemImage: "square.and.pencil") {
                        session.newChat()
                        dismiss()
                    }
                    .labelStyle(.titleAndIcon).disabled(!session.idle)
                }
                ToolbarItem(placement: .bottomBar) {
                    Button("Clear All", role: .destructive) { clearing = true }
                        .disabled(!session.idle || !session.hasSavedChats)
                        .confirmationDialog("Permanently delete all chats and their images?",
                                            isPresented: $clearing, titleVisibility: .visible) {
                            Button("Delete All Chats", role: .destructive) { session.deleteAll() }
                                .disabled(!session.idle)
                        }
                }
            }
            .alert("Rename chat", isPresented: $renaming, presenting: target) { chat in
                TextField("Chat title", text: $title)
                Button("Save") { session.rename(chat.id, to: title) }.disabled(!session.idle)
                Button("Cancel", role: .cancel) {}
            } message: { _ in
                Text("Leave the title empty to use the first message.")
            }
            .alert("Delete chat?", isPresented: $deleting, presenting: target) { chat in
                Button("Delete", role: .destructive) { session.delete(chat.id) }.disabled(!session.idle)
                Button("Cancel", role: .cancel) {}
            } message: { chat in
                Text("“\(chat.title)” and its images will be removed from this device.")
            }
        }
    }

    private func row(_ chat: Conversation) -> some View {
        let selected = session.chat.id == chat.id
        let messageCount = chat.exchanges.reduce(0) { $0 + ($1.hasAnswer || !$1.thinking.isEmpty ? 2 : 1) }
        return Button {
            if !selected { session.select(chat.id) }
            dismiss()
        } label: {
            VStack(alignment: .leading, spacing: 7) {
                HStack(spacing: 6) {
                    if chat.isPinned { Image(systemName: "pin.fill").font(.caption).foregroundStyle(.indigo) }
                    Text(verbatim: chat.title).font(.body.weight(.medium)).lineLimit(1)
                    Spacer()
                    if selected { Image(systemName: "checkmark.circle.fill").foregroundStyle(.indigo) }
                }
                if let match = matches[chat.id] {
                    HStack(alignment: .firstTextBaseline) {
                        Text(match.matchSource.rawValue.capitalized)
                            .font(.caption2.bold()).foregroundStyle(.indigo)
                            .padding(.horizontal, 6).padding(.vertical, 2)
                            .background(.indigo.opacity(0.12), in: Capsule())
                        Text(verbatim: match.snippet).font(.callout).lineLimit(2)
                    }
                }
                HStack {
                    Text(messageCount == 1 ? "1 message" : "\(messageCount) messages")
                    Spacer()
                    Text(chat.updatedAt.formatted(.relative(presentation: .numeric)))
                }
                .font(.caption).foregroundStyle(.secondary)
            }
            .padding(.vertical, 4).contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(!session.idle)
        .listRowBackground(selected ? Color.indigo.opacity(0.10) : Color(uiColor: .secondarySystemGroupedBackground))
        .swipeActions(edge: .leading) { pin(chat).tint(.indigo) }
        .swipeActions(edge: .trailing, allowsFullSwipe: false) {
            delete(chat)
            rename(chat).tint(.orange)
        }
        .contextMenu {
            pin(chat)
            rename(chat)
            Button("Duplicate", systemImage: "plus.square.on.square") {
                session.branch(chat.id)
                dismiss()
            }
            .disabled(!session.idle)
            ChatExportLink(chat: chat)
            Divider()
            delete(chat)
        }
    }

    private func pin(_ chat: Conversation) -> some View {
        Button(chat.isPinned ? "Unpin" : "Pin", systemImage: chat.isPinned ? "pin.slash" : "pin") {
            session.togglePin(chat.id)
        }
        .disabled(!session.idle)
    }

    private func rename(_ chat: Conversation) -> some View {
        Button("Rename", systemImage: "pencil") {
            target = chat
            title = chat.title
            renaming = true
        }
        .disabled(!session.idle)
    }

    private func delete(_ chat: Conversation) -> some View {
        Button("Delete", systemImage: "trash", role: .destructive) {
            target = chat
            deleting = true
        }
        .disabled(!session.idle)
    }
}

// MARK: - Chat

private struct ChatView: View {
    @EnvironmentObject private var session: Session
    @State private var controls = false
    @State private var showingHistory = false
    @State private var expanded = false

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                if session.loaded { vitals }
                if session.history.isEmpty {
                    welcome.frame(maxHeight: .infinity)
                } else {
                    transcript.id(session.chat.id)
                }
                if session.loaded {
                    Composer().id(session.chat.id)
                } else if !session.history.isEmpty {
                    HStack {
                        if session.ready {
                            Button("Load model to continue", action: session.load).disabled(!session.idle)
                        } else {
                            Button("Set up model") { session.tab = 2 }
                        }
                        if !session.idle { ProgressView().controlSize(.small) }
                    }
                    .buttonStyle(.borderedProminent).padding()
                }
            }
            .navigationTitle(session.history.isEmpty ? "Qwen4" : session.chat.title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button("History", systemImage: "line.3.horizontal") { showingHistory = true }
                }
                ToolbarItemGroup(placement: .primaryAction) {
                    Button("New Chat", systemImage: "square.and.pencil", action: session.newChat)
                        .disabled(!session.idle)
                    Menu {
                        EffortPicker(effort: $session.settings.effort).disabled(!session.idle)
                        Button("Generation settings", systemImage: "slider.horizontal.3") { controls = true }
                            .disabled(!session.idle)
                        Divider()
                        ChatExportLink(chat: session.chat).disabled(session.history.isEmpty)
                    } label: {
                        Label("Chat options", systemImage: "ellipsis.circle")
                    }
                }
            }
            .sheet(isPresented: $showingHistory) { HistorySheet() }
            .sheet(isPresented: $controls) { ControlsView(settings: $session.settings) }
        }
    }

    private var vitals: some View {
        DisclosureGroup(isExpanded: $expanded) {
            MetricRows(stats: session.stats, compact: true).padding(.top, 6)
        } label: {
            HStack {
                Image(systemName: "waveform.path.ecg").foregroundStyle(.indigo)
                Text("\(number(session.stats?.decodeTokPerSec)) tok/s")
                Spacer()
                Label(session.visionReady ? "Vision" : "Text-only",
                      systemImage: session.visionReady ? "eye.fill" : "eye.slash")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(session.visionReady ? Color.indigo : Color.secondary)
                    .padding(.horizontal, 8).padding(.vertical, 4)
                    .background(.quaternary, in: Capsule())
                Text(session.stats?.thermalState ?? "—").foregroundStyle(.secondary)
            }
            .font(.subheadline.weight(.medium)).monospacedDigit()
        }
        .padding(.horizontal).padding(.vertical, 10)
        .background(.thinMaterial)
    }

    @ViewBuilder private var welcome: some View {
        if session.loaded {
            ContentUnavailableView("Ready to chat", systemImage: "bubble.left.and.text.bubble.right",
                                   description: Text("Qwen4 runs locally. Each reply uses the conversation above."))
        } else {
            ContentUnavailableView {
                Label("Qwen4 · 35B A3B", systemImage: "cpu")
            } description: {
                Text(session.ready ? "The model files are ready in Documents." : "Copy the model to this device to start a local conversation.")
            } actions: {
                if !session.idle { ProgressView() }
                else if session.ready { Button("Load model", action: session.load).buttonStyle(.borderedProminent) }
                else { Button("Set up model") { session.tab = 2 }.buttonStyle(.borderedProminent) }
            }
        }
    }

    private var transcript: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 20) {
                    ForEach(session.history) { turn in
                        UserMessage(turn: turn)
                        ReplyView(turn: turn, replying: session.activity == .replying && turn.id == session.history.last?.id)
                    }
                    Color.clear.frame(height: 1).id("end")
                }
                .padding()
            }
            .defaultScrollAnchor(.bottom)
            .scrollDismissesKeyboard(.interactively)
            .task(id: session.activity) { @MainActor in
                // Let the stack finish layout and coalesce committed groups.
                // SwiftUI cancels this task when the activity or view changes.
                await Task.yield()
                guard !Task.isCancelled, !session.history.isEmpty else { return }
                if session.idle {
                    scrollToEnd(proxy)
                    return
                }
                var lastEmission: UInt64?
                while session.activity == .replying && !Task.isCancelled {
                    let emitted = session.stats?.emitted ?? 0
                    if emitted != lastEmission {
                        scrollToEnd(proxy)
                        lastEmission = emitted
                    }
                    do { try await Task.sleep(for: .milliseconds(75)) } catch { return }
                }
            }
        }
    }

    private func scrollToEnd(_ proxy: ScrollViewProxy) {
        var transaction = Transaction(animation: nil)
        transaction.disablesAnimations = true
        withTransaction(transaction) { proxy.scrollTo("end", anchor: .bottom) }
    }
}

private struct Composer: View {
    @EnvironmentObject private var session: Session
    @FocusState private var composing: Bool
    @State private var picking = false
    @State private var selection: [PhotosPickerItem] = []
    @State private var importing = false

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if !session.pendingImages.isEmpty { pendingStrip }
            HStack(alignment: .bottom, spacing: 10) {
                attachments
                VStack(alignment: .leading, spacing: 6) {
                    TextField("Message Qwen4", text: $session.draft, axis: .vertical)
                        .textFieldStyle(.plain).lineLimit(1...6).focused($composing)
                    Menu {
                        EffortPicker(effort: $session.settings.effort).pickerStyle(.inline)
                    } label: {
                        Label(session.settings.effort.label, systemImage: "brain")
                            .font(.caption.weight(.medium))
                    }
                    .accessibilityLabel("Reasoning effort, \(session.settings.effort.label)")
                    .disabled(!session.idle)
                }
                .padding(12).background(.background, in: RoundedRectangle(cornerRadius: 18))

                if session.running {
                    StopButton()
                } else {
                    Button("Send", systemImage: "arrow.up.circle.fill") {
                        session.send()
                        composing = false
                    }
                    .labelStyle(.iconOnly).font(.largeTitle)
                    .frame(minHeight: 44).disabled(!session.canSend || importing)
                }
            }
        }
        .padding(12).background(.regularMaterial)
    }

    private var attachments: some View {
        Button {
            picking = true
        } label: {
            if importing {
                ProgressView().controlSize(.small)
            } else {
                Label("Add photo", systemImage: "photo.on.rectangle.angled")
                    .labelStyle(.iconOnly).font(.title2)
            }
        }
        .frame(minHeight: 44)
        .disabled(!session.idle || importing || session.pendingImages.count >= 4)
        .photosPicker(isPresented: $picking, selection: $selection,
                      maxSelectionCount: max(1, 4 - session.pendingImages.count), matching: .images)
        .task(id: selection) {
            guard !selection.isEmpty else { return }
            importing = true
            defer { importing = false }
            let id = session.chat.id
            for item in selection.prefix(4 - session.pendingImages.count) {
                let data = try? await item.loadTransferable(type: Data.self)
                guard !Task.isCancelled, session.chat.id == id else { return }
                if let data, let image = await PendingImage.jpeg(from: data) {
                    guard !Task.isCancelled, session.chat.id == id else { return }
                    session.pendingImages.append(image)
                } else {
                    session.problem = "One of the selected photos could not be read."
                }
            }
            selection = []
        }
    }

    private var pendingStrip: some View {
        VStack(alignment: .leading, spacing: 4) {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 10) {
                    ForEach(session.pendingImages) { image in
                        AttachmentThumbnail(id: image.id, pending: image.data, size: 72)
                            .overlay(alignment: .topTrailing) {
                                Button("Remove image", systemImage: "xmark.circle.fill") {
                                    session.pendingImages.removeAll { $0.id == image.id }
                                }
                                .labelStyle(.iconOnly).symbolRenderingMode(.palette)
                                .foregroundStyle(.white, .black.opacity(0.7)).padding(4)
                            }
                    }
                }
                .padding(.vertical, 2)
            }
            .frame(height: 76)
            if !session.visionReady {
                Text("Images are saved with this chat. Install visual_encoder.q4moe (--push-vision) to enable vision; text-only replies ignore attached images.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }
}

private enum PromptPreset: String, CaseIterable, Identifiable {
    case empty = "Default / Empty"
    case concise = "Concise Assistant"
    case engineer = "Senior Engineer"
    case translator = "Bilingual Translator"
    case tutor = "Academic Tutor"

    var id: Self { self }
    var prompt: String {
        switch self {
        case .empty: ""
        case .concise: "Answer directly and concisely. Lead with the answer and include only essential context."
        case .engineer: "Act as a senior software engineer. Explain trade-offs, identify edge cases and give testable code."
        case .translator: "Translate between English and Chinese. Preserve tone, formatting and technical terms. Return the translation only."
        case .tutor: "Act as an academic tutor. Explain unfamiliar concepts with examples and check my understanding."
        }
    }
}

private struct ControlsView: View {
    @Binding var settings: Settings
    @EnvironmentObject private var session: Session
    @State private var savedDefault: String?
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                promptEditor
                Section {
                    Picker("Context window", selection: $settings.context) {
                        ForEach(ContextWindow.allCases, id: \.self) { window in
                            Text("\(window.rawValue / 1024)K").tag(window)
                        }
                    }.pickerStyle(.segmented)
                    Toggle("Multi-turn prefix cache", isOn: $settings.reusePrefix)
                } header: {
                    Text("Context")
                } footer: {
                    Text("History and replies share this window. The cache grows as needed and reuses matching turns. New chat frees the extra memory.")
                }
                Section {
                    EffortPicker(effort: $settings.effort).pickerStyle(.segmented)
                    Toggle("Preserve prior thinking", isOn: $settings.preserveThinking)
                    Stepper("Reply limit · \(settings.limit) tokens", value: $settings.limit, in: 64...8192, step: 64)
                } header: {
                    Text("Thinking")
                } footer: {
                    Text("Thinking and the answer share the reply limit. Official Qwen4 sampling presets apply automatically for thinking and non-thinking modes.")
                }
                Section("Multi-token prediction") {
                    Picker("MTP depth", selection: $settings.depth) {
                        Text("Off").tag(0)
                        Text("B=2").tag(1)
                        Text("B=3").tag(2)
                    }.pickerStyle(.segmented)
                    Toggle("Cross-layer prefetch", isOn: $settings.prefetch)
                }
                Text("The engine may lower the selected depth to manage memory and heat.").font(.footnote)
                Section("Current chat") {
                    ChatExportLink(chat: session.chat).disabled(session.history.isEmpty)
                }
            }
            .formStyle(.grouped)
            .navigationTitle("Generation")
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
        }
    }

    private var promptEditor: some View {
        Section {
            TextEditor(text: Binding(get: { session.chat.systemPrompt }, set: { session.saveSystemPrompt($0) }))
                .font(.body).frame(minHeight: 88)
                .accessibilityLabel("System prompt")
            Menu("Quick presets", systemImage: "text.badge.star") {
                ForEach(PromptPreset.allCases) { preset in
                    Button(preset.rawValue) { session.saveSystemPrompt(preset.prompt) }
                }
            }
            Button {
                session.saveDefaultPrompt()
                savedDefault = session.chat.systemPrompt
            } label: {
                let saved = savedDefault == session.chat.systemPrompt
                Label(saved ? "Saved as default" : "Save as default for new chats",
                      systemImage: saved ? "checkmark" : "square.and.arrow.down")
            }
        } header: {
            Text("System prompt")
        } footer: {
            Text("Changes are saved to this chat and applied as the system prompt on the next reply.")
        }
    }
}

private struct MetricRows: View {
    let stats: Q4TelemetrySnapshot?
    var compact = false

    var body: some View {
        VStack(spacing: compact ? 4 : 12) {
            if let stats, stats.allocatedContext > 0 {
                LabeledContent("Context", value: "\(stats.contextTokens.formatted()) / \(stats.allocatedContext.formatted()) tok")
                LabeledContent("Prefix reused", value: "\(stats.reusedTokens.formatted()) tok")
            }
            LabeledContent("Prefill", value: "\(number(stats?.prefillTokPerSec)) tok/s")
            LabeledContent("Mean accepted", value: "\(number(stats?.meanAccepted, digits: 2)) drafts/step")
            LabeledContent("Hot-expert hit", value: "\(number(stats?.hotPct))%")
            LabeledContent("Prefetch hit", value: "\(number(stats?.prefetchHitPct))%")
            LabeledContent("Effective NVMe", value: "\(number(stats?.effectiveNVMeGBs, digits: 2)) GB/s")
            LabeledContent("Host overhead", value: "\(number(stats?.hostOverheadMsPerTok, digits: 2)) ms/tok")
            if compact {
                LabeledContent("Footprint", value: footprint(stats, cap: memoryCap(stats)))
                LabeledContent("Jetsam headroom", value: headroom(stats))
                LabeledContent("Adjusted roofline", value: percent(stats))
            }
        }
        .font(compact ? .caption : .subheadline).monospacedDigit()
    }
}

private func memoryCap(_ stats: Q4TelemetrySnapshot?) -> Double {
    guard let cap = stats?.capMB, cap > 0 else { return 6000 }
    return cap
}

private func footprint(_ stats: Q4TelemetrySnapshot?, cap: Double) -> String {
    "\(number(stats?.footprintMB, digits: 0)) / \(number(cap, digits: 0)) MB"
}

private func headroom(_ stats: Q4TelemetrySnapshot?) -> String {
    guard let value = stats?.availableMB else { return "Unavailable" }
    return "\(number(value.doubleValue, digits: 0)) MB"
}

private func percent(_ stats: Q4TelemetrySnapshot?) -> String {
    guard let value = stats?.adjustedPct else { return "—" }
    return "\(number(value.doubleValue))%"
}

private struct TelemetryView: View {
    @EnvironmentObject var session: Session
    private var stats: Q4TelemetrySnapshot? { session.stats }
    private var hot: Bool { ["Serious", "Critical"].contains(stats?.thermalState ?? "") }

    var body: some View {
        NavigationStack {
            List {
                Section("iPhone 18 Pro · adjusted roofline") {
                    HStack(spacing: 20) {
                        reading("Decode · tok/s", number(stats?.decodeTokPerSec))
                        Divider()
                        reading("Of plan", percent(stats))
                    }.padding(.vertical, 6)
                    MetricRows(stats: stats).padding(.vertical, 4)
                }
                Section("Memory and thermals") {
                    VStack(alignment: .leading, spacing: 8) {
                        let cap = memoryCap(stats)
                        let used = stats?.footprintMB ?? 0
                        LabeledContent("Physical footprint", value: footprint(stats, cap: cap))
                        ProgressView(value: min(used, cap), total: cap)
                            .tint(used > cap * (6800.0 / 7200.0) ? .orange : .indigo)
                    }
                    LabeledContent("Jetsam headroom", value: headroom(stats))
                    if let stats, stats.contextLimit > 0 {
                        LabeledContent("KV ceiling", value: "\(stats.contextLimit.formatted()) tok")
                    }
                    LabeledContent("Pinned experts", value: stats.map { String($0.hotSlots) } ?? "—")
                    LabeledContent("Active width", value: stats.map { "B=\($0.depth + 1)" } ?? "—")
                    LabeledContent("A20 Pro thermal state") {
                        Text(stats?.thermalState ?? "—").foregroundStyle(hot ? Color.orange : Color.secondary)
                    }
                }
                Section {
                    Picker("Mode", selection: $session.benchmarkMode) {
                        ForEach(BenchmarkMode.allCases, id: \.self) { mode in
                            Text(mode.rawValue).tag(mode)
                        }
                    }
                    .pickerStyle(.segmented)
                    .disabled(session.activity == .benchmarking)
                    if session.activity == .benchmarking {
                        HStack {
                            ProgressView().controlSize(.small)
                            Text(session.benchmarkStage.isEmpty ? "Running benchmark…" : "Running \(session.benchmarkStage)…")
                            Spacer()
                            StopButton()
                        }
                    } else {
                        Button(action: session.benchmark) {
                            Label(session.benchmarkMode == .realisticChat
                                  ? "Run Realistic Chat Benchmark" : "Run Synthetic Roofline Benchmark",
                                  systemImage: "speedometer")
                        }
                        .disabled(!session.loaded || !session.idle)
                    }
                    if let report = session.report {
                        ShareLink(item: report) {
                            Label(report.lastPathComponent, systemImage: "square.and.arrow.up")
                                .font(.footnote).lineLimit(2)
                        }
                    }
                    if !session.loaded { Button("Open Models") { session.tab = 2 } }
                } header: {
                    Text("\(session.benchmarkMode.rawValue) benchmark")
                } footer: {
                    if session.benchmarkMode == .realisticChat {
                        Text("After warmup, four English and Chinese turns measure time to first token (TTFT), prefix reuse and the switch from Off to Low thinking. Reports are saved in Documents/benchmarks.")
                    } else {
                        Text("For historical comparisons, warmup and the measured run each use 128 input IDs and up to 12 greedy outputs. The roofline is a bandwidth estimate. Reports are saved in Documents/benchmarks.")
                    }
                }
                if let report = session.chatBenchmarkReport {
                    Section("Chat benchmark breakdown") {
                        LabeledContent("Total wall time", value: "\(number(report.wallSeconds, digits: 2)) s")
                        ForEach(report.turns) { turn in
                            VStack(alignment: .leading, spacing: 4) {
                                Text(turn.label).font(.subheadline.weight(.medium))
                                Text("TTFT \(number(turn.ttftMs)) ms · \(turn.reusedTokens.formatted()) tokens reused")
                                Text("Prefill \(number(turn.telemetry.prefill.tokS)) tok/s · Decode \(number(turn.telemetry.decode.tokS)) tok/s")
                                    .foregroundStyle(.secondary)
                            }
                            .font(.footnote)
                            .padding(.vertical, 2)
                        }
                    }
                }
            }
            .navigationTitle("Telemetry")
            .monospacedDigit()
        }
    }

    private func reading(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(label).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.title.bold()).lineLimit(1).minimumScaleFactor(0.6)
                .contentTransition(.numericText())
        }.frame(maxWidth: .infinity, alignment: .leading)
    }
}

private struct ModelsView: View {
    @EnvironmentObject var session: Session
    @State private var folder = ""

    var body: some View {
        NavigationStack {
            Form {
                Section("Model folder") {
                    Text("Documents/\(session.folder)").font(.callout.monospaced()).textSelection(.enabled)
                    if !session.loaded {
                        TextField("Folder name", text: $folder)
                            .autocorrectionDisabled()
#if os(iOS)
                            .textInputAutocapitalization(.never)
#endif
                        Button("Use folder") { session.switchFolder(folder) }
                            .disabled(!session.idle || folder == session.folder)
                    }
                    if let info = session.inspection {
                        Label(session.loaded ? "Loaded" : info.ready ? "Ready to load" : "Setup needed",
                              systemImage: info.ready ? "checkmark.circle.fill" : "exclamationmark.triangle")
                            .foregroundStyle(info.ready ? Color.green : Color.orange)
                        if let issue = info.issue { Text(issue).font(.footnote).foregroundStyle(.secondary) }
                        if info.visionReady {
                            Label("Vision ready (visual_encoder.q4moe)", systemImage: "eye.fill")
                                .foregroundStyle(.indigo)
                        } else if let vis = info.files.first(where: { $0.name == "visual_encoder.q4moe" }),
                                  let issue = vis.issue {
                            Label("Text-only — \(issue)", systemImage: "eye.slash")
                                .foregroundStyle(.orange)
                        } else {
                            Label("Text-only (optional visual_encoder.q4moe not installed)", systemImage: "eye.slash")
                                .foregroundStyle(.secondary)
                        }
                    } else {
                        ProgressView("Checking files…")
                    }
                    if session.activity == .loading || session.activity == .unloading {
                        ProgressView(session.loaded ? "Unloading…" : "Loading model…")
                    } else if session.loaded {
                        Button("Unload model", action: session.unload).disabled(!session.idle)
                    } else {
                        Button("Load model", action: session.load).disabled(!session.ready || !session.idle)
                    }
                }
                if let info = session.inspection {
                    Section("Files") {
                        ForEach(info.files, id: \.name) { file in
                            HStack(alignment: .top) {
                                let valid = file.present && file.issue == nil
                                Image(systemName: valid ? "checkmark.circle" : "xmark.circle")
                                    .foregroundStyle(valid ? Color.green : Color.orange)
                                    .accessibilityLabel(valid ? "Present" : "Needs attention")
                                VStack(alignment: .leading, spacing: 4) {
                                    Text(file.name).font(.callout.monospaced())
                                    if file.present {
                                        Text(ByteCountFormatter.string(fromByteCount: Int64(clamping: file.bytes),
                                                                      countStyle: .file))
                                    }
                                    if let id = file.generation {
                                        Text(id).font(.caption2.monospaced()).textSelection(.enabled)
                                    }
                                    if let issue = file.issue { Text(issue).foregroundStyle(.orange) }
                                }
                                .font(.caption).foregroundStyle(.secondary)
                            }
                        }
                        LabeledContent("Generation UUIDs", value: info.generationsMatch ? "Match" : "No match")
                    }
                }
                Section("Transfer over USB 3.2") {
                    Text("Unload the model before replacing files. Connect and unlock the iPhone, then trust this Mac.")
                    Text("In Finder, select the iPhone → Files → Qwen4. Drag the entire \(session.folder) folder into the app, then refresh above.")
                    Text("For the default folder, run this from the repository on the Mac. The script uses devicectl.")
                    Text("ios/deploy_to_iphone.sh --push-weights")
                        .font(.footnote.monospaced()).textSelection(.enabled)
                    Text("To add just visual_encoder.q4moe without copying the text packs again, run")
                    Text("ios/deploy_to_iphone.sh --push-vision")
                        .font(.footnote.monospaced()).textSelection(.enabled)
                }.font(.callout)
            }
            .formStyle(.grouped)
            .navigationTitle("Models")
            .toolbar {
                Button("Refresh", systemImage: "arrow.clockwise", action: session.inspect)
                    .disabled(!session.idle)
            }
            .onAppear {
                folder = session.folder
                session.inspect()
            }
        }
    }
}
