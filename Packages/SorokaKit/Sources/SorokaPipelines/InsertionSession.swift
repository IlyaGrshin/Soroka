import SorokaCore
import SorokaMetrics
import SorokaText

/// How a piece of text got into the field (the developer timeline's codes: `rawValue`; 3 there = nothing inserted).
public enum InsertionMethod: Int, Sendable {
    case accessibility = 0
    case pasteboard = 1
    /// Soroka's own field (the onboarding's "try it").
    case inApp = 2
}

/// A piece of text in the field: how, when it was in, and which app took it (live pacing learns per app).
public struct InsertionLanding: Sendable {
    public var method: InsertionMethod
    public var at: Timestamp
    public var app: String?

    public init(method: InsertionMethod, at: Timestamp, app: String? = nil) {
        self.method = method
        self.at = at
        self.app = app
    }
}

/// Where dictated text goes: the focused field of the frontmost app (Accessibility, then the pasteboard), Soroka's own
/// "try it" field, the bench's simulated field, a test fake. The caret is at the end of what was inserted.
@MainActor
public protocol InsertionField: AnyObject {
    func insert(_ text: String) async -> InsertionLanding
    /// Replaces `old`, which must be right before the caret, with `new`; false: not possible, nothing changed.
    func replaceBeforeCaret(_ old: String, with new: String) async -> Bool
    /// Up to 64 characters left of the caret (spacing and capitalization of what goes in next); nil: unknown.
    func precedingText() -> String?
    /// Text goes into Soroka itself now (no overlay for final text; finest live pacing).
    var insertsInApp: Bool { get }
    /// The app that takes the text now and whether it pastes (live pacing).
    func frontmost() -> (app: String?, usesPasteboard: Bool)
}

/// Shows the dictation at the caret while it goes in (the app's caret overlay).
@MainActor
public protocol InsertionPresenter: AnyObject {
    /// The newest hypothesis; `skipping` of its words are already in the field, `pouring` more go in now.
    func showPartial(stable: String, volatile: String, skipping: Int, pouring: Int)
    /// A segment's final text; words from `firstIndex` on are new.
    func showFinal(_ text: String, firstIndex: Int)
}

/// What inserting into each app cost, across dictations: slow apps get coarser live insertion.
@MainActor
public final class LiveInsertionPacer {
    public private(set) var pacing = LiveInsertionPacing()

    public init() {}

    func record(app: String?, ms: Double) { pacing.record(app: app, ms: ms) }
    func policy(app: String?, pasteboard: Bool) -> LiveInsertionPolicy { pacing.policy(app: app, pasteboard: pasteboard) }
}

/// One dictation's insertion: consumes the pipeline's events and puts the text into `field` as it is recognized.
/// Stable words of a partial hypothesis go in while the user speaks (live insertion); each segment's final text then
/// adds the rest or corrects what went in. Applies the dictation's text recipe, holds a chat-style final period back,
/// paces live insertion per app, shows the text on `presenter`, records the insertion metrics and the developer
/// timeline. Cancelled (the dictation failed): nothing more goes into the field.
@MainActor
public final class InsertionSession {
    public enum Live {
        case off
        /// Policy per partial from what inserting into the frontmost app costs (`pacer`; the app).
        case paced
        /// One policy throughout (the bench).
        case fixed(LiveInsertionPolicy)
    }

    /// Progress as it happens, for a caller that measures it (the bench).
    public enum Progress {
        /// An event from the pipeline, as it arrived.
        case event(DictationEvent, at: Timestamp)
        /// Live insertion: a chunk of segment `segment` landed; `inserted`: all of it in the field so far.
        case chunk(segment: Int, inserted: String, at: Timestamp)
        /// Segment `segment`'s final text is in (or there was nothing left to insert).
        case landed(segment: Int, at: Timestamp)
    }

    public struct Summary: Sendable {
        /// When the last text landed; nil: nothing went in.
        public var lastLanded: Timestamp?
        public var usedPasteboard = false
        /// Live chunks and segments whose final text did not continue them.
        public var chunks = 0
        public var divergences = 0
        /// The text as it went into an app's field (`captureText`), for the developer dataset.
        public var insertedText = ""
        /// Words shown and inserted over time (recorded only while the developer probe records).
        public var timeline = DictationWordTimeline()
        /// False: cancelled before the end.
        public var finished = false
    }

    private let field: any InsertionField
    private let presenter: (any InsertionPresenter)?
    private let live: Live
    private let pacer: LiveInsertionPacer?
    private let captureText: Bool
    private let progress: ((Progress) -> Void)?
    private var cursor: LiveInsertionCursor
    private var periodHold: FinalPeriodHold
    /// The newest partial (overlay text for a chunk that goes in after the previous segment's commit).
    private var lastPartial: DictationPartial?
    private var summary = Summary()

    /// `pacer`: learns what inserting into each app costs from every insertion, live or not (`.paced` reads it).
    public init(field: any InsertionField, presenter: (any InsertionPresenter)?, recipe: DictationTextRecipe, live: Live,
                pacer: LiveInsertionPacer? = nil, captureText: Bool = false, progress: ((Progress) -> Void)? = nil) {
        self.field = field
        self.presenter = presenter
        self.live = live
        self.pacer = pacer
        self.captureText = captureText
        self.progress = progress
        let policy: LiveInsertionPolicy = switch live {
        case .off: .off
        case .paced: .fine
        case .fixed(let policy): policy
        }
        cursor = recipe.cursor(policy: policy)
        periodHold = FinalPeriodHold(enabled: recipe.style.dropsFinalPeriod)
    }

    private var liveEnabled: Bool {
        switch live {
        case .off: false
        case .paced: true
        case .fixed(let policy): policy.enabled
        }
    }

    /// Inserts until `events` finishes (or the task is cancelled); call once.
    public func run(_ events: AsyncStream<DictationEvent>) async -> Summary {
        for await event in events {
            progress?(.event(event, at: .now()))
            switch event {
            case .partial(let partial):
                await partialArrived(partial)
            case .segment(let segment):
                await segmentArrived(segment)
            }
        }
        summary.chunks = cursor.chunks
        summary.divergences = cursor.divergences
        // Cancelled: the dictation failed. Nothing more goes into the field (not even into the next dictation's).
        if Task.isCancelled { return summary }
        if let landed = await perform(cursor.finish(), segment: cursor.segment) { summary.lastLanded = landed.at }
        periodHold.finish()
        summary.chunks = cursor.chunks
        summary.divergences = cursor.divergences
        if liveEnabled {
            PerfRecorder.shared.record("dictation.live_chunks", Double(cursor.chunks))
            PerfRecorder.shared.record("dictation.live_divergences", Double(cursor.divergences))
        }
        summary.finished = true
        return summary
    }

    private func partialArrived(_ partial: DictationPartial) async {
        if !partial.isEmpty { lastPartial = partial }
        shown(.partial(partial))
        if case .paced = live {
            if field.insertsInApp {
                cursor.policy = .fine
            } else {
                let target = field.frontmost()
                cursor.policy = pacer?.policy(app: target.app, pasteboard: target.usesPasteboard) ?? .fine
            }
        }
        let before = partial.segment == cursor.segment ? cursor.insertedWords : 0
        let field = field
        if !partial.isEmpty,
           let chunk = cursor.partial(segment: partial.segment, words: partial.words, agreed: partial.agreed,
                                      evidence: partial.evidence, now: Timestamp.now().seconds,
                                      preceding: { field.precedingText() }) {
            await insertChunk(chunk, before: before)
        } else {
            presenter?.showPartial(stable: partial.stable, volatile: partial.volatile, skipping: before, pouring: 0)
        }
    }

    private func segmentArrived(_ segment: DictationSegment) async {
        shown(.segment(segment))
        DevProbe.mark(.insertStart, a: segment.index)
        // Context left of the cursor already includes earlier segments (spacing, capitalization).
        let before = segment.index == cursor.segment ? cursor.insertedWords : 0
        let field = field
        let steps = cursor.final(segment: segment.index, text: segment.text, preceding: { field.precedingText() })
        if !field.insertsInApp, let presenter {
            var shown = "", first = before
            for step in steps {
                switch step {
                case .insert(let text): shown += text
                case .correct(_, let final, _):
                    shown = final
                    first = 0
                }
            }
            presenter.showFinal(shown, firstIndex: first)
        }
        let result = await perform(steps, segment: segment.index)
        let landed = result?.at ?? .now()
        if DevProbe.isRecording {
            DevProbe.mark(.insertEnd, at: landed, a: segment.index, b: result?.method.rawValue ?? 3)
            summary.timeline.inserted(segment: segment.index, at: landed)
        }
        progress?(.landed(segment: segment.index, at: landed))
        if result != nil {
            PerfRecorder.shared.record("dictation.segment_insert_ms", segment.cutAt.milliseconds(to: landed))
            summary.lastLanded = landed
        }
        // A partial of the next segment that arrived before this commit.
        if let chunk = cursor.resume(now: Timestamp.now().seconds, preceding: { field.precedingText() }) {
            await insertChunk(chunk, before: 0, show: false) // the previous text is still pouring
        }
    }

    /// A live chunk: its words pour from the overlay into the caret as they go into the field.
    private func insertChunk(_ text: String, before: Int, show: Bool = true) async {
        let segment = cursor.segment, after = cursor.insertedWords
        if show, let partial = lastPartial, partial.segment == segment {
            presenter?.showPartial(stable: partial.stable, volatile: partial.volatile, skipping: before, pouring: after - before)
        }
        DevProbe.mark(.chunkInsertStart, a: segment)
        let (method, at) = await put(text)
        if DevProbe.isRecording {
            DevProbe.mark(.chunkInsertEnd, at: at, a: segment, b: method.rawValue, c: after)
            summary.timeline.inserted(segment: segment, words: after, at: at)
        }
        progress?(.chunk(segment: segment, inserted: cursor.inserted, at: at))
        summary.lastLanded = at
    }

    private func perform(_ steps: [LiveInsertionStep], segment: Int) async -> (method: InsertionMethod, at: Timestamp)? {
        var last: (method: InsertionMethod, at: Timestamp)?
        for step in steps {
            switch step {
            case .insert(let text):
                last = await put(text)
            case let .correct(intendedInserted, intendedFinal, fallback):
                let held = periodHold
                let (inserted, final) = periodHold.correct(inserted: intendedInserted, final: intendedFinal)
                let fixed = await field.replaceBeforeCaret(inserted, with: final)
                if fixed, captureText, summary.insertedText.hasSuffix(inserted) {
                    summary.insertedText = String(summary.insertedText.dropLast(inserted.count)) + final
                }
                DevProbe.mark(.liveDivergence, a: segment, b: fixed ? 1 : 0)
                PerfRecorder.shared.record("dictation.live_divergence_corrected", fixed ? 1 : 0)
                if fixed {
                    last = (.accessibility, .now())
                } else {
                    periodHold = held // nothing changed in the field
                    if !fallback.isEmpty { last = await put(fallback) }
                }
            }
        }
        return last
    }

    private func put(_ intended: String) async -> (method: InsertionMethod, at: Timestamp) {
        let text = periodHold.insert(intended)
        guard !text.isEmpty else { return (.inApp, .now()) } // only a period, held
        let start = Timestamp.now()
        let landing = await field.insert(text)
        guard landing.method != .inApp else { return (.inApp, landing.at) }
        pacer?.record(app: landing.app, ms: start.milliseconds(to: landing.at))
        if landing.method == .pasteboard { summary.usedPasteboard = true }
        if captureText { summary.insertedText += text }
        return (landing.method, landing.at)
    }

    /// Every pipeline event as the overlay shows it (developer timeline).
    private func shown(_ event: DictationEvent) {
        guard DevProbe.isRecording else { return }
        let now = Timestamp.now()
        if case .partial(let partial) = event, !partial.isEmpty {
            let stable = partial.stable.split(whereSeparator: \.isWhitespace).count
            let volatile = partial.volatile.split(whereSeparator: \.isWhitespace).count
            DevProbe.mark(.partialShown, at: now, a: stable, b: volatile, c: partial.text.count)
        }
        summary.timeline.apply(event, at: now)
    }
}
