import AppKit
import SorokaCore
import SorokaInput
import SorokaPipelines

/// The dictation's field: the focused field of the frontmost app (`TextInserter`: Accessibility, then the pasteboard),
/// or, during the onboarding's "try it" step while Soroka is active, `AppModel.tryItText` (Accessibility calls into our
/// own process from the main thread would block). Decided per call: the user may switch apps mid-dictation.
@MainActor
final class DictationField: InsertionField {
    private let inserter: TextInserter
    private weak var model: AppModel?

    init(inserter: TextInserter, model: AppModel) {
        self.inserter = inserter
        self.model = model
    }

    var insertsInApp: Bool { (model?.tryItActive ?? false) && NSApp.isActive }

    func insert(_ text: String) async -> InsertionLanding {
        if insertsInApp, let model {
            model.tryItText += text
            return InsertionLanding(method: .inApp, at: .now())
        }
        let result = await inserter.insert(text)
        return InsertionLanding(method: result.method == .pasteboard ? .pasteboard : .accessibility,
                                at: result.completedAt, app: result.bundleID)
    }

    func replaceBeforeCaret(_ old: String, with new: String) async -> Bool {
        if insertsInApp, let model {
            guard model.tryItText.hasSuffix(old) else { return false }
            model.tryItText = String(model.tryItText.dropLast(old.count)) + new
            return true
        }
        return inserter.replaceBeforeCaret(old, with: new)
    }

    func precedingText() -> String? {
        if insertsInApp, let model { return String(model.tryItText.suffix(64)) }
        return inserter.precedingText()
    }

    func frontmost() -> (app: String?, usesPasteboard: Bool) {
        (NSWorkspace.shared.frontmostApplication?.bundleIdentifier, inserter.frontmostUsesPasteboard())
    }
}

extension CaretOverlay: InsertionPresenter {
    func showPartial(stable: String, volatile: String, skipping: Int, pouring: Int) {
        update(stable: stable, volatile: volatile, skipping: skipping, pouring: pouring)
    }

    func showFinal(_ text: String, firstIndex: Int) {
        update(text: text, final: true, firstIndex: firstIndex)
    }
}
