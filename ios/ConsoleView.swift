import UIKit

/// Keep console traffic off the SwiftUI update path. Full logs stay on disk.
final class ConsoleView: UITextView {
    func append(_ line: String) {
        let tail = textStorage
        tail.beginEditing()
        tail.append(NSAttributedString(string: line, attributes: typingAttributes))
        if tail.length > 60_000 {
            let range = (tail.string as NSString).rangeOfComposedCharacterSequences(
                for: NSRange(location: 0, length: tail.length - 50_000))
            tail.deleteCharacters(in: range)
        }
        tail.endEditing()
        scrollRangeToVisible(NSRange(location: tail.length, length: 0))
    }

    convenience init() {
        self.init(frame: .zero, textContainer: nil)
        isEditable = false
        font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        adjustsFontForContentSizeCategory = true
        backgroundColor = .secondarySystemBackground
        accessibilityLabel = "Run log"
    }
}
