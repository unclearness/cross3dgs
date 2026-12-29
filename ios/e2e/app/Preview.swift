import SwiftUI

// Preserve one native image surface for fast previews, evidence and orbit
// rendering even while SwiftUI updates the surrounding controls.
struct Preview: UIViewRepresentable {
    let surface: OrbitSurface

    func makeUIView(context: Context) -> OrbitSurface { surface }
    func updateUIView(_ view: OrbitSurface, context: Context) {}
}

final class OrbitSurface: UIImageView, UIGestureRecognizerDelegate {
    private let session: E2eSession
    private var touches = 0
    private var lastPoint = CGPoint.zero

    init(session: E2eSession) {
        self.session = session
        super.init(frame: .zero)
        backgroundColor = .black
        contentMode = .scaleAspectFit
        clipsToBounds = true
        isUserInteractionEnabled = true
        let pan = UIPanGestureRecognizer(target: self, action: #selector(drag))
        pan.maximumNumberOfTouches = 2
        let pinch = UIPinchGestureRecognizer(target: self, action: #selector(zoom))
        for gesture in [pan, pinch] {
            gesture.delegate = self
            addGestureRecognizer(gesture)
        }
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError() }

    override var intrinsicContentSize: CGSize {
        CGSize(width: UIView.noIntrinsicMetric, height: UIView.noIntrinsicMetric)
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        session.resizeSurface()
    }

    func gestureRecognizer(_ gesture: UIGestureRecognizer,
                           shouldRecognizeSimultaneouslyWith other: UIGestureRecognizer) -> Bool {
        other.view === self
    }

    @objc private func drag(_ gesture: UIPanGestureRecognizer) {
        let point = gesture.location(in: self)
        defer {
            touches = gesture.numberOfTouches
            lastPoint = point
        }
        // Rebase when a finger lands or lifts to avoid a jump in the centroid.
        guard gesture.state == .changed, gesture.numberOfTouches == touches else { return }
        session.drag(by: CGPoint(x: point.x - lastPoint.x, y: point.y - lastPoint.y),
                     translating: touches == 2)
    }

    @objc private func zoom(_ gesture: UIPinchGestureRecognizer) {
        session.pinch(gesture.scale, began: gesture.state == .began)
    }
}
