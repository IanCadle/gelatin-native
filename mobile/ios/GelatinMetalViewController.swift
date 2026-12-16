import UIKit
import QuartzCore
import JavaScriptCore

@main
final class GelatinAppDelegate: UIResponder, UIApplicationDelegate {
    var window: UIWindow?

    func application(
        _ application: UIApplication,
        didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]? = nil
    ) -> Bool {
        let win = UIWindow(frame: UIScreen.main.bounds)
        win.rootViewController = GelatinMetalViewController()
        win.makeKeyAndVisible()
        window = win
        return true
    }
}

final class GelatinMetalView: UIView {
    override class var layerClass: AnyClass { CAMetalLayer.self }
    var metalLayer: CAMetalLayer { layer as! CAMetalLayer }
}

final class GelatinMetalViewController: UIViewController {
    private var engine: OpaquePointer?
    private var displayLink: CADisplayLink?
    private var lastTimestamp: CFTimeInterval = 0

    override func loadView() {
        let metalView = GelatinMetalView(frame: UIScreen.main.bounds)
        metalView.metalLayer.pixelFormat = .bgra8Unorm_srgb
        metalView.metalLayer.framebufferOnly = true
        metalView.metalLayer.contentsScale = UIScreen.main.scale
        view = metalView
    }

    override func viewDidLoad() {
        super.viewDidLoad()
        let env = ProcessInfo.processInfo.environment
        let scene = env["GELATIN_SCENE"] ?? "furnace"
        let validation: UInt8 = (env["GELATIN_VALIDATION"] == "1") ? 1 : 0
        let scale = Float(UIScreen.main.scale)
        let w = UInt32(view.bounds.width * CGFloat(scale))
        let h = UInt32(view.bounds.height * CGFloat(scale))

        engine = scene.withCString { cstr in
            gelatin_ios_create_engine(cstr, w, h, validation)
        }
        if let eng = engine, let mv = view as? GelatinMetalView {
            let rawLayer = Unmanaged.passUnretained(mv.metalLayer).toOpaque()
            gelatin_ios_attach_metal_layer(eng, rawLayer, w, h, scale)
        }

        let link = CADisplayLink(target: self, selector: #selector(onDisplayLink(_:)))
        link.preferredFrameRateRange = CAFrameRateRange(minimum: 60, maximum: 120, preferred: 120)
        link.add(to: .main, forMode: .common)
        displayLink = link
    }

    @objc private func onDisplayLink(_ link: CADisplayLink) {
        guard let eng = engine else { return }
        let dt = lastTimestamp > 0 ? Float(link.timestamp - lastTimestamp) : (1.0 / 60.0)
        lastTimestamp = link.timestamp
        let frame = gelatin_ios_step_frame(eng, dt)
        if frame == 1 || frame % 120 == 0 {
            var buf = [UInt8](repeating: 0, count: 1024)
            let len = gelatin_ios_get_telemetry_json(eng, &buf, buf.count)
            if len > 0, let str = String(bytes: buf[0..<len], encoding: .utf8) {
                NSLog("%@", str)
            }
        }
    }

    deinit {
        displayLink?.invalidate()
        if let eng = engine {
            gelatin_ios_destroy_engine(eng)
        }
    }
}
