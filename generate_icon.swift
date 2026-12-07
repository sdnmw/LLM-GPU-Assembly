import Cocoa
import CoreGraphics

let size: CGFloat = 1024
let rect = CGRect(x: 0, y: 0, width: size, height: size)

guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
      let ctx = CGContext(
        data: nil,
        width: Int(size),
        height: Int(size),
        bitsPerComponent: 8,
        bytesPerRow: 0,
        space: colorSpace,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
      ) else {
    fatalError("Failed to create CGContext")
}

ctx.setAllowsAntialiasing(true)
ctx.setShouldAntialias(true)

// Helper for rounded rect path
func roundedRectPath(_ r: CGRect, radius: CGFloat) -> CGPath {
    CGPath(roundedRect: r, cornerWidth: radius, cornerHeight: radius, transform: nil)
}

// 1. macOS Squircle Outer Icon Bounds (Apple HIG standard margin ~100px on 1024)
let iconInset: CGFloat = 92
let iconRect = rect.insetBy(dx: iconInset, dy: iconInset)
let iconRadius: CGFloat = 190
let iconPath = roundedRectPath(iconRect, radius: iconRadius)

// Outer subtle shadow
ctx.saveGState()
ctx.setShadow(offset: CGSize(width: 0, height: -18), blur: 36, color: CGColor(red: 0, green: 0, blue: 0, alpha: 0.45))
ctx.addPath(iconPath)
ctx.setFillColor(CGColor(red: 0.04, green: 0.05, blue: 0.12, alpha: 1.0))
ctx.fillPath()
ctx.restoreGState()

// Clip to squircle
ctx.saveGState()
ctx.addPath(iconPath)
ctx.clip()

// Deep midnight-indigo to obsidian radial background gradient
let bgColors = [
    CGColor(red: 0.11, green: 0.14, blue: 0.30, alpha: 1.0),
    CGColor(red: 0.05, green: 0.07, blue: 0.16, alpha: 1.0),
    CGColor(red: 0.02, green: 0.03, blue: 0.08, alpha: 1.0)
] as CFArray
let bgGrad = CGGradient(colorsSpace: colorSpace, colors: bgColors, locations: [0.0, 0.55, 1.0])!
ctx.drawRadialGradient(
    bgGrad,
    startCenter: CGPoint(x: size * 0.5, y: size * 0.54),
    startRadius: 20,
    endCenter: CGPoint(x: size * 0.5, y: size * 0.5),
    endRadius: size * 0.52,
    options: [.drawsBeforeStartLocation, .drawsAfterEndLocation]
)

// Subtle cyan/violet ambient glow behind the GPU chip
let cyanGlow = CGGradient(
    colorsSpace: colorSpace,
    colors: [CGColor(red: 0.0, green: 0.85, blue: 1.0, alpha: 0.24), CGColor(red: 0.0, green: 0.85, blue: 1.0, alpha: 0.0)] as CFArray,
    locations: [0.0, 1.0]
)!
ctx.drawRadialGradient(cyanGlow, startCenter: CGPoint(x: size * 0.36, y: size * 0.52), startRadius: 10, endCenter: CGPoint(x: size * 0.36, y: size * 0.52), endRadius: 310, options: [])

let violetGlow = CGGradient(
    colorsSpace: colorSpace,
    colors: [CGColor(red: 0.62, green: 0.32, blue: 1.0, alpha: 0.24), CGColor(red: 0.62, green: 0.32, blue: 1.0, alpha: 0.0)] as CFArray,
    locations: [0.0, 1.0]
)!
ctx.drawRadialGradient(violetGlow, startCenter: CGPoint(x: size * 0.64, y: size * 0.48), startRadius: 10, endCenter: CGPoint(x: size * 0.64, y: size * 0.48), endRadius: 310, options: [])

// 2. GPU Metallic Pins around the outer chip frame
let chipSize: CGFloat = 500
let chipRect = CGRect(x: (size - chipSize) / 2, y: (size - chipSize) / 2, width: chipSize, height: chipSize)
let pinCount = 12
let pinLength: CGFloat = 46
let pinWidth: CGFloat = 12
let pinStart = chipRect.minX + 64
let pinSpacing = (chipSize - 128) / CGFloat(pinCount - 1)

for i in 0..<pinCount {
    let offset = pinStart + CGFloat(i) * pinSpacing
    let t = CGFloat(i) / CGFloat(pinCount - 1)
    let pinColor = CGColor(red: 0.35 + 0.35 * t, green: 0.78 - 0.30 * t, blue: 0.98, alpha: 0.85)
    ctx.setFillColor(pinColor)

    // Top & Bottom pins
    ctx.addPath(roundedRectPath(CGRect(x: offset - pinWidth / 2, y: chipRect.maxY - 6, width: pinWidth, height: pinLength), radius: 4))
    ctx.fillPath()
    ctx.addPath(roundedRectPath(CGRect(x: offset - pinWidth / 2, y: chipRect.minY - pinLength + 6, width: pinWidth, height: pinLength), radius: 4))
    ctx.fillPath()

    // Left & Right pins
    ctx.addPath(roundedRectPath(CGRect(x: chipRect.minX - pinLength + 6, y: offset - pinWidth / 2, width: pinLength, height: pinWidth), radius: 4))
    ctx.fillPath()
    ctx.addPath(roundedRectPath(CGRect(x: chipRect.maxX - 6, y: offset - pinWidth / 2, width: pinLength, height: pinWidth), radius: 4))
    ctx.fillPath()
}

// 3. Outer Glassmorphic GPU Substrate
let chipPath = roundedRectPath(chipRect, radius: 52)
ctx.saveGState()
ctx.setShadow(offset: CGSize(width: 0, height: -10), blur: 24, color: CGColor(red: 0, green: 0, blue: 0, alpha: 0.55))
ctx.addPath(chipPath)
ctx.setFillColor(CGColor(red: 0.10, green: 0.13, blue: 0.24, alpha: 0.92))
ctx.fillPath()
ctx.restoreGState()

// Substrate inner gradient highlight
ctx.saveGState()
ctx.addPath(chipPath)
ctx.clip()
let subGrad = CGGradient(
    colorsSpace: colorSpace,
    colors: [CGColor(red: 0.25, green: 0.34, blue: 0.55, alpha: 0.40), CGColor(red: 0.06, green: 0.08, blue: 0.16, alpha: 0.20)] as CFArray,
    locations: [0.0, 1.0]
)!
ctx.drawLinearGradient(subGrad, start: CGPoint(x: chipRect.minX, y: chipRect.maxY), end: CGPoint(x: chipRect.maxX, y: chipRect.minY), options: [])

// Glowing Circuit Traces radiating from inner core to pins
let coreSize: CGFloat = 286
let coreRect = CGRect(x: (size - coreSize) / 2, y: (size - coreSize) / 2, width: coreSize, height: coreSize)
ctx.setLineWidth(4.0)
ctx.setLineCap(.round)
for i in 0..<pinCount {
    let offset = pinStart + CGFloat(i) * pinSpacing
    let t = CGFloat(i) / CGFloat(pinCount - 1)
    let traceColor = CGColor(red: 0.10 + 0.62 * t, green: 0.88 - 0.42 * t, blue: 1.0, alpha: 0.65)
    ctx.setStrokeColor(traceColor)
    let innerOffset = coreRect.minX + 34 + (coreSize - 68) * t

    // Top
    ctx.move(to: CGPoint(x: offset, y: chipRect.maxY))
    ctx.addLine(to: CGPoint(x: offset, y: coreRect.maxY + 42))
    ctx.addLine(to: CGPoint(x: innerOffset, y: coreRect.maxY))
    ctx.strokePath()

    // Bottom
    ctx.move(to: CGPoint(x: offset, y: chipRect.minY))
    ctx.addLine(to: CGPoint(x: offset, y: coreRect.minY - 42))
    ctx.addLine(to: CGPoint(x: innerOffset, y: coreRect.minY))
    ctx.strokePath()

    // Left
    ctx.move(to: CGPoint(x: chipRect.minX, y: offset))
    ctx.addLine(to: CGPoint(x: coreRect.minX - 42, y: offset))
    ctx.addLine(to: CGPoint(x: coreRect.minX, y: innerOffset))
    ctx.strokePath()

    // Right
    ctx.move(to: CGPoint(x: chipRect.maxX, y: offset))
    ctx.addLine(to: CGPoint(x: coreRect.maxX + 42, y: offset))
    ctx.addLine(to: CGPoint(x: coreRect.maxX, y: innerOffset))
    ctx.strokePath()
}
ctx.restoreGState()

// Metallic border on GPU substrate
ctx.addPath(chipPath)
ctx.setStrokeColor(CGColor(red: 0.55, green: 0.72, blue: 0.95, alpha: 0.45))
ctx.setLineWidth(4.5)
ctx.strokePath()

// 4. Inner Glass Silicon Die (LLM Core)
let corePath = roundedRectPath(coreRect, radius: 34)
ctx.saveGState()
ctx.setShadow(offset: CGSize(width: 0, height: 0), blur: 28, color: CGColor(red: 0.25, green: 0.75, blue: 1.0, alpha: 0.45))
ctx.addPath(corePath)
ctx.setFillColor(CGColor(red: 0.07, green: 0.10, blue: 0.20, alpha: 0.96))
ctx.fillPath()
ctx.restoreGState()

ctx.addPath(corePath)
ctx.setStrokeColor(CGColor(red: 0.45, green: 0.85, blue: 1.0, alpha: 0.75))
ctx.setLineWidth(4.0)
ctx.strokePath()

// 5. LLM Neural Network Constellation & Central AI Spark inside Core
let center = CGPoint(x: size / 2, y: size / 2)
var nodes: [CGPoint] = []
let outerR: CGFloat = 96
let innerR: CGFloat = 54
for i in 0..<8 {
    let a = CGFloat(i) * (.pi / 4.0) + .pi / 8.0
    nodes.append(CGPoint(x: center.x + cos(a) * outerR, y: center.y + sin(a) * outerR))
}
for i in 0..<6 {
    let a = CGFloat(i) * (.pi / 3.0)
    nodes.append(CGPoint(x: center.x + cos(a) * innerR, y: center.y + sin(a) * innerR))
}

// Constellation links
ctx.setLineWidth(2.4)
for i in 0..<nodes.count {
    for j in (i + 1)..<nodes.count {
        let dx = nodes[i].x - nodes[j].x
        let dy = nodes[i].y - nodes[j].y
        let dist = sqrt(dx * dx + dy * dy)
        if dist < 115 {
            ctx.setStrokeColor(CGColor(red: 0.45, green: 0.82, blue: 1.0, alpha: 0.42))
            ctx.move(to: nodes[i])
            ctx.addLine(to: nodes[j])
            ctx.strokePath()
        }
    }
    // Link to center
    ctx.setStrokeColor(CGColor(red: 0.65, green: 0.88, blue: 1.0, alpha: 0.55))
    ctx.move(to: nodes[i])
    ctx.addLine(to: center)
    ctx.strokePath()
}

// Glowing nodes
for (idx, p) in nodes.enumerated() {
    let r: CGFloat = idx < 8 ? 6.5 : 5.5
    ctx.setFillColor(CGColor(red: 0.75, green: 0.95, blue: 1.0, alpha: 0.95))
    ctx.fillEllipse(in: CGRect(x: p.x - r, y: p.y - r, width: r * 2, height: r * 2))
}

// Central AI Spark burst
let sparkGlow = CGGradient(
    colorsSpace: colorSpace,
    colors: [
        CGColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 0.98),
        CGColor(red: 0.35, green: 0.88, blue: 1.0, alpha: 0.70),
        CGColor(red: 0.55, green: 0.35, blue: 1.0, alpha: 0.0)
    ] as CFArray,
    locations: [0.0, 0.32, 1.0]
)!
ctx.drawRadialGradient(sparkGlow, startCenter: center, startRadius: 2, endCenter: center, endRadius: 72, options: [])

// 4-point crisp AI star in center
let starPath = CGMutablePath()
let starR: CGFloat = 34
let starIn: CGFloat = 9
starPath.move(to: CGPoint(x: center.x, y: center.y + starR))
starPath.addQuadCurve(to: CGPoint(x: center.x + starR, y: center.y), control: CGPoint(x: center.x + starIn, y: center.y + starIn))
starPath.addQuadCurve(to: CGPoint(x: center.x, y: center.y - starR), control: CGPoint(x: center.x + starIn, y: center.y - starIn))
starPath.addQuadCurve(to: CGPoint(x: center.x - starR, y: center.y), control: CGPoint(x: center.x - starIn, y: center.y - starIn))
starPath.addQuadCurve(to: CGPoint(x: center.x, y: center.y + starR), control: CGPoint(x: center.x - starIn, y: center.y + starIn))
starPath.closeSubpath()
ctx.addPath(starPath)
ctx.setFillColor(CGColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 1.0))
ctx.fillPath()

ctx.restoreGState()

// Outer metallic bevel ring on macOS squircle
ctx.addPath(iconPath)
ctx.setStrokeColor(CGColor(red: 0.62, green: 0.70, blue: 0.85, alpha: 0.48))
ctx.setLineWidth(6.0)
ctx.strokePath()

// Save PNG
guard let image = ctx.makeImage() else { fatalError("Failed to make CGImage") }
let outPath = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "/tmp/AppIcon_1024.png"
let rep = NSBitmapImageRep(cgImage: image)
if let data = rep.representation(using: .png, properties: [:]) {
    try data.write(to: URL(fileURLWithPath: outPath))
    print("✅ Generated icon PNG: \(outPath)")
}

// Write native Apple .icns bundle directly (no temp dir needed)
func pngData(from cgImage: CGImage, targetSize: Int) -> Data {
    let cs = CGColorSpace(name: CGColorSpace.sRGB)!
    let c = CGContext(data: nil, width: targetSize, height: targetSize, bitsPerComponent: 8, bytesPerRow: 0, space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    c.interpolationQuality = .high
    c.draw(cgImage, in: CGRect(x: 0, y: 0, width: targetSize, height: targetSize))
    let scaled = c.makeImage()!
    return NSBitmapImageRep(cgImage: scaled).representation(using: .png, properties: [:])!
}

let icnsEntries: [(String, Int)] = [
    ("ic10", 1024), // 512x512@2x
    ("ic09", 512),  // 512x512
    ("ic08", 256),  // 256x256
    ("ic14", 512),  // 256x256@2x
    ("ic07", 128),  // 128x128
    ("ic13", 256),  // 128x128@2x
    ("ic12", 64),   // 32x32@2x
    ("ic11", 32),   // 16x16@2x
]

var chunks = Data()
for (fourCC, dim) in icnsEntries {
    let png = pngData(from: image, targetSize: dim)
    chunks.append(contentsOf: fourCC.utf8)
    var chunkLen = UInt32(8 + png.count).bigEndian
    chunks.append(Data(bytes: &chunkLen, count: 4))
    chunks.append(png)
}

var icnsData = Data("icns".utf8)
var totalLen = UInt32(8 + chunks.count).bigEndian
icnsData.append(Data(bytes: &totalLen, count: 4))
icnsData.append(chunks)

let icnsPath = CommandLine.arguments.count > 2 ? CommandLine.arguments[2] : "/Users/mw/gemini/LLM算力计算/AppIcon.icns"
try icnsData.write(to: URL(fileURLWithPath: icnsPath))
print("✅ Generated native .icns: \(icnsPath) (\(icnsData.count) bytes)")
