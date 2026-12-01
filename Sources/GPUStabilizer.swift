import Foundation
import AVFoundation
import CoreVideo
import Metal
import MetalKit
import simd

class GPUStabilizer {

    struct RegionFlowEstimate {
        let offset: SIMD2<Float>
        let confidence: Float
        let inlierCount: Int
        let sampleCount: Int
    }

    struct TrackEstimate {
        let point: SIMD2<Float>
        let confidence: Float
        let regionFlowConfidence: Float
    }

    private struct FlowMatchResult {
        var offset: SIMD2<Int32> = .zero
        var error: Float = .greatestFiniteMagnitude
        var valid: UInt32 = 0
    }

    private struct FlowCandidate {
        let sourceOffset: SIMD2<Float>
        let offset: SIMD2<Float>
        let error: Float
    }

    private struct AffineFlowModel {
        let dx: SIMD3<Float>
        let dy: SIMD3<Float>

        func predictedOffset(at point: SIMD2<Float>) -> SIMD2<Float> {
            let basis = SIMD3<Float>(1, point.x, point.y)
            return SIMD2<Float>(simd_dot(dx, basis), simd_dot(dy, basis))
        }
    }
    
    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    var textureCache: CVMetalTextureCache?
    
    var opticalFlowPipeline: MTLComputePipelineState?
    var opticalFlowMultiPointPipeline: MTLComputePipelineState?  // 并行多点光流
    var templateMatchPipeline: MTLComputePipelineState?
    var extractPatchPipeline: MTLComputePipelineState?
    var renderPipeline: MTLRenderPipelineState?
    
    // Track state
    var currentPoint: SIMD2<Float> = .zero
    var lastGoodPoint: SIMD2<Float> = .zero
    var velocity: SIMD2<Float> = .zero
    
    // 模板匹配相关
    var templateTexture: MTLTexture?
    var templatePatchSize: Int = 21
    var searchRadiusTemplate: Float = 40  // 模板搜索范围
    var frameIndex: Int = 0
    
    // 融合配置
    var flowFailThreshold: Float = 24.0    // 光流跳变阈值
    var stableConfidenceThreshold: Float = 0.005  // 稳定判定阈值
    var stableMotionThreshold: Float = 20.0       // 稳定时的运动阈值
    
    // 动态搜索半径
    var minSearchRadius: Float = 20.0
    var maxSearchRadius: Float = 120.0
    var templateRefreshInterval: Int = 12
    var templateValidationDistance: Float = 0.035
    private var trackingRegionSizePixels = SIMD2<Float>(80, 80)
    private var consecutiveLowConfidenceFrames = 0
    private var regionConfigured = false
    
    // Multi-point tracking (3x3 grid = 9 points)
    let pointOffsets: [SIMD2<Float>] = [
        SIMD2<Float>(-6, -6), SIMD2<Float>(0, -6), SIMD2<Float>(6, -6),
        SIMD2<Float>(-6, 0),  SIMD2<Float>(0, 0),  SIMD2<Float>(6, 0),
        SIMD2<Float>(-6, 6),  SIMD2<Float>(0, 6),  SIMD2<Float>(6, 6)
    ]
    
    // 配置
    var searchRadius: Int = 16  // 增大搜索范围
    var confidenceThreshold: Float = 0.15
    
    // 调试模式
    var debugMode: Bool = false

    func configureTrackingRegion(width: CGFloat, height: CGFloat) {
        regionConfigured = true
        trackingRegionSizePixels = SIMD2<Float>(
            max(24, Float(width)),
            max(24, Float(height))
        )
    }
    
    init?() {
        guard let device = MTLCreateSystemDefaultDevice() else {
            print("Metal not supported")
            return nil
        }
        self.device = device
        
        guard let queue = device.makeCommandQueue() else {
            return nil
        }
        self.commandQueue = queue
        
        var cache: CVMetalTextureCache?
        let status = CVMetalTextureCacheCreate(nil, nil, device, nil, &cache)
        if status != kCVReturnSuccess {
            print("⚠️ Metal 纹理缓存创建失败: \(status)")
        }
        self.textureCache = cache
        
        if debugMode {
            print("GPUStabilizer 初始化完成")
            print("  - opticalFlowPipeline: \(opticalFlowPipeline != nil)")
            print("  - opticalFlowMultiPointPipeline: \(opticalFlowMultiPointPipeline != nil)")
            print("  - textureCache: \(textureCache != nil)")
        }
        
        setupPipelines()
    }
    
    private func setupPipelines() {
        guard let library = loadMetalLibrary() else {
            print("Failed to load Metal library")
            return
        }
        
        // Gradient-based optical flow
        if let func_ = library.makeFunction(name: "opticalFlowGradient") {
            opticalFlowPipeline = try? device.makeComputePipelineState(function: func_)
        }
        
        // 并行多点光流 - 一次dispatch处理9个点
        if let func_ = library.makeFunction(name: "opticalFlowMultiPoint") {
            opticalFlowMultiPointPipeline = try? device.makeComputePipelineState(function: func_)
        }
        
        // Template matching pipeline
        if let func_ = library.makeFunction(name: "templateMatchParallel") {
            templateMatchPipeline = try? device.makeComputePipelineState(function: func_)
        }
        
        // Extract patch pipeline
        if let func_ = library.makeFunction(name: "extractPatch") {
            extractPatchPipeline = try? device.makeComputePipelineState(function: func_)
        }
        
        // Render pipeline
        if let vs = library.makeFunction(name: "stableVertex"),
           let fs = library.makeFunction(name: "stableFragment") {
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.vertexFunction = vs
            descriptor.fragmentFunction = fs
            descriptor.colorAttachments[0].pixelFormat = .bgra8Unorm
            
            renderPipeline = try? device.makeRenderPipelineState(descriptor: descriptor)
        }
    }

    private func loadMetalLibrary() -> MTLLibrary? {
        if let defaultLibrary = device.makeDefaultLibrary() {
            return defaultLibrary
        }

        let candidateURLs = metalSourceCandidateURLs()
        for url in candidateURLs where FileManager.default.fileExists(atPath: url.path) {
            if let source = try? String(contentsOf: url, encoding: .utf8),
               let library = try? device.makeLibrary(source: source, options: nil) {
                if debugMode {
                    print("GPUStabilizer: Loaded Metal source from \(url.path)")
                }
                return library
            }
        }

        return nil
    }

    private func metalSourceCandidateURLs() -> [URL] {
        var urls: [URL] = []

        // 安全查找 SPM resource bundle（避免 Bundle.module 的 fatalError）
        let bundleName = "StableFlow_StableFlow"
        let candidateBundles: [Bundle?] = [
            Bundle.main.url(forResource: bundleName, withExtension: "bundle")
                .flatMap { Bundle(url: $0) },
            {
                guard let resURL = Bundle.main.resourceURL else { return nil }
                return Bundle(url: resURL.appendingPathComponent("\(bundleName).bundle"))
            }(),
        ]
        for case let bundle? in candidateBundles {
            if let url = bundle.url(forResource: "Shaders", withExtension: "metal") {
                urls.append(url)
            }
        }

        // 注意：不使用 Bundle.module，因为它在非开发环境会 fatalError

        if let bundled = Bundle.main.url(forResource: "Shaders", withExtension: "metal") {
            urls.append(bundled)
        }

        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        urls.append(cwd.appendingPathComponent("Sources/Shaders.metal"))

        if let executableDir = Bundle.main.executableURL?.deletingLastPathComponent() {
            urls.append(executableDir.appendingPathComponent("Shaders.metal"))
            urls.append(executableDir.appendingPathComponent("../Resources/Shaders.metal").standardizedFileURL)
            // app bundle 内的 resource bundle 路径
            urls.append(executableDir
                .appendingPathComponent("../Resources/\(bundleName).bundle/Shaders.metal")
                .standardizedFileURL)
        }

        return urls
    }
    
    func createTexture(from pixelBuffer: CVPixelBuffer) -> MTLTexture? {
        guard let cache = textureCache else { 
            if debugMode { print("错误: textureCache 为 nil") }
            return nil 
        }
        
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        
        var cvTexture: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
            nil, cache, pixelBuffer, nil,
            .bgra8Unorm, width, height, 0, &cvTexture
        )
        
        guard status == kCVReturnSuccess, let texture = cvTexture else {
            if debugMode { print("错误: 纹理创建失败 status=\(status)") }
            return nil
        }
        
        return CVMetalTextureGetTexture(texture)
    }
    
    // 跟踪单点（带梯度特征 + 置信度）
    func trackPointWithGradient(
        prev: MTLTexture,
        curr: MTLTexture,
        point: SIMD2<Float>
    ) -> (offset: SIMD2<Float>, confidence: Float)? {
        guard let pipeline = opticalFlowPipeline else { return nil }
        
        let width = Float(prev.width)
        let height = Float(prev.height)
        
        guard let resultX = device.makeBuffer(length: MemoryLayout<UInt32>.size, options: .storageModeShared),
              let resultY = device.makeBuffer(length: MemoryLayout<UInt32>.size, options: .storageModeShared),
              let resultCount = device.makeBuffer(length: MemoryLayout<UInt32>.size, options: .storageModeShared) else {
            return nil
        }
        
        // 初始化
        var zero: UInt32 = 0
        memcpy(resultX.contents(), &zero, MemoryLayout<UInt32>.size)
        memcpy(resultY.contents(), &zero, MemoryLayout<UInt32>.size)
        memcpy(resultCount.contents(), &zero, MemoryLayout<UInt32>.size)
        
        guard let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            return nil
        }
        
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(prev, index: 0)
        encoder.setTexture(curr, index: 1)
        encoder.setBuffer(resultX, offset: 0, index: 0)
        encoder.setBuffer(resultY, offset: 0, index: 1)
        encoder.setBuffer(resultCount, offset: 0, index: 2)
        
        var pt = point
        var size = SIMD2<Float>(width, height)
        var radius = Int32(searchRadius)
        
        encoder.setBytes(&pt, length: MemoryLayout<SIMD2<Float>>.size, index: 3)
        encoder.setBytes(&size, length: MemoryLayout<SIMD2<Float>>.size, index: 4)
        encoder.setBytes(&radius, length: MemoryLayout<Int32>.size, index: 5)
        
        // This kernel searches one point; the image-sized dispatch repeated the
        // same expensive search once per pixel without producing more evidence.
        let threadsPerGroup = MTLSize(width: 1, height: 1, depth: 1)
        let numGroups = MTLSize(width: 1, height: 1, depth: 1)
        
        encoder.dispatchThreadgroups(numGroups, threadsPerThreadgroup: threadsPerGroup)
        encoder.endEncoding()
        
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        guard commandBuffer.status == .completed else { return nil }
        
        // 读取结果
        let dx = Int32(bitPattern: resultX.contents().load(as: UInt32.self))
        let dy = Int32(bitPattern: resultY.contents().load(as: UInt32.self))
        let count = Int32(bitPattern: resultCount.contents().load(as: UInt32.self))
        
        let confidence: Float = count > 0 ? 1 : 0
        
        guard count > 0 else {
            return nil  // 跟踪失败
        }
        
        let avgDx = Float(dx) / Float(count)
        let avgDy = Float(dy) / Float(count)
        
        return (SIMD2<Float>(avgDx, avgDy), confidence)
    }
    
    // 多点投票跟踪
    func trackPointMultiPoint(
        prev: MTLTexture,
        curr: MTLTexture,
        centerPoint: SIMD2<Float>
    ) -> SIMD2<Float>? {
        
        var votes: [SIMD2<Float>] = []
        var totalConfidence: Float = 0
        
        // 对9个点进行跟踪
        for offset in pointOffsets {
            let point = SIMD2<Float>(
                centerPoint.x + offset.x / Float(prev.width),
                centerPoint.y + offset.y / Float(prev.height)
            )
            
            // 边界检查
            if point.x < 0.02 || point.x > 0.98 || point.y < 0.02 || point.y > 0.98 {
                continue
            }
            
            if let result = trackPointWithGradient(prev: prev, curr: curr, point: point) {
                // 置信度高才接受
                if result.confidence > confidenceThreshold {
                    votes.append(result.offset)
                    totalConfidence += result.confidence
                }
            }
        }
        
        // 需要至少3个点成功才认为是稳定的
        guard votes.count >= 3 else {
            return nil
        }
        
        // 加权平均
        var avgX: Float = 0
        var avgY: Float = 0
        
        for vote in votes {
            avgX += vote.x
            avgY += vote.y
        }
        
        avgX /= Float(votes.count)
        avgY /= Float(votes.count)
        
        // 限制最大跳变
        let maxJump: Float = 20.0
        avgX = max(-maxJump, min(maxJump, avgX))
        avgY = max(-maxJump, min(maxJump, avgY))
        
        return SIMD2<Float>(avgX, avgY)
    }
    
    func trackPointMultiPointParallel(
        prev: MTLTexture,
        curr: MTLTexture,
        centerPoint: SIMD2<Float>
    ) -> SIMD2<Float>? {
        estimateRegionFlow(prev: prev, curr: curr, centerPoint: centerPoint)?.offset
    }

    // 并行区域光流：在用户框选区域内取样，再用鲁棒统计求位移。
    private func estimateRegionFlow(
        prev: MTLTexture,
        curr: MTLTexture,
        centerPoint: SIMD2<Float>
    ) -> RegionFlowEstimate? {
        
        guard let pipeline = opticalFlowMultiPointPipeline else {
            guard let offset = trackPointMultiPoint(prev: prev, curr: curr, centerPoint: centerPoint) else {
                return nil
            }
            return RegionFlowEstimate(
                offset: offset,
                confidence: 0.35,
                inlierCount: pointOffsets.count,
                sampleCount: pointOffsets.count
            )
        }
        
        let width = Float(prev.width)
        let height = Float(prev.height)
        
        let points = regionConfigured ? trackingPoints(
            around: centerPoint,
            textureWidth: prev.width,
            textureHeight: prev.height
        ) : pointOffsets.map { centerPoint + $0 / SIMD2<Float>(width, height) }
        guard !points.isEmpty else { return nil }
        
        let resultLength = MemoryLayout<FlowMatchResult>.stride * points.count
        guard let resultBuffer = device.makeBuffer(length: resultLength, options: .storageModeShared) else {
            return nil
        }
        memset(resultBuffer.contents(), 0, resultLength)
        
        guard let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            return nil
        }
        
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(prev, index: 0)
        encoder.setTexture(curr, index: 1)
        encoder.setBuffer(resultBuffer, offset: 0, index: 0)
        
        var size = SIMD2<Float>(width, height)
        var radius = Int32(searchRadius)
        var numPoints = Int32(points.count)
        
        points.withUnsafeBytes { rawBuffer in
            if let baseAddress = rawBuffer.baseAddress {
                encoder.setBytes(baseAddress, length: rawBuffer.count, index: 1)
            }
        }
        encoder.setBytes(&size, length: MemoryLayout<SIMD2<Float>>.stride, index: 2)
        encoder.setBytes(&radius, length: MemoryLayout<Int32>.stride, index: 3)
        encoder.setBytes(&numPoints, length: MemoryLayout<Int32>.stride, index: 4)

        let threadWidth = max(1, min(points.count, pipeline.maxTotalThreadsPerThreadgroup))
        encoder.dispatchThreads(
            MTLSize(width: points.count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threadWidth, height: 1, depth: 1)
        )
        encoder.endEncoding()
        
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        
        guard commandBuffer.status == .completed else { return nil }
        let matches = resultBuffer.contents().bindMemory(
            to: FlowMatchResult.self,
            capacity: points.count
        )
        var candidates: [FlowCandidate] = []
        candidates.reserveCapacity(points.count)
        for index in 0..<points.count {
            let match = matches[index]
            guard match.valid >= (regionConfigured ? 2 : 1), match.error.isFinite else { continue }
            candidates.append(FlowCandidate(
                sourceOffset: SIMD2<Float>(
                    (points[index].x - centerPoint.x) * width,
                    (points[index].y - centerPoint.y) * height
                ),
                offset: SIMD2<Float>(Float(match.offset.x), Float(match.offset.y)),
                error: match.error
            ))
        }

        if !regionConfigured {
            guard !candidates.isEmpty else { return nil }
            let offset = candidates.reduce(SIMD2<Float>.zero) { $0 + $1.offset } / Float(candidates.count)
            return RegionFlowEstimate(offset: offset, confidence: 1, inlierCount: candidates.count, sampleCount: points.count)
        }
        return robustFlowEstimate(candidates, sampleCount: points.count)
    }

    private func trackingPoints(
        around center: SIMD2<Float>,
        textureWidth: Int,
        textureHeight: Int
    ) -> [SIMD2<Float>] {
        let xFractions: [Float] = [-0.72, -0.36, 0, 0.36, 0.72]
        let yFractions: [Float] = [-0.72, -0.36, 0, 0.36, 0.72]
        let marginX = Float(searchRadius + 5) / Float(max(textureWidth, 1))
        let marginY = Float(searchRadius + 5) / Float(max(textureHeight, 1))
        let halfWidth = min(trackingRegionSizePixels.x * 0.5, Float(textureWidth) * 0.2)
        let halfHeight = min(trackingRegionSizePixels.y * 0.5, Float(textureHeight) * 0.2)

        var points: [SIMD2<Float>] = []
        points.reserveCapacity(xFractions.count * yFractions.count)
        for fy in yFractions {
            for fx in xFractions {
                let point = SIMD2<Float>(
                    center.x + fx * halfWidth / Float(max(textureWidth, 1)),
                    center.y + fy * halfHeight / Float(max(textureHeight, 1))
                )
                if point.x >= marginX, point.x <= 1 - marginX,
                   point.y >= marginY, point.y <= 1 - marginY {
                    points.append(point)
                }
            }
        }

        if points.count < 5,
           center.x >= marginX, center.x <= 1 - marginX,
           center.y >= marginY, center.y <= 1 - marginY {
            return [center]
        }
        return points
    }

    private func robustFlowEstimate(
        _ candidates: [FlowCandidate],
        sampleCount: Int
    ) -> RegionFlowEstimate? {
        guard candidates.count >= max(3, sampleCount / 5) else { return nil }

        let initialModel = fitAffineFlow(candidates)
        let medianOffset = SIMD2<Float>(
            median(candidates.map { $0.offset.x }),
            median(candidates.map { $0.offset.y })
        )
        let residuals = candidates.map { candidate -> Float in
            let predicted = initialModel?.predictedOffset(at: candidate.sourceOffset) ?? medianOffset
            return hypot(candidate.offset.x - predicted.x, candidate.offset.y - predicted.y)
        }
        let medianResidual = median(residuals)
        let deviations = residuals.map { abs($0 - medianResidual) }
        let mad = median(deviations)
        let inlierLimit = max(1.25, medianResidual + max(1.0, mad * 2.8))

        let inliers = zip(candidates, residuals).compactMap { candidate, residual in
            residual <= inlierLimit ? candidate : nil
        }
        guard inliers.count >= max(3, sampleCount / 5) else { return nil }

        var errorSum: Float = 0
        for candidate in inliers {
            errorSum += candidate.error
        }

        let meanError = errorSum / Float(inliers.count)
        let support = Float(inliers.count) / Float(max(sampleCount, 1))
        let matchQuality = max(0, min(1, 1 - meanError / 0.15))
        let residualQuality = max(0, min(1, 1 - medianResidual / 4))
        let confidence = max(
            0,
            min(1, support * 0.55 + matchQuality * 0.30 + residualQuality * 0.15)
        )
        let maxJump = max(20, Float(searchRadius))
        // The affine model is valuable for rejecting scale/rotation-consistent
        // samples, but its intercept can drift on repeated textures. The
        // coordinate median of affine inliers is the safer center translation.
        var offset = SIMD2<Float>(
            median(inliers.map { $0.offset.x }),
            median(inliers.map { $0.offset.y })
        )
        offset.x = max(-maxJump, min(maxJump, offset.x))
        offset.y = max(-maxJump, min(maxJump, offset.y))

        return RegionFlowEstimate(
            offset: offset,
            confidence: confidence,
            inlierCount: inliers.count,
            sampleCount: sampleCount
        )
    }

    private func fitAffineFlow(_ candidates: [FlowCandidate]) -> AffineFlowModel? {
        guard candidates.count >= 6 else { return nil }

        var normal = [[Double]](
            repeating: [Double](repeating: 0, count: 3),
            count: 3
        )
        var targetX = [Double](repeating: 0, count: 3)
        var targetY = [Double](repeating: 0, count: 3)

        for candidate in candidates {
            let basis = [
                1.0,
                Double(candidate.sourceOffset.x),
                Double(candidate.sourceOffset.y),
            ]
            let weight = min(12.0, max(1.0, 1.0 / Double(candidate.error + 0.02)))
            for row in 0..<3 {
                targetX[row] += weight * basis[row] * Double(candidate.offset.x)
                targetY[row] += weight * basis[row] * Double(candidate.offset.y)
                for column in 0..<3 {
                    normal[row][column] += weight * basis[row] * basis[column]
                }
            }
        }

        guard let coefficientsX = solve3x3(normal, targetX),
              let coefficientsY = solve3x3(normal, targetY) else {
            return nil
        }
        return AffineFlowModel(
            dx: SIMD3<Float>(coefficientsX.map(Float.init)),
            dy: SIMD3<Float>(coefficientsY.map(Float.init))
        )
    }

    private func solve3x3(_ matrix: [[Double]], _ target: [Double]) -> [Double]? {
        guard matrix.count == 3, target.count == 3 else { return nil }
        var augmented = (0..<3).map { row in
            matrix[row] + [target[row]]
        }

        for column in 0..<3 {
            guard let pivotRow = (column..<3).max(by: {
                abs(augmented[$0][column]) < abs(augmented[$1][column])
            }), abs(augmented[pivotRow][column]) > 1e-9 else {
                return nil
            }
            if pivotRow != column {
                augmented.swapAt(pivotRow, column)
            }

            let pivot = augmented[column][column]
            for valueIndex in column..<4 {
                augmented[column][valueIndex] /= pivot
            }
            for row in 0..<3 where row != column {
                let factor = augmented[row][column]
                for valueIndex in column..<4 {
                    augmented[row][valueIndex] -= factor * augmented[column][valueIndex]
                }
            }
        }

        return augmented.map { $0[3] }
    }

    private func median(_ values: [Float]) -> Float {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let middle = sorted.count / 2
        if sorted.count.isMultiple(of: 2) {
            return (sorted[middle - 1] + sorted[middle]) * 0.5
        }
        return sorted[middle]
    }
    
    // 主跟踪函数
    func track(
        prev: MTLTexture,
        curr: MTLTexture,
        centerPoint: SIMD2<Float>
    ) -> SIMD2<Float> {
        
        // 使用多点投票
        if let offset = trackPointMultiPoint(prev: prev, curr: curr, centerPoint: centerPoint) {
            
            // 计算新位置
            let newX = centerPoint.x + offset.x / Float(curr.width)
            let newY = centerPoint.y + offset.y / Float(curr.height)
            
            // 惯性平滑 (0.7 old + 0.3 new)
            currentPoint = SIMD2<Float>(
                currentPoint.x * 0.7 + newX * 0.3,
                currentPoint.y * 0.7 + newY * 0.3
            )
            
            velocity = offset
            lastGoodPoint = currentPoint
        } else {
            // 跟踪失败，保持位置并衰减速度
            velocity = velocity * 0.5
        }
        
        return currentPoint
    }
    
    // 渲染
    func applyTransform(input: MTLTexture, output: MTLTexture, offset: SIMD2<Float>, scale: Float) {
        guard let pipeline = renderPipeline,
              let commandBuffer = commandQueue.makeCommandBuffer() else {
            return
        }
        
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = output
        descriptor.colorAttachments[0].loadAction = .clear
        descriptor.colorAttachments[0].storeAction = .store
        descriptor.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else {
            return
        }
        
        encoder.setRenderPipelineState(pipeline)
        encoder.setFragmentTexture(input, index: 0)
        
        var off = offset
        var sc = scale
        encoder.setFragmentBytes(&off, length: MemoryLayout<SIMD2<Float>>.size, index: 0)
        encoder.setFragmentBytes(&sc, length: MemoryLayout<Float>.size, index: 1)
        
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        encoder.endEncoding()
        
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
    }
    
    // ============================================================
    // 模板匹配相关功能
    // ============================================================
    
    // 初始化模板（从当前帧提取patch）
    func initTemplate(from texture: MTLTexture, at point: SIMD2<Float>) {
        let size = templatePatchSize
        
        // 创建模板纹理
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r8Unorm,
            width: size,
            height: size,
            mipmapped: false
        )
        descriptor.usage = [.shaderRead, .shaderWrite]
        
        guard let patchTex = device.makeTexture(descriptor: descriptor) else {
            print("Failed to create patch texture")
            return
        }

        guard let pipeline = extractPatchPipeline,
              let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            return
        }
        
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(texture, index: 0)
        encoder.setTexture(patchTex, index: 1)
        
        var center = point
        var imageSize = SIMD2<Float>(Float(texture.width), Float(texture.height))
        
        encoder.setBytes(&center, length: MemoryLayout<SIMD2<Float>>.size, index: 0)
        encoder.setBytes(&imageSize, length: MemoryLayout<SIMD2<Float>>.size, index: 1)
        
        let threadsPerGroup = MTLSize(width: 16, height: 16, depth: 1)
        let numGroups = MTLSize(
            width: (size + 15) / 16,
            height: (size + 15) / 16,
            depth: 1
        )
        
        encoder.dispatchThreadgroups(numGroups, threadsPerThreadgroup: threadsPerGroup)
        encoder.endEncoding()
        
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        guard commandBuffer.status == .completed else { return }
        
        self.templateTexture = patchTex
        print("Template initialized at \(point)")
    }
    
    // 更新模板（每隔N帧）
    func updateTemplate(from texture: MTLTexture, at point: SIMD2<Float>) {
        initTemplate(from: texture, at: point)
    }
    
    // 模板匹配搜索（全局搜索）
    func templateMatch(texture: MTLTexture, around searchCenter: SIMD2<Float>? = nil) -> (position: SIMD2<Float>, error: Float)? {
        guard let templateTex = templateTexture,
              let pipeline = templateMatchPipeline else {
            return nil
        }
        
        let searchR = Int(searchRadiusTemplate)
        let totalWidth = searchR * 2 + 1
        let totalCandidates = totalWidth * totalWidth
        
        // 创建误差buffer
        guard let errorsBuffer = device.makeBuffer(
            length: totalCandidates * MemoryLayout<Float>.size,
            options: .storageModeShared
        ) else {
            return nil
        }
        
        // 初始化误差为最大值
        let initErrors = [Float](repeating: 1e9, count: totalCandidates)
        memcpy(errorsBuffer.contents(), initErrors, totalCandidates * MemoryLayout<Float>.size)
        
        guard let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            return nil
        }
        
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(texture, index: 0)
        encoder.setTexture(templateTex, index: 1)
        encoder.setBuffer(errorsBuffer, offset: 0, index: 0)
        
        var center = searchCenter ?? currentPoint
        var imageSize = SIMD2<Float>(Float(texture.width), Float(texture.height))
        var radius = searchRadiusTemplate
        
        encoder.setBytes(&center, length: MemoryLayout<SIMD2<Float>>.size, index: 1)
        encoder.setBytes(&imageSize, length: MemoryLayout<SIMD2<Float>>.size, index: 2)
        encoder.setBytes(&radius, length: MemoryLayout<Float>.size, index: 3)
        
        let threadsPerGroup = MTLSize(width: 16, height: 16, depth: 1)
        let numGroups = MTLSize(
            width: (totalWidth + 15) / 16,
            height: (totalWidth + 15) / 16,
            depth: 1
        )
        
        encoder.dispatchThreadgroups(numGroups, threadsPerThreadgroup: threadsPerGroup)
        encoder.endEncoding()
        
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        guard commandBuffer.status == .completed else { return nil }
        
        // 找最小误差
        let errors = errorsBuffer.contents().bindMemory(to: Float.self, capacity: totalCandidates)
        
        var minError: Float = 1e9
        var minIndex: Int = 0
        var minDistanceSquared = Int.max

        for i in 0..<totalCandidates {
            let dx = i % totalWidth - searchR
            let dy = i / totalWidth - searchR
            let distanceSquared = dx * dx + dy * dy
            if errors[i] < minError ||
                (errors[i] == minError && distanceSquared < minDistanceSquared) {
                minError = errors[i]
                minIndex = i
                minDistanceSquared = distanceSquared
            }
        }

        // A minimum index exists even when no candidate was evaluated. Never
        // turn the sentinel into a successful recovery and replace the template.
        guard minError.isFinite, minError < 1e9 else {
            return nil
        }

        // 计算最佳位置
        let dx = minIndex % (searchR * 2 + 1) - searchR
        let dy = minIndex / (searchR * 2 + 1) - searchR
        
        let bestPosition = SIMD2<Float>(
            center.x + Float(dx) / Float(texture.width),
            center.y + Float(dy) / Float(texture.height)
        )
        
        return (bestPosition, minError)
    }
    
    // ============================================================
    // 融合跟踪（光流 + 模板匹配）
    // ============================================================
    
    // 带重定位的跟踪
    func trackWithRecovery(
        prev: MTLTexture,
        curr: MTLTexture,
        centerPoint: SIMD2<Float>
    ) -> SIMD2<Float> {
        
        frameIndex += 1
        
        // 第一次初始化模板
        if templateTexture == nil {
            initTemplate(from: prev, at: centerPoint)
            currentPoint = centerPoint
            lastGoodPoint = centerPoint
            // Initialization uses prev; still track prev -> curr on this call.
        }
        
        // 1. 光流跟踪
        // 🚀 使用并行多点光流（大幅提速）
        let flowOffset = trackPointMultiPointParallel(prev: prev, curr: curr, centerPoint: centerPoint)
        
        // 2. 计算光流是否失效
        var flowValid = false
        var flowResult = centerPoint
        var motion: Float = 0
        
        if let offset = flowOffset {
            motion = hypot(offset.x, offset.y)
            
            // 检查跳变是否过大
            if motion < flowFailThreshold {
                flowValid = true
                flowResult = SIMD2<Float>(
                    centerPoint.x + offset.x / Float(curr.width),
                    centerPoint.y + offset.y / Float(curr.height)
                )
            }
        }
        
        // 3. 动态搜索半径（基于速度）
        searchRadiusTemplate = min(max(motion * 2.0, minSearchRadius), maxSearchRadius)
        
        // 4. 模板匹配（失效时 OR 每5帧验证）
        var templateResult: SIMD2<Float>?
        var needsRecovery = false
        
        if !flowValid {
            // 光流失败，强制用模板匹配
            needsRecovery = true
            templateResult = templateMatch(texture: curr)?.position
        } else if frameIndex % 5 == 0 {
            // 即使光流有效，也每隔5帧做一次模板匹配验证
            templateResult = templateMatch(texture: curr)?.position
        }
        
        // 5. 融合策略：不是加权平均，而是选择信任谁
        var finalPoint: SIMD2<Float>
        
        if needsRecovery, let tmpl = templateResult {
            // 关键恢复：用模板匹配结果强制拉回
            finalPoint = tmpl
            updateTemplate(from: curr, at: finalPoint)
            if debugMode {
                print("🔄 Recovery: flow failed (motion=\(motion)), using template match")
            }
        } else if flowValid {
            // 光流有效，信任光流
            finalPoint = flowResult

            // 只在模板验证也一致时，低频刷新模板，避免模板追着背景一起漂。
            if let tmpl = templateResult {
                let disagreement = hypot(tmpl.x - flowResult.x, tmpl.y - flowResult.y)
                let shouldRefreshTemplate =
                    disagreement < templateValidationDistance &&
                    motion < stableMotionThreshold * 0.35 &&
                    frameIndex % max(templateRefreshInterval, 1) == 0
                if shouldRefreshTemplate && templateTexture != nil {
                    updateTemplate(from: curr, at: finalPoint)
                }
            }
        } else if let tmpl = templateResult {
            // 只有模板有效
            finalPoint = tmpl
            updateTemplate(from: curr, at: finalPoint)
        } else {
            // 都失败，退回最近一次可靠位置，避免继续把漂移累积进轨迹。
            finalPoint = lastGoodPoint
            if debugMode {
                print("⚠️ Both flow and template failed!")
            }
        }
        
        // 7. 边界检查
        finalPoint.x = max(0.05, min(0.95, finalPoint.x))
        finalPoint.y = max(0.05, min(0.95, finalPoint.y))
        
        // 8. 跟踪层不要再引入明显滞后。
        // 之前这里的惯性平滑会让点位在持续运动时总慢半拍，
        // 后面的“特征居中”再怎么补偿，也是在追一个已经落后的点。
        let trackingBlend: Float
        if needsRecovery {
            trackingBlend = 0.82
        } else if flowValid {
            trackingBlend = 0.99
        } else {
            trackingBlend = 0.92
        }

        currentPoint = SIMD2<Float>(
            currentPoint.x + (finalPoint.x - currentPoint.x) * trackingBlend,
            currentPoint.y + (finalPoint.y - currentPoint.y) * trackingBlend
        )

        if flowValid || templateResult != nil {
            lastGoodPoint = currentPoint
        }

        return currentPoint
    }

    func trackWithRecoveryEstimate(
        prev: MTLTexture,
        curr: MTLTexture,
        centerPoint: SIMD2<Float>
    ) -> TrackEstimate {

        frameIndex += 1

        if templateTexture == nil {
            initTemplate(from: prev, at: centerPoint)
            currentPoint = centerPoint
            lastGoodPoint = centerPoint
        }

        let flowEstimate = estimateRegionFlow(prev: prev, curr: curr, centerPoint: centerPoint)
        var flowValid = false
        var flowResult = centerPoint
        var motion: Float = 0

        if let flowEstimate {
            motion = hypot(flowEstimate.offset.x, flowEstimate.offset.y)
            if motion < flowFailThreshold, flowEstimate.confidence >= 0.30 {
                flowValid = true
                flowResult = SIMD2<Float>(
                    centerPoint.x + flowEstimate.offset.x / Float(curr.width),
                    centerPoint.y + flowEstimate.offset.y / Float(curr.height)
                )
            }
        }

        if !flowValid {
            consecutiveLowConfidenceFrames += 1
        }
        let expandedRecoveryRadius = minSearchRadius + Float(consecutiveLowConfidenceFrames * 8)
        searchRadiusTemplate = min(
            max(max(motion * 2.0, minSearchRadius), expandedRecoveryRadius),
            maxSearchRadius
        )

        let dimensions = SIMD2<Float>(Float(curr.width), Float(curr.height))
        let prediction = Float(min(consecutiveLowConfidenceFrames, 6))
        let searchCenter = flowValid ? flowResult : lastGoodPoint + velocity * prediction / dimensions
        let match = templateMatch(texture: curr, around: searchCenter)
        let trusted = match.flatMap { $0.error < 0.08 ? $0 : nil }
        var point = lastGoodPoint
        var confidence: Float = 0
        if flowValid, let flowEstimate {
            point = flowResult
            velocity = flowEstimate.offset
            confidence = flowEstimate.confidence
            if let trusted {
                let distance = simd_length((trusted.position - flowResult) * dimensions)
                let tolerance = max(3, min(max(trackingRegionSizePixels.x, trackingRegionSizePixels.y) * 0.16, 14))
                consecutiveLowConfidenceFrames = 0
                if distance > tolerance {
                    point = trusted.position
                    confidence = min(confidence, 0.25)
                } else if motion < stableMotionThreshold * 0.35, frameIndex % max(templateRefreshInterval, 1) == 0 {
                    updateTemplate(from: curr, at: point)
                }
            } else {
                confidence = min(confidence, 0.20)
                consecutiveLowConfidenceFrames = min(consecutiveLowConfidenceFrames + 1, 20)
            }
        } else if let trusted {
            point = trusted.position
            confidence = min(0.27, max(0.12, (0.08 - trusted.error) / 0.08 * 0.27))
        }

        currentPoint = simd_clamp(point, .zero, SIMD2<Float>(repeating: 1))
        if confidence >= 0.30 { lastGoodPoint = currentPoint }
        return TrackEstimate(point: currentPoint, confidence: confidence, regionFlowConfidence: flowEstimate?.confidence ?? 0)
    }

    func reanchor(to texture: MTLTexture, at point: SIMD2<Float>) {
        currentPoint = point
        lastGoodPoint = point
        velocity = .zero
        templateTexture = nil
        initTemplate(from: texture, at: point)
    }

    func relocatePreservingTemplate(to point: SIMD2<Float>) {
        currentPoint = point
        velocity = .zero
    }
}
