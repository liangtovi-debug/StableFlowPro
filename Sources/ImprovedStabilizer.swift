import Foundation
import AVFoundation
import CoreVideo
import CoreImage
import Metal
import Vision
import Accelerate

struct StabilizationAnalysis {
    let frameSize: CGSize
    let rawTrajectory: [CGPoint]
    let smoothedTrajectory: [CGPoint]
    let renderedTrajectory: [CGPoint]
    let transforms: [CGPoint]
    let isCentering: Bool
    let cropRatio: Double
    let cropLimited: Bool
    let meanCenterError: Double
    let maxCenterError: Double
    let meanTransformDelta: Double
    let maxTransformDelta: Double
}

class ImprovedStabilizer {

    private struct TrackingSample {
        let point: CGPoint
        let presentationTime: CMTime
        let confidence: Float
    }

    private struct VisionCorrectionAnchor {
        let frameIndex: Int
        let correctionPixels: CGPoint
    }
    
    var gpuStabilizer: GPUStabilizer?
    private let ciContext: CIContext = {
        if let device = MTLCreateSystemDefaultDevice() {
            return CIContext(mtlDevice: device, options: [
                .cacheIntermediates: false,
                .priorityRequestLow: false
            ])
        }
        return CIContext(options: nil)
    }()
    private(set) var lastAnalysis: StabilizationAnalysis?
    private(set) var lastWarning: String?
    
    // 调试模式
    var debugMode: Bool = false

    func reset() {
        gpuStabilizer = nil
        lastAnalysis = nil
        lastWarning = nil
    }
    
    func stabilizeVideo(
        inputURL: URL,
        outputURL: URL,
        trackingPoint: CGPoint?,
        trackingBoxSize: CGSize = CGSize(width: 80, height: 80),
        exportFormat: String = "mp4",
        processingQuality: String = "平衡",
        smoothFactor: Double = 0.5,
        stabilizeStrength: Double = 0.8,
        rollingShutterCompensation: Bool = true,
        clipStart: Double = 0,
        clipEnd: Double = 1,
        progressHandler: @escaping (Double, String) -> Void
    ) -> Bool {
        lastAnalysis = nil
        lastWarning = nil
        var succeeded = false
        defer {
            if !succeeded { lastAnalysis = nil }
        }

        guard inputURL.standardizedFileURL.resolvingSymlinksInPath() != outputURL.standardizedFileURL.resolvingSymlinksInPath() else {
            progressHandler(1.0, "错误：输入和输出不能是同一文件")
            return false
        }
        guard smoothFactor.isFinite, (0...1).contains(smoothFactor),
              stabilizeStrength.isFinite, (0...1).contains(stabilizeStrength),
              trackingBoxSize.width.isFinite, trackingBoxSize.height.isFinite,
              trackingBoxSize.width > 0, trackingBoxSize.height > 0,
              trackingPoint.map({ $0.x.isFinite && $0.y.isFinite }) ?? true else {
            progressHandler(1.0, "错误：无效处理参数")
            return false
        }
        
        // 调试信息
        if debugMode {
            print("=== StableFlow GPU 调试 ===")
            print("输入: \(inputURL.lastPathComponent)")
            print("GPU 可用: \(MTLCreateSystemDefaultDevice() != nil)")
        }
        
        let asset = AVURLAsset(url: inputURL)

        guard let videoInfo = loadVideoInfo(for: asset) else {
            progressHandler(1.0, "错误：无法读取视频轨道")
            if debugMode { print("错误: 无视频轨道") }
            return false
        }

        let videoTrack = videoInfo.track
        let preferredTransform = videoInfo.preferredTransform
        let totalDuration = CMTimeGetSeconds(videoInfo.duration)
        let fps = Double(videoInfo.nominalFrameRate)

        guard videoInfo.naturalSize.width.isFinite, videoInfo.naturalSize.height.isFinite,
              videoInfo.naturalSize.width > 0, videoInfo.naturalSize.height > 0,
              videoInfo.naturalSize.width <= CGFloat(Int32.max),
              videoInfo.naturalSize.height <= CGFloat(Int32.max),
              fps.isFinite, fps > 0, fps <= Double(Int32.max),
              let clipTimeRange = Self.makeClipTimeRange(
                duration: videoInfo.duration, clipStart: clipStart, clipEnd: clipEnd
              ) else {
            progressHandler(1.0, "错误：无效视频或裁切参数")
            return false
        }
        let width = Int(videoInfo.naturalSize.width)
        let height = Int(videoInfo.naturalSize.height)
        
        if debugMode {
            print("视频: \(width)x\(height), \(fps)fps, \(totalDuration)s")
        }
        
        guard width > 0 && height > 0 && fps > 0 else {
            progressHandler(1.0, "错误：无效视频参数")
            return false
        }
        
        let clipStartTime = clipTimeRange.start
        let clipDuration = CMTimeGetSeconds(clipTimeRange.duration)
        guard (clipDuration * fps).isFinite, clipDuration * fps < Double(Int.max) else {
            progressHandler(1.0, "错误：视频时长或帧率过大")
            return false
        }
        
        // 跟踪点
        let trackX: CGFloat
        let trackY: CGFloat
        if let tp = trackingPoint {
            trackX = tp.x
            trackY = tp.y
        } else {
            trackX = CGFloat(width) / 2
            trackY = CGFloat(height) / 2
        }
        
        let settings: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ]
        
        var trajectory: [(x: Float, y: Float)] = []
        var usedVisionTracking = false
        var trackedSamples: [TrackingSample] = []

        if trackingPoint != nil {
            progressHandler(0.05, "Vision 特征跟踪...")
            if let visionTrajectory = trackTrajectoryWithVision(
                asset: asset,
                videoTrack: videoTrack,
                settings: settings,
                clipTimeRange: clipTimeRange,
                clipDuration: clipDuration,
                fps: fps,
                initialPoint: CGPoint(x: trackX, y: trackY),
                trackingBoxSize: trackingBoxSize,
                frameSize: CGSize(width: width, height: height),
                progressHandler: progressHandler
            ) {
                trackedSamples = visionTrajectory
                trajectory = visionTrajectory.map { (x: Float($0.point.x), y: Float($0.point.y)) }
                usedVisionTracking = true
            }
        }
        
        if trajectory.isEmpty {
            // Initialize GPU stabilizer with more checks
            guard let gpu = GPUStabilizer() else {
                progressHandler(1.0, "错误：GPU 不可用")
                if debugMode { print("错误: GPUStabilizer 初始化失败") }
                return false
            }
            gpu.debugMode = debugMode
            
            // 检查 pipeline
            if gpu.opticalFlowPipeline == nil && gpu.opticalFlowMultiPointPipeline == nil {
                progressHandler(1.0, "错误：GPU Pipeline 不可用")
                if debugMode { print("错误: 所有 GPU pipeline 都为空") }
                return false
            }
            
            gpuStabilizer = gpu
            
            if debugMode { print("GPU 初始化成功，开始读取视频...") }
            
            // 初始化跟踪点（归一化坐标）
            gpu.currentPoint = SIMD2<Float>(
                Float(trackX) / Float(width),
                Float(trackY) / Float(height)
            )
            gpu.lastGoodPoint = gpu.currentPoint
            gpu.velocity = .zero
            
            progressHandler(0.05, "GPU 多点跟踪...")
            
            // ─── 第一遍：GPU 光流跟踪轨迹 ─────────────────────────────
            guard let reader = try? AVAssetReader(asset: asset) else {
                progressHandler(1.0, "错误：无法打开视频")
                return false
            }
            
            let output = AVAssetReaderTrackOutput(track: videoTrack, outputSettings: settings)
            guard reader.canAdd(output) else {
                progressHandler(1.0, "错误：无法读取视频轨道")
                return false
            }
            reader.add(output)
            reader.timeRange = clipTimeRange
            guard reader.startReading() else {
                progressHandler(1.0, "错误：无法开始读取视频")
                return false
            }
            
            var prevTexture: MTLTexture?
            var frameCount = 0
            let totalFrames = Int(clipDuration * fps)
            let trackingProgressInterval = max(1, totalFrames / 120)
            
            var trackingFailed = false
            while !trackingFailed, let sample = output.copyNextSampleBuffer() {
                let pts = CMSampleBufferGetPresentationTimeStamp(sample)
                guard Self.includesPresentationTime(pts, in: clipTimeRange) else { continue }
                autoreleasepool {
                    guard let pixelBuf = CMSampleBufferGetImageBuffer(sample),
                          let currTexture = gpu.createTexture(from: pixelBuf) else {
                        trackingFailed = true
                        return
                    }
                    
                    defer {
                        prevTexture = currTexture
                        frameCount += 1
                        if frameCount == 1 || frameCount == totalFrames || frameCount % trackingProgressInterval == 0 {
                            let prog = 0.05 + Double(frameCount) / Double(max(totalFrames, 1)) * 0.4
                            progressHandler(min(prog, 0.45), "GPU 跟踪中 \(frameCount)/\(totalFrames)")
                        }
                    }
                    
                    if let prev = prevTexture {
                        let trackedPoint = gpu.trackWithRecovery(prev: prev, curr: currTexture, centerPoint: gpu.currentPoint)
                        gpu.currentPoint = trackedPoint
                    }
                    
                    trajectory.append((x: gpu.currentPoint.x, y: gpu.currentPoint.y))
                }
            }
            guard !trackingFailed, reader.status == .completed else {
                reader.cancelReading()
                progressHandler(1.0, "错误：视频跟踪读取失败")
                return false
            }
        }
        
        guard trajectory.count > 2 else {
            progressHandler(1.0, "错误：轨迹数据不足")
            return false
        }
        
        // ─── 第二步：轨迹平滑 ─────────────────────────────
        progressHandler(0.45, "平滑轨迹...")
        
        // 有显式选中的跟踪点时，目标是把该特征拉到画面中心。
        // 否则走普通防抖：只补偿原始轨迹与平滑轨迹之间的抖动量。
        let shouldCenterTrackedFeature = trackingPoint != nil
        let rawTrajectory = trackedSamples.isEmpty ? repairFrozenTrajectorySegments(trajectory) : trajectory
        let filteredTrajectory = trackedSamples.isEmpty ? suppressTrajectoryOutliers(rawTrajectory) : rawTrajectory
        let centerLockTrajectory = shouldCenterTrackedFeature
            ? refineCenterLockTrajectory(
                filteredTrajectory,
                confidences: trackedSamples.map(\.confidence),
                fps: fps,
                frameWidth: width,
                frameHeight: height
            )
            : filteredTrajectory
        let qualityKey = processingQuality.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let qualityWindowMultiplier: Double
        let bitrateMultiplier: Double
        switch qualityKey {
        case "快速", "fast":
            qualityWindowMultiplier = 0.85
            bitrateMultiplier = 0.8
        case "最佳", "best":
            qualityWindowMultiplier = 1.2
            bitrateMultiplier = 1.35
        default:
            qualityWindowMultiplier = 1.0
            bitrateMultiplier = 1.0
        }
        let windowSize = max(7, Int(fps * smoothFactor * 0.5 * qualityWindowMultiplier))
        let smoothTrajectory = shouldCenterTrackedFeature
            ? centerLockTrajectory
            : smoothGPU(
                smoothGPU(filteredTrajectory, windowSize: windowSize),
                windowSize: max(3, windowSize / 2)
            )
        
        if debugMode {
            print("=== 轨迹调试 ===")
            print("来源: \(usedVisionTracking ? "Vision" : "GPU")")
            print("轨迹点数: \(rawTrajectory.count)")
            if !rawTrajectory.isEmpty {
                print("首帧: (\(rawTrajectory[0].x), \(rawTrajectory[0].y))")
                print("末帧: (\(rawTrajectory[rawTrajectory.count-1].x), \(rawTrajectory[rawTrajectory.count-1].y))")
            }
        }
        
        // ─── 第三步：计算补偿 ─────────────────────────────
        let centerX: Float = 0.5
        let centerY: Float = 0.5
        
        let desiredCenterTransforms = shouldCenterTrackedFeature
            ? Self.centerFollowTransforms(
                for: centerLockTrajectory, width: width, height: height,
                fps: fps, strength: stabilizeStrength
            )
            : []
        var transforms: [(x: Float, y: Float)]
        if shouldCenterTrackedFeature {
            transforms = desiredCenterTransforms
        } else {
            transforms = filteredTrajectory.enumerated().map { i, point in
                let smoothX = i < smoothTrajectory.count ? smoothTrajectory[i].x : point.x
                let smoothY = i < smoothTrajectory.count ? smoothTrajectory[i].y : point.y
                return (
                    x: (smoothX - point.x) * Float(stabilizeStrength) * Float(width),
                    y: (point.y - smoothY) * Float(stabilizeStrength) * Float(height)
                )
            }
            // 普通防抖仍然使用单向平滑。
            let transformAlpha: Float = 0.15
            for i in 1..<transforms.count {
                transforms[i].x = transforms[i - 1].x * (1 - transformAlpha) + transforms[i].x * transformAlpha
                transforms[i].y = transforms[i - 1].y * (1 - transformAlpha) + transforms[i].y * transformAlpha
            }
        }

        // 限幅（防止突变）
        let maxStep: Float = 10
        if !shouldCenterTrackedFeature {
            for i in 1..<transforms.count {
                let dx = transforms[i].x - transforms[i-1].x
                let dy = transforms[i].y - transforms[i-1].y
                if abs(dx) > maxStep {
                    transforms[i].x = transforms[i-1].x + (dx > 0 ? maxStep : -maxStep)
                }
                if abs(dy) > maxStep {
                    transforms[i].y = transforms[i-1].y + (dy > 0 ? maxStep : -maxStep)
                }
            }
        }

        if rollingShutterCompensation && !shouldCenterTrackedFeature {
            let shutterWindow = max(
                1,
                min(
                    4,
                    Int((fps * 0.012).rounded(.toNearestOrEven))
                )
            )
            transforms = smoothTransformSeries(
                transforms,
                windowRadius: shutterWindow
            )
            if debugMode {
                print("滚动快门修复: 启用")
                print("滚动快门平滑窗口: \(shutterWindow)")
            }
        } else if debugMode {
            print("滚动快门修复: 关闭")
        }
        
        if debugMode {
            print("=== GPU 变换调试 ===")
            print("变换点数: \(transforms.count)")
            print("shouldCenter: \(shouldCenterTrackedFeature)")
            if shouldCenterTrackedFeature && !centerLockTrajectory.isEmpty {
                let step = max(1, centerLockTrajectory.count / 20)
                for si in stride(from: 0, to: centerLockTrajectory.count, by: step) {
                    let cx = centerLockTrajectory[si].x, cy = centerLockTrajectory[si].y
                    let dx = (centerX - cx) * Float(width), dy = (cy - centerY) * Float(height)
                    let tx = transforms[si].x, ty = transforms[si].y
                    print("帧\(si): 轨迹=(\(String(format:"%.4f",cx)),\(String(format:"%.4f",cy))) 期望dx=\(String(format:"%.1f",dx)) dy=\(String(format:"%.1f",dy)) 实际tx=\(String(format:"%.1f",tx)) ty=\(String(format:"%.1f",ty))")
                }
                let rawStep = max(1, rawTrajectory.count / 20)
                print("--- 原始轨迹(平滑前) ---")
                for si in stride(from: 0, to: rawTrajectory.count, by: rawStep) {
                    print("原始帧\(si): (\(String(format:"%.4f",rawTrajectory[si].x)),\(String(format:"%.4f",rawTrajectory[si].y)))")
                }
            }
            if !transforms.isEmpty {
                let maxDx = transforms.map { abs($0.x) }.max() ?? 0
                let maxDy = transforms.map { abs($0.y) }.max() ?? 0
                print("最大位移: (\(maxDx), \(maxDy))")
                print("首帧transform: (\(transforms[0].x), \(transforms[0].y))")
                let midI = transforms.count / 2
                print("中帧transform: (\(transforms[midI].x), \(transforms[midI].y))")
                let lastI = transforms.count - 1
                print("末帧transform: (\(transforms[lastI].x), \(transforms[lastI].y))")
            }
        }
        
        // ─── 第四步：渲染 ─────────────────────────────
        progressHandler(0.5, "GPU 渲染中...")
        
        // 计算裁切边距（基于绝对位移）
        let padX = robustPadding(for: transforms.map { $0.x }, extraMargin: 10)
        let padY = robustPadding(for: transforms.map { $0.y }, extraMargin: 10)
        let requiredPadRatio = max(padX / Float(width), padY / Float(height))
        let algorithmCropFloor: Float = shouldCenterTrackedFeature ? 0.04 : 0.015
        let preferredAutomaticCropRatio: Float = shouldCenterTrackedFeature ? 0.28 : 0.10
        let automaticCropTarget = max(requiredPadRatio, algorithmCropFloor)
        let safePadRatio = min(automaticCropTarget, preferredAutomaticCropRatio)
        let outputW = width
        let outputH = height
        let zoomDenominator = max(0.02, 1 - 2 * safePadRatio)
        let renderScale = CGFloat(1.0 / zoomDenominator)

        let maxTransformX = max(Float(width) * 0.46, 0)
        let maxTransformY = max(Float(height) * 0.46, 0)
        for i in 0..<transforms.count {
            transforms[i].x = max(-maxTransformX, min(maxTransformX, transforms[i].x))
            transforms[i].y = max(-maxTransformY, min(maxTransformY, transforms[i].y))
        }

        if !shouldCenterTrackedFeature {
            let finalMaxDelta = max(Float(max(width, height)) * 0.003, 2.0)
            for i in 1..<transforms.count {
                let dx = transforms[i].x - transforms[i-1].x
                let dy = transforms[i].y - transforms[i-1].y
                let delta = hypot(dx, dy)
                if delta > finalMaxDelta {
                    let scale = finalMaxDelta / delta
                    transforms[i].x = transforms[i-1].x + dx * scale
                    transforms[i].y = transforms[i-1].y + dy * scale
                }
            }
        }

        let outputWidth = CGFloat(outputW)
        let outputHeight = CGFloat(outputH)
        let centerPixelX = outputWidth / 2
        let centerPixelY = outputHeight / 2
        let targetPoint = CGPoint(x: CGFloat(centerX), y: CGFloat(centerY))
        
        var centerErrors: [Double] = []
        let renderedTrajectory = filteredTrajectory.enumerated().map { index, point in
            let sourceX = CGFloat(point.x) * CGFloat(width) + CGFloat(transforms[index].x)
            let sourceY = (1 - CGFloat(point.y)) * CGFloat(height) + CGFloat(transforms[index].y)
            let renderedBottomY = ((sourceY - centerPixelY) * renderScale + centerPixelY) / outputHeight
            let rendered = CGPoint(
                x: ((sourceX - centerPixelX) * renderScale + centerPixelX) / outputWidth,
                y: 1 - renderedBottomY
            )
            let error = hypot(rendered.x - targetPoint.x, rendered.y - targetPoint.y)
            centerErrors.append(Double(error))
            return rendered
        }

        var transformDeltas: [Double] = []
        if transforms.count > 1 {
            for i in 1..<transforms.count {
                let dx = Double(transforms[i].x - transforms[i - 1].x)
                let dy = Double(transforms[i].y - transforms[i - 1].y)
                transformDeltas.append(hypot(dx, dy))
            }
        }

        lastAnalysis = StabilizationAnalysis(
            frameSize: CGSize(width: width, height: height),
            rawTrajectory: rawTrajectory.map { CGPoint(x: CGFloat($0.x), y: CGFloat($0.y)) },
            smoothedTrajectory: smoothTrajectory.map { CGPoint(x: CGFloat($0.x), y: CGFloat($0.y)) },
            renderedTrajectory: renderedTrajectory,
            transforms: transforms.map { CGPoint(x: CGFloat($0.x), y: CGFloat($0.y)) },
            isCentering: shouldCenterTrackedFeature,
            cropRatio: Double(safePadRatio),
            cropLimited: automaticCropTarget > safePadRatio + 0.0001,
            meanCenterError: centerErrors.isEmpty ? 0 : centerErrors.reduce(0, +) / Double(centerErrors.count),
            maxCenterError: centerErrors.max() ?? 0,
            meanTransformDelta: transformDeltas.isEmpty ? 0 : transformDeltas.reduce(0, +) / Double(transformDeltas.count),
            maxTransformDelta: transformDeltas.max() ?? 0
        )
        
        guard outputW > 64 && outputH > 64 else {
            progressHandler(1.0, "错误：运动过大")
            return false
        }
        
        let writerFileType: AVFileType
        let videoCodec: AVVideoCodecType
        switch exportFormat.lowercased() {
        case "mov":
            writerFileType = .mov
            videoCodec = .h264
        case "prores":
            writerFileType = .mov
            videoCodec = .proRes422HQ
        default:
            writerFileType = .mp4
            videoCodec = .h264
        }
        
        // Keep an existing destination intact until a complete export is ready.
        let workingOutputURL = outputURL.deletingLastPathComponent()
            .appendingPathComponent(".stableflow-" + UUID().uuidString)
            .appendingPathExtension(outputURL.pathExtension)
        guard let writer = try? AVAssetWriter(outputURL: workingOutputURL, fileType: writerFileType) else {
            progressHandler(1.0, "错误：无法创建输出")
            return false
        }
        
        defer {
            if !succeeded {
                if writer.status == .writing { writer.cancelWriting() }
                try? FileManager.default.removeItem(at: workingOutputURL)
            }
        }

        var videoSettings: [String: Any] = [
            AVVideoCodecKey: videoCodec,
            AVVideoWidthKey: outputW,
            AVVideoHeightKey: outputH
        ]
        // ProRes chooses its own bitrate and does not accept H.264 rate-control keys.
        if videoCodec == .h264 {
            let bitrate = Double(outputW) * Double(outputH) * fps * 0.1 * bitrateMultiplier
            guard bitrate.isFinite, bitrate > 0, bitrate < Double(Int.max) else {
                progressHandler(1.0, "错误：无效输出码率")
                return false
            }
            videoSettings[AVVideoCompressionPropertiesKey] = [
                AVVideoAverageBitRateKey: max(1, Int(bitrate)),
                AVVideoExpectedSourceFrameRateKey: Int(fps),
                AVVideoMaxKeyFrameIntervalKey: Int(fps)
            ]
        }
        guard writer.canApply(outputSettings: videoSettings, forMediaType: .video) else {
            progressHandler(1.0, "错误：不支持所选导出格式")
            return false
        }
        
        let writerInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
        writerInput.expectsMediaDataInRealTime = false
        writerInput.transform = preferredTransform
        
        let adaptorAttrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: outputW,
            kCVPixelBufferHeightKey as String: outputH,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:],
            kCVPixelBufferMetalCompatibilityKey as String: true
        ]
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: writerInput,
            sourcePixelBufferAttributes: adaptorAttrs
        )
        guard writer.canAdd(writerInput) else {
            progressHandler(1.0, "错误：无法创建视频写入轨道")
            return false
        }
        writer.add(writerInput)
        guard writer.startWriting() else {
            progressHandler(1.0, "错误：无法开始写入视频")
            return false
        }
        writer.startSession(atSourceTime: .zero)
        
        guard let reader2 = try? AVAssetReader(asset: asset) else {
            progressHandler(1.0, "错误：无法重新读取")
            return false
        }
        
        let out2 = AVAssetReaderTrackOutput(track: videoTrack, outputSettings: settings)
        guard reader2.canAdd(out2) else {
            progressHandler(1.0, "错误：无法重新读取视频轨道")
            return false
        }
        reader2.add(out2)
        reader2.timeRange = clipTimeRange
        guard reader2.startReading() else {
            progressHandler(1.0, "错误：无法开始渲染读取")
            return false
        }
        defer {
            if reader2.status == .reading { reader2.cancelReading() }
        }
        
        var frameIndex = 0
        let totalFrames = transforms.count
        let renderProgressInterval = max(1, totalFrames / 120)

        // 创建像素缓冲池，避免每帧分配内存
        var renderPool: CVPixelBufferPool?
        let poolAttrs: [String: Any] = [
            kCVPixelBufferPoolMinimumBufferCountKey as String: 3
        ]
        let bufAttrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: outputW,
            kCVPixelBufferHeightKey as String: outputH,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:],
            kCVPixelBufferMetalCompatibilityKey as String: true
        ]
        CVPixelBufferPoolCreate(
            kCFAllocatorDefault,
            poolAttrs as CFDictionary,
            bufAttrs as CFDictionary,
            &renderPool
        )

        var renderFailed = false
        while !renderFailed, let sample = out2.copyNextSampleBuffer() {
            let pts = CMSampleBufferGetPresentationTimeStamp(sample)
            guard Self.includesPresentationTime(pts, in: clipTimeRange) else { continue }
            autoreleasepool {
                guard frameIndex < totalFrames,
                      trackedSamples.isEmpty || CMTimeCompare(trackedSamples[frameIndex].presentationTime, pts) == 0 else {
                    renderFailed = true
                    return
                }
                let tx = transforms[frameIndex].x
                let ty = transforms[frameIndex].y

                guard let inBuf = CMSampleBufferGetImageBuffer(sample),
                      let outBuf = applyGPULegacy(
                        input: inBuf,
                        width: width, height: height,
                        outputW: outputW, outputH: outputH,
                       shiftX: CGFloat(tx), shiftY: CGFloat(ty),
                       scale: renderScale,
                       pixelBufferPool: renderPool
                      ) else {
                    renderFailed = true
                    return
                }
                let presentationTime = adjustedPresentationTime(for: pts, relativeTo: clipStartTime)
                while !adaptor.assetWriterInput.isReadyForMoreMediaData {
                    guard writer.status == .writing else {
                        renderFailed = true
                        return
                    }
                    Thread.sleep(forTimeInterval: 0.01)
                }
                guard writer.status == .writing,
                      adaptor.append(outBuf, withPresentationTime: presentationTime) else {
                    renderFailed = true
                    return
                }

                frameIndex += 1

                if frameIndex == 1 || frameIndex == totalFrames || frameIndex % renderProgressInterval == 0 {
                    let prog = 0.5 + Double(frameIndex) / Double(totalFrames) * 0.5
                    progressHandler(min(prog, 1.0), "渲染中 \(frameIndex)/\(totalFrames)")
                }
            }
        }

        guard !renderFailed, reader2.status == .completed,
              frameIndex == totalFrames, frameIndex > 0, writer.status == .writing else {
            progressHandler(1.0, "错误：视频读取或写入失败")
            return false
        }
        writer.endSession(atSourceTime: clipTimeRange.duration)
        writerInput.markAsFinished()
        let sem = DispatchSemaphore(value: 0)
        writer.finishWriting { sem.signal() }
        sem.wait()
        
        if writer.status == .completed, FileManager.default.fileExists(atPath: workingOutputURL.path) {
            if videoInfo.audioTrack != nil {
                progressHandler(0.98, "合并原始音频...")
                let merged = muxOriginalAudioIfPossible(
                    from: asset,
                    into: workingOutputURL,
                    clipTimeRange: clipTimeRange,
                    outputFileType: writerFileType
                )
                if !merged {
                    lastWarning = "原始音频合并失败，导出为静音视频"
                    if debugMode { print("警告: \(lastWarning!)") }
                }
            }
            do {
                if FileManager.default.fileExists(atPath: outputURL.path) {
                    _ = try FileManager.default.replaceItemAt(outputURL, withItemAt: workingOutputURL)
                } else {
                    try FileManager.default.moveItem(at: workingOutputURL, to: outputURL)
                }
            } catch {
                progressHandler(1.0, "错误：无法保存导出视频")
                return false
            }
            succeeded = true
            progressHandler(1.0, lastWarning.map { "完成（\($0)）" } ?? "完成")
            return true
        } else {
            progressHandler(1.0, "错误：写入失败")
            return false
        }
    }
    
    // GPU 轨迹平滑
    private func smoothGPU(_ input: [(x: Float, y: Float)], windowSize: Int) -> [(x: Float, y: Float)] {
        guard !input.isEmpty else { return input }
        
        var result = input
        
        // 移动平均
        for i in 0..<input.count {
            var sumX: Float = 0
            var sumY: Float = 0
            var count: Float = 0
            
            for j in max(0, i - windowSize)...min(input.count - 1, i + windowSize) {
                sumX += input[j].x
                sumY += input[j].y
                count += 1
            }
            
            result[i].x = sumX / count
            result[i].y = sumY / count
        }
        
        // 指数平滑
        var smooth = result
        let alpha: Float = 0.1
        
        for i in 1..<result.count {
            smooth[i].x = smooth[i-1].x * (1 - alpha) + result[i].x * alpha
            smooth[i].y = smooth[i-1].y * (1 - alpha) + result[i].y * alpha
        }
        
        return smooth
    }

    private func repairFrozenTrajectorySegments(
        _ input: [(x: Float, y: Float)]
    ) -> [(x: Float, y: Float)] {
        guard input.count > 12 else { return input }

        var result = input
        let freezeStepThreshold: Float = 0.00018
        let minimumFrozenLength = 6
        let postJumpThreshold: Float = 0.0032
        // 长冻结阈值：超过此长度的冻结段即使没有跳变也需要修复
        let longFreezeThreshold = 20

        var i = 1
        while i < result.count - 2 {
            let prev = result[i - 1]
            let curr = result[i]
            if hypot(curr.x - prev.x, curr.y - prev.y) > freezeStepThreshold {
                i += 1
                continue
            }

            let runStart = i - 1
            var runEnd = i
            while runEnd + 1 < result.count {
                let a = result[runEnd]
                let b = result[runEnd + 1]
                if hypot(b.x - a.x, b.y - a.y) > freezeStepThreshold {
                    break
                }
                runEnd += 1
            }

            let frozenLength = runEnd - runStart

            // ── Case 1: 冻结后跳变 (原有逻辑) ──
            let hasContext = runStart >= 2 && runEnd + 2 < result.count
            if frozenLength >= minimumFrozenLength && hasContext {
                let before = result[runStart - 1]
                let atStart = result[runStart]
                let after = result[runEnd + 1]
                let afterNext = result[runEnd + 2]
                let jumpAfterFreeze = hypot(after.x - atStart.x, after.y - atStart.y)

                if jumpAfterFreeze > postJumpThreshold {
                    let startVelocity = (
                        x: atStart.x - before.x,
                        y: atStart.y - before.y
                    )
                    let endVelocity = (
                        x: afterNext.x - after.x,
                        y: afterNext.y - after.y
                    )
                    let span = Float((runEnd + 1) - runStart + 1)

                    for j in runStart...runEnd {
                        let t = Float(j - runStart + 1) / span
                        let t2 = t * t
                        let t3 = t2 * t
                        let h00 = 2 * t3 - 3 * t2 + 1
                        let h10 = t3 - 2 * t2 + t
                        let h01 = -2 * t3 + 3 * t2
                        let h11 = t3 - t2

                        result[j].x =
                            h00 * atStart.x +
                            h10 * startVelocity.x * span +
                            h01 * after.x +
                            h11 * endVelocity.x * span
                        result[j].y =
                            h00 * atStart.y +
                            h10 * startVelocity.y * span +
                            h01 * after.y +
                            h11 * endVelocity.y * span
                    }
                    i = runEnd + 1
                    continue
                }
            }

            // ── Case 2: 长时间冻结但没有明显跳变 (0107 模式) ──
            // 找到冻结段前后最近的"活跃"（非冻结）锚点，线性插值填充
            if frozenLength >= longFreezeThreshold {
                // 向前找最近的活跃锚点
                var anchorBefore: (index: Int, point: (x: Float, y: Float))?
                if runStart > 0 {
                    // 继续向前跳过更早的冻结段
                    var ab = runStart - 1
                    while ab > 0 {
                        let d = hypot(result[ab].x - result[ab - 1].x, result[ab].y - result[ab - 1].y)
                        if d > freezeStepThreshold { break }
                        ab -= 1
                    }
                    // 确认锚点不是同一冻结值
                    if ab >= 0 && hypot(result[ab].x - result[runStart].x, result[ab].y - result[runStart].y) > freezeStepThreshold * 3 {
                        anchorBefore = (ab, result[ab])
                    }
                }

                // 向后找最近的活跃锚点
                var anchorAfter: (index: Int, point: (x: Float, y: Float))?
                if runEnd + 1 < result.count {
                    var aa = runEnd + 1
                    // 跳过紧接着的另一段冻结
                    while aa + 1 < result.count {
                        let d = hypot(result[aa + 1].x - result[aa].x, result[aa + 1].y - result[aa].y)
                        if d > freezeStepThreshold { break }
                        aa += 1
                    }
                    if aa < result.count && hypot(result[aa].x - result[runStart].x, result[aa].y - result[runStart].y) > freezeStepThreshold * 3 {
                        anchorAfter = (aa, result[aa])
                    }
                }

                if let before = anchorBefore, let after = anchorAfter {
                    // 有前后锚点 → 线性插值
                    let totalSpan = Float(after.index - before.index)
                    if totalSpan > 0 {
                        for j in runStart...runEnd {
                            let t = Float(j - before.index) / totalSpan
                            result[j].x = before.point.x + (after.point.x - before.point.x) * t
                            result[j].y = before.point.y + (after.point.y - before.point.y) * t
                        }
                        if debugMode {
                            print("repairFrozen: linear interpolated long freeze [\(runStart)...\(runEnd)] between anchors \(before.index) and \(after.index)")
                        }
                    }
                } else if let after = anchorAfter {
                    // 只有后锚点（冻结从开头开始）→ 从冻结值渐变到后锚点
                    let frozen = result[runStart]
                    let totalSpan = Float(after.index - runStart)
                    if totalSpan > 0 {
                        for j in runStart...runEnd {
                            let t = Float(j - runStart) / totalSpan
                            // 用 ease-in 曲线，越靠近冻结段开头越保守
                            let easeT = t * t
                            result[j].x = frozen.x + (after.point.x - frozen.x) * easeT
                            result[j].y = frozen.y + (after.point.y - frozen.y) * easeT
                        }
                        if debugMode {
                            print("repairFrozen: ease-in from frozen start [\(runStart)...\(runEnd)] toward anchor \(after.index)")
                        }
                    }
                } else if let before = anchorBefore {
                    // 只有前锚点（冻结到结尾）→ 从前锚点渐变
                    let frozen = result[runStart]
                    let totalSpan = Float(runEnd - before.index)
                    if totalSpan > 0 {
                        for j in runStart...runEnd {
                            let t = Float(j - before.index) / totalSpan
                            // ease-out: 越远离锚点越保守
                            let easeT = 1 - (1 - t) * (1 - t)
                            result[j].x = before.point.x + (frozen.x - before.point.x) * easeT
                            result[j].y = before.point.y + (frozen.y - before.point.y) * easeT
                        }
                        if debugMode {
                            print("repairFrozen: ease-out from anchor \(before.index) through freeze [\(runStart)...\(runEnd)]")
                        }
                    }
                }
                // 如果前后都没有锚点，保持不变（整段视频都冻结，无法修复）
            }

            i = runEnd + 1
        }

        return result
    }

    private func suppressTrajectoryOutliers(
        _ input: [(x: Float, y: Float)]
    ) -> [(x: Float, y: Float)] {
        guard input.count > 4 else { return input }

        var result = input

        for index in 1..<(input.count - 1) {
            let previous = result[index - 1]
            let current = input[index]
            let next = input[index + 1]

            let expectedX = (previous.x + next.x) * 0.5
            let expectedY = (previous.y + next.y) * 0.5
            let expected = (x: expectedX, y: expectedY)

            let deviation = hypot(current.x - expected.x, current.y - expected.y)
            let neighborSpan = hypot(next.x - previous.x, next.y - previous.y)
            let prevJump = hypot(current.x - previous.x, current.y - previous.y)
            let nextJump = hypot(next.x - current.x, next.y - current.y)

            let incomingX = current.x - previous.x
            let incomingY = current.y - previous.y
            let outgoingX = next.x - current.x
            let outgoingY = next.y - current.y
            let directionFlip = (incomingX * outgoingX + incomingY * outgoingY) < 0

            let threshold = max(0.010, neighborSpan * 1.8 + 0.004)
            let isIsolatedSpike = deviation > threshold
                && prevJump > threshold * 0.85
                && nextJump > threshold * 0.85

            if isIsolatedSpike && (directionFlip || deviation > threshold * 1.5) {
                result[index] = expected
            }
        }

        return result
    }

    private func refineCenterLockTrajectory(
        _ input: [(x: Float, y: Float)],
        confidences: [Float],
        fps: Double,
        frameWidth: Int,
        frameHeight: Int
    ) -> [(x: Float, y: Float)] {
        guard input.count > 2 else { return input }

        let confidence = confidences.count == input.count
            ? confidences.map { max(0, min(1, $0)) }
            : [Float](repeating: 1, count: input.count)
        // Confidence penalties from template disagreement are advisory: scale
        // and rotation can change the reference patch while region flow remains
        // geometrically accurate. Only hard failures are interpolated outright.
        var needsRepair = confidence.map { $0 < 0.10 }

        // Only reject a geometric spike when its own measurement is weak.
        // A high-confidence one-frame movement may be real camera shake and must
        // remain in the trajectory so the renderer can cancel it.
        for index in 1..<(input.count - 1) where confidence[index] < 0.12 {
            let expected = (
                x: (input[index - 1].x + input[index + 1].x) * 0.5,
                y: (input[index - 1].y + input[index + 1].y) * 0.5
            )
            let residual = normalizedPixelDistance(
                input[index],
                expected,
                frameWidth: frameWidth,
                frameHeight: frameHeight
            )
            let neighborSpan = normalizedPixelDistance(
                input[index - 1],
                input[index + 1],
                frameWidth: frameWidth,
                frameHeight: frameHeight
            )
            let threshold = max(3.0, min(18.0, 3.0 + neighborSpan * 0.35))
            if confidence[index - 1] >= 0.45,
               confidence[index + 1] >= 0.45,
               residual > threshold {
                needsRepair[index] = true
            }
        }

        var result = input
        var repairedFrames = 0
        var index = 0
        let longGapFrames = max(2, Int((fps * 1.5).rounded(.toNearestOrEven)))
        while index < result.count {
            guard needsRepair[index] else {
                index += 1
                continue
            }

            let runStart = index
            while index + 1 < result.count, needsRepair[index + 1] {
                index += 1
            }
            let runEnd = index
            let before = runStart > 0 ? runStart - 1 : nil
            let after = runEnd + 1 < result.count ? runEnd + 1 : nil

            if let before, let after {
                let span = Float(after - before)
                for frame in runStart...runEnd {
                    let t = Float(frame - before) / span
                    result[frame].x = result[before].x + (result[after].x - result[before].x) * t
                    result[frame].y = result[before].y + (result[after].y - result[before].y) * t
                }
            } else if let before {
                for frame in runStart...runEnd {
                    result[frame] = result[before]
                }
            } else if let after {
                for frame in runStart...runEnd {
                    result[frame] = result[after]
                }
            }

            repairedFrames += runEnd - runStart + 1
            if debugMode, runEnd - runStart + 1 >= longGapFrames {
                print("跟踪低置信长缺口: 帧 \(runStart)...\(runEnd)，使用锚点插值")
            }
            index += 1
        }

        if debugMode, repairedFrames > 0 {
            print("低置信轨迹修复: \(repairedFrames)/\(input.count) 帧")
        }
        return result.map(clampNormalizedPoint)
    }

    private func normalizedPixelDistance(
        _ lhs: (x: Float, y: Float),
        _ rhs: (x: Float, y: Float),
        frameWidth: Int,
        frameHeight: Int
    ) -> Float {
        let dx = (lhs.x - rhs.x) * Float(frameWidth)
        let dy = (lhs.y - rhs.y) * Float(frameHeight)
        return sqrt(dx * dx + dy * dy)
    }

    private func clampNormalizedPoint(
        _ point: (x: Float, y: Float)
    ) -> (x: Float, y: Float) {
        (
            x: max(0, min(1, point.x)),
            y: max(0, min(1, point.y))
        )
    }

    private func median(_ values: [Float]) -> Float {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let middle = sorted.count / 2
        if sorted.count % 2 == 0 {
            return (sorted[middle - 1] + sorted[middle]) * 0.5
        }
        return sorted[middle]
    }

    static func centerFollowTransforms(
        for trajectory: [(x: Float, y: Float)],
        width: Int, height: Int, fps: Double, strength: Double
    ) -> [(x: Float, y: Float)] {
        var transforms = trajectory.map { point in
            (x: (0.5 - point.x) * Float(width), y: (point.y - 0.5) * Float(height))
        }
        guard transforms.count > 1, strength < 1 else { return transforms }

        // 首帧直接居中。目标移动后，最低强度每 0.25 秒消除一半跟随误差。
        // A high-strength lock must not trail a fast push-in by several frames.
        let softness = 1 - strength
        let halfLife = 0.25 * softness * softness
        let blend = Float(-expm1(-log(2.0) / (fps * halfLife)))
        for i in 1..<transforms.count {
            let previous = transforms[i - 1]
            let target = transforms[i]
            transforms[i] = (
                x: previous.x + blend * (target.x - previous.x),
                y: previous.y + blend * (target.y - previous.y)
            )
        }
        return transforms
    }

    private func smoothTransformSeries(
        _ input: [(x: Float, y: Float)],
        windowRadius: Int
    ) -> [(x: Float, y: Float)] {
        guard !input.isEmpty, windowRadius > 0 else { return input }

        var result = input
        for i in 0..<input.count {
            let lower = max(0, i - windowRadius)
            let upper = min(input.count - 1, i + windowRadius)
            var sumX: Float = 0
            var sumY: Float = 0
            var count: Float = 0

            for j in lower...upper {
                sumX += input[j].x
                sumY += input[j].y
                count += 1
            }

            result[i].x = sumX / count
            result[i].y = sumY / count
        }

        return result
    }

    private func robustPadding(
        for values: [Float],
        extraMargin: Float
    ) -> Float {
        guard !values.isEmpty else {
            return extraMargin
        }

        let absoluteValues = values.map { abs($0) }.sorted()
        let percentileIndex = min(
            absoluteValues.count - 1,
            max(0, Int((Double(absoluteValues.count - 1) * 0.96).rounded(.toNearestOrEven)))
        )
        let percentileValue = absoluteValues[percentileIndex]
        let maxValue = absoluteValues.last ?? percentileValue
        let blendedValue = percentileValue * 0.85 + maxValue * 0.15
        return blendedValue + extraMargin
    }

    private func renderedPoint(
        for point: (x: Float, y: Float),
        transform: (x: Float, y: Float),
        frameWidth: Int,
        frameHeight: Int,
        outputWidth: CGFloat,
        outputHeight: CGFloat,
        renderScale: CGFloat,
        centerPixelX: CGFloat,
        centerPixelY: CGFloat
    ) -> CGPoint {
        let sourceX = CGFloat(point.x) * CGFloat(frameWidth) + CGFloat(transform.x)
        let sourceY = (1 - CGFloat(point.y)) * CGFloat(frameHeight) + CGFloat(transform.y)
        let renderedBottomY = ((sourceY - centerPixelY) * renderScale + centerPixelY) / outputHeight
        return CGPoint(
            x: ((sourceX - centerPixelX) * renderScale + centerPixelX) / outputWidth,
            y: 1 - renderedBottomY
        )
    }

    private struct GrayscaleFrame {
        let width: Int
        let height: Int
        let pixels: [UInt8]
    }

    private struct RectangleTemplateTracker {
        private enum MatchMode {
            case combined
            case referenceBiased
        }

        private struct MatchCandidate {
            let point: CGPoint
            let score: Double
            let scale: CGFloat
            let referenceScore: Double
            let referenceCorrelationScore: Double
        }

        private struct PatchSamplingKey: Hashable {
            let sourceWidth: Int
            let sourceHeight: Int
        }

        private struct PatchSamplingPlan {
            let columnOffsets: [Int]
            let rowOffsets: [Int]
        }

        struct TrackResult {
            let point: CGPoint
            let score: Double
            let lostFrames: Int
            let scale: CGFloat
        }

        let frameWidth: Int
        let frameHeight: Int
        let templateWidth: Int
        let templateHeight: Int
        let halfTemplateWidth: Int
        let halfTemplateHeight: Int
        let referenceTemplate: [UInt8]
        var adaptiveTemplate: [UInt8]
        var lastCenter: CGPoint
        var velocity: CGPoint = .zero
        var lastScore: Double = .greatestFiniteMagnitude
        var lostFrames: Int = 0
        var currentScale: CGFloat = 1.0
        var trackingFrameIndex: Int = 0
        var referenceDriftFrames: Int = 0
        private var patchSamplingPlans: [PatchSamplingKey: PatchSamplingPlan] = [:]

        init?(
            frame: GrayscaleFrame,
            initialCenter: CGPoint,
            boxSize: CGSize
        ) {
            frameWidth = frame.width
            frameHeight = frame.height
            templateWidth = max(12, Int(boxSize.width.rounded(.toNearestOrEven)))
            templateHeight = max(12, Int(boxSize.height.rounded(.toNearestOrEven)))
            halfTemplateWidth = templateWidth / 2
            halfTemplateHeight = templateHeight / 2
            lastCenter = initialCenter

            guard let initialPatch = RectangleTemplateTracker.extractPatch(
                from: frame,
                centerX: Int(initialCenter.x.rounded(.toNearestOrEven)),
                centerY: Int(initialCenter.y.rounded(.toNearestOrEven)),
                sourceWidth: templateWidth,
                sourceHeight: templateHeight,
                outputWidth: templateWidth,
                outputHeight: templateHeight
            ) else {
                return nil
            }

            referenceTemplate = initialPatch
            adaptiveTemplate = initialPatch
        }

        mutating func track(frame: GrayscaleFrame) -> TrackResult {
            trackingFrameIndex += 1
            let predictedX = lastCenter.x + velocity.x
            let predictedY = lastCenter.y + velocity.y
            let velocityMagnitude = hypot(velocity.x, velocity.y)
            let scaledTemplateWidth = max(12, Int((CGFloat(templateWidth) * currentScale).rounded(.toNearestOrEven)))
            let scaledTemplateHeight = max(12, Int((CGFloat(templateHeight) * currentScale).rounded(.toNearestOrEven)))
            let baseRadius = max(scaledTemplateWidth, scaledTemplateHeight) / 3
            let searchRadius = min(
                min(max(frame.width, frame.height) / 8, 60),
                max(baseRadius + Int(velocityMagnitude.rounded(.up)) + lostFrames * 5, 10)
            )
            let coarseStep = searchRadius > 20 ? 3 : 2
            let scaleCandidates = candidateScales()

            guard let coarseCenter = bestCenter(
                in: frame,
                around: CGPoint(x: predictedX, y: predictedY),
                radius: searchRadius,
                step: coarseStep,
                scales: [currentScale]
            ) else {
                lostFrames += 1
                velocity.x *= 0.5
                velocity.y *= 0.5
                let fallbackPoint = clampCenter(CGPoint(x: predictedX, y: predictedY))
                return TrackResult(
                    point: fallbackPoint,
                    score: Double.greatestFiniteMagnitude,
                    lostFrames: lostFrames,
                    scale: currentScale
                )
            }

            let refineRadius = max(2, coarseStep + 1)
            let refinedCenter = bestCenter(
                in: frame,
                around: coarseCenter.point,
                radius: refineRadius,
                step: 1,
                scales: scaleCandidates,
                mode: .combined
            ) ?? coarseCenter

            let predictedCenter = clampCenter(CGPoint(x: predictedX, y: predictedY))
            let referenceDriftDetected = refinedCenter.referenceScore > 26
            if referenceDriftDetected {
                referenceDriftFrames = min(referenceDriftFrames + 1, 6)
            } else {
                referenceDriftFrames = max(referenceDriftFrames - 1, 0)
            }

            let shouldReferenceReanchor = lostFrames == 0 && (
                trackingFrameIndex % 15 == 0 ||
                referenceDriftFrames >= 2
            )
            let referenceCenter: MatchCandidate?
            if shouldReferenceReanchor {
                let reanchorRadius = min(searchRadius + 8, 50)
                referenceCenter = bestCenter(
                    in: frame,
                    around: predictedCenter,
                    radius: reanchorRadius,
                    step: max(2, reanchorRadius / 10),
                    scales: scaleCandidates,
                    mode: .referenceBiased
                )
            } else {
                referenceCenter = nil
            }

            let resolvedCenter: MatchCandidate
            let usedReferenceAnchor: Bool
            if let referenceCenter {
                let referenceDeviation = hypot(
                    referenceCenter.point.x - predictedCenter.x,
                    referenceCenter.point.y - predictedCenter.y
                )
                let maxReferenceDeviation = CGFloat(max(templateWidth, templateHeight)) * (referenceDriftFrames >= 3 ? 1.65 : 1.35)
                let referenceClearlyBetter =
                    referenceCenter.referenceScore + 4 < refinedCenter.referenceScore ||
                    referenceCenter.score + 2 < refinedCenter.score
                if referenceDeviation <= maxReferenceDeviation && referenceClearlyBetter {
                    resolvedCenter = referenceCenter
                    usedReferenceAnchor = true
                } else {
                    resolvedCenter = refinedCenter
                    usedReferenceAnchor = false
                }
            } else {
                resolvedCenter = refinedCenter
                usedReferenceAnchor = false
            }

            let previousCenter = lastCenter
            let candidateDeviation = hypot(resolvedCenter.point.x - predictedCenter.x, resolvedCenter.point.y - predictedCenter.y)
            // lostFrames 越多，允许的偏移越大（目标可能旋转/缩放后位移较大）
            let baseTrustedDeviation = CGFloat(max(templateWidth, templateHeight)) * (lostFrames > 0 ? 2.2 : 1.4)
            let driftDeviationScale: CGFloat
            switch referenceDriftFrames {
            case 0...1:
                driftDeviationScale = 1.0
            case 2...3:
                driftDeviationScale = 0.90  // 旋转/外观漂移时适当放宽（原 0.82）
            default:
                driftDeviationScale = 0.78  // 原 0.68，避免旋转目标被误判为丢失
            }
            let maxTrustedDeviation = baseTrustedDeviation * driftDeviationScale
            let scoreImprovementLimit: Double
            switch referenceDriftFrames {
            case 0...1:
                scoreImprovementLimit = 1.35
            case 2...3:
                scoreImprovementLimit = 1.28
            default:
                scoreImprovementLimit = 1.22  // 外观变化时放宽相对分数要求
            }
            let scoreImprovedEnough = lastScore.isFinite == false || resolvedCenter.score <= lastScore * scoreImprovementLimit
            // 外观变化场景（旋转/缩放）：只要 candidate 比预测点的 score 更低且偏移合理，就接受
            let candidateBetterThanFreeze: Bool
            if let frozenScore = RectangleTemplateTracker.extractPatch(
                from: frame,
                centerX: Int(predictedCenter.x.rounded()),
                centerY: Int(predictedCenter.y.rounded()),
                sourceWidth: templateWidth, sourceHeight: templateHeight,
                outputWidth: templateWidth, outputHeight: templateHeight
            ).map({ patch -> Double in
                var err = 0
                for i in 0..<patch.count { err += abs(Int(patch[i]) - Int(adaptiveTemplate[i])) }
                return Double(err) / Double(max(patch.count, 1))
            }) {
                candidateBetterThanFreeze = resolvedCenter.score < frozenScore * 1.05
            } else {
                candidateBetterThanFreeze = true
            }
            let acceptCandidate =
                resolvedCenter.score < 32 ||
                (resolvedCenter.score < 48 && candidateDeviation <= maxTrustedDeviation) ||
                (scoreImprovedEnough && candidateDeviation <= maxTrustedDeviation * 0.60) ||
                (candidateBetterThanFreeze && candidateDeviation <= maxTrustedDeviation)
            let chosenCenter = acceptCandidate ? resolvedCenter.point : predictedCenter
            let chosenScale = acceptCandidate ? resolvedCenter.scale : currentScale

            velocity = CGPoint(
                x: chosenCenter.x - previousCenter.x,
                y: chosenCenter.y - previousCenter.y
            )
            lastCenter = chosenCenter
            lastScore = resolvedCenter.score
            currentScale = max(0.72, min(1.45, chosenScale))

            if usedReferenceAnchor {
                let reanchorAlpha = resolvedCenter.score < 24 ? 0.10 : 0.05
                refreshTemplate(from: frame, center: chosenCenter, scale: currentScale, alpha: reanchorAlpha)
                referenceDriftFrames = max(referenceDriftFrames - 3, 0)
            }

            if resolvedCenter.score < 24 {
                lostFrames = 0
                refreshTemplate(from: frame, center: chosenCenter, scale: currentScale, alpha: 0.08)
                referenceDriftFrames = max(referenceDriftFrames - 2, 0)
            } else if resolvedCenter.score < 44 {  // 原 36，旋转/缩放目标外观变化大，放宽丢失阈值
                lostFrames = max(0, lostFrames - 1)
            } else {
                lostFrames += 1
                velocity.x *= 0.6
                velocity.y *= 0.6
                referenceDriftFrames = min(referenceDriftFrames + 1, 6)
            }

            return TrackResult(
                point: chosenCenter,
                score: resolvedCenter.score,
                lostFrames: lostFrames,
                scale: currentScale
            )
        }

        mutating func applyExternalCorrection(
            center: CGPoint,
            frame: GrayscaleFrame,
            shouldRefreshTemplate: Bool
        ) {
            let clamped = clampCenter(center)
            velocity = CGPoint(
                x: clamped.x - lastCenter.x,
                y: clamped.y - lastCenter.y
            )
            let canRefreshDuringExternalCorrection = shouldRefreshTemplate && referenceDriftFrames <= 1
            lastCenter = clamped
            if canRefreshDuringExternalCorrection {
                refreshTemplate(from: frame, center: clamped, scale: currentScale, alpha: 0.05)
                lostFrames = max(0, lostFrames - 2)
                lastScore = min(lastScore, 28)
            }
        }

        private mutating func refreshTemplate(
            from frame: GrayscaleFrame,
            center: CGPoint,
            scale: CGFloat,
            alpha: Double
        ) {
            guard let patch = extractPatch(
                from: frame,
                centerX: Int(center.x.rounded(.toNearestOrEven)),
                centerY: Int(center.y.rounded(.toNearestOrEven)),
                sourceWidth: max(12, Int((CGFloat(templateWidth) * scale).rounded(.toNearestOrEven))),
                sourceHeight: max(12, Int((CGFloat(templateHeight) * scale).rounded(.toNearestOrEven)))
            ) else {
                return
            }

            let refreshWeight = referenceRefreshWeight(for: patch)
            guard refreshWeight > 0 else {
                return
            }
            let driftRefreshMultiplier = max(0.28, 1.0 - Double(referenceDriftFrames) * 0.16)
            let recoveryRefreshMultiplier = lostFrames > 0 ? 0.72 : 1.0
            let effectiveAlpha = alpha * refreshWeight * driftRefreshMultiplier * recoveryRefreshMultiplier

            for index in 0..<adaptiveTemplate.count {
                let blended = Double(adaptiveTemplate[index]) * (1 - effectiveAlpha) + Double(patch[index]) * effectiveAlpha
                adaptiveTemplate[index] = UInt8(max(0, min(255, Int(blended.rounded(.toNearestOrEven)))))
            }
        }

        private func referenceRefreshWeight(for patch: [UInt8]) -> Double {
            guard patch.count == referenceTemplate.count, !patch.isEmpty else {
                return 0
            }

            var referenceError = 0
            var patchSum = 0
            var referenceSum = 0
            for index in 0..<patch.count {
                patchSum += Int(patch[index])
                referenceSum += Int(referenceTemplate[index])
                referenceError += abs(Int(patch[index]) - Int(referenceTemplate[index]))
            }

            let pixelCount = max(patch.count, 1)
            let referenceScore = Double(referenceError) / Double(pixelCount)
            let patchMean = patchSum / pixelCount
            let referenceMean = referenceSum / pixelCount

            var cross: Double = 0
            var patchVariance: Double = 0
            var referenceVariance: Double = 0
            for index in 0..<patch.count {
                let patchCentered = Int(patch[index]) - patchMean
                let referenceCentered = Int(referenceTemplate[index]) - referenceMean
                cross += Double(patchCentered * referenceCentered)
                patchVariance += Double(patchCentered * patchCentered)
                referenceVariance += Double(referenceCentered * referenceCentered)
            }

            let referenceCorrelationScore = normalizedCorrelationScore(
                cross: cross,
                lhsVariance: patchVariance,
                rhsVariance: referenceVariance
            )

            if referenceScore < 20 && referenceCorrelationScore < 0.30 {
                return 1.0
            }
            if referenceScore < 28 && referenceCorrelationScore < 0.42 {
                return 0.45
            }
            if referenceScore < 36 && referenceCorrelationScore < 0.55 {
                return 0.18
            }

            return 0
        }

        private mutating func bestCenter(
            in frame: GrayscaleFrame,
            around center: CGPoint,
            radius: Int,
            step: Int,
            scales: [CGFloat],
            mode: MatchMode = .combined
        ) -> MatchCandidate? {
            let clampedCenter = clampCenter(center)
            let centerX = Int(clampedCenter.x.rounded(.toNearestOrEven))
            let centerY = Int(clampedCenter.y.rounded(.toNearestOrEven))
            let minX = max(halfTemplateWidth, centerX - radius)
            let maxX = min(frame.width - halfTemplateWidth - 1, centerX + radius)
            let minY = max(halfTemplateHeight, centerY - radius)
            let maxY = min(frame.height - halfTemplateHeight - 1, centerY + radius)

            guard minX <= maxX, minY <= maxY else {
                return nil
            }

            var bestPoint = clampedCenter
            var bestScore = Double.greatestFiniteMagnitude
            var bestScale = currentScale
            var bestReferenceScore = Double.greatestFiniteMagnitude
            var bestReferenceCorrelationScore = Double.greatestFiniteMagnitude
            var bestDistanceFromPrediction = Double.greatestFiniteMagnitude
            let searchStep = max(step, 1)
            let candidateXs = orderedSearchPositions(
                minValue: minX,
                maxValue: maxX,
                step: searchStep,
                anchor: centerX
            )
            let candidateYs = orderedSearchPositions(
                minValue: minY,
                maxValue: maxY,
                step: searchStep,
                anchor: centerY
            )

            for candidateY in candidateYs {
                for candidateX in candidateXs {
                    for scale in scales {
                        let tieWindow: Double = mode == .combined ? 0.45 : 0.30
                        guard let score = scoreCandidate(
                            in: frame,
                            centerX: candidateX,
                            centerY: candidateY,
                            scale: scale,
                            predictedCenter: clampedCenter,
                            searchRadius: radius,
                            currentBestScoreCutoff: bestScore.isFinite ? bestScore + tieWindow : Double.greatestFiniteMagnitude,
                            mode: mode
                        ) else {
                            continue
                        }
                        let candidateDistanceFromPrediction = Double(
                            hypot(
                                CGFloat(candidateX) - clampedCenter.x,
                                CGFloat(candidateY) - clampedCenter.y
                            )
                        )
                        let betterScore = score.score < bestScore - 0.0001
                        let nearTie = score.score <= bestScore + tieWindow
                        let referenceAdvantage: Bool
                        let referenceComparable: Bool
                        switch mode {
                        case .combined:
                            let driftMargin = referenceDriftFrames >= 2 ? 0.55 : 0.30
                            let comparableMargin = referenceDriftFrames >= 2 ? 0.90 : 0.45
                            referenceAdvantage = score.referenceScore + driftMargin < bestReferenceScore
                            referenceComparable = score.referenceScore <= bestReferenceScore + comparableMargin
                        case .referenceBiased:
                            referenceAdvantage = score.referenceScore + 0.25 < bestReferenceScore
                            referenceComparable = score.referenceScore <= bestReferenceScore + 0.25
                        }
                        let distanceAdvantage = candidateDistanceFromPrediction + 0.35 < bestDistanceFromPrediction
                        let betterTieBreak =
                            nearTie && (
                                referenceAdvantage ||
                                (referenceComparable && distanceAdvantage)
                            )

                        if betterScore || betterTieBreak {
                            bestScore = score.score
                            bestPoint = CGPoint(x: candidateX, y: candidateY)
                            bestScale = scale
                            bestReferenceScore = score.referenceScore
                            bestReferenceCorrelationScore = score.referenceCorrelationScore
                            bestDistanceFromPrediction = candidateDistanceFromPrediction
                        }
                    }
                }
            }

            guard bestScore.isFinite else {
                return nil
            }

            return MatchCandidate(
                point: bestPoint,
                score: bestScore,
                scale: bestScale,
                referenceScore: bestReferenceScore,
                referenceCorrelationScore: bestReferenceCorrelationScore
            )
        }

        private mutating func scoreCandidate(
            in frame: GrayscaleFrame,
            centerX: Int,
            centerY: Int,
            scale: CGFloat,
            predictedCenter: CGPoint,
            searchRadius: Int,
            currentBestScoreCutoff: Double,
            mode: MatchMode
        ) -> (score: Double, referenceScore: Double, referenceCorrelationScore: Double)? {
            let distanceFromPrediction = hypot(
                CGFloat(centerX) - predictedCenter.x,
                CGFloat(centerY) - predictedCenter.y
            )
            let normalizedDistance = Double(distanceFromPrediction) / Double(max(searchRadius, 1))
            let motionPenaltyWeight: Double
            switch lostFrames {
            case 0:
                motionPenaltyWeight = 2.8
            case 1:
                motionPenaltyWeight = 1.6
            default:
                motionPenaltyWeight = 0.6
            }
            let scalePenalty = Double(abs(scale - currentScale)) * (lostFrames == 0 ? 2.0 : 0.8)
            let geometricLowerBound = normalizedDistance * motionPenaltyWeight + scalePenalty
            let driftBias = min(Double(referenceDriftFrames) / 4.0, 1.0)
            let adaptiveScoreWeight: Double
            let referenceScoreWeight: Double
            switch mode {
            case .combined:
                adaptiveScoreWeight = 0.20 * (1 - driftBias) + 0.05 * driftBias
                referenceScoreWeight = 0.08 * (1 - driftBias) + 0.18 * driftBias
            case .referenceBiased:
                adaptiveScoreWeight = 0.05
                referenceScoreWeight = 0.18
            }
            if currentBestScoreCutoff.isFinite && geometricLowerBound > currentBestScoreCutoff {
                return nil
            }

            let sourceWidth = max(12, Int((CGFloat(templateWidth) * scale).rounded(.toNearestOrEven)))
            let sourceHeight = max(12, Int((CGFloat(templateHeight) * scale).rounded(.toNearestOrEven)))
            guard let patch = extractPatch(
                from: frame,
                centerX: centerX,
                centerY: centerY,
                sourceWidth: sourceWidth,
                sourceHeight: sourceHeight
            ) else {
                return nil
            }

            // Accelerate 向量化 SAD 计算
            let count = patch.count
            var adaptiveError = 0
            var referenceError = 0
            var patchSum = 0
            var adaptiveSum = 0
            var referenceSum = 0

            patch.withUnsafeBufferPointer { patchBuf in
                adaptiveTemplate.withUnsafeBufferPointer { adaptBuf in
                    referenceTemplate.withUnsafeBufferPointer { refBuf in
                        let pPtr = patchBuf.baseAddress!
                        let aPtr = adaptBuf.baseAddress!
                        let rPtr = refBuf.baseAddress!
                        for index in 0..<count {
                            let p = Int(pPtr[index])
                            let a = Int(aPtr[index])
                            let r = Int(rPtr[index])
                            patchSum &+= p
                            adaptiveSum &+= a
                            referenceSum &+= r
                            adaptiveError &+= abs(p &- a)
                            referenceError &+= abs(p &- r)
                        }
                    }
                }
            }

            let pixelCount = max(patch.count, 1)
            let adaptiveScore = Double(adaptiveError) / Double(pixelCount)
            let referenceScore = Double(referenceError) / Double(pixelCount)
            if currentBestScoreCutoff.isFinite {
                let lowerBound =
                    geometricLowerBound
                    + adaptiveScoreWeight * adaptiveScore
                    + referenceScoreWeight * referenceScore
                if lowerBound > currentBestScoreCutoff {
                    return nil
                }
            }
            let patchMean = patchSum / pixelCount
            let adaptiveMean = adaptiveSum / pixelCount
            let referenceMean = referenceSum / pixelCount

            var adaptiveTextureError = 0
            var referenceTextureError = 0
            var adaptiveCross: Double = 0
            var referenceCross: Double = 0
            var patchVariance: Double = 0
            var adaptiveVariance: Double = 0
            var referenceVariance: Double = 0
            for index in 0..<patch.count {
                let patchCentered = Int(patch[index]) - patchMean
                let adaptiveCentered = Int(adaptiveTemplate[index]) - adaptiveMean
                let referenceCentered = Int(referenceTemplate[index]) - referenceMean
                adaptiveTextureError += abs(patchCentered - adaptiveCentered)
                referenceTextureError += abs(patchCentered - referenceCentered)
                adaptiveCross += Double(patchCentered * adaptiveCentered)
                referenceCross += Double(patchCentered * referenceCentered)
                patchVariance += Double(patchCentered * patchCentered)
                adaptiveVariance += Double(adaptiveCentered * adaptiveCentered)
                referenceVariance += Double(referenceCentered * referenceCentered)
            }

            let adaptiveTextureScore = Double(adaptiveTextureError) / Double(pixelCount)
            let referenceTextureScore = Double(referenceTextureError) / Double(pixelCount)
            let adaptiveCorrelationScore = normalizedCorrelationScore(
                cross: adaptiveCross,
                lhsVariance: patchVariance,
                rhsVariance: adaptiveVariance
            )
            let referenceCorrelationScore = normalizedCorrelationScore(
                cross: referenceCross,
                lhsVariance: patchVariance,
                rhsVariance: referenceVariance
            )

            var adaptiveGradientError = 0
            var referenceGradientError = 0
            if templateWidth > 2 && templateHeight > 2 {
                for row in 1..<(templateHeight - 1) {
                    let rowOffset = row * templateWidth
                    for column in 1..<(templateWidth - 1) {
                        let index = rowOffset + column
                        let left = index - 1
                        let right = index + 1
                        let top = index - templateWidth
                        let bottom = index + templateWidth

                        let patchGradX = Int(patch[right]) - Int(patch[left])
                        let patchGradY = Int(patch[bottom]) - Int(patch[top])
                        let adaptiveGradX = Int(adaptiveTemplate[right]) - Int(adaptiveTemplate[left])
                        let adaptiveGradY = Int(adaptiveTemplate[bottom]) - Int(adaptiveTemplate[top])
                        let referenceGradX = Int(referenceTemplate[right]) - Int(referenceTemplate[left])
                        let referenceGradY = Int(referenceTemplate[bottom]) - Int(referenceTemplate[top])

                        adaptiveGradientError += abs(patchGradX - adaptiveGradX) + abs(patchGradY - adaptiveGradY)
                        referenceGradientError += abs(patchGradX - referenceGradX) + abs(patchGradY - referenceGradY)
                    }
                }
            }

            let gradientPixelCount = max((templateWidth - 2) * (templateHeight - 2) * 2, 1)
            let adaptiveGradientScore = Double(adaptiveGradientError) / Double(gradientPixelCount)
            let referenceGradientScore = Double(referenceGradientError) / Double(gradientPixelCount)

            let combinedAppearanceScore = adaptiveScore * 0.20
                + referenceScore * 0.08
                + adaptiveTextureScore * 0.22
                + referenceTextureScore * 0.10
                + adaptiveGradientScore * 0.22
                + referenceGradientScore * 0.10
                + adaptiveCorrelationScore * 18.0
                + referenceCorrelationScore * 10.0
            let referenceBiasedAppearanceScore = adaptiveScore * 0.05
                + referenceScore * 0.18
                + adaptiveTextureScore * 0.08
                + referenceTextureScore * 0.24
                + adaptiveGradientScore * 0.06
                + referenceGradientScore * 0.22
                + adaptiveCorrelationScore * 4.0
                + referenceCorrelationScore * 20.0

            let appearanceScore: Double
            switch mode {
            case .combined:
                appearanceScore = combinedAppearanceScore * (1 - driftBias)
                    + referenceBiasedAppearanceScore * driftBias
            case .referenceBiased:
                appearanceScore = referenceBiasedAppearanceScore
            }
            let totalScore = appearanceScore
                + geometricLowerBound

            return (totalScore, referenceScore, referenceCorrelationScore)
        }

        private func normalizedCorrelationScore(
            cross: Double,
            lhsVariance: Double,
            rhsVariance: Double
        ) -> Double {
            let epsilon = 1e-6
            let denominator = max(epsilon, sqrt(lhsVariance * rhsVariance))
            let correlation = max(-1.0, min(1.0, cross / denominator))
            return 1.0 - correlation
        }

        private func orderedSearchPositions(
            minValue: Int,
            maxValue: Int,
            step: Int,
            anchor: Int
        ) -> [Int] {
            let resolvedStep = max(step, 1)
            let count = max(0, (maxValue - minValue) / resolvedStep + 1)
            guard count > 0 else {
                return []
            }

            let clampedAnchor = min(max(minValue, anchor), maxValue)
            var positions: [Int] = []
            positions.reserveCapacity(count)

            var leftIndex = min(count - 1, max(0, (clampedAnchor - minValue) / resolvedStep))
            var rightIndex = leftIndex + 1

            while leftIndex >= 0 || rightIndex < count {
                let leftValue = leftIndex >= 0 ? (minValue + leftIndex * resolvedStep) : nil
                let rightValue = rightIndex < count ? (minValue + rightIndex * resolvedStep) : nil

                switch (leftValue, rightValue) {
                case let (lhs?, rhs?):
                    let lhsDistance = abs(lhs - clampedAnchor)
                    let rhsDistance = abs(rhs - clampedAnchor)
                    if lhsDistance <= rhsDistance {
                        positions.append(lhs)
                        leftIndex -= 1
                    } else {
                        positions.append(rhs)
                        rightIndex += 1
                    }
                case let (lhs?, nil):
                    positions.append(lhs)
                    leftIndex -= 1
                case let (nil, rhs?):
                    positions.append(rhs)
                    rightIndex += 1
                case (nil, nil):
                    break
                }
            }

            return positions
        }

        private mutating func patchSamplingPlan(
            sourceWidth: Int,
            sourceHeight: Int
        ) -> PatchSamplingPlan {
            let key = PatchSamplingKey(sourceWidth: sourceWidth, sourceHeight: sourceHeight)
            if let existing = patchSamplingPlans[key] {
                return existing
            }

            let widthScale = Double(sourceWidth) / Double(max(templateWidth, 1))
            let heightScale = Double(sourceHeight) / Double(max(templateHeight, 1))
            var columnOffsets = [Int](repeating: 0, count: templateWidth)
            var rowOffsets = [Int](repeating: 0, count: templateHeight)

            for column in 0..<templateWidth {
                columnOffsets[column] = min(
                    sourceWidth - 1,
                    max(0, Int((Double(column) + 0.5) * widthScale))
                )
            }
            for row in 0..<templateHeight {
                rowOffsets[row] = min(
                    sourceHeight - 1,
                    max(0, Int((Double(row) + 0.5) * heightScale))
                )
            }

            let plan = PatchSamplingPlan(
                columnOffsets: columnOffsets,
                rowOffsets: rowOffsets
            )
            patchSamplingPlans[key] = plan
            return plan
        }

        private mutating func extractPatch(
            from frame: GrayscaleFrame,
            centerX: Int,
            centerY: Int,
            sourceWidth: Int,
            sourceHeight: Int
        ) -> [UInt8]? {
            let halfWidth = sourceWidth / 2
            let halfHeight = sourceHeight / 2
            let minX = centerX - halfWidth
            let minY = centerY - halfHeight
            let maxX = minX + sourceWidth
            let maxY = minY + sourceHeight

            guard minX >= 0, minY >= 0, maxX <= frame.width, maxY <= frame.height else {
                return nil
            }

            let plan = patchSamplingPlan(sourceWidth: sourceWidth, sourceHeight: sourceHeight)
            var patch = [UInt8](repeating: 0, count: templateWidth * templateHeight)
            var outputIndex = 0

            for rowOffset in plan.rowOffsets {
                let rowBase = (minY + rowOffset) * frame.width + minX
                for columnOffset in plan.columnOffsets {
                    patch[outputIndex] = frame.pixels[rowBase + columnOffset]
                    outputIndex += 1
                }
            }

            return patch
        }

        private func candidateScales() -> [CGFloat] {
            let base = max(0.72, min(1.45, currentScale))
            let step: CGFloat = lostFrames > 0 ? 0.08 : 0.05
            let candidates = [
                max(0.72, base - step),
                base,
                min(1.45, base + step)
            ]
            var unique: [CGFloat] = []
            for value in candidates {
                if !unique.contains(where: { abs($0 - value) < 0.0001 }) {
                    unique.append(value)
                }
            }
            return unique
        }

        private func clampCenter(_ point: CGPoint) -> CGPoint {
            CGPoint(
                x: min(max(CGFloat(halfTemplateWidth), point.x), CGFloat(frameWidth - halfTemplateWidth - 1)),
                y: min(max(CGFloat(halfTemplateHeight), point.y), CGFloat(frameHeight - halfTemplateHeight - 1))
            )
        }

        private static func extractPatch(
            from frame: GrayscaleFrame,
            centerX: Int,
            centerY: Int,
            sourceWidth: Int,
            sourceHeight: Int,
            outputWidth: Int,
            outputHeight: Int
        ) -> [UInt8]? {
            let halfWidth = sourceWidth / 2
            let halfHeight = sourceHeight / 2
            let minX = centerX - halfWidth
            let minY = centerY - halfHeight
            let maxX = minX + sourceWidth
            let maxY = minY + sourceHeight

            guard minX >= 0, minY >= 0, maxX <= frame.width, maxY <= frame.height else {
                return nil
            }

            var patch = [UInt8]()
            patch.reserveCapacity(outputWidth * outputHeight)
            let widthScale = Double(sourceWidth) / Double(max(outputWidth, 1))
            let heightScale = Double(sourceHeight) / Double(max(outputHeight, 1))

            for row in 0..<outputHeight {
                let sampleY = min(
                    maxY - 1,
                    max(minY, minY + Int((Double(row) + 0.5) * heightScale))
                )
                let rowBase = sampleY * frame.width
                for column in 0..<outputWidth {
                    let sampleX = min(
                        maxX - 1,
                        max(minX, minX + Int((Double(column) + 0.5) * widthScale))
                    )
                    patch.append(frame.pixels[rowBase + sampleX])
                }
            }
            return patch
        }
    }

    private func trackTrajectoryWithTemplateMatching(
        asset: AVAsset,
        videoTrack: AVAssetTrack,
        settings: [String: Any],
        clipTimeRange: CMTimeRange,
        clipDuration: Double,
        fps: Double,
        initialPoint: CGPoint,
        trackingBoxSize: CGSize,
        frameSize: CGSize,
        progressHandler: @escaping (Double, String) -> Void
    ) -> [CGPoint]? {
        guard let reader = try? AVAssetReader(asset: asset) else {
            return nil
        }

        let output = AVAssetReaderTrackOutput(track: videoTrack, outputSettings: settings)
        guard reader.canAdd(output) else { return nil }
        reader.add(output)
        reader.timeRange = clipTimeRange
        guard reader.startReading() else { return nil }
        defer {
            if reader.status == .reading { reader.cancelReading() }
        }

        let downsampleStep = max(2, Int(max(frameSize.width, frameSize.height) / 480.0))
        let scaledBox = CGSize(
            width: max(16, trackingBoxSize.width / CGFloat(downsampleStep)),
            height: max(16, trackingBoxSize.height / CGFloat(downsampleStep))
        )
        let initialCenter = CGPoint(
            x: initialPoint.x / CGFloat(downsampleStep),
            y: initialPoint.y / CGFloat(downsampleStep)
        )

        var trajectory: [CGPoint] = []
        var tracker: RectangleTemplateTracker?
        let gpuTracker = GPUStabilizer()
        gpuTracker?.debugMode = debugMode
        var previousTexture: MTLTexture?
        var lastNormalizedPoint = CGPoint(
            x: initialPoint.x / frameSize.width,
            y: initialPoint.y / frameSize.height
        )
        var frameCount = 0
        let totalFrames = Int(clipDuration * fps)
        let templateProgressInterval = max(1, totalFrames / 120)

        var trackingFailed = false
        while !trackingFailed, let sample = output.copyNextSampleBuffer() {
            let pts = CMSampleBufferGetPresentationTimeStamp(sample)
            guard Self.includesPresentationTime(pts, in: clipTimeRange) else { continue }
            autoreleasepool {
                guard let pixelBuffer = CMSampleBufferGetImageBuffer(sample),
                      let grayFrame = makeGrayscaleFrame(from: pixelBuffer, step: downsampleStep) else {
                    trackingFailed = true
                    return
                }
                let currentTexture = gpuTracker?.createTexture(from: pixelBuffer)
                var gpuPoint: CGPoint?
                if let gpuTracker, let currentTexture {
                    if let previousTexture {
                        let tracked = gpuTracker.trackWithRecovery(
                            prev: previousTexture,
                            curr: currentTexture,
                            centerPoint: SIMD2<Float>(Float(lastNormalizedPoint.x), Float(lastNormalizedPoint.y))
                        )
                        gpuPoint = CGPoint(x: CGFloat(tracked.x), y: CGFloat(tracked.y))
                    } else {
                        gpuTracker.currentPoint = SIMD2<Float>(Float(lastNormalizedPoint.x), Float(lastNormalizedPoint.y))
                        gpuTracker.lastGoodPoint = gpuTracker.currentPoint
                        gpuPoint = lastNormalizedPoint
                    }
                }

                if tracker == nil {
                    tracker = RectangleTemplateTracker(
                        frame: grayFrame,
                        initialCenter: initialCenter,
                        boxSize: scaledBox
                    )
                }

                guard var activeTracker = tracker else {
                    trackingFailed = true
                    return
                }
                let templateResult = frameCount == 0
                    ? RectangleTemplateTracker.TrackResult(
                        point: activeTracker.lastCenter,
                        score: 0,
                        lostFrames: 0,
                        scale: activeTracker.currentScale
                    )
                    : activeTracker.track(frame: grayFrame)

                let templatePointNormalized = CGPoint(
                    x: templateResult.point.x / CGFloat(grayFrame.width),
                    y: templateResult.point.y / CGFloat(grayFrame.height)
                )

                let chosenPointNormalized: CGPoint
                if let gpuPoint {
                    let disagreement = hypot(
                        templatePointNormalized.x - gpuPoint.x,
                        templatePointNormalized.y - gpuPoint.y
                    )
                    let templateStrong = templateResult.lostFrames == 0 && templateResult.score < 26
                    let templateRecovering = templateResult.lostFrames <= 2 && templateResult.score < 34
                    let canTrustGPUCorrection = disagreement < 0.06 && templateResult.lostFrames >= 2

                    if templateStrong || (templateRecovering && disagreement < 0.04) {
                        let blend: CGFloat = templateStrong ? 0.86 : 0.65
                        chosenPointNormalized = CGPoint(
                            x: templatePointNormalized.x * blend + gpuPoint.x * (1 - blend),
                            y: templatePointNormalized.y * blend + gpuPoint.y * (1 - blend)
                        )
                    } else if canTrustGPUCorrection {
                        let correctedCenter = CGPoint(
                            x: gpuPoint.x * CGFloat(grayFrame.width),
                            y: gpuPoint.y * CGFloat(grayFrame.height)
                        )
                        activeTracker.applyExternalCorrection(
                            center: correctedCenter,
                            frame: grayFrame,
                            shouldRefreshTemplate: templateResult.lostFrames == 2 && disagreement < 0.04
                        )
                        chosenPointNormalized = gpuPoint
                    } else {
                        chosenPointNormalized = templatePointNormalized
                    }
                } else {
                    chosenPointNormalized = templatePointNormalized
                }

                tracker = activeTracker

                trajectory.append(chosenPointNormalized)
                lastNormalizedPoint = chosenPointNormalized
                previousTexture = currentTexture

                frameCount += 1
                if frameCount == 1 || frameCount == totalFrames || frameCount % templateProgressInterval == 0 {
                    let prog = 0.05 + Double(frameCount) / Double(max(totalFrames, 1)) * 0.4
                    progressHandler(min(prog, 0.45), "模板跟踪中 \(frameCount)/\(totalFrames)")
                }
            }
        }

        return !trackingFailed && reader.status == .completed && trajectory.count > 2 ? trajectory : nil
    }

    private func makeGrayscaleFrame(
        from pixelBuffer: CVPixelBuffer,
        step: Int
    ) -> GrayscaleFrame? {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            return nil
        }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let scaledWidth = max(1, width / step)
        let scaledHeight = max(1, height / step)
        let source = baseAddress.assumingMemoryBound(to: UInt8.self)

        var pixels = [UInt8](repeating: 0, count: scaledWidth * scaledHeight)
        for y in 0..<scaledHeight {
            let sourceY = min(height - 1, y * step)
            let rowBase = source + sourceY * bytesPerRow
            for x in 0..<scaledWidth {
                let sourceX = min(width - 1, x * step)
                let pixelBase = rowBase + sourceX * 4
                let b = Int(pixelBase[0])
                let g = Int(pixelBase[1])
                let r = Int(pixelBase[2])
                pixels[y * scaledWidth + x] = UInt8((77 * r + 150 * g + 29 * b) >> 8)
            }
        }

        return GrayscaleFrame(width: scaledWidth, height: scaledHeight, pixels: pixels)
    }

    private func updatedTrackingRegion(
        current: CGSize,
        observed: CGSize,
        initial: CGSize,
        frameSize: CGSize
    ) -> CGSize {
        guard initial.width > 0, initial.height > 0 else { return current }

        let minimumScale = max(
            0.08,
            max(32 / initial.width, 32 / initial.height)
        )
        let maximumScale = max(
            minimumScale,
            min(
                8,
                min(
                    frameSize.width * 0.45 / initial.width,
                    frameSize.height * 0.45 / initial.height
                )
            )
        )
        let currentScale = min(
            current.width / initial.width,
            current.height / initial.height
        )
        // Preserve the user's box aspect ratio. Vision occasionally stretches
        // one axis onto nearby bodywork even while the selected feature remains
        // circular; the common scale is safer than independent width/height.
        let observedScale = min(
            observed.width / initial.width,
            observed.height / initial.height
        )
        let validScale = max(minimumScale, min(maximumScale, observedScale))
        let rateLimitedScale = max(
            currentScale * 0.92,
            min(currentScale * 1.08, validScale)
        )
        let scale = currentScale * 0.76 + rateLimitedScale * 0.24
        return CGSize(width: initial.width * scale, height: initial.height * scale)
    }

    private func trackTrajectoryWithVision(
        asset: AVAsset,
        videoTrack: AVAssetTrack,
        settings: [String: Any],
        clipTimeRange: CMTimeRange,
        clipDuration: Double,
        fps: Double,
        initialPoint: CGPoint,
        trackingBoxSize: CGSize,
        frameSize: CGSize,
        progressHandler: @escaping (Double, String) -> Void
    ) -> [TrackingSample]? {
        guard let reader = try? AVAssetReader(asset: asset) else { return nil }

        let output = AVAssetReaderTrackOutput(track: videoTrack, outputSettings: settings)
        guard reader.canAdd(output) else { return nil }
        reader.add(output)
        reader.timeRange = clipTimeRange
        guard reader.startReading() else { return nil }
        defer { if reader.status == .reading { reader.cancelReading() } }
        let minNormalizedDimension: CGFloat = 0.025
        let normalizedBoxWidth = min(
            0.6,
            max(minNormalizedDimension, trackingBoxSize.width / frameSize.width)
        )
        let normalizedBoxHeight = min(
            0.6,
            max(minNormalizedDimension, trackingBoxSize.height / frameSize.height)
        )
        let initialNormalizedPoint = CGPoint(
            x: initialPoint.x / frameSize.width,
            y: initialPoint.y / frameSize.height
        )
        let initialRect = makeTrackingRect(
            around: initialNormalizedPoint,
            width: normalizedBoxWidth,
            height: normalizedBoxHeight,
            fallback: CGRect(
                x: max(0, initialNormalizedPoint.x - normalizedBoxWidth / 2),
                y: max(0, 1 - initialNormalizedPoint.y - normalizedBoxHeight / 2),
                width: normalizedBoxWidth,
                height: normalizedBoxHeight
            )
        )

        let gpuTracker = GPUStabilizer()
        gpuTracker?.debugMode = debugMode
        gpuTracker?.configureTrackingRegion(
            width: trackingBoxSize.width,
            height: trackingBoxSize.height
        )
        gpuTracker?.currentPoint = SIMD2<Float>(
            Float(initialNormalizedPoint.x),
            Float(initialNormalizedPoint.y)
        )
        gpuTracker?.lastGoodPoint = gpuTracker?.currentPoint ?? .zero

        let sequenceHandler = VNSequenceRequestHandler()
        var visionRequest: VNTrackObjectRequest? = makeVisionTrackingRequest(
            observation: VNDetectedObjectObservation(boundingBox: initialRect)
        )
        // Vision, Metal and the selection use the same unrotated pixel-buffer space.
        var visionDisabled = false
        var visionErrorCount = 0
        var previousTexture: MTLTexture?
        var lastPoint = initialNormalizedPoint
        var adaptiveTrackingRegion = trackingBoxSize
        var previousVisionPoint: CGPoint?
        var recentVisionVelocities: [CGPoint] = []
        var visionFeatureOffsetInBox = CGPoint.zero
        var pendingVisionFeaturePoint: CGPoint?
        var visionPrimaryAfterRecovery = false
        var visionPrimaryNeedsGPUReanchor = false
        var frozenVisionFrames = 0
        var stableVisionFrames = 0
        var visionFlowDivergenceFrames = 0
        var pendingVisionRecovery: [(frameIndex: Int, point: CGPoint)] = []
        var pendingVisionFreezeFrames: [Int] = []
        var lowFlowStreak = 0
        var samples: [TrackingSample] = []
        var visionCorrectionAnchors: [VisionCorrectionAnchor] = [
            VisionCorrectionAnchor(frameIndex: 0, correctionPixels: .zero)
        ]
        var frameCount = 0
        let totalFrames = max(1, Int(clipDuration * fps))
        let progressInterval = max(1, totalFrames / 120)

        var failed = false
        while !failed, let sampleBuffer = output.copyNextSampleBuffer() {
            autoreleasepool {
                let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
                guard Self.includesPresentationTime(pts, in: clipTimeRange) else { return }
                guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
                    failed = true
                    return
                }

                let currentTexture = gpuTracker?.createTexture(from: pixelBuffer)
                var flowEstimate: GPUStabilizer.TrackEstimate?
                if let gpuTracker, let currentTexture {
                    if let previousTexture {
                        flowEstimate = gpuTracker.trackWithRecoveryEstimate(
                            prev: previousTexture,
                            curr: currentTexture,
                            centerPoint: SIMD2<Float>(Float(lastPoint.x), Float(lastPoint.y))
                        )
                    } else {
                        gpuTracker.reanchor(
                            to: currentTexture,
                            at: SIMD2<Float>(Float(lastPoint.x), Float(lastPoint.y))
                        )
                    }
                }

                var visionPoint: CGPoint?
                var visionConfidence: Float = 0
                var observedTrackingRegion: CGSize?
                if !visionDisabled, let request = visionRequest {
                    do {
                        try sequenceHandler.perform(
                            [request],
                            on: pixelBuffer,
                            orientation: .up
                        )
                        if let observation = request.results?.first as? VNDetectedObjectObservation,
                           observation.confidence >= 0.12 {
                            let candidatePoint = CGPoint(
                                x: observation.boundingBox.midX,
                                y: 1 - observation.boundingBox.midY
                            )
                            let visionMotionPixels = previousVisionPoint.map {
                                hypot(
                                    (candidatePoint.x - $0.x) * frameSize.width,
                                    (candidatePoint.y - $0.y) * frameSize.height
                                )
                            } ?? .greatestFiniteMagnitude
                            if let previousVisionPoint, visionMotionPixels > 0.10 {
                                recentVisionVelocities.append(CGPoint(
                                    x: candidatePoint.x - previousVisionPoint.x,
                                    y: candidatePoint.y - previousVisionPoint.y
                                ))
                                if recentVisionVelocities.count > 6 {
                                    recentVisionVelocities.removeFirst()
                                }
                            }
                            let flowMotionPixels = flowEstimate.map {
                                hypot(
                                    (CGFloat($0.point.x) - lastPoint.x) * frameSize.width,
                                    (CGFloat($0.point.y) - lastPoint.y) * frameSize.height
                                )
                            } ?? 0

                            if visionMotionPixels <= 0.10, flowMotionPixels >= 1.5 {
                                frozenVisionFrames += 1
                            } else {
                                frozenVisionFrames = 0
                            }

                            if frozenVisionFrames >= 3 {
                                let previousRepairCount = max(0, frozenVisionFrames - 1)
                                let firstRepairIndex = max(0, samples.count - previousRepairCount)
                                pendingVisionFreezeFrames = Array(firstRepairIndex...frameCount)
                                let predictionFrames = CGFloat(frozenVisionFrames)
                                let velocityX = CGFloat(median(recentVisionVelocities.map { Float($0.x) }))
                                let velocityY = CGFloat(median(recentVisionVelocities.map { Float($0.y) }))
                                let predictedVisionPoint = previousVisionPoint.map { previous -> CGPoint in
                                    return CGPoint(
                                        x: max(0, min(1, previous.x + velocityX * predictionFrames)),
                                        y: max(0, min(1, previous.y + velocityY * predictionFrames))
                                    )
                                }
                                let recoveryPoint = predictedVisionPoint ?? flowEstimate.map {
                                    CGPoint(x: CGFloat($0.point.x), y: CGFloat($0.point.y))
                                } ?? lastPoint
                                let recoveryWidth = min(
                                    0.6,
                                    max(minNormalizedDimension, adaptiveTrackingRegion.width / frameSize.width)
                                )
                                let recoveryHeight = min(
                                    0.6,
                                    max(minNormalizedDimension, adaptiveTrackingRegion.height / frameSize.height)
                                )
                                let recoveryRect = makeTrackingRect(
                                    around: recoveryPoint,
                                    width: recoveryWidth,
                                    height: recoveryHeight,
                                    fallback: initialRect
                                )
                                visionRequest = makeVisionTrackingRequest(
                                    observation: VNDetectedObjectObservation(boundingBox: recoveryRect)
                                )
                                pendingVisionFeaturePoint = CGPoint(
                                    x: max(0, min(1, recoveryPoint.x + velocityX * 2)),
                                    y: max(0, min(1, recoveryPoint.y + velocityY * 2))
                                )
                                visionFeatureOffsetInBox = .zero
                                visionPrimaryAfterRecovery = false
                                visionPrimaryNeedsGPUReanchor = false
                                previousVisionPoint = nil
                                recentVisionVelocities.removeAll(keepingCapacity: true)
                                frozenVisionFrames = 0
                                stableVisionFrames = 0
                                visionFlowDivergenceFrames = 0
                                pendingVisionRecovery.removeAll(keepingCapacity: true)
                                if debugMode {
                                    print("Vision 冻结，已在第 \(frameCount) 帧重新捕获")
                                }
                            } else {
                                request.inputObservation = observation
                                let observedRegion = CGSize(
                                    width: observation.boundingBox.width * frameSize.width,
                                    height: observation.boundingBox.height * frameSize.height
                                )
                                if let expectedPoint = pendingVisionFeaturePoint,
                                   observedRegion.width > 1,
                                   observedRegion.height > 1 {
                                    visionFeatureOffsetInBox = CGPoint(
                                        x: max(
                                            -0.35,
                                            min(
                                                0.35,
                                                (expectedPoint.x - candidatePoint.x) * frameSize.width /
                                                    observedRegion.width
                                            )
                                        ),
                                        y: max(
                                            -0.35,
                                            min(
                                                0.35,
                                                (expectedPoint.y - candidatePoint.y) * frameSize.height /
                                                    observedRegion.height
                                            )
                                        )
                                    )
                                    let recoveryOffsetMagnitude = hypot(
                                        visionFeatureOffsetInBox.x,
                                        visionFeatureOffsetInBox.y
                                    )
                                    let recoveryTrusted =
                                        abs(visionFeatureOffsetInBox.x) <= 0.12 &&
                                        abs(visionFeatureOffsetInBox.y) <= 0.12 &&
                                        recoveryOffsetMagnitude <= 0.14
                                    visionCorrectionAnchors.removeAll {
                                        pendingVisionFreezeFrames.contains($0.frameIndex)
                                    }
                                    if recoveryTrusted {
                                        for repairIndex in pendingVisionFreezeFrames
                                            where repairIndex < samples.count {
                                            let previous = samples[repairIndex]
                                            samples[repairIndex] = TrackingSample(
                                                point: previous.point,
                                                presentationTime: previous.presentationTime,
                                                confidence: 0
                                            )
                                        }
                                        visionPrimaryAfterRecovery = true
                                        visionPrimaryNeedsGPUReanchor = true
                                    } else {
                                        visionPrimaryAfterRecovery = false
                                        visionPrimaryNeedsGPUReanchor = false
                                        visionDisabled = true
                                        visionRequest = nil
                                    }
                                    pendingVisionFreezeFrames.removeAll(keepingCapacity: true)
                                    pendingVisionFeaturePoint = nil
                                    if debugMode {
                                        print(String(
                                            format: "Vision 框内特征偏移: (%.3f, %.3f) %@",
                                            visionFeatureOffsetInBox.x,
                                            visionFeatureOffsetInBox.y,
                                            recoveryTrusted ? "通过" : "拒绝"
                                        ))
                                    }
                                }
                                if !visionDisabled {
                                    visionPoint = CGPoint(
                                        x: max(
                                            0,
                                            min(
                                                1,
                                                candidatePoint.x + visionFeatureOffsetInBox.x *
                                                    observedRegion.width / frameSize.width
                                            )
                                        ),
                                        y: max(
                                            0,
                                            min(
                                                1,
                                                candidatePoint.y + visionFeatureOffsetInBox.y *
                                                    observedRegion.height / frameSize.height
                                            )
                                        )
                                    )
                                    observedTrackingRegion = observedRegion
                                    visionConfidence = observation.confidence
                                    visionErrorCount = 0
                                    previousVisionPoint = candidatePoint
                                    stableVisionFrames += 1
                                } else {
                                    previousVisionPoint = nil
                                    stableVisionFrames = 0
                                }
                            }
                        }
                    } catch {
                        visionErrorCount += 1
                        if debugMode {
                            print("Vision 校验失败 [\(visionErrorCount)]: \(error)")
                        }
                        if visionErrorCount >= 2 {
                            visionDisabled = true
                            visionRequest = nil
                        }
                    }
                }

                if let observedTrackingRegion, let gpuTracker {
                    adaptiveTrackingRegion = updatedTrackingRegion(
                        current: adaptiveTrackingRegion,
                        observed: observedTrackingRegion,
                        initial: trackingBoxSize,
                        frameSize: frameSize
                    )
                    gpuTracker.configureTrackingRegion(
                        width: adaptiveTrackingRegion.width,
                        height: adaptiveTrackingRegion.height
                    )
                    if debugMode, frameCount % max(progressInterval * 10, 1) == 0 {
                        print(String(
                            format: "自适应跟踪框: %.1fx%.1f",
                            adaptiveTrackingRegion.width,
                            adaptiveTrackingRegion.height
                        ))
                    }
                }

                var selectedPoint = lastPoint
                var selectedConfidence: Float = frameCount == 0 ? 1 : 0
                if let flowEstimate {
                    let flowPoint = CGPoint(
                        x: CGFloat(flowEstimate.point.x),
                        y: CGFloat(flowEstimate.point.y)
                    )
                    if flowEstimate.regionFlowConfidence >= 0.30 {
                        // Region flow is the sole primary source. Vision is not
                        // blended frame by frame because its box center is a
                        // different geometric measurement.
                        selectedPoint = flowPoint
                        selectedConfidence = flowEstimate.regionFlowConfidence
                        lowFlowStreak = 0
                    } else {
                        lowFlowStreak += 1
                        if let visionPoint, let gpuTracker {
                            let disagreementPixels = hypot(
                                (visionPoint.x - flowPoint.x) * frameSize.width,
                                (visionPoint.y - flowPoint.y) * frameSize.height
                            )
                            let baseRecoveryDistance = max(
                                16,
                                min(max(trackingBoxSize.width, trackingBoxSize.height) * 0.75, 140)
                            )
                            let recoveryDistance = baseRecoveryDistance + CGFloat(min(lowFlowStreak, 8) * 4)
                            if visionConfidence >= 0.25, disagreementPixels <= recoveryDistance {
                                selectedPoint = visionPoint
                                // Vision supplied a measured position, not a
                                // missing frame. Keep it above the hard-failure
                                // threshold so exact motion is not discarded.
                                selectedConfidence = min(
                                    0.24,
                                    max(0.12, visionConfidence * 0.25)
                                )
                                gpuTracker.relocatePreservingTemplate(
                                    to: SIMD2<Float>(Float(visionPoint.x), Float(visionPoint.y))
                                )
                                lowFlowStreak = 0
                            } else {
                                selectedPoint = flowPoint
                                selectedConfidence = flowEstimate.confidence
                            }
                        } else {
                            selectedPoint = flowPoint
                            selectedConfidence = flowEstimate.confidence
                        }
                    }
                } else if let visionPoint {
                    selectedPoint = visionPoint
                    selectedConfidence = frameCount == 0
                        ? 1
                        : min(0.24, max(0.12, visionConfidence * 0.25))
                }

                if visionPrimaryAfterRecovery,
                   let visionPoint,
                   visionConfidence >= 0.25 {
                    selectedPoint = visionPoint
                    selectedConfidence = max(0.35, min(0.70, visionConfidence))
                    if visionPrimaryNeedsGPUReanchor,
                       let gpuTracker,
                       let currentTexture {
                        gpuTracker.reanchor(
                            to: currentTexture,
                            at: SIMD2<Float>(Float(visionPoint.x), Float(visionPoint.y))
                        )
                        visionPrimaryNeedsGPUReanchor = false
                        if debugMode {
                            print("Vision 重捕获完成，切换为校准后的单一主源")
                        }
                    }
                }

                if let visionPoint,
                   let gpuTracker,
                   let currentTexture,
                   visionConfidence >= 0.35,
                   stableVisionFrames >= 5,
                   flowEstimate != nil {
                    let disagreementPixels = hypot(
                        (visionPoint.x - selectedPoint.x) * frameSize.width,
                        (visionPoint.y - selectedPoint.y) * frameSize.height
                    )
                    let reanchorDistance = max(
                        20,
                        min(
                            min(adaptiveTrackingRegion.width, adaptiveTrackingRegion.height) * 0.18,
                            36
                        )
                    )
                    if disagreementPixels > reanchorDistance {
                        visionFlowDivergenceFrames += 1
                        pendingVisionRecovery.append((
                            frameIndex: frameCount,
                            point: visionPoint
                        ))
                        if pendingVisionRecovery.count > 3 {
                            pendingVisionRecovery.removeFirst()
                        }
                    } else {
                        visionFlowDivergenceFrames = 0
                        pendingVisionRecovery.removeAll(keepingCapacity: true)
                    }

                    if visionFlowDivergenceFrames >= 3 {
                        for recovery in pendingVisionRecovery where recovery.frameIndex < samples.count {
                            let previous = samples[recovery.frameIndex]
                            samples[recovery.frameIndex] = TrackingSample(
                                point: recovery.point,
                                presentationTime: previous.presentationTime,
                                confidence: max(previous.confidence, 0.35)
                            )
                            visionCorrectionAnchors.removeAll {
                                $0.frameIndex == recovery.frameIndex
                            }
                            visionCorrectionAnchors.append(VisionCorrectionAnchor(
                                frameIndex: recovery.frameIndex,
                                correctionPixels: .zero
                            ))
                        }
                        selectedPoint = visionPoint
                        selectedConfidence = max(0.35, min(0.70, visionConfidence))
                        gpuTracker.reanchor(
                            to: currentTexture,
                            at: SIMD2<Float>(Float(visionPoint.x), Float(visionPoint.y))
                        )
                        visionFlowDivergenceFrames = 0
                        pendingVisionRecovery.removeAll(keepingCapacity: true)
                        if debugMode {
                            print(String(
                                format: "Vision/GPU 分歧 %.1fpx，第 %d 帧重锚",
                                disagreementPixels,
                                frameCount
                            ))
                        }
                    }
                } else {
                    visionFlowDivergenceFrames = 0
                    pendingVisionRecovery.removeAll(keepingCapacity: true)
                }

                selectedPoint.x = max(0, min(1, selectedPoint.x))
                selectedPoint.y = max(0, min(1, selectedPoint.y))

                if frameCount > 0,
                   flowEstimate != nil,
                   let visionPoint,
                   visionConfidence >= 0.35 {
                    let correctionPixels = CGPoint(
                        x: (visionPoint.x - selectedPoint.x) * frameSize.width,
                        y: (visionPoint.y - selectedPoint.y) * frameSize.height
                    )
                    let correctionMagnitude = hypot(correctionPixels.x, correctionPixels.y)
                    let correctionLimit = max(
                        12,
                        min(max(trackingBoxSize.width, trackingBoxSize.height) * 0.45, 56)
                    )
                    if correctionMagnitude <= correctionLimit {
                        visionCorrectionAnchors.append(VisionCorrectionAnchor(
                            frameIndex: frameCount,
                            correctionPixels: correctionPixels
                        ))
                    }
                }

                samples.append(TrackingSample(
                    point: selectedPoint,
                    presentationTime: pts,
                    confidence: selectedConfidence
                ))
                lastPoint = selectedPoint
                previousTexture = currentTexture
                frameCount += 1

                if frameCount == 1 || frameCount == totalFrames || frameCount % progressInterval == 0 {
                    let progress = 0.05 + Double(frameCount) / Double(totalFrames) * 0.4
                    progressHandler(
                        min(progress, 0.45),
                        "区域跟踪中 \(frameCount)/\(totalFrames)"
                    )
                }
            }
        }

        guard !failed, reader.status == .completed else { return nil }
        let orderedVisionAnchors = visionCorrectionAnchors.sorted {
            $0.frameIndex < $1.frameIndex
        }
        let correctedSamples = applyVisionDriftCorrection(
            to: samples,
            anchors: orderedVisionAnchors,
            frameSize: frameSize,
            fps: fps
        )
        if debugMode {
            let lowConfidenceCount = correctedSamples.filter { $0.confidence < 0.10 }.count
            print(
                "区域跟踪完成: \(correctedSamples.count) 帧，低置信 \(lowConfidenceCount) 帧，" +
                "Vision 漂移锚点 \(visionCorrectionAnchors.count) 个"
            )
        }
        return correctedSamples.count > 2 ? correctedSamples : nil
    }

    private func applyVisionDriftCorrection(
        to samples: [TrackingSample],
        anchors: [VisionCorrectionAnchor],
        frameSize: CGSize,
        fps: Double
    ) -> [TrackingSample] {
        guard samples.count > 2, anchors.count >= 3 else { return samples }

        var smoothedAnchors = anchors
        // A three-frame median rejects an isolated Vision wobble without
        // hiding a real two-frame correction from the independent tracker.
        let radius = max(1, min(3, Int((fps * 0.02).rounded(.toNearestOrEven))))
        for index in anchors.indices {
            let lower = max(0, index - radius)
            let upper = min(anchors.count - 1, index + radius)
            let window = Array(anchors[lower...upper])
            let medianX = median(window.map { Float($0.correctionPixels.x) })
            let medianY = median(window.map { Float($0.correctionPixels.y) })
            smoothedAnchors[index] = VisionCorrectionAnchor(
                frameIndex: anchors[index].frameIndex,
                correctionPixels: CGPoint(x: CGFloat(medianX), y: CGFloat(medianY))
            )
        }
        smoothedAnchors[0] = VisionCorrectionAnchor(frameIndex: 0, correctionPixels: .zero)

        var result = samples
        var anchorIndex = 0
        for frameIndex in result.indices {
            while anchorIndex + 1 < smoothedAnchors.count,
                  smoothedAnchors[anchorIndex + 1].frameIndex <= frameIndex {
                anchorIndex += 1
            }

            let correction: CGPoint
            if anchorIndex + 1 < smoothedAnchors.count {
                let lower = smoothedAnchors[anchorIndex]
                let upper = smoothedAnchors[anchorIndex + 1]
                let span = max(upper.frameIndex - lower.frameIndex, 1)
                let amount = CGFloat(frameIndex - lower.frameIndex) / CGFloat(span)
                correction = CGPoint(
                    x: lower.correctionPixels.x + (upper.correctionPixels.x - lower.correctionPixels.x) * amount,
                    y: lower.correctionPixels.y + (upper.correctionPixels.y - lower.correctionPixels.y) * amount
                )
            } else {
                correction = smoothedAnchors[anchorIndex].correctionPixels
            }

            result[frameIndex] = TrackingSample(
                point: CGPoint(
                    x: max(0, min(1, samples[frameIndex].point.x + correction.x / frameSize.width)),
                    y: max(0, min(1, samples[frameIndex].point.y + correction.y / frameSize.height))
                ),
                presentationTime: samples[frameIndex].presentationTime,
                confidence: samples[frameIndex].confidence
            )
        }
        return result
    }

    private func makeTrackingRect(
        around point: CGPoint,
        width: CGFloat,
        height: CGFloat,
        fallback: CGRect
    ) -> CGRect {
        let x = max(0, min(1 - width, point.x - width / 2))
        let y = max(0, min(1 - height, 1 - point.y - height / 2))
        guard x.isFinite, y.isFinite, width.isFinite, height.isFinite, width > 0, height > 0 else {
            return fallback
        }
        let candidate = CGRect(x: x, y: y, width: width, height: height)
        return candidate
    }

    private func makeVisionTrackingRequest(
        observation: VNDetectedObjectObservation
    ) -> VNTrackObjectRequest {
        let request = VNTrackObjectRequest(detectedObjectObservation: observation)
        request.trackingLevel = .accurate
        return request
    }

    private struct VideoInfo {
        let track: AVAssetTrack
        let audioTrack: AVAssetTrack?
        let naturalSize: CGSize
        let preferredTransform: CGAffineTransform
        let duration: CMTime
        let nominalFrameRate: Float
    }

    private func loadVideoInfo(for asset: AVAsset) -> VideoInfo? {
        let semaphore = DispatchSemaphore(value: 0)
        var result: VideoInfo?

        Task {
            defer { semaphore.signal() }
            do {
                let tracks = try await asset.loadTracks(withMediaType: .video)
                guard let track = tracks.first else { return }
                let audioTrack = try await asset.loadTracks(withMediaType: .audio).first
                let naturalSize = try await track.load(.naturalSize)
                let preferredTransform = try await track.load(.preferredTransform)
                let duration = try await asset.load(.duration)
                let nominalFrameRate = try await track.load(.nominalFrameRate)
                result = VideoInfo(
                    track: track,
                    audioTrack: audioTrack,
                    naturalSize: naturalSize,
                    preferredTransform: preferredTransform,
                    duration: duration,
                    nominalFrameRate: nominalFrameRate
                )
            } catch {
                if debugMode {
                    print("加载视频信息失败: \(error)")
                }
            }
        }

        semaphore.wait()
        return result
    }
    
    // GPU 加速渲染 (Metal CIContext)
    private func applyGPULegacy(
        input: CVPixelBuffer,
        width: Int, height: Int,
        outputW: Int, outputH: Int,
        shiftX: CGFloat, shiftY: CGFloat,
        scale: CGFloat,
        pixelBufferPool: CVPixelBufferPool? = nil
    ) -> CVPixelBuffer? {
        var outBuf: CVPixelBuffer?
        if let pool = pixelBufferPool {
            guard CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &outBuf) == kCVReturnSuccess,
                  let _ = outBuf else { return nil }
        } else {
            let attrs: [String: Any] = [
                kCVPixelBufferIOSurfacePropertiesKey as String: [:],
                kCVPixelBufferMetalCompatibilityKey as String: true
            ]
            guard CVPixelBufferCreate(
                kCFAllocatorDefault, outputW, outputH,
                kCVPixelFormatType_32BGRA,
                attrs as CFDictionary, &outBuf
            ) == kCVReturnSuccess, let _ = outBuf else { return nil }
        }
        let out = outBuf!

        let ciImage = CIImage(cvPixelBuffer: input)
        let center = CGPoint(x: CGFloat(width) / 2, y: CGFloat(height) / 2)
        let translated = ciImage.transformed(
            by: CGAffineTransform(translationX: shiftX, y: shiftY)
        )
        let scaled = translated.transformed(
            by: CGAffineTransform(translationX: center.x, y: center.y)
                .scaledBy(x: scale, y: scale)
                .translatedBy(x: -center.x, y: -center.y)
        )
        let cropped = scaled
            .clampedToExtent()
            .cropped(to: CGRect(x: 0, y: 0, width: outputW, height: outputH))

        ciContext.render(
            cropped,
            to: out,
            bounds: CGRect(x: 0, y: 0, width: outputW, height: outputH),
            colorSpace: CGColorSpaceCreateDeviceRGB()
        )

        return out
    }

    static func makeClipTimeRange(duration: CMTime, clipStart: Double, clipEnd: Double) -> CMTimeRange? {
        let seconds = CMTimeGetSeconds(duration)
        guard duration.isNumeric, seconds.isFinite, seconds > 0,
              clipStart.isFinite, clipEnd.isFinite,
              clipStart >= 0, clipEnd <= 1, clipStart < clipEnd else {
            return nil
        }
        let timescale = max(duration.timescale, 600)
        let start = CMTime(seconds: seconds * clipStart, preferredTimescale: timescale)
        let end = CMTime(seconds: seconds * clipEnd, preferredTimescale: timescale)
        guard start.isNumeric, end.isNumeric, CMTimeCompare(end, start) > 0 else { return nil }
        return CMTimeRange(start: start, end: end)
    }

    // Use the same half-open interval for every pass, including sample buffers
    // returned as preroll by AVAssetReader. An end-boundary frame belongs to the next clip.
    static func includesPresentationTime(_ time: CMTime, in range: CMTimeRange) -> Bool {
        time.isNumeric && CMTimeRangeContainsTime(range, time: time)
    }

    private func adjustedPresentationTime(for time: CMTime, relativeTo start: CMTime) -> CMTime {
        let adjusted = CMTimeSubtract(time, start)
        return CMTimeCompare(adjusted, .zero) < 0 ? .zero : adjusted
    }

    private func muxOriginalAudioIfPossible(
        from asset: AVAsset,
        into outputURL: URL,
        clipTimeRange: CMTimeRange,
        outputFileType: AVFileType
    ) -> Bool {
        let semaphore = DispatchSemaphore(value: 0)
        var result = false

        Task {
            defer { semaphore.signal() }
            do {
                let processedAsset = AVURLAsset(url: outputURL)
                let processedVideoTrack = try await processedAsset.loadTracks(withMediaType: .video).first
                let sourceAudioTrack = try await asset.loadTracks(withMediaType: .audio).first
                guard let processedVideoTrack,
                      let sourceAudioTrack else {
                    result = true
                    return
                }

                let processedDuration = try await processedAsset.load(.duration)
                let audioDuration = CMTimeMinimum(processedDuration, clipTimeRange.duration)
                let sourceAudioRange = try await sourceAudioTrack.load(.timeRange)
                let audioStart = CMTimeMaximum(clipTimeRange.start, sourceAudioRange.start)
                let audioEnd = CMTimeMinimum(
                    CMTimeAdd(clipTimeRange.start, audioDuration),
                    CMTimeRangeGetEnd(sourceAudioRange)
                )
                guard CMTimeCompare(audioEnd, audioStart) > 0 else {
                    result = true // The selected clip does not overlap the source audio.
                    return
                }
                let audioRange = CMTimeRange(start: audioStart, end: audioEnd)

                let composition = AVMutableComposition()
                guard let compositionVideoTrack = composition.addMutableTrack(
                    withMediaType: .video,
                    preferredTrackID: kCMPersistentTrackID_Invalid
                ),
                let compositionAudioTrack = composition.addMutableTrack(
                    withMediaType: .audio,
                    preferredTrackID: kCMPersistentTrackID_Invalid
                ) else {
                    return
                }

                try compositionVideoTrack.insertTimeRange(
                    CMTimeRange(start: .zero, duration: processedDuration),
                    of: processedVideoTrack,
                    at: .zero
                )
                compositionVideoTrack.preferredTransform = processedVideoTrack.preferredTransform

                try compositionAudioTrack.insertTimeRange(
                    audioRange,
                    of: sourceAudioTrack,
                    at: CMTimeSubtract(audioStart, clipTimeRange.start)
                )

                let tempURL = outputURL
                    .deletingLastPathComponent()
                    .appendingPathComponent(outputURL.deletingPathExtension().lastPathComponent + "_muxed_" + UUID().uuidString)
                    .appendingPathExtension(outputURL.pathExtension)
                defer { try? FileManager.default.removeItem(at: tempURL) }

                guard let exporter = AVAssetExportSession(
                    asset: composition,
                    presetName: AVAssetExportPresetPassthrough
                ) else {
                    return
                }

                exporter.outputURL = tempURL
                exporter.outputFileType = outputFileType
                exporter.shouldOptimizeForNetworkUse = false

                await withCheckedContinuation { continuation in
                    exporter.exportAsynchronously {
                        continuation.resume()
                    }
                }

                guard exporter.status == .completed else {
                    if self.debugMode, let error = exporter.error {
                        print("音频合并失败: \(error)")
                    }
                    try? FileManager.default.removeItem(at: tempURL)
                    return
                }

                _ = try FileManager.default.replaceItemAt(outputURL, withItemAt: tempURL)
                result = true
            } catch {
                if self.debugMode {
                    print("音频合并异常: \(error)")
                }
            }
        }

        semaphore.wait()
        return result
    }
}
