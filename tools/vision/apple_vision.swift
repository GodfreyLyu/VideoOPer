import Foundation
import ImageIO
import Vision

typealias Json = [String: Any]

func rounded(_ value: Double, to steps: Double = 10) -> Double {
  (value * steps).rounded() / steps
}

func loadImage(_ path: String) -> CGImage? {
  guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil) else { return nil }
  return CGImageSourceCreateImageAtIndex(source, 0, nil)
}

func pixelBox(_ box: CGRect, in size: CGSize) -> [Double] {
  let left = box.minX * size.width, top = (1 - box.maxY) * size.height
  return [left, top, box.width * size.width, box.height * size.height].map { rounded(Double($0)) }
}

func pixelPoints(_ points: [VNRecognizedPoint], in size: CGSize) -> [[Double]] {
  points.map { point in
    let x = Double(point.location.x) * Double(size.width)
    let y = (1 - Double(point.location.y)) * Double(size.height)
    return [rounded(x), rounded(y), rounded(Double(point.confidence), to: 100)]
  }
}

func pixelPoints(_ region: VNFaceLandmarkRegion2D?, in size: CGSize) -> [[Double]] {
  (region?.pointsInImage(imageSize: size) ?? []).map { point in
    [rounded(Double(point.x)), rounded(Double(size.height) - Double(point.y))]
  }
}

func describeFace(_ face: VNFaceObservation, in size: CGSize) -> Json {
  ["box": pixelBox(face.boundingBox, in: size), "conf": Double(face.confidence)]
}

func describeHand(_ hand: VNHumanHandPoseObservation, in size: CGSize) -> Json {
  let joints = (try? hand.recognizedPoints(.all)) ?? [:]
  return [
    "side": hand.chirality.rawValue,
    "conf": Double(hand.confidence),
    "pts": pixelPoints(joints.values.filter { $0.confidence > 0.3 }, in: size),
    "wrist": pixelPoints([joints[.wrist]].compactMap { $0 }, in: size),
  ]
}

func describeBody(_ body: VNHumanBodyPoseObservation, in size: CGSize) -> Json {
  let joints = (try? body.recognizedPoints(.all)) ?? [:]
  var description: Json = [:]
  for (name, point) in joints where point.confidence > 0.2 {
    description[name.rawValue.rawValue] = pixelPoints([point], in: size)[0]
  }
  return description
}

/// Asks Apple Vision for the faces, hands and bodies in the image.
func locatePeople(_ image: CGImage) -> Json {
  let faces = VNDetectFaceLandmarksRequest()
  let hands = VNDetectHumanHandPoseRequest()
  let bodies = VNDetectHumanBodyPoseRequest()
  hands.maximumHandCount = 6
  try? VNImageRequestHandler(cgImage: image, options: [:]).perform([faces, hands, bodies])
  let size = CGSize(width: image.width, height: image.height)
  return [
    "faces": (faces.results ?? []).map { describeFace($0, in: size) },
    "hands": (hands.results ?? []).map { describeHand($0, in: size) },
    "bodies": (bodies.results ?? []).map { describeBody($0, in: size) },
  ]
}

/// Asks Apple Vision for the outline, eyes, eyebrows, nose and mouth of the largest face.
func findFaceLandmarks(_ image: CGImage) -> Json {
  let request = VNDetectFaceLandmarksRequest()
  try? VNImageRequestHandler(cgImage: image, options: [:]).perform([request])
  let largest = request.results?.max { $0.boundingBox.width < $1.boundingBox.width }
  guard let face = largest, let landmarks = face.landmarks else { return [:] }
  let size = CGSize(width: image.width, height: image.height)
  var description = describeFace(face, in: size)
  description["contour"] = pixelPoints(landmarks.faceContour, in: size)
  description["le"] = pixelPoints(landmarks.leftEye, in: size)
  description["re"] = pixelPoints(landmarks.rightEye, in: size)
  description["lb"] = pixelPoints(landmarks.leftEyebrow, in: size)
  description["rb"] = pixelPoints(landmarks.rightEyebrow, in: size)
  description["nose"] = pixelPoints(landmarks.nose, in: size)
  description["lips"] = pixelPoints(landmarks.outerLips, in: size)
  description["mouth"] = pixelPoints(landmarks.innerLips, in: size)
  return description
}

/// Asks Apple Vision for a feature vector, returned as base64 of float32 numbers.
func computeImageFeatures(_ image: CGImage) -> Json {
  let request = VNGenerateImageFeaturePrintRequest()
  request.imageCropAndScaleOption = .scaleFill
  try? VNImageRequestHandler(cgImage: image, options: [:]).perform([request])
  guard let features = request.results?.first as? VNFeaturePrintObservation else { return [:] }
  return ["features": features.data.base64EncodedString()]
}

func jsonLine(_ description: Json) -> String {
  guard let data = try? JSONSerialization.data(withJSONObject: description) else { return "{}" }
  return String(data: data, encoding: .utf8) ?? "{}"
}

func describeInParallel(_ paths: [String], with describe: @escaping (CGImage) -> Json) -> [String] {
  var lines = [String](repeating: "{}", count: paths.count)
  let lock = NSLock()
  DispatchQueue.concurrentPerform(iterations: paths.count) { index in
    autoreleasepool {
      guard let image = loadImage(paths[index]) else { return }
      let line = jsonLine(describe(image))
      lock.withLock { lines[index] = line }
    }
  }
  return lines
}

let descriptions = [
  "people": locatePeople,
  "face-landmarks": findFaceLandmarks,
  "image-features": computeImageFeatures,
]
guard CommandLine.arguments.count > 1, let describe = descriptions[CommandLine.arguments[1]] else {
  FileHandle.standardError.write(Data("usage: apple_vision people|face-landmarks|image-features image...\n".utf8))
  exit(2)
}
print(describeInParallel(Array(CommandLine.arguments.dropFirst(2)), with: describe).joined(separator: "\n"))
