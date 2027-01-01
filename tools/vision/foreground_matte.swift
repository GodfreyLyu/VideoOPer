import Accelerate
import Foundation
import Vision

func stop(_ message: String) -> Never {
  FileHandle.standardError.write(Data(message.utf8))
  exit(1)
}

func rgbImage(_ pixels: [UInt8], width: Int, height: Int) -> CGImage {
  CGImage(
    width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: width * 3,
    space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
    provider: CGDataProvider(data: Data(pixels) as CFData)!, decode: nil, shouldInterpolate: false,
    intent: .defaultIntent)!
}

func grayLevels(_ mask: CVPixelBuffer, width: Int, height: Int) -> [UInt8] {
  CVPixelBufferLockBaseAddress(mask, .readOnly)
  defer { CVPixelBufferUnlockBaseAddress(mask, .readOnly) }
  var shares = vImage_Buffer(
    data: CVPixelBufferGetBaseAddress(mask), height: UInt(height), width: UInt(width),
    rowBytes: CVPixelBufferGetBytesPerRow(mask))
  return [UInt8](unsafeUninitializedCapacity: width * height) { levels, count in
    var gray = vImage_Buffer(data: levels.baseAddress, height: UInt(height), width: UInt(width), rowBytes: width)
    vImageConvert_PlanarFtoPlanar8(&shares, &gray, 1, 0, 0)
    count = width * height
  }
}

/// Asks Apple Vision for everything in the foreground. The matte is black when it finds nothing.
@available(macOS 14.0, *)
func foregroundMatte(_ image: CGImage) throws -> [UInt8] {
  let request = VNGenerateForegroundInstanceMaskRequest()
  let handler = VNImageRequestHandler(cgImage: image, options: [:])
  try handler.perform([request])
  guard let found = request.results?.first else { return [UInt8](repeating: 0, count: image.width * image.height) }
  let mask = try found.generateScaledMaskForImage(forInstances: found.allInstances, from: handler)
  return grayLevels(mask, width: image.width, height: image.height)
}

@available(macOS 14.0, *)
func answerEveryFrame(width: Int, height: Int) {
  var pixels = [UInt8](repeating: 0, count: width * height * 3)
  while fread(&pixels, 1, pixels.count, stdin) == pixels.count {
    autoreleasepool {
      do {
        let matte = try foregroundMatte(rgbImage(pixels, width: width, height: height))
        fwrite(matte, 1, matte.count, stdout)
        fflush(stdout)
      } catch {
        stop(error.localizedDescription)
      }
    }
  }
}

let size = CommandLine.arguments.dropFirst().compactMap { Int($0) }
guard size.count == 2 else { stop("usage: foreground_matte WIDTH HEIGHT < rgb frames > gray mattes") }
if #available(macOS 14.0, *) {
  answerEveryFrame(width: size[0], height: size[1])
} else {
  stop("finding the foreground needs macOS 14 or newer")
}
