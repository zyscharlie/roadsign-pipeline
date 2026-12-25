// Independent local OCR signal for the exact crop pixels. No network access.
import Foundation
import Vision

struct OCRRow: Encodable {
    let path: String
    let strings: [String]
    let confidences: [Float]
    let boxes_normalized_xywh: [[Double]]
    let error: String?
}

var paths: [String] = []
var outputPath: String? = nil
var requestedLanguages = ["en-US", "ja-JP", "zh-Hans", "fr-FR", "de-DE", "es-ES", "ar-SA"]
var index = 1
while index < CommandLine.arguments.count {
    let argument = CommandLine.arguments[index]
    if argument == "--manifest" && index + 1 < CommandLine.arguments.count {
        index += 1
        let text = try String(contentsOfFile: CommandLine.arguments[index], encoding: .utf8)
        for line in text.split(separator: "\n") {
            let object = try JSONSerialization.jsonObject(with: Data(line.utf8)) as! [String: Any]
            if let crop = object["crop"] as? String { paths.append(crop) }
        }
    } else if argument == "--output" && index + 1 < CommandLine.arguments.count {
        index += 1
        outputPath = CommandLine.arguments[index]
    } else if argument == "--languages" && index + 1 < CommandLine.arguments.count {
        index += 1
        requestedLanguages = CommandLine.arguments[index].split(separator: ",").map(String.init)
    } else {
        paths.append(argument)
    }
    index += 1
}

var lines: [String] = []
for path in paths {
    do {
        let request = VNRecognizeTextRequest()
        request.recognitionLevel = .accurate
        let supported = try request.supportedRecognitionLanguages()
        let selected = requestedLanguages.filter { supported.contains($0) }
        request.recognitionLanguages = selected.isEmpty ? ["en-US"] : selected
        request.usesLanguageCorrection = false
        let handler = VNImageRequestHandler(url: URL(fileURLWithPath: path), options: [:])
        try handler.perform([request])
        let observations = (request.results ?? []).filter { !$0.topCandidates(1).isEmpty }
        let candidates = observations.compactMap { $0.topCandidates(1).first }
        let boxes = observations.map { observation in
            let box = observation.boundingBox
            return [Double(box.minX), Double(box.minY), Double(box.width), Double(box.height)]
        }
        let row = OCRRow(path: path, strings: candidates.map(\.string),
                         confidences: candidates.map(\.confidence),
                         boxes_normalized_xywh: boxes, error: nil)
        let data = try JSONEncoder().encode(row)
        lines.append(String(data: data, encoding: .utf8)!)
    } catch {
        let failure = error as NSError
        let row = OCRRow(path: path, strings: [], confidences: [], boxes_normalized_xywh: [],
                         error: "\(failure.domain):\(failure.code) \(failure.localizedDescription)")
        let data = try! JSONEncoder().encode(row)
        lines.append(String(data: data, encoding: .utf8)!)
    }
}
let output = lines.joined(separator: "\n") + "\n"
if let outputPath {
    try output.write(toFile: outputPath, atomically: true, encoding: .utf8)
} else {
    print(output, terminator: "")
}
