// Standalone ONNX -> SOFIE Alpaka code emitter used for baseline vs experimental fusion benchmarks.
// Usage: emit_model <onnx_path> <output_hxx_path>

#include "SOFIE/RModel.hxx"
#include "SOFIE/RModelParser_ONNX.hxx"
#include "SOFIE/RModel_Base.hxx"

#include <exception>
#include <iostream>
#include <string>

int main(int argc, char *argv[])
{
   if (argc != 3) {
      std::cerr << "Usage: " << argv[0] << " <onnx_path> <output_hxx_path>\n";
      return 2;
   }
   const std::string onnxPath = argv[1];
   const std::string outPath = argv[2];
   try {
      SOFIE::RModelParser_ONNX parser;
      SOFIE::RModel model = parser.Parse(onnxPath);
      model.GenerateGPU_ALPAKA(SOFIE::Options::kTextWeightFile);
      model.OutputGenerated(outPath);
      return 0;
   } catch (const std::exception &e) {
      std::cerr << "[ERROR] emit_model failed on " << onnxPath << ": " << e.what() << "\n";
      return 1;
   }
}
