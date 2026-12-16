#include "SOFIE/RModel.hxx"
#include "SOFIE/RModelParser_ONNX.hxx"
#include "SOFIE/SOFIE_common.hxx"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string EscapeJson(const std::string &s)
{
   std::string out;
   out.reserve(s.size() + 8);
   for (unsigned char c : s) {
      switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
         if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
            out += buf;
         } else {
            out += static_cast<char>(c);
         }
      }
   }
   return out;
}

std::string TensorTypeName(SOFIE::ETensorType t)
{
   switch (t) {
   case SOFIE::ETensorType::FLOAT: return "FLOAT";
   case SOFIE::ETensorType::DOUBLE: return "DOUBLE";
   case SOFIE::ETensorType::INT8: return "INT8";
   case SOFIE::ETensorType::UINT8: return "UINT8";
   case SOFIE::ETensorType::INT16: return "INT16";
   case SOFIE::ETensorType::UINT16: return "UINT16";
   case SOFIE::ETensorType::INT32: return "INT32";
   case SOFIE::ETensorType::UINT32: return "UINT32";
   case SOFIE::ETensorType::INT64: return "INT64";
   case SOFIE::ETensorType::UINT64: return "UINT64";
   case SOFIE::ETensorType::BOOL: return "BOOL";
   case SOFIE::ETensorType::FLOAT16: return "FLOAT16";
   case SOFIE::ETensorType::BFLOAT16: return "BFLOAT16";
   case SOFIE::ETensorType::FLOAT8E4M3FN: return "FLOAT8E4M3FN";
   case SOFIE::ETensorType::FLOAT8E4M3FNUZ: return "FLOAT8E4M3FNUZ";
   case SOFIE::ETensorType::FLOAT8E5M2: return "FLOAT8E5M2";
   case SOFIE::ETensorType::FLOAT8E5M2FNUZ: return "FLOAT8E5M2FNUZ";
   case SOFIE::ETensorType::FLOAT8E8M0: return "FLOAT8E8M0";
   default: return "UNDEFINED";
   }
}

void WriteTensorListJson(std::ostream &os, const SOFIE::RModel &model, const std::vector<std::string> &names)
{
   os << "[";
   for (std::size_t i = 0; i < names.size(); ++i) {
      if (i > 0) os << ", ";
      const auto &name = names[i];
      const auto type = model.GetTensorType(name);
      const auto dims = model.GetDimTensorShape(name);
      os << "{\"name\": \"" << EscapeJson(name) << "\", \"type\": \"" << TensorTypeName(type) << "\", \"shape\": [";
      for (std::size_t d = 0; d < dims.size(); ++d) {
         if (d > 0) os << ", ";
         if (dims[d].isParam) {
            os << "\"" << EscapeJson(dims[d].param) << "\"";
         } else {
            os << dims[d].dim;
         }
      }
      os << "]}";
   }
   os << "]";
}

} // namespace

int main(int argc, char *argv[])
{
   if (argc < 3 || argc > 4) {
      std::cerr << "Usage: " << argv[0] << " <onnx_path> <out_prefix> [batch_size]\n";
      return 64;
   }

   const std::string onnxPath = argv[1];
   const std::string outPrefix = argv[2];
   const int batchSize = (argc == 4) ? std::atoi(argv[3]) : -1;

   const std::string headerPath = outPrefix + ".hxx";
   const std::string metaPath = outPrefix + ".meta.json";

   SOFIE::RModelParser_ONNX parser;
   int stage = 1; // 1=parse, 2=codegen
   try {
      SOFIE::RModel model = parser.Parse(onnxPath);
      stage = 2;
      model.Generate_ALPAKA(SOFIE::Options::kDefault, batchSize);
      model.OutputGenerated(headerPath);

      std::string weightFile;
      if (std::filesystem::exists(outPrefix + ".bin")) {
         weightFile = outPrefix + ".bin";
      } else if (std::filesystem::exists(outPrefix + ".dat")) {
         weightFile = outPrefix + ".dat";
      }

      std::size_t emittedOps = 0;
      for (std::size_t i = 0; i < model.GetOperatorCount(); ++i) {
         if (model.GetEmittedOperatorAt(i) != nullptr)
            ++emittedOps;
      }

      std::ofstream meta(metaPath);
      if (!meta.is_open()) {
         std::cerr << "[META_ERROR] Failed to write " << metaPath << "\n";
         return 3;
      }

      meta << "{\n";
      meta << "  \"model_name\": \"" << EscapeJson(model.GetName()) << "\",\n";
      meta << "  \"header_path\": \"" << EscapeJson(headerPath) << "\",\n";
      meta << "  \"weight_file\": \"" << EscapeJson(weightFile) << "\",\n";
      meta << "  \"operator_count\": " << model.GetOperatorCount() << ",\n";
      meta << "  \"emitted_operator_count\": " << emittedOps << ",\n";
      meta << "  \"inputs\": ";
      WriteTensorListJson(meta, model, model.GetInputTensorNames());
      meta << ",\n  \"outputs\": ";
      WriteTensorListJson(meta, model, model.GetOutputTensorNames());
      meta << "\n}\n";
      meta.close();
      return 0;
   } catch (const std::exception &e) {
      std::cerr << (stage == 1 ? "[PARSE_ERROR] " : "[CODEGEN_ERROR] ") << e.what() << "\n";
      return stage;
   } catch (...) {
      std::cerr << (stage == 1 ? "[PARSE_ERROR] " : "[CODEGEN_ERROR] ") << "Unknown exception\n";
      return stage;
   }
}
