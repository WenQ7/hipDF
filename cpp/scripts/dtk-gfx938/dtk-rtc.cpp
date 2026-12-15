#include <amd_comgr.h>
#include <hip/hiprtc.h>
#include <dlfcn.h>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace {
std::mutex names_mutex;
std::map<hiprtcProgram, std::map<std::string, std::string>> names;
struct Bitcode {
  amd_comgr_data_t data{};
  ~Bitcode() { if (data.handle) amd_comgr_release_data(data); }
};
}

extern "C" hiprtcResult hiprtcGetLoweredName(hiprtcProgram prog, char const* expression, char const** lowered)
{
  auto const orig = reinterpret_cast<decltype(&hiprtcGetLoweredName)>(dlsym(RTLD_NEXT,"hiprtcGetLoweredName"));
  if (!orig) return HIPRTC_ERROR_INTERNAL_ERROR;
  auto const rc = orig(prog, expression, lowered);
  if (rc != HIPRTC_ERROR_NAME_EXPRESSION_NOT_VALID || !expression || !lowered) return rc;
  try {
    size_t size = 0;
    if (hiprtcGetBitcodeSize(prog, &size) != HIPRTC_SUCCESS || !size) return rc;
    std::vector<char> code(size);
    if (hiprtcGetBitcode(prog, code.data()) != HIPRTC_SUCCESS) return rc;
    Bitcode bc;
    if (amd_comgr_create_data(AMD_COMGR_DATA_KIND_BC, &bc.data) ||
        amd_comgr_set_data(bc.data, size, code.data()) ||
        amd_comgr_populate_name_expression_map(bc.data, &size)) return rc;
    std::string expr(expression);
    if (amd_comgr_map_name_expression_to_symbol_name(bc.data,&size,expr.data(),nullptr) || !size) return rc;
    std::string symbol(size,'\0');
    if (amd_comgr_map_name_expression_to_symbol_name(bc.data,&size,expr.data(),symbol.data())) return rc;
    std::lock_guard<std::mutex> lock(names_mutex);
    *lowered = names[prog].try_emplace(expr,std::move(symbol)).first->second.c_str();
    return HIPRTC_SUCCESS;
  } catch (...) { return HIPRTC_ERROR_OUT_OF_MEMORY; }
}

extern "C" hiprtcResult hiprtcDestroyProgram(hiprtcProgram* prog)
{
  auto const orig = reinterpret_cast<decltype(&hiprtcDestroyProgram)>(dlsym(RTLD_NEXT,"hiprtcDestroyProgram"));
  if (!orig) return HIPRTC_ERROR_INTERNAL_ERROR;
  if (prog) {
    std::lock_guard<std::mutex> lock(names_mutex);
    names.erase(*prog);
  }
  return orig(prog);
}

extern "C" hiprtcResult hiprtcCompileProgram(hiprtcProgram program,
                                              int n,
                                              const char* const* options)
{
  auto const original = reinterpret_cast<decltype(&hiprtcCompileProgram)>(
    dlsym(RTLD_NEXT, "hiprtcCompileProgram"));
  if (!original) return HIPRTC_ERROR_INTERNAL_ERROR;
  if (n < 0 || (n > 0 && !options)) return HIPRTC_ERROR_INVALID_INPUT;
  try {
    std::vector<char const*> args;
    for (int i = 0; i < n; ++i) {
      if (!options[i]) return HIPRTC_ERROR_INVALID_INPUT;
      std::string_view const opt{options[i]};
      if (opt == "--gpu-max-threads-per-block" || opt.find("--gpu-max-threads-per-block=") == 0) {
        return original(program, n, options);
      }
      args.push_back(options[i]);
    }
    args.push_back("--gpu-max-threads-per-block=1024");
    return original(program, static_cast<int>(args.size()), args.data());
  } catch (...) {
    return HIPRTC_ERROR_OUT_OF_MEMORY;
  }
}
