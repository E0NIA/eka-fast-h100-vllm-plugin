// Python bindings for the prebuilt extension (eka_vllm_fast._C).
#include <torch/extension.h>

void moe_df11_mm(torch::Tensor X, int64_t xdiv, torch::Tensor sorted_ids, torch::Tensor expert_ids,
                 torch::Tensor ntpp, int64_t num_valid, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE,
                 torch::Tensor C, int64_t N, int64_t K, int64_t mt, int64_t warps, torch::Tensor esc_ptr,
                 torch::Tensor esc_k, torch::Tensor esc_val, torch::Tensor esc_clamp);
void df11_unpack(torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, torch::Tensor W, int64_t E, int64_t N,
                 int64_t K, int64_t interleaved, torch::Tensor esc_ptr, torch::Tensor esc_k, torch::Tensor esc_val);
void moe_df11_mm_act(torch::Tensor X, int64_t xdiv, torch::Tensor sorted_ids, torch::Tensor expert_ids,
                     torch::Tensor ntpp, int64_t num_valid, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE,
                     torch::Tensor C, int64_t N, int64_t K, torch::Tensor topk_w, torch::Tensor esc_ptr,
                     torch::Tensor esc_k, torch::Tensor esc_val, torch::Tensor esc_clamp);
torch::Tensor embed_df11_gather(torch::Tensor ids, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE,
                                torch::Tensor esc_ptr, torch::Tensor esc_k, torch::Tensor esc_val, int64_t K);
void rows_df11_unpack(torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, torch::Tensor W,
                      torch::Tensor esc_ptr, torch::Tensor esc_k, torch::Tensor esc_val, int64_t K);
torch::Tensor make_tmap(torch::Tensor W, int64_t b_mn);
torch::Tensor wgmma_tma_bf16_mm(torch::Tensor X, torch::Tensor W, torch::Tensor tB, torch::Tensor WS,
                                int64_t N, int64_t K, int64_t nt, int64_t stages, int64_t split_k);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe_df11_mm", &moe_df11_mm, "DF11 routed-MoE matmul");
  m.def("df11_unpack", &df11_unpack, "unpack DF11 experts to bf16");
  m.def("moe_df11_mm_act", &moe_df11_mm_act, "DF11 routed-MoE gate/up matmul with fused SiLU*up*weight");
  m.def("embed_df11_gather", &embed_df11_gather, "lossless DF11 row-wise embedding gather");
  m.def("rows_df11_unpack", &rows_df11_unpack, "unpack row-wise DF11 weights to bf16");
  m.def("make_tmap", &make_tmap, "encode Hopper 2D TMA tensor map for [N, K] bf16");
  m.def("wgmma_tma_bf16_mm", &wgmma_tma_bf16_mm, "Hopper TMA WGMMA bf16 dense matmul");
}
