#include <torch/extension.h>

torch::Tensor hash_encode_fwd(torch::Tensor x, torch::Tensor table, torch::Tensor res, int64_t version);
torch::Tensor hash_encode_bwd(torch::Tensor x, torch::Tensor grad_out, torch::Tensor res, int64_t T, int64_t F, int64_t version);
std::vector<torch::Tensor> march_rays(torch::Tensor o, torch::Tensor d, torch::Tensor u, torch::Tensor occ,
                                      std::vector<double> aabb, int64_t res, double dt);
torch::Tensor density_mlp_fwd(torch::Tensor enc, torch::Tensor w1, torch::Tensor w2);
std::vector<torch::Tensor> mlp_fwd(torch::Tensor enc, torch::Tensor dirs, std::vector<torch::Tensor> ws, bool save,
                                   int64_t version);
std::vector<torch::Tensor> mlp_bwd(torch::Tensor enc, torch::Tensor act, torch::Tensor sigma, torch::Tensor rgb,
                                   torch::Tensor g_sigma, torch::Tensor g_rgb, std::vector<torch::Tensor> ws, int64_t version);
torch::Tensor ray_ranges(torch::Tensor ray, int64_t R);
std::vector<torch::Tensor> prune_samples(torch::Tensor sigma, torch::Tensor ray, torch::Tensor t, torch::Tensor rng,
                                         double dt, double thresh);
std::vector<torch::Tensor> composite_fwd(torch::Tensor sigma, torch::Tensor rgb, torch::Tensor rng, double dt);
std::vector<torch::Tensor> composite_bwd(torch::Tensor g_color, torch::Tensor g_acc, torch::Tensor sigma, torch::Tensor rgb,
                                         torch::Tensor rng, torch::Tensor color, torch::Tensor acc, double dt);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("hash_encode_fwd", &hash_encode_fwd);
  m.def("hash_encode_bwd", &hash_encode_bwd);
  m.def("march_rays", &march_rays);
  m.def("density_mlp_fwd", &density_mlp_fwd);
  m.def("mlp_fwd", &mlp_fwd);
  m.def("mlp_bwd", &mlp_bwd);
  m.def("ray_ranges", &ray_ranges);
  m.def("prune_samples", &prune_samples);
  m.def("composite_fwd", &composite_fwd);
  m.def("composite_bwd", &composite_bwd);
}
