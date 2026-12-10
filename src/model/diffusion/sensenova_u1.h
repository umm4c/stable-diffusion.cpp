#ifndef __SD_MODEL_DIFFUSION_SENSENOVA_U1_H__
#define __SD_MODEL_DIFFUSION_SENSENOVA_U1_H__

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "core/ggml_extend.hpp"
#include "model/diffusion/dit.hpp"
#include "model/diffusion/model.hpp"
#include "model/te/llm.hpp"
#include "model_loader.h"

namespace SenseNovaU1 {
    constexpr int SENSENOVA_U1_GRAPH_SIZE = 327680;

    struct SenseNovaU1Config {
        int64_t hidden_size                  = 4096;
        int64_t intermediate_size            = 12288;
        int64_t num_layers                   = 42;
        int64_t num_heads                    = 32;
        int64_t num_kv_heads                 = 8;
        int64_t head_dim                     = 128;
        int64_t vocab_size                   = 151936;
        int64_t max_position_embeddings      = 262144;
        int64_t max_position_embeddings_hw   = 10000;
        int64_t vision_hidden_size           = 1024;
        int64_t patch_size                   = 16;
        int64_t vision_downsample_factor     = 2;
        int64_t in_channels                  = 3;
        int64_t timestep_embedding_size      = 256;
        float rms_norm_eps                   = 1e-6f;
        float rope_theta                     = 5000000.f;
        float rope_theta_hw                  = 10000.f;
        float noise_scale_base_image_seq_len = 64.f;
        float noise_scale_max_value          = 16.f;
        float t_eps                          = 0.05f;
        bool add_noise_scale_embedding       = true;
        ggml_type generation_compute_type     = GGML_TYPE_F32;

        int64_t image_token_stride() const {
            return patch_size * vision_downsample_factor;
        }

        static SenseNovaU1Config detect_from_weights(const String2TensorStorage& tensor_storage_map,
                                                     const std::string& prefix,
                                                     ggml_backend_t backend) {
            SenseNovaU1Config config;
            config.num_layers      = 0;
            const std::string root = prefix.empty() ? "" : prefix + ".";

            for (const auto& [name, tensor_storage] : tensor_storage_map) {
                if (!starts_with(name, root)) {
                    continue;
                }
                if (ends_with(name, "language_model.model.embed_tokens.weight") && tensor_storage.n_dims == 2) {
                    config.hidden_size = tensor_storage.ne[0];
                    config.vocab_size  = tensor_storage.ne[1];
                } else if (ends_with(name, "language_model.model.layers.0.mlp.gate_proj.weight") && tensor_storage.n_dims == 2) {
                    config.intermediate_size = tensor_storage.ne[1];
                } else if (ends_with(name, "language_model.model.layers.0.self_attn.q_proj.weight") && tensor_storage.n_dims == 2) {
                    config.num_heads = tensor_storage.ne[1] / config.head_dim;
                } else if (ends_with(name, "language_model.model.layers.0.self_attn.k_proj.weight") && tensor_storage.n_dims == 2) {
                    config.num_kv_heads = tensor_storage.ne[1] / config.head_dim;
                } else if (ends_with(name, "fm_modules.vision_model_mot_gen.embeddings.patch_embedding.weight") && tensor_storage.n_dims == 4) {
                    config.patch_size         = tensor_storage.ne[0];
                    config.in_channels        = tensor_storage.ne[2];
                    config.vision_hidden_size = tensor_storage.ne[3];
                    const ggml_type storage_type = tensor_storage.expected_type != GGML_TYPE_COUNT
                                                       ? tensor_storage.expected_type
                                                       : tensor_storage.type;
                    config.generation_compute_type = storage_type == GGML_TYPE_F16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
                } else if (ends_with(name, "fm_modules.vision_model_mot_gen.embeddings.dense_embedding.weight") && tensor_storage.n_dims == 4) {
                    config.vision_downsample_factor = tensor_storage.ne[0];
                }

                const std::string layer_prefix = root + "language_model.model.layers.";
                if (starts_with(name, layer_prefix)) {
                    const char* index_begin = name.c_str() + layer_prefix.size();
                    config.num_layers       = std::max<int64_t>(config.num_layers, std::strtoll(index_begin, nullptr, 10) + 1);
                }
            }

            if (config.num_layers == 0) {
                config.num_layers = 42;
            }
            config.add_noise_scale_embedding = tensor_storage_map.find(root + "fm_modules.noise_scale_embedder.mlp.0.weight") != tensor_storage_map.end();
            if (!sd_backend_uses_cann(backend)) {
                config.generation_compute_type = GGML_TYPE_F32;
            }

            LOG_DEBUG("sensenova-u1.5: layers=%" PRId64 ", hidden=%" PRId64 ", intermediate=%" PRId64 ", heads=%" PRId64 ", kv_heads=%" PRId64 ", patch=%" PRId64 "x%" PRId64 ", generation_compute=%s",
                      config.num_layers,
                      config.hidden_size,
                      config.intermediate_size,
                      config.num_heads,
                      config.num_kv_heads,
                      config.patch_size,
                      config.vision_downsample_factor,
                      ggml_type_name(config.generation_compute_type));
            return config;
        }
    };

    class StorageConv2d : public Conv2d {
    protected:
        void init_params(ggml_context* ctx,
                         const String2TensorStorage& tensor_storage_map = {},
                         const std::string prefix                       = "") override {
            this->prefix     = prefix;
            ggml_type wtype  = get_type(prefix + "weight", tensor_storage_map, GGML_TYPE_F16);
            params["weight"] = ggml_new_tensor_4d(ctx,
                                                  wtype,
                                                  kernel_size.second,
                                                  kernel_size.first,
                                                  in_channels,
                                                  out_channels);
            if (bias) {
                params["bias"] = ggml_new_tensor_1d(ctx,
                                                     get_type(prefix + "bias", tensor_storage_map, output_type),
                                                     out_channels);
            }
        }

    public:
        StorageConv2d(int64_t in_channels,
                      int64_t out_channels,
                      std::pair<int, int> kernel_size,
                      std::pair<int, int> stride  = {1, 1},
                      std::pair<int, int> padding = {0, 0},
                      bool bias                   = true,
                      ggml_type output_type       = GGML_TYPE_F32)
            : Conv2d(in_channels,
                     out_channels,
                     kernel_size,
                     stride,
                     padding,
                     {1, 1},
                     bias,
                     output_type) {}
    };

    struct TimestepEmbedder : public GGMLBlock {
        int64_t frequency_embedding_size;

        TimestepEmbedder(int64_t hidden_size,
                         int64_t frequency_embedding_size = 256,
                         ggml_type output_type = GGML_TYPE_F32)
            : frequency_embedding_size(frequency_embedding_size) {
            blocks["mlp.0"] = std::make_shared<Linear>(frequency_embedding_size, hidden_size, true, false, false, 1.f, output_type);
            blocks["mlp.2"] = std::make_shared<Linear>(hidden_size, hidden_size, true, false, false, 1.f, output_type);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* timesteps) {
            auto mlp_0 = std::dynamic_pointer_cast<Linear>(blocks["mlp.0"]);
            auto mlp_2 = std::dynamic_pointer_cast<Linear>(blocks["mlp.2"]);
            auto x     = ggml_ext_timestep_embedding(ctx->ggml_ctx,
                                                     timesteps,
                                                     static_cast<int>(frequency_embedding_size),
                                                     10000.f,
                                                     1.f);
            x          = mlp_0->forward(ctx, x);
            x          = ggml_silu_inplace(ctx->ggml_ctx, x);
            return mlp_2->forward(ctx, x);
        }
    };

    inline ggml_tensor* apply_vision_rope(GGMLRunnerContext* ctx,
                                          ggml_tensor* x,
                                          ggml_tensor* position_x,
                                          ggml_tensor* position_y,
                                          float theta,
                                          int max_position) {
        GGML_ASSERT(x->ne[0] % 2 == 0);
        if (x->type != GGML_TYPE_F32) {
            x = ggml_cast(ctx->ggml_ctx, x, GGML_TYPE_F32);
        }
        // ggml_rope_ext addresses positions through ne[2]. The vision
        // embeddings arrive as [hidden, tokens, batch], so add the singleton
        // head axis used by the RoPE kernel: [hidden, 1, tokens, batch].
        x                  = ggml_reshape_4d(ctx->ggml_ctx, x, x->ne[0], 1, x->ne[1], x->ne[2]);
        const int64_t half = x->ne[0] / 2;
        auto x_part        = ggml_ext_slice(ctx->ggml_ctx, x, 0, 0, half);
        auto y_part        = ggml_ext_slice(ctx->ggml_ctx, x, 0, half, x->ne[0]);
        x_part             = ggml_rope_ext(ctx->ggml_ctx,
                                           x_part,
                                           position_x,
                                           nullptr,
                                           static_cast<int>(half),
                                           GGML_ROPE_TYPE_NORMAL,
                                           max_position,
                                           theta,
                                           1.f,
                                           0.f,
                                           1.f,
                                           32.f,
                                           1.f);
        y_part             = ggml_rope_ext(ctx->ggml_ctx,
                                           y_part,
                                           position_y,
                                           nullptr,
                                           static_cast<int>(half),
                                           GGML_ROPE_TYPE_NORMAL,
                                           max_position,
                                           theta,
                                           1.f,
                                           0.f,
                                           1.f,
                                           32.f,
                                           1.f);
        return ggml_concat(ctx->ggml_ctx, x_part, y_part, 0);
    }

    struct VisionEmbeddings : public GGMLBlock {
        SenseNovaU1Config config;
        ggml_type output_type;

        explicit VisionEmbeddings(const SenseNovaU1Config& config,
                                  ggml_type output_type = GGML_TYPE_F32)
            : config(config), output_type(output_type) {
            blocks["patch_embedding"] = std::make_shared<StorageConv2d>(config.in_channels,
                                                                        config.vision_hidden_size,
                                                                        std::pair<int, int>{static_cast<int>(config.patch_size), static_cast<int>(config.patch_size)},
                                                                        std::pair<int, int>{static_cast<int>(config.patch_size), static_cast<int>(config.patch_size)},
                                                                        std::pair<int, int>{0, 0},
                                                                        true,
                                                                        output_type);
            blocks["dense_embedding"] = std::make_shared<StorageConv2d>(config.vision_hidden_size,
                                                                        config.hidden_size,
                                                                        std::pair<int, int>{static_cast<int>(config.vision_downsample_factor), static_cast<int>(config.vision_downsample_factor)},
                                                                        std::pair<int, int>{static_cast<int>(config.vision_downsample_factor), static_cast<int>(config.vision_downsample_factor)},
                                                                        std::pair<int, int>{0, 0},
                                                                        true,
                                                                        output_type);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* image,
                             ggml_tensor* position_x,
                             ggml_tensor* position_y) {
            auto patch_embedding = std::dynamic_pointer_cast<StorageConv2d>(blocks["patch_embedding"]);
            auto dense_embedding = std::dynamic_pointer_cast<StorageConv2d>(blocks["dense_embedding"]);

            auto x = patch_embedding->forward(ctx, image);
            x      = ggml_gelu_erf(ctx->ggml_ctx, x);

            const int64_t grid_w = x->ne[0];
            const int64_t grid_h = x->ne[1];
            const int64_t batch  = x->ne[3];
            x                    = ggml_reshape_3d(ctx->ggml_ctx, x, grid_w * grid_h, x->ne[2], batch);
            x                    = ggml_cont(ctx->ggml_ctx, ggml_permute(ctx->ggml_ctx, x, 1, 0, 2, 3));
            x                    = apply_vision_rope(ctx,
                                                     x,
                                                     position_x,
                                                     position_y,
                                                     config.rope_theta_hw,
                                                     static_cast<int>(config.max_position_embeddings_hw));
            if (x->type != output_type) {
                x = ggml_cast(ctx->ggml_ctx, x, output_type);
            }
            x                    = ggml_reshape_4d(ctx->ggml_ctx, x, config.vision_hidden_size, grid_w, grid_h, batch);
            x                    = ggml_cont(ctx->ggml_ctx, ggml_permute(ctx->ggml_ctx, x, 2, 0, 1, 3));
            x                    = dense_embedding->forward(ctx, x);

            const int64_t token_w = x->ne[0];
            const int64_t token_h = x->ne[1];
            x                     = ggml_reshape_3d(ctx->ggml_ctx, x, token_w * token_h, x->ne[2], x->ne[3]);
            return ggml_cont(ctx->ggml_ctx, ggml_permute(ctx->ggml_ctx, x, 1, 0, 2, 3));
        }
    };

    inline ggml_tensor* pixel_shuffle(GGMLRunnerContext* ctx,
                                      ggml_tensor* x,
                                      int upscale_factor) {
        GGML_ASSERT(upscale_factor > 0);
        const int64_t h = x->ne[1];
        const int64_t w = x->ne[0];
        GGML_ASSERT(x->ne[2] % (upscale_factor * upscale_factor) == 0);
        x = ggml_ext_cont(ctx->ggml_ctx,
                          ggml_ext_torch_permute(ctx->ggml_ctx, x, 2, 0, 1, 3));
        x = ggml_reshape_3d(ctx->ggml_ctx, x, x->ne[0], x->ne[1] * x->ne[2], x->ne[3]);
        return DiT::unpatchify(ctx->ggml_ctx, x, h, w, upscale_factor, upscale_factor, true);
    }

    struct PixelDecoder : public GGMLBlock {
        explicit PixelDecoder(const SenseNovaU1Config& config) {
            blocks["conv1"] = std::make_shared<StorageConv2d>(config.hidden_size / 4,
                                                              1024,
                                                              std::pair<int, int>{3, 3},
                                                              std::pair<int, int>{1, 1},
                                                              std::pair<int, int>{1, 1},
                                                              true,
                                                              config.generation_compute_type);
            blocks["conv2"] = std::make_shared<StorageConv2d>(256,
                                                              192,
                                                              std::pair<int, int>{3, 3},
                                                              std::pair<int, int>{1, 1},
                                                              std::pair<int, int>{1, 1},
                                                              true,
                                                              config.generation_compute_type);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto conv1 = std::dynamic_pointer_cast<StorageConv2d>(blocks["conv1"]);
            auto conv2 = std::dynamic_pointer_cast<StorageConv2d>(blocks["conv2"]);
            x          = pixel_shuffle(ctx, x, 2);
            x          = conv1->forward(ctx, x);
            x          = ggml_gelu_erf(ctx->ggml_ctx, x);
            x          = pixel_shuffle(ctx, x, 2);
            x          = conv2->forward(ctx, x);
            return pixel_shuffle(ctx, x, 8);
        }
    };

    enum class Branch {
        UNDERSTANDING,
        GENERATION,
    };

    struct Attention : public GGMLBlock {
        SenseNovaU1Config config;
        int layer_index;

        Attention(const SenseNovaU1Config& config, int layer_index, bool generation_only = false)
            : config(config), layer_index(layer_index) {
            if (!generation_only) {
                blocks["q_proj"]         = std::make_shared<Linear>(config.hidden_size, config.num_heads * config.head_dim, false);
                blocks["k_proj"]         = std::make_shared<Linear>(config.hidden_size, config.num_kv_heads * config.head_dim, false);
                blocks["v_proj"]         = std::make_shared<Linear>(config.hidden_size, config.num_kv_heads * config.head_dim, false);
                blocks["o_proj"]         = std::make_shared<Linear>(config.num_heads * config.head_dim, config.hidden_size, false);
            }
            blocks["q_proj_mot_gen"] = std::make_shared<Linear>(config.hidden_size, config.num_heads * config.head_dim, false, false, false, 1.f, config.generation_compute_type);
            blocks["k_proj_mot_gen"] = std::make_shared<Linear>(config.hidden_size, config.num_kv_heads * config.head_dim, false, false, false, 1.f, config.generation_compute_type);
            blocks["v_proj_mot_gen"] = std::make_shared<Linear>(config.hidden_size, config.num_kv_heads * config.head_dim, false, false, false, 1.f, config.generation_compute_type);
            blocks["o_proj_mot_gen"] = std::make_shared<Linear>(config.num_heads * config.head_dim, config.hidden_size, false, false, false, 1.f, config.generation_compute_type);
            const int64_t axis_dim      = config.head_dim / 2;
            if (!generation_only) {
                blocks["q_norm"]            = std::make_shared<LLM::LLMRMSNorm>(axis_dim, config.rms_norm_eps);
                blocks["k_norm"]            = std::make_shared<LLM::LLMRMSNorm>(axis_dim, config.rms_norm_eps);
                blocks["q_norm_hw"]         = std::make_shared<LLM::LLMRMSNorm>(axis_dim, config.rms_norm_eps);
                blocks["k_norm_hw"]         = std::make_shared<LLM::LLMRMSNorm>(axis_dim, config.rms_norm_eps);
            }
            blocks["q_norm_mot_gen"]    = std::make_shared<LLM::LLMRMSNorm>(axis_dim, config.rms_norm_eps, false, true);
            blocks["k_norm_mot_gen"]    = std::make_shared<LLM::LLMRMSNorm>(axis_dim, config.rms_norm_eps, false, true);
            blocks["q_norm_hw_mot_gen"] = std::make_shared<LLM::LLMRMSNorm>(axis_dim, config.rms_norm_eps, false, true);
            blocks["k_norm_hw_mot_gen"] = std::make_shared<LLM::LLMRMSNorm>(axis_dim, config.rms_norm_eps, false, true);
        }

        ggml_tensor* apply_axis_rope(GGMLRunnerContext* ctx,
                                     ggml_tensor* x,
                                     ggml_tensor* positions,
                                     int dimensions,
                                     float theta,
                                     int max_position) {
            return ggml_rope_ext(ctx->ggml_ctx,
                                 x,
                                 positions,
                                 nullptr,
                                 dimensions,
                                 GGML_ROPE_TYPE_NEOX,
                                 max_position,
                                 theta,
                                 1.f,
                                 0.f,
                                 1.f,
                                 32.f,
                                 1.f);
        }

        ggml_tensor* normalize_and_rotate(GGMLRunnerContext* ctx,
                                          ggml_tensor* x,
                                          ggml_tensor* position_t,
                                          ggml_tensor* position_h,
                                          ggml_tensor* position_w,
                                          const std::string& norm_name,
                                          const std::string& norm_hw_name) {
            const int64_t temporal_dim = config.head_dim / 2;
            const int64_t spatial_dim  = config.head_dim - temporal_dim;
            const int64_t axis_dim     = spatial_dim / 2;

            auto temporal = ggml_ext_slice(ctx->ggml_ctx, x, 0, 0, temporal_dim);
            auto spatial  = ggml_ext_slice(ctx->ggml_ctx, x, 0, temporal_dim, config.head_dim);
            temporal      = std::dynamic_pointer_cast<LLM::LLMRMSNorm>(blocks[norm_name])->forward(ctx, temporal);
            spatial       = std::dynamic_pointer_cast<LLM::LLMRMSNorm>(blocks[norm_hw_name])->forward(ctx, spatial);

            auto height = ggml_ext_slice(ctx->ggml_ctx, spatial, 0, 0, axis_dim);
            auto width  = ggml_ext_slice(ctx->ggml_ctx, spatial, 0, axis_dim, spatial_dim);
            temporal    = apply_axis_rope(ctx,
                                          temporal,
                                          position_t,
                                          static_cast<int>(temporal_dim),
                                          config.rope_theta,
                                          static_cast<int>(config.max_position_embeddings));
            height      = apply_axis_rope(ctx,
                                          height,
                                          position_h,
                                          static_cast<int>(axis_dim),
                                          config.rope_theta_hw,
                                          static_cast<int>(config.max_position_embeddings_hw));
            width       = apply_axis_rope(ctx,
                                          width,
                                          position_w,
                                          static_cast<int>(axis_dim),
                                          config.rope_theta_hw,
                                          static_cast<int>(config.max_position_embeddings_hw));
            return ggml_concat(ctx->ggml_ctx,
                               ggml_concat(ctx->ggml_ctx, temporal, height, 0),
                               width,
                               0);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             ggml_tensor* position_t,
                             ggml_tensor* position_h,
                             ggml_tensor* position_w,
                             ggml_tensor* attention_mask,
                             Branch branch,
                             const std::string& cache_prefix) {
            const bool generation    = branch == Branch::GENERATION;
            const std::string suffix = generation ? "_mot_gen" : "";
            auto q_proj              = std::dynamic_pointer_cast<Linear>(blocks["q_proj" + suffix]);
            auto k_proj              = std::dynamic_pointer_cast<Linear>(blocks["k_proj" + suffix]);
            auto v_proj              = std::dynamic_pointer_cast<Linear>(blocks["v_proj" + suffix]);
            auto o_proj              = std::dynamic_pointer_cast<Linear>(blocks["o_proj" + suffix]);

            const int64_t n_tokens = x->ne[1];
            const int64_t batch    = x->ne[2];
            auto q                 = ggml_reshape_4d(ctx->ggml_ctx,
                                                     q_proj->forward(ctx, x),
                                                     config.head_dim,
                                                     config.num_heads,
                                                     n_tokens,
                                                     batch);
            auto k                 = ggml_reshape_4d(ctx->ggml_ctx,
                                                     k_proj->forward(ctx, x),
                                                     config.head_dim,
                                                     config.num_kv_heads,
                                                     n_tokens,
                                                     batch);
            auto v                 = ggml_reshape_4d(ctx->ggml_ctx,
                                                     v_proj->forward(ctx, x),
                                                     config.head_dim,
                                                     config.num_kv_heads,
                                                     n_tokens,
                                                     batch);

            q = normalize_and_rotate(ctx,
                                     q,
                                     position_t,
                                     position_h,
                                     position_w,
                                     "q_norm" + suffix,
                                     "q_norm_hw" + suffix);
            k = normalize_and_rotate(ctx,
                                     k,
                                     position_t,
                                     position_h,
                                     position_w,
                                     "k_norm" + suffix,
                                     "k_norm_hw" + suffix);
            if (generation && config.generation_compute_type == GGML_TYPE_F16) {
                q = ggml_cast(ctx->ggml_ctx, q, GGML_TYPE_F16);
                k = ggml_cast(ctx->ggml_ctx, k, GGML_TYPE_F16);
            }

            const std::string layer_cache = cache_prefix + "." + std::to_string(layer_index);
            if (generation) {
                auto prefix_k = ctx->load_cache_tensor(layer_cache + ".k");
                auto prefix_v = ctx->load_cache_tensor(layer_cache + ".v");
                GGML_ASSERT(prefix_k != nullptr && prefix_v != nullptr);
                if (prefix_k->type != config.generation_compute_type) {
                    prefix_k = ggml_cast(ctx->ggml_ctx, prefix_k, config.generation_compute_type);
                }
                if (prefix_v->type != config.generation_compute_type) {
                    prefix_v = ggml_cast(ctx->ggml_ctx, prefix_v, config.generation_compute_type);
                }
                k = ggml_concat(ctx->ggml_ctx, prefix_k, k, 2);
                v = ggml_concat(ctx->ggml_ctx, prefix_v, v, 2);
            } else {
                // Keep dedicated graph outputs alive until the runner copies them
                // into its persistent cache buffer after graph execution.
                auto cache_k = ggml_dup_tensor(ctx->ggml_ctx, k);
                cache_k      = ggml_cpy(ctx->ggml_ctx, k, cache_k);
                ggml_set_output(cache_k);
                auto cache_v = ggml_dup_tensor(ctx->ggml_ctx, v);
                cache_v      = ggml_cpy(ctx->ggml_ctx, v, cache_v);
                ggml_set_output(cache_v);
                ctx->persist_cache_tensor(layer_cache + ".k", cache_k);
                ctx->persist_cache_tensor(layer_cache + ".v", cache_v);
            }

            q = ggml_cont(ctx->ggml_ctx,
                          ggml_ext_torch_permute(ctx->ggml_ctx, q, 0, 2, 1, 3));
            q = ggml_reshape_3d(ctx->ggml_ctx, q, q->ne[0], q->ne[1], q->ne[2] * q->ne[3]);
            k = ggml_cont(ctx->ggml_ctx,
                          ggml_ext_torch_permute(ctx->ggml_ctx, k, 0, 2, 1, 3));
            k = ggml_reshape_3d(ctx->ggml_ctx, k, k->ne[0], k->ne[1], k->ne[2] * k->ne[3]);

            auto out = ggml_ext_attention_ext(ctx->ggml_ctx,
                                              ctx->backend,
                                              q,
                                              k,
                                              v,
                                              config.num_heads,
                                              attention_mask,
                                              true,
                                              ctx->flash_attn_enabled,
                                              1.0f,
                                              generation ? config.generation_compute_type : GGML_TYPE_F32);
            return o_proj->forward(ctx, out);
        }
    };

    struct TransformerBlock : public GGMLBlock {
        TransformerBlock(const SenseNovaU1Config& config, int layer_index, bool generation_only = false) {
            blocks["self_attn"]                        = std::make_shared<Attention>(config, layer_index, generation_only);
            blocks["mlp_mot_gen"]                      = std::make_shared<LLM::MLP>(config.hidden_size, config.intermediate_size, false, LLM::MLPActivation::SILU, config.generation_compute_type);
            blocks["input_layernorm_mot_gen"]          = std::make_shared<LLM::LLMRMSNorm>(config.hidden_size, config.rms_norm_eps, false, true);
            blocks["post_attention_layernorm_mot_gen"] = std::make_shared<LLM::LLMRMSNorm>(config.hidden_size, config.rms_norm_eps, false, true);
            if (!generation_only) {
                blocks["mlp"]                              = std::make_shared<LLM::MLP>(config.hidden_size, config.intermediate_size, false);
                blocks["input_layernorm"]                  = std::make_shared<LLM::LLMRMSNorm>(config.hidden_size, config.rms_norm_eps);
                blocks["post_attention_layernorm"]         = std::make_shared<LLM::LLMRMSNorm>(config.hidden_size, config.rms_norm_eps);
            }
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             ggml_tensor* position_t,
                             ggml_tensor* position_h,
                             ggml_tensor* position_w,
                             ggml_tensor* attention_mask,
                             Branch branch,
                             const std::string& cache_prefix) {
            const bool generation = branch == Branch::GENERATION;
            auto input_norm       = std::dynamic_pointer_cast<LLM::LLMRMSNorm>(
                blocks[generation ? "input_layernorm_mot_gen" : "input_layernorm"]);
            auto post_norm = std::dynamic_pointer_cast<LLM::LLMRMSNorm>(
                blocks[generation ? "post_attention_layernorm_mot_gen" : "post_attention_layernorm"]);
            auto attention = std::dynamic_pointer_cast<Attention>(blocks["self_attn"]);
            auto mlp       = std::dynamic_pointer_cast<LLM::MLP>(blocks[generation ? "mlp_mot_gen" : "mlp"]);

            auto residual = x;
            x             = input_norm->forward(ctx, x);
            x             = attention->forward(ctx,
                                               x,
                                               position_t,
                                               position_h,
                                               position_w,
                                               attention_mask,
                                               branch,
                                               cache_prefix);
            x             = ggml_add_inplace(ctx->ggml_ctx, x, residual);

            residual = x;
            x        = post_norm->forward(ctx, x);
            x        = mlp->forward(ctx, x);
            return ggml_add_inplace(ctx->ggml_ctx, x, residual);
        }
    };

    struct TextModel : public GGMLBlock {
        SenseNovaU1Config config;

        explicit TextModel(const SenseNovaU1Config& config, bool generation_only = false)
            : config(config) {
            if (!generation_only) {
                blocks["embed_tokens"] = std::make_shared<Embedding>(config.vocab_size, config.hidden_size);
                blocks["norm"] = std::make_shared<LLM::LLMRMSNorm>(config.hidden_size, config.rms_norm_eps);
            }
            for (int i = 0; i < config.num_layers; ++i) {
                blocks["layers." + std::to_string(i)] = std::make_shared<TransformerBlock>(config, i, generation_only);
            }
            blocks["norm_mot_gen"] = std::make_shared<LLM::LLMRMSNorm>(config.hidden_size, config.rms_norm_eps, false, true);
        }

        ggml_tensor* embed(GGMLRunnerContext* ctx, ggml_tensor* input_ids) {
            return std::dynamic_pointer_cast<Embedding>(blocks["embed_tokens"])->forward(ctx, input_ids);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             ggml_tensor* position_t,
                             ggml_tensor* position_h,
                             ggml_tensor* position_w,
                             ggml_tensor* attention_mask,
                             Branch branch,
                             const std::string& cache_prefix) {
            for (int i = 0; i < config.num_layers; ++i) {
                auto layer = std::dynamic_pointer_cast<TransformerBlock>(blocks["layers." + std::to_string(i)]);
                x          = layer->forward(ctx,
                                            x,
                                            position_t,
                                            position_h,
                                            position_w,
                                            attention_mask,
                                            branch,
                                            cache_prefix);
            }
            auto norm = std::dynamic_pointer_cast<LLM::LLMRMSNorm>(
                blocks[branch == Branch::GENERATION ? "norm_mot_gen" : "norm"]);
            return norm->forward(ctx, x);
        }
    };

    struct SenseNovaU1Model : public GGMLBlock {
        SenseNovaU1Config config;

        explicit SenseNovaU1Model(const SenseNovaU1Config& config,
                                  bool generation_only = false,
                                  bool has_understanding_vision = false)
            : config(config) {
            blocks["language_model.model"] = std::make_shared<TextModel>(config, generation_only);
            if (!generation_only || has_understanding_vision) {
                blocks["vision_model.embeddings"] = std::make_shared<VisionEmbeddings>(config, GGML_TYPE_F32);
            }
            blocks["fm_modules.vision_model_mot_gen.embeddings"] = std::make_shared<VisionEmbeddings>(config, config.generation_compute_type);
            blocks["fm_modules.timestep_embedder"]               = std::make_shared<TimestepEmbedder>(config.hidden_size,
                                                                                                      config.timestep_embedding_size,
                                                                                                      config.generation_compute_type);
            if (config.add_noise_scale_embedding) {
                blocks["fm_modules.noise_scale_embedder"] = std::make_shared<TimestepEmbedder>(config.hidden_size,
                                                                                               config.timestep_embedding_size,
                                                                                               config.generation_compute_type);
            }
            blocks["fm_modules.fm_head"] = std::make_shared<PixelDecoder>(config);
        }

        std::shared_ptr<TextModel> text_model() {
            return std::dynamic_pointer_cast<TextModel>(blocks["language_model.model"]);
        }

        std::shared_ptr<VisionEmbeddings> vision_embeddings() {
            return std::dynamic_pointer_cast<VisionEmbeddings>(blocks["fm_modules.vision_model_mot_gen.embeddings"]);
        }

        std::shared_ptr<VisionEmbeddings> understanding_vision_embeddings() {
            auto it = blocks.find("vision_model.embeddings");
            return it == blocks.end() ? nullptr : std::dynamic_pointer_cast<VisionEmbeddings>(it->second);
        }

        std::shared_ptr<TimestepEmbedder> timestep_embedder() {
            return std::dynamic_pointer_cast<TimestepEmbedder>(blocks["fm_modules.timestep_embedder"]);
        }

        std::shared_ptr<TimestepEmbedder> noise_scale_embedder() {
            if (!config.add_noise_scale_embedding) {
                return nullptr;
            }
            return std::dynamic_pointer_cast<TimestepEmbedder>(blocks["fm_modules.noise_scale_embedder"]);
        }

        std::shared_ptr<PixelDecoder> pixel_decoder() {
            return std::dynamic_pointer_cast<PixelDecoder>(blocks["fm_modules.fm_head"]);
        }
    };

    struct SenseNovaU1Runner : public DiffusionModelRunner {
        static bool has_understanding_vision_weights(const String2TensorStorage& weights,
                                                     const std::string& prefix) {
            const std::string root = prefix.empty() ? "" : prefix + ".";
            const char* names[] = {
                "vision_model.embeddings.patch_embedding.weight",
                "vision_model.embeddings.patch_embedding.bias",
                "vision_model.embeddings.dense_embedding.weight",
                "vision_model.embeddings.dense_embedding.bias",
            };
            size_t count = 0;
            for (const char* name : names) {
                count += weights.count(root + name);
            }
            if (count != 0 && count != 4) {
                throw std::runtime_error("Incomplete SenseNova U1 understanding vision weights");
            }
            return count == 4;
        }

        SenseNovaU1Config config;
        SenseNovaU1Model model;
        bool external_prefix;
        std::unordered_set<uint64_t> cached_prefix_hashes;
        std::map<uint64_t, std::string> imported_prefixes;
        std::map<uint64_t, int64_t> imported_prefix_lengths;
        std::vector<int32_t> position_t_vec;
        std::vector<int32_t> position_h_vec;
        std::vector<int32_t> position_w_vec;
        std::vector<int32_t> vision_position_h_vec;
        std::vector<int32_t> vision_position_w_vec;
        std::vector<float> attention_mask_vec;
        std::vector<float> noise_scale_vec;

        SenseNovaU1Runner(ggml_backend_t backend,
                          const String2TensorStorage& tensor_storage_map      = {},
                          const std::string& prefix                           = "",
                          std::shared_ptr<RunnerWeightManager> weight_manager = nullptr,
                          bool external_prefix = false)
            : DiffusionModelRunner(backend, prefix, weight_manager),
              config(SenseNovaU1Config::detect_from_weights(tensor_storage_map, prefix, backend)),
              model(config, external_prefix, has_understanding_vision_weights(tensor_storage_map, prefix)),
              external_prefix(external_prefix) {
            model.init(params_ctx, tensor_storage_map, prefix);
        }

        std::string get_desc() override {
            return "SenseNova U1.5";
        }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors,
                               const std::string& prefix) override {
            model.get_param_tensors(tensors, prefix);
        }

        static uint64_t hash_input_ids(const sd::Tensor<int32_t>& input_ids, int slot = 0) {
            uint64_t hash = 1469598103934665603ULL;
            for (int32_t token : input_ids.values()) {
                uint32_t value = static_cast<uint32_t>(token);
                for (int byte = 0; byte < 4; ++byte) {
                    hash ^= static_cast<uint8_t>(value & 0xffU);
                    hash *= 1099511628211ULL;
                    value >>= 8;
                }
            }
            hash ^= static_cast<uint64_t>(input_ids.numel());
            hash *= 1099511628211ULL;
            hash ^= static_cast<uint64_t>(slot + 1);
            hash *= 1099511628211ULL;
            return hash;
        }

        static std::string cache_prefix(uint64_t hash) {
            return "snu15." + std::to_string(hash);
        }

        bool supports_kv_prefix() const override { return true; }

        void set_prefix_upload_observer(sd_sensenova_u1_upload_cb_t callback, void* data) {
            input_upload_observer = callback ? std::function<void(bool)>([callback, data](bool begin) {
                callback(begin, data);
            }) : nullptr;
        }

        bool set_kv_prefix(int n_threads, bool unconditional, const sd_kv_prefix_t& data) override {
            return set_kv_prefix_slot(n_threads, unconditional ? 1 : 0, data);
        }

        static const char* prefix_name(int slot) {
            switch (slot) {
                case 0: return "snu15.conditional";
                case 1: return "snu15.without_text";
                case 2: return "snu15.without_image";
                default: return nullptr;
            }
        }

        bool set_kv_prefix_slot(int n_threads, int slot, const sd_kv_prefix_t& data) override {
            constexpr size_t max_prefix_tokens = 12288;
            const char* prefix_name_value = prefix_name(slot);
            const auto keys = data.keys;
            const auto values = data.values;
            const auto layers = data.layer_count;
            if (!external_prefix || prefix_name_value == nullptr || data.token_ids == nullptr || data.token_count == 0 ||
                data.token_count > max_prefix_tokens || layers != static_cast<size_t>(config.num_layers) ||
                keys == nullptr || values == nullptr) {
                return false;
            }
            if (data.positions) {
                for (size_t i = 0; i < data.token_count; ++i) {
                    if (data.positions[i] < 0 || (i && data.positions[i] < data.positions[i - 1])) {
                        return false;
                    }
                }
            }
            sd::Tensor<int32_t> ids({static_cast<int64_t>(data.token_count)},
                                    std::vector<int32_t>(data.token_ids, data.token_ids + data.token_count));
            for (size_t i = 0; i < layers; ++i) {
                for (auto tensor : {keys[i], values[i]}) {
                    if (tensor == nullptr || tensor->ne[0] != config.head_dim ||
                        tensor->ne[1] != config.num_kv_heads || tensor->ne[2] != ids.numel() ||
                        tensor->ne[3] != 1 || !ggml_is_contiguous(tensor) ||
                        (tensor->type != GGML_TYPE_F16 && tensor->type != GGML_TYPE_BF16 &&
                         tensor->type != GGML_TYPE_F32)) {
                        LOG_ERROR("Invalid SenseNova U1.5 prefix at layer %zu", i);
                        return false;
                    }
                }
            }
            const auto hash = hash_input_ids(ids, slot);
            const std::string prefix(prefix_name_value);
            const int64_t prefix_length = data.positions
                                              ? static_cast<int64_t>(data.positions[data.token_count - 1]) + 1
                                              : static_cast<int64_t>(data.token_count);
            if (prefix_length <= 0 || prefix_length > max_prefix_tokens) {
                return false;
            }
            auto next_prefixes = imported_prefixes;
            auto next_lengths  = imported_prefix_lengths;
            for (auto it = next_prefixes.begin(); it != next_prefixes.end();) {
                if (it->second == prefix) {
                    next_lengths.erase(it->first);
                    it = next_prefixes.erase(it);
                } else {
                    ++it;
                }
            }
            next_prefixes[hash] = prefix;
            next_lengths[hash]  = prefix_length;
            auto get_graph = [&]() {
                auto graph = new_graph_custom(SENSENOVA_U1_GRAPH_SIZE);
                auto input = [&](ggml_tensor* source) {
                    auto* tensor = to_backend(source);
                    if (graph_inspector && tensor == source) {
                        // Graph construction can name a leaf. Leave the exported host tensor untouched.
                        tensor = ggml_dup_tensor(compute_ctx, source);
                        ggml_set_name(tensor, source->name);
                    }
                    return tensor;
                };
                for (size_t i = 0; i < layers; ++i) {
                    const auto name = prefix + "." + std::to_string(i);
                    auto k = ggml_cast(compute_ctx, input(keys[i]), config.generation_compute_type);
                    auto v = ggml_cast(compute_ctx, input(values[i]), config.generation_compute_type);
                    ggml_set_output(k);
                    ggml_set_output(v);
                    cache(name + ".k", k);
                    cache(name + ".v", v);
                    ggml_build_forward_expand(graph, k);
                    ggml_build_forward_expand(graph, v);
                }
                return graph;
            };
            if (graph_inspector) {
                return inspect_graph(get_graph, false);
            }
            if (!GGMLRunner::compute<float>(get_graph, n_threads, false, true, true, true).has_value()) {
                return false;
            }
            imported_prefixes.swap(next_prefixes);
            imported_prefix_lengths.swap(next_lengths);
            return true;
        }

        sd::Tensor<float> encode_understanding_image(int n_threads, const sd::Tensor<float>& image) {
            if (image.dim() != 4 || image.shape()[2] != config.in_channels || image.shape()[3] != 1 ||
                image.shape()[0] < config.image_token_stride() ||
                image.shape()[1] < config.image_token_stride() ||
                image.shape()[0] % config.image_token_stride() ||
                image.shape()[1] % config.image_token_stride()) {
                return {};
            }
            auto understanding_vision = model.understanding_vision_embeddings();
            if (!understanding_vision) {
                return {};
            }
            const int64_t grid_w = image.shape()[0] / config.patch_size;
            const int64_t grid_h = image.shape()[1] / config.patch_size;
            vision_position_h_vec.resize(grid_w * grid_h);
            vision_position_w_vec.resize(grid_w * grid_h);
            for (int64_t index = 0; index < grid_w * grid_h; ++index) {
                vision_position_h_vec[index] = static_cast<int32_t>(index / grid_w);
                vision_position_w_vec[index] = static_cast<int32_t>(index % grid_w);
            }
            auto get_graph = [&]() {
                auto graph = new_graph_custom(SENSENOVA_U1_GRAPH_SIZE);
                auto image_input = make_input(image);
                auto position_x = make_position_tensor(vision_position_w_vec, "snu15.understanding.position_x");
                auto position_y = make_position_tensor(vision_position_h_vec, "snu15.understanding.position_y");
                auto runner_ctx = get_context();
                auto hidden = understanding_vision->forward(&runner_ctx,
                                                             image_input,
                                                             position_x,
                                                             position_y);
                ggml_build_forward_expand(graph, hidden);
                return graph;
            };
            if (graph_inspector) {
                inspection_ok = inspect_graph(get_graph, false);
                return {};
            }
            return restore_trailing_singleton_dims(
                GGMLRunner::compute<float>(get_graph, n_threads, false, false, false),
                3);
        }

        ggml_tensor* make_position_tensor(const std::vector<int32_t>& values,
                                          const std::string& name) {
            auto tensor = ggml_new_tensor_1d(compute_ctx, GGML_TYPE_I32, values.size());
            ggml_set_name(tensor, name.c_str());
            set_backend_tensor_data(tensor, values.data());
            return tensor;
        }

        ggml_cgraph* build_prefix_graph(const sd::Tensor<int32_t>& input_ids_tensor,
                                        const std::string& prefix_cache) {
            ggml_cgraph* graph   = new_graph_custom(SENSENOVA_U1_GRAPH_SIZE);
            ggml_tensor* ids     = make_input(input_ids_tensor);
            const int64_t length = input_ids_tensor.numel();

            position_t_vec.resize(length);
            position_h_vec.assign(length, 0);
            position_w_vec.assign(length, 0);
            for (int64_t i = 0; i < length; ++i) {
                position_t_vec[i] = static_cast<int32_t>(i);
            }
            auto position_t = make_position_tensor(position_t_vec, "snu15.prefix.position_t");
            auto position_h = make_position_tensor(position_h_vec, "snu15.prefix.position_h");
            auto position_w = make_position_tensor(position_w_vec, "snu15.prefix.position_w");

            attention_mask_vec.assign(static_cast<size_t>(length * length), 0.f);
            for (int64_t query = 0; query < length; ++query) {
                for (int64_t key = query + 1; key < length; ++key) {
                    attention_mask_vec[static_cast<size_t>(query * length + key)] = -INFINITY;
                }
            }
            auto attention_mask = ggml_new_tensor_2d(compute_ctx,
                                                     GGML_TYPE_F32,
                                                     length,
                                                     length);
            ggml_set_name(attention_mask, "snu15.prefix.attention_mask");
            set_backend_tensor_data(attention_mask, attention_mask_vec.data());

            auto runner_ctx = get_context();
            auto text_model = model.text_model();
            auto hidden     = text_model->embed(&runner_ctx, ids);
            hidden          = text_model->forward(&runner_ctx,
                                                  hidden,
                                                  position_t,
                                                  position_h,
                                                  position_w,
                                                  attention_mask,
                                                  Branch::UNDERSTANDING,
                                                  prefix_cache);
            ggml_build_forward_expand(graph, hidden);
            return graph;
        }

        bool ensure_prefix_cache(int n_threads,
                                 const sd::Tensor<int32_t>& input_ids,
                                 int slot,
                                 std::string* prefix_cache,
                                 int64_t* prefix_length) {
            const uint64_t hash = hash_input_ids(input_ids, slot);
            if (external_prefix) {
                const auto it = imported_prefixes.find(hash);
                if (it != imported_prefixes.end() && get_cache_tensor_by_name(it->second + ".0.k") != nullptr) {
                    *prefix_cache = it->second;
                    *prefix_length = imported_prefix_lengths.at(hash);
                    return true;
                }
                LOG_ERROR("SenseNova U1.5 requires an imported prefix for this token sequence");
                return false;
            }
            *prefix_cache       = cache_prefix(hash);
            *prefix_length      = input_ids.numel();
            if (cached_prefix_hashes.find(hash) != cached_prefix_hashes.end() &&
                get_cache_tensor_by_name(*prefix_cache + ".0.k") != nullptr) {
                return true;
            }

            if (cached_prefix_hashes.size() >= 2) {
                free_cache_ctx_and_buffer();
                cached_prefix_hashes.clear();
            }
            auto get_graph = [&]() {
                return build_prefix_graph(input_ids, *prefix_cache);
            };
            auto result = GGMLRunner::compute<float>(get_graph,
                                                     n_threads,
                                                     false,
                                                     true,
                                                     true,
                                                     true);
            if (!result.has_value()) {
                LOG_ERROR("SenseNova U1.5 prefix cache computation failed");
                return false;
            }
            cached_prefix_hashes.insert(hash);
            return true;
        }

        ggml_cgraph* build_graph(const sd::Tensor<float>& x_tensor,
                                 const sd::Tensor<float>& timestep_tensor,
                                 const std::string& prefix_cache,
                                 int64_t prefix_length,
                                 const sd_kv_prefix_t* inspect_prefix = nullptr) {
            ggml_cgraph* graph = new_graph_custom(SENSENOVA_U1_GRAPH_SIZE);
            ggml_tensor* x     = make_input(x_tensor);
            ggml_tensor* t     = make_input(timestep_tensor);
            GGML_ASSERT(x->ne[3] == 1);
            GGML_ASSERT(x->ne[0] % config.image_token_stride() == 0);
            GGML_ASSERT(x->ne[1] % config.image_token_stride() == 0);

            const int64_t grid_w  = x->ne[0] / config.patch_size;
            const int64_t grid_h  = x->ne[1] / config.patch_size;
            const int64_t token_w = grid_w / config.vision_downsample_factor;
            const int64_t token_h = grid_h / config.vision_downsample_factor;
            const int64_t tokens  = token_w * token_h;

            // Upload is deferred until compute; image-token positions need separate storage.
            vision_position_h_vec.resize(grid_w * grid_h);
            vision_position_w_vec.resize(grid_w * grid_h);
            for (int64_t index = 0; index < grid_w * grid_h; ++index) {
                vision_position_h_vec[index] = static_cast<int32_t>(index / grid_w);
                vision_position_w_vec[index] = static_cast<int32_t>(index % grid_w);
            }
            auto vision_position_x = make_position_tensor(vision_position_w_vec, "snu15.vision.position_x");
            auto vision_position_y = make_position_tensor(vision_position_h_vec, "snu15.vision.position_y");

            auto runner_ctx     = get_context();
            auto hidden         = model.vision_embeddings()->forward(&runner_ctx,
                                                                     x,
                                                                     vision_position_x,
                                                                     vision_position_y);
            auto time_embedding = model.timestep_embedder()->forward(&runner_ctx, t);
            time_embedding      = ggml_reshape_3d(compute_ctx, time_embedding, config.hidden_size, 1, 1);
            hidden              = ggml_add(compute_ctx, hidden, time_embedding);

            if (config.add_noise_scale_embedding) {
                const float image_tokens = static_cast<float>(tokens);
                const float noise_scale  = std::min(config.noise_scale_max_value,
                                                    std::sqrt(image_tokens / config.noise_scale_base_image_seq_len));
                noise_scale_vec          = {noise_scale / config.noise_scale_max_value};
                auto noise_scale_tensor  = ggml_new_tensor_1d(compute_ctx, GGML_TYPE_F32, 1);
                ggml_set_name(noise_scale_tensor, "snu15.noise_scale");
                set_backend_tensor_data(noise_scale_tensor, noise_scale_vec.data());
                auto noise_embedding = model.noise_scale_embedder()->forward(&runner_ctx, noise_scale_tensor);
                noise_embedding      = ggml_reshape_3d(compute_ctx, noise_embedding, config.hidden_size, 1, 1);
                hidden               = ggml_add(compute_ctx, hidden, noise_embedding);
            }

            position_t_vec.assign(tokens, static_cast<int32_t>(prefix_length));
            position_h_vec.resize(tokens);
            position_w_vec.resize(tokens);
            for (int64_t index = 0; index < tokens; ++index) {
                position_h_vec[index] = static_cast<int32_t>(index / token_w);
                position_w_vec[index] = static_cast<int32_t>(index % token_w);
            }
            auto position_t = make_position_tensor(position_t_vec, "snu15.image.position_t");
            auto position_h = make_position_tensor(position_h_vec, "snu15.image.position_h");
            auto position_w = make_position_tensor(position_w_vec, "snu15.image.position_w");

            if (inspect_prefix) {
                std::map<std::string, ggml_tensor*> descriptors;
                for (size_t i = 0; i < inspect_prefix->layer_count; ++i) {
                    const auto layer = prefix_cache + "." + std::to_string(i);
                    for (const auto& [suffix, source] : {std::make_pair(".k", inspect_prefix->keys[i]),
                                                        std::make_pair(".v", inspect_prefix->values[i])}) {
                        auto* tensor = ggml_new_tensor(compute_ctx, config.generation_compute_type, GGML_MAX_DIMS, source->ne);
                        const auto name = layer + suffix;
                        ggml_set_name(tensor, name.c_str());
                        descriptors.emplace(name, tensor);
                    }
                }
                runner_ctx.get_cache_tensor = [descriptors = std::move(descriptors)](const std::string& name) {
                    const auto it = descriptors.find(name);
                    return it == descriptors.end() ? nullptr : it->second;
                };
            }

            hidden            = model.text_model()->forward(&runner_ctx,
                                                            hidden,
                                                            position_t,
                                                            position_h,
                                                            position_w,
                                                            nullptr,
                                                            Branch::GENERATION,
                                                            prefix_cache);
            hidden            = ggml_reshape_4d(compute_ctx,
                                                hidden,
                                                config.hidden_size,
                                                token_w,
                                                token_h,
                                                x->ne[3]);
            hidden            = ggml_cont(compute_ctx, ggml_permute(compute_ctx, hidden, 2, 0, 1, 3));
            auto x_prediction = model.pixel_decoder()->forward(&runner_ctx, hidden);
            if (x_prediction->type != GGML_TYPE_F32) {
                x_prediction = ggml_cast(compute_ctx, x_prediction, GGML_TYPE_F32);
            }

            const float timestep = timestep_tensor.values()[0];
            const float denom    = std::max(1.f - timestep, config.t_eps);
            auto velocity        = ggml_scale(compute_ctx,
                                              ggml_sub(compute_ctx, x_prediction, x),
                                              1.f / denom);
            ggml_build_forward_expand(graph, velocity);
            if (config.generation_compute_type == GGML_TYPE_F16) {
                for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                    const ggml_tensor* node = ggml_graph_node(graph, i);
                    if (node->op == GGML_OP_RMS_NORM || node->op == GGML_OP_SOFT_MAX || node->op == GGML_OP_ROPE) {
                        GGML_ASSERT(node->type == GGML_TYPE_F32);
                    }
                }
            }
            return graph;
        }

        bool inspect_graphs(int slot, const sd_kv_prefix_t* prefix, int width, int height,
                            sd_sensenova_u1_graph_cb_t callback, void* data) {
            if (!external_prefix || !callback || graph_inspector || width <= 0 || height <= 0 ||
                width % config.image_token_stride() || height % config.image_token_stride()) {
                return false;
            }
            graph_inspector = callback;
            graph_inspector_data = data;
            struct Reset {
                SenseNovaU1Runner& runner;
                ~Reset() { runner.graph_inspector = nullptr; }
            } reset{*this};
            const auto image = sd::zeros<float>({width, height, config.in_channels, 1});
            if (!prefix) {
                inspection_ok = false;
                encode_understanding_image(0, image);
                return inspection_ok;
            }
            if (!set_kv_prefix_slot(0, slot, *prefix)) {
                return false;
            }
            const auto length = prefix->positions ? static_cast<int64_t>(prefix->positions[prefix->token_count - 1]) + 1
                                                  : static_cast<int64_t>(prefix->token_count);
            const auto timestep = sd::zeros<float>({1});
            return inspect_graph([&] { return build_graph(image, timestep, prefix_name(slot), length, prefix); }, true);
        }

    private:
        sd_sensenova_u1_graph_cb_t graph_inspector = nullptr;
        void* graph_inspector_data = nullptr;
        bool inspection_ok = false;

        bool inspect_graph(get_graph_cb_t build, bool denoise) {
            struct Reset {
                SenseNovaU1Runner& runner;
                ~Reset() {
                    runner.cache_tensor_map.clear();
                    runner.free_compute_ctx();
                }
            } reset{*this};
            ggml_cgraph* graph = nullptr;
            return prepare_compute_graph(std::move(build), &graph) && graph_inspector(denoise, graph, graph_inspector_data);
        }

    public:
        sd::Tensor<float> compute(int n_threads,
                                  const sd::Tensor<float>& x,
                                  const sd::Tensor<float>& timestep,
                                  const sd::Tensor<int32_t>& input_ids) {
            return compute(n_threads, x, timestep, input_ids, 0);
        }

        sd::Tensor<float> compute(int n_threads,
                                  const sd::Tensor<float>& x,
                                  const sd::Tensor<float>& timestep,
                                  const sd::Tensor<int32_t>& input_ids,
                                  int slot) {
            std::string prefix_cache;
            int64_t prefix_length = 0;
            if (!ensure_prefix_cache(n_threads, input_ids, slot, &prefix_cache, &prefix_length)) {
                return {};
            }
            auto get_graph = [&]() {
                return build_graph(x, timestep, prefix_cache, prefix_length);
            };
            return restore_trailing_singleton_dims(
                GGMLRunner::compute<float>(get_graph, n_threads, false, false, false),
                x.dim());
        }

        sd::Tensor<float> compute(int n_threads,
                                  const DiffusionParams& diffusion_params) override {
            GGML_ASSERT(diffusion_params.x != nullptr);
            GGML_ASSERT(diffusion_params.timesteps != nullptr);
            const auto* extra = diffusion_extra_as<SenseNovaU1DiffusionExtra>(diffusion_params);
            GGML_ASSERT(extra->input_ids != nullptr);
            return compute(n_threads,
                           *diffusion_params.x,
                           *diffusion_params.timesteps,
                           *extra->input_ids,
                           extra->kv_prefix_slot >= 0 ? extra->kv_prefix_slot : 0);
        }
    };
}  // namespace SenseNovaU1

#endif  // __SD_MODEL_DIFFUSION_SENSENOVA_U1_H__
