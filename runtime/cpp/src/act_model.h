#pragma once
// BSNN wrapper for the ACT policy package: 2 inputs (image INT8, state INT8), 1 output (action INT16).
#include <bsnn.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

class ActModel {
 public:
  explicit ActModel(const std::string& meta_path) {
    if (!check(bsnn_init(&ctx_, meta_path.c_str(), BSNN_FLAG_ENABLE_BUFFER_OUTSIDE, 0, BSNN_CORE_MASK_AUTO),
               "bsnn_init"))
      return;
    int inputs = 0, outputs = 0;
    if (!check(bsnn_query(ctx_, BSNN_QUERY_MODEL_INPUTS_NUMS, &inputs, sizeof(inputs)), "query inputs") ||
        !check(bsnn_query(ctx_, BSNN_QUERY_MODEL_OUTPUTS_NUMS, &outputs, sizeof(outputs)), "query outputs") ||
        inputs != 2 || outputs != 1) {
      std::cerr << "unexpected tensor count: " << inputs << ", " << outputs << std::endl;
      return;
    }
    in_attrs_.resize(inputs);
    out_attrs_.resize(outputs);
    if (!check(bsnn_query(ctx_, BSNN_QUERY_MODEL_INPUTS_ATTR, in_attrs_.data(),
                          in_attrs_.size() * sizeof(bsnn_tensor_attr)), "query input attr") ||
        !check(bsnn_query(ctx_, BSNN_QUERY_MODEL_OUTPUTS_ATTR, out_attrs_.data(),
                          out_attrs_.size() * sizeof(bsnn_tensor_attr)), "query output attr"))
      return;
    size_t internal_size = 0;
    if (!check(bsnn_query(ctx_, BSNN_QUERY_MODEL_INTERNAL_SIZE, &internal_size, sizeof(internal_size)),
               "query internal size") || internal_size == 0)
      return;
    internal_mem_ = bsnn_mem_create(ctx_, internal_size);
    if (!internal_mem_ || !check(bsnn_set_internal_mem(ctx_, 0, internal_mem_), "set internal mem")) return;
    in_mem_.assign(inputs, nullptr);
    for (int i = 0; i < inputs; ++i) {
      in_mem_[i] = bsnn_mem_create(ctx_, in_attrs_[i].size);
      if (!in_mem_[i] || !check(bsnn_set_input_mem(ctx_, i, 0, in_mem_[i]), "set input")) return;
      const std::string n = in_attrs_[i].tensor_name ? in_attrs_[i].tensor_name : "";
      if (n == "image") image_idx_ = i;
      else if (n == "state") state_idx_ = i;
    }
    if (image_idx_ < 0 || state_idx_ < 0) {
      std::cerr << "input tensors 'image'/'state' not found in model" << std::endl;
      return;
    }
    out_mem_ = bsnn_mem_create(ctx_, out_attrs_[0].size);
    if (!out_mem_ || !check(bsnn_set_output_mem(ctx_, 0, 0, out_mem_), "set output")) return;
    data_unit_ = bsnn_get_dataunit(ctx_);
    if (!data_unit_) {
      std::cerr << "get BSNN data unit failed" << std::endl;
      return;
    }
    initialized_ = true;
  }

  ~ActModel() {
    if (data_unit_) bsnn_put_dataunit(ctx_, data_unit_);
    for (auto m : in_mem_) if (m) bsnn_mem_destroy(ctx_, m);
    if (out_mem_) bsnn_mem_destroy(ctx_, out_mem_);
    if (internal_mem_) bsnn_mem_destroy(ctx_, internal_mem_);
    if (ctx_) bsnn_deinit(ctx_);
  }

  bool valid() const { return initialized_; }
  size_t image_bytes() const { return in_attrs_[image_idx_].size; }
  size_t state_bytes() const { return in_attrs_[state_idx_].size; }
  size_t output_bytes() const { return out_attrs_[0].size; }
  size_t output_elem_bytes() const {
    return (!out_attrs_.empty() && out_attrs_[0].dtype == BSNN_TENSOR_INT8) ? sizeof(int8_t) : sizeof(int16_t);
  }
  float image_scale() const { return scale(in_attrs_[image_idx_], 0.03125f); }
  float state_scale() const { return scale(in_attrs_[state_idx_], 0.0625f); }
  float action_scale() const { return scale(out_attrs_[0], 1.0f / 4096.0f); }

  bool run(const std::vector<uint8_t>& image, const std::vector<uint8_t>& state, std::vector<int16_t>& action) {
    if (!initialized_ || image.size() > in_mem_[image_idx_]->size || state.size() > in_mem_[state_idx_]->size)
      return false;
    std::memcpy(in_mem_[image_idx_]->va, image.data(), image.size());
    std::memcpy(in_mem_[state_idx_]->va, state.data(), state.size());
    for (auto m : in_mem_)
      if (!check(bsnn_mem_sync(ctx_, m, BSNN_MEM_SYNC_TO_DEVICE), "sync input")) return false;
    bsnn_infer infer{};
    infer.timeout_ms = 5000;
    infer.dataunit = data_unit_;
    if (!check(bsnn_run(ctx_, &infer), "bsnn_run") || !check(bsnn_wait(ctx_, &infer), "bsnn_wait")) return false;
    if (!check(bsnn_mem_sync(ctx_, out_mem_, BSNN_MEM_SYNC_FROM_DEVICE), "sync output")) return false;
    // A1000B0 上 ACT 输出张量为 INT8，C1200 为 INT16；按 dtype 统一转为 int16_t
    if (!out_attrs_.empty() && out_attrs_[0].dtype == BSNN_TENSOR_INT8) {
      const size_t n = out_mem_->size;
      const auto* src = static_cast<const int8_t*>(out_mem_->va);
      action.resize(n);
      for (size_t i = 0; i < n; ++i) action[i] = static_cast<int16_t>(src[i]);
      return true;
    }
    action.resize(out_mem_->size / sizeof(int16_t));
    std::memcpy(action.data(), out_mem_->va, out_mem_->size);
    return true;
  }

 private:
  static float scale(const bsnn_tensor_attr& a, float fallback) {
    if (!a.quant || !a.quant->quantized || a.quant->channel_count <= 0) return fallback;
    return a.quant->quant_infos[0].scale;
  }
  bool check(BSNN_RET ret, const char* name) {
    if (ret != BSNN_SUCCESS) {
      std::cerr << name << " failed: " << ret << std::endl;
      return false;
    }
    return true;
  }

  BSNN_CTX ctx_ = nullptr;
  BSNN_DATAUNIT data_unit_ = nullptr;
  BSNN_MEM internal_mem_ = nullptr;
  BSNN_MEM out_mem_ = nullptr;
  std::vector<BSNN_MEM> in_mem_;
  std::vector<bsnn_tensor_attr> in_attrs_, out_attrs_;
  int image_idx_ = -1, state_idx_ = -1;
  bool initialized_ = false;
};
