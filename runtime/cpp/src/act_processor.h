#pragma once
// CPU pre/post-processing for the ACT policy (same math as runtime/python/act_common.py).
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

class ActProcessor {
 public:
  static constexpr int kW = 640, kH = 480, kChunk = 100, kDim = 14;

  // norm_stats.txt: one line per array "<name> v0 v1 ..."
  bool load_norm(const std::string& path) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    std::map<std::string, std::vector<float>> d;
    while (std::getline(in, line)) {
      std::istringstream ss(line);
      std::string k;
      if (!(ss >> k)) continue;
      float v;
      while (ss >> v) d[k].push_back(v);
    }
    for (const char* k : {"image_mean", "image_std", "state_mean", "state_std", "action_mean", "action_std"})
      if (!d.count(k)) return false;
    im_mean_ = d["image_mean"]; im_std_ = d["image_std"];
    st_mean_ = d["state_mean"]; st_std_ = d["state_std"];
    a_mean_ = d["action_mean"]; a_std_ = d["action_std"];
    return im_mean_.size() == 3 && st_mean_.size() == kDim && a_mean_.size() == kDim;
  }

  static int8_t quant(float x, float s, int lo = -128, int hi = 127) {
    return static_cast<int8_t>(std::min(hi, std::max(lo, static_cast<int>(std::floor(x / s + 0.5f)))));
  }

  // set the input scales read from the model, build the pixel LUT [3][256]
  void configure(float image_scale, float state_scale, size_t state_bytes, size_t out_bytes,
                 size_t out_elem_bytes = sizeof(int16_t)) {
    s_state_ = state_scale;
    state_bytes_ = state_bytes;
    out_pitch_ = static_cast<int>(out_bytes / out_elem_bytes / kChunk);
    for (int c = 0; c < 3; ++c)
      for (int v = 0; v < 256; ++v)
        lut_[c][v] = static_cast<uint8_t>(quant((v / 255.0f - im_mean_[c]) / im_std_[c], image_scale));
  }

  // BGR image -> planar RGB int8 codes (C,H,W)
  void prepare_image(const cv::Mat& bgr, std::vector<uint8_t>& out) const {
    cv::Mat m = bgr;
    if (m.cols != kW || m.rows != kH) cv::resize(bgr, m, cv::Size(kW, kH), 0, 0, cv::INTER_AREA);
    out.resize(static_cast<size_t>(3) * kW * kH);
    for (int y = 0; y < kH; ++y) {
      const uint8_t* p = m.ptr<uint8_t>(y);
      for (int x = 0; x < kW; ++x) {
        const size_t o = static_cast<size_t>(y) * kW + x;
        out[o] = lut_[0][p[3 * x + 2]];                              // R
        out[o + static_cast<size_t>(kW) * kH] = lut_[1][p[3 * x + 1]];  // G
        out[o + 2 * static_cast<size_t>(kW) * kH] = lut_[2][p[3 * x]];  // B
      }
    }
  }

  void prepare_state(const std::vector<float>& state, std::vector<uint8_t>& out) const {
    out.assign(state_bytes_, 0);
    for (int j = 0; j < kDim; ++j)
      out[j] = static_cast<uint8_t>(quant((state[j] - st_mean_[j]) / (st_std_[j] + 1e-8f), s_state_));
  }

  // int16 output (row pitch out_pitch_) -> raw joint targets [100][14]
  std::vector<float> decode(const std::vector<int16_t>& raw, float scale) const {
    std::vector<float> a(kChunk * kDim);
    for (int t = 0; t < kChunk; ++t)
      for (int j = 0; j < kDim; ++j)
        a[t * kDim + j] = raw[t * out_pitch_ + j] * scale * a_std_[j] + a_mean_[j];
    return a;
  }

  static void draw(const cv::Mat& bgr, const std::vector<float>& act, cv::Mat& out) {
    const int h = 300;
    cv::Mat plot(h, bgr.cols, CV_8UC3, cv::Scalar(255, 255, 255));
    cv::RNG rng(1);
    for (int j = 0; j < kDim; ++j) {
      float lo = 1e30f, hi = -1e30f;
      for (int t = 0; t < kChunk; ++t) { lo = std::min(lo, act[t * kDim + j]); hi = std::max(hi, act[t * kDim + j]); }
      std::vector<cv::Point> pts;
      for (int t = 0; t < kChunk; ++t) {
        const float y = (act[t * kDim + j] - lo) / std::max(hi - lo, 1e-6f);
        pts.emplace_back(static_cast<int>(10 + t * (plot.cols - 20) / (kChunk - 1.0)), static_cast<int>(h - 20 - y * (h - 50)));
      }
      cv::polylines(plot, pts, false, cv::Scalar(rng.uniform(0, 200), rng.uniform(0, 200), rng.uniform(0, 200)), 1, cv::LINE_AA);
    }
    cv::putText(plot, "action chunk 100x14 (per-joint scaled)", cv::Point(10, 18), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    cv::vconcat(bgr, plot, out);
  }

 private:
  std::vector<float> im_mean_, im_std_, st_mean_, st_std_, a_mean_, a_std_;
  uint8_t lut_[3][256] = {};
  float s_state_ = 0.0625f;
  size_t state_bytes_ = 16;
  int out_pitch_ = 16;
};

inline bool read_state(const std::string& path, std::vector<float>& s) {
  std::ifstream in(path);
  float v;
  s.clear();
  while (in >> v) s.push_back(v);
  return s.size() == ActProcessor::kDim;
}
