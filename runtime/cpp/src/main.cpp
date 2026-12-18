// ACT policy demo/benchmark: preprocess -> BSNN run+wait -> action de-normalisation -> draw.
// Single frame:  act_policy -m <.meta> -i <image> -s <state.txt> --norm <norm_stats.txt> -o <result.jpg>
//                           [-w 10] [-l 50] [--dump actions.txt]
// Frame list:    act_policy -m <.meta> --list <list.txt> --norm <norm_stats.txt> [-w 10] [--dump actions.txt]
//   list line: "<image path> <state txt path>"; dump line: 1400 floats (100x14 raw joint targets) per frame.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "act_model.h"
#include "act_processor.h"
#include "timing.h"

static double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char** argv) {
  std::string image_path = "../../test_data/sample_0.png";
  std::string state_path = "../../test_data/sample_0_state.txt";
  std::string model_path = "../../model/c1200/act-aloha-sim-transfer-cube-policy-c1200/act-aloha-sim-transfer-cube-policy.meta";
  std::string norm_path = "../../test_data/norm_stats.txt";
  std::string output_path = "../../test_data/act-aloha-sim-transfer-cube-policy_inferresult.jpg";
  std::string list_path, dump_path;
  int warmup = 10, loops = 50;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-i" && i + 1 < argc) image_path = argv[++i];
    else if (a == "-s" && i + 1 < argc) state_path = argv[++i];
    else if (a == "-m" && i + 1 < argc) model_path = argv[++i];
    else if (a == "--norm" && i + 1 < argc) norm_path = argv[++i];
    else if (a == "-o" && i + 1 < argc) output_path = argv[++i];
    else if (a == "--list" && i + 1 < argc) list_path = argv[++i];
    else if (a == "--dump" && i + 1 < argc) dump_path = argv[++i];
    else if (a == "-w" && i + 1 < argc) warmup = std::max(0, std::stoi(argv[++i]));
    else if (a == "-l" && i + 1 < argc) loops = std::max(1, std::stoi(argv[++i]));
  }

  ActProcessor proc;
  if (!proc.load_norm(norm_path)) {
    std::cerr << "cannot load norm stats: " << norm_path << std::endl;
    return 2;
  }
  ActModel model(model_path);
  if (!model.valid()) {
    std::cerr << "model initialization failed: " << model_path << std::endl;
    return 4;
  }
  proc.configure(model.image_scale(), model.state_scale(), model.state_bytes(), model.output_bytes(),
                 model.output_elem_bytes());
  std::cout << "input scales: image " << model.image_scale() << ", state " << model.state_scale()
            << "; action scale " << model.action_scale() << std::endl;

  // build the work list
  std::vector<std::pair<std::string, std::string>> items;
  if (!list_path.empty()) {
    std::ifstream in(list_path);
    std::string a, b;
    while (in >> a >> b) items.emplace_back(a, b);
  } else {
    items.emplace_back(image_path, state_path);
  }
  if (items.empty()) {
    std::cerr << "no input" << std::endl;
    return 2;
  }
  std::ofstream dump;
  if (!dump_path.empty()) dump.open(dump_path);

  const bool single = list_path.empty();
  const int iters = single ? warmup + loops : static_cast<int>(items.size()) + warmup;
  std::vector<double> pre_ms, inf_ms, post_ms, total_ms;
  std::vector<uint8_t> x_img, x_state;
  std::vector<int16_t> raw;
  std::vector<float> actions;
  cv::Mat image;
  Timing timer;
  for (int it = 0; it < iters; ++it) {
    // list mode: the first `warmup` iterations repeat item 0 (not recorded, not dumped)
    const size_t k = single ? 0 : (it < warmup ? 0 : it - warmup);
    const bool record = it >= warmup;
    image = cv::imread(items[k].first);
    std::vector<float> state;
    if (image.empty() || !read_state(items[k].second, state)) {
      std::cerr << "cannot read " << items[k].first << " / " << items[k].second << std::endl;
      return 3;
    }
    timer.start();
    proc.prepare_image(image, x_img);
    proc.prepare_state(state, x_state);
    const double pre = timer.elapsed_ms();
    timer.start();
    if (!model.run(x_img, x_state, raw)) return 5;
    const double inf = timer.elapsed_ms();
    timer.start();
    actions = proc.decode(raw, model.action_scale());
    const double post = timer.elapsed_ms();
    if (!record) continue;
    pre_ms.push_back(pre);
    inf_ms.push_back(inf);
    post_ms.push_back(post);
    total_ms.push_back(pre + inf + post);
    if (dump.is_open()) {
      for (float v : actions) dump << v << ' ';
      dump << '\n';
    }
  }

  if (single) {
    cv::Mat vis;
    ActProcessor::draw(image, actions, vis);
    if (!cv::imwrite(output_path, vis)) {
      std::cerr << "failed to write output image: " << output_path << std::endl;
      return 6;
    }
    std::cout << "action chunk first step:";
    for (int j = 0; j < ActProcessor::kDim; ++j) std::cout << ' ' << actions[j];
    std::cout << std::endl << "result: " << output_path << std::endl;
  }
  const double inf = median(inf_ms);
  std::cout << "frames: " << inf_ms.size() << " (warmup " << warmup << ")" << std::endl;
  std::cout << "preprocess_median_ms: " << median(pre_ms) << std::endl;
  std::cout << "inference_median_ms: " << inf << " (FPS " << (inf > 0 ? 1000.0 / inf : 0) << ")" << std::endl;
  std::cout << "postprocess_median_ms: " << median(post_ms) << std::endl;
  const double tot = median(total_ms);
  std::cout << "total_median_ms: " << tot << " (end-to-end FPS " << (tot > 0 ? 1000.0 / tot : 0) << ")" << std::endl;
  return 0;
}
