#include "targets.hpp"

#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace trace {

std::vector<Target> readTargets(const std::string& csvPath) {
  std::ifstream in(csvPath);
  if (!in) throw std::runtime_error("cannot open " + csvPath);

  struct Row {
    std::string file;
    cv::Rect box;
    bool scored;
  };
  std::vector<Row> rows;
  auto trim = [](std::string s) {
    s.erase(0, s.find_first_not_of(" \t\r"));
    s.erase(s.find_last_not_of(" \t\r") + 1);
    return s;
  };
  std::string line;
  while (std::getline(in, line)) {
    line = trim(line);
    if (line.empty() || line[0] == '#') continue;
    std::vector<std::string> f;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) f.push_back(trim(tok));
    if (f.size() < 5) continue;
    try {
      const cv::Rect b(std::stoi(f[1]), std::stoi(f[2]), std::stoi(f[3]), std::stoi(f[4]));
      const bool scored = f.size() < 6 || f[5].empty() || std::stoi(f[5]) != 0;
      rows.push_back({f[0], b, scored});
    } catch (const std::exception&) {  // header row
    }
  }

  std::map<std::string, std::vector<cv::Rect>> byFile;
  for (const Row& r : rows) byFile[r.file].push_back(r.box);

  std::vector<Target> out;
  for (const Row& r : rows) {
    if (!r.scored) continue;
    Target t{r.file, r.box, {}};
    bool skippedSelf = false;
    for (const cv::Rect& b : byFile[r.file]) {
      if (!skippedSelf && b == r.box) {
        skippedSelf = true;
        continue;
      }
      t.exclude.push_back(b);
    }
    out.push_back(std::move(t));
  }
  return out;
}

}  // namespace trace
