#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace uppe_view {

struct Row {
  double z = 0.0;
  double value = 0.0;
};

struct Sample {
  double z = 0.0;
  double imax = 0.0;
  double nemax = 0.0;
  double den = 0.0;
  double step_seconds = 0.0;
};

// Incremental shared reader. A trailing line without '\n' remains buffered.
class TailReader {
 public:
  explicit TailReader(std::filesystem::path path = {});

  void set_path(std::filesystem::path path);
  const std::filesystem::path& path() const { return path_; }
  bool read_lines(std::vector<std::string>& lines, bool& reset);

 private:
  std::filesystem::path path_;
  std::uint64_t offset_ = 0;
  std::string partial_;
};

bool parse_data_row(const std::string& line, Row& row);
bool parse_step_time(const std::string& line, double& seconds);

class Telemetry {
 public:
  Telemetry(const std::filesystem::path& result_dir, const std::filesystem::path& log_path);

  // Returns true if the committed series changed.
  bool poll();
  const std::vector<Sample>& samples() const { return samples_; }
  const std::filesystem::path& result_dir() const { return result_dir_; }
  const std::filesystem::path& log_path() const { return log_.path(); }

 private:
  void clear();
  void ingest(TailReader& reader, std::vector<Row>& rows, bool& any_reset);
  void rebuild();

  std::filesystem::path result_dir_;
  TailReader imax_, nemax_, den_, log_;
  std::vector<Row> imax_rows_, nemax_rows_, den_rows_;
  std::vector<double> step_times_;
  std::vector<Sample> samples_;
};

// Keeps chronological extrema while limiting a plotted line to about 2*pixel_width points.
std::vector<Row> downsample(const std::vector<Row>& rows, int pixel_width);

}  // namespace uppe_view
